"""Asyncio UDS / loopback TCP JSON-RPC 2.0 server for `veora-infer`.

Protocol framing: 4-byte big-endian uint32 payload length followed by UTF-8 JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import struct
import time
from pathlib import Path
from typing import Any

from veora_infer.character_catalog import resolve_character_model
from veora_infer.model_inspect import inspect_model_file
from veora_infer.pipelines.dereverb import run_dereverb
from veora_infer.pipelines.pitch import run_pitch_extract
from veora_infer.pipelines.separation import run_separation
from veora_infer.pipelines.voice_convert import run_voice_convert
from veora_infer.shm_bridge import (
    LAYOUT_F0_CURVE_F32,
    LAYOUT_PLANAR_AUDIO_F32,
    read_shm_array,
    write_shm_array,
)
from veora_infer.tile_engine import WarmTileEngine, analyze_voice_star
from veora_infer.vram_governor import VramGovernor

LEN_STRUCT = struct.Struct(">I")


class WorkerServer:
    def __init__(self, socket_path: str | None = None, tcp_addr: str | None = None) -> None:
        if bool(socket_path) == bool(tcp_addr):
            raise ValueError("Specify exactly one of socket_path or tcp_addr")
        self.socket_path = socket_path
        self.tcp_addr = tcp_addr
        self.governor = VramGovernor()
        self.tile_engine = WarmTileEngine(self.governor)
        self.cancelled_jobs: set[str] = set()
        self.stop_event = asyncio.Event()
        self._write_lock = asyncio.Lock()

    async def _send_frame(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        import json

        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        async with self._write_lock:
            writer.write(LEN_STRUCT.pack(len(data)) + data)
            await writer.drain()

    def _emit_progress_sync(
        self,
        loop: asyncio.AbstractEventLoop,
        writer: asyncio.StreamWriter,
        job_id: str,
        stage: str,
        fraction: float,
        message: str,
    ) -> None:
        hw = self.governor.hardware_info()
        frame = {
            "jsonrpc": "2.0",
            "method": "progress",
            "params": {
                "job_id": job_id,
                "stage": stage,
                "fraction": float(max(0.0, min(1.0, fraction))),
                "message": message,
                "vram_used_mb": hw["vram_used_mb"],
                "vram_total_mb": hw["vram_total_mb"],
            },
        }
        asyncio.run_coroutine_threadsafe(self._send_frame(writer, frame), loop)

    async def _dispatch(
        self,
        method: str,
        params: dict[str, Any],
        writer: asyncio.StreamWriter,
    ) -> Any:
        loop = asyncio.get_running_loop()

        if method == "ping":
            return {"ok": True}
        if method == "get_hardware_info":
            return self.governor.hardware_info()
        if method == "set_vram_budget":
            return self.governor.set_budget_mb(int(params.get("max_vram_mb", 4096)))
        if method == "purge_vram":
            self.tile_engine.evict_all()
            return self.governor.evict_all()
        if method == "analyze_voice_star":
            audio, sr, _ = read_shm_array(params["input_shm_path"], verify_crc=False)
            return await asyncio.to_thread(analyze_voice_star, audio, sr)
        if method == "inspect_model":
            return inspect_model_file(params["path"])
        if method == "resolve_character_model":
            query = str(params["query"])
            return await asyncio.to_thread(resolve_character_model, query)
        if method == "cancel_job":
            self.cancelled_jobs.add(str(params.get("job_id", "")))
            return {"ok": True}
        if method == "shutdown":
            self.tile_engine.evict_all()
            self.governor.evict_all()
            self.stop_event.set()
            return {"ok": True}

        job_id = str(params.get("job_id", "default"))
        self.cancelled_jobs.discard(job_id)
        cancel_check = lambda: job_id in self.cancelled_jobs  # noqa: E731

        if method == "run_separate":
            t0 = time.perf_counter()
            audio, sr, _ = read_shm_array(params["input_shm_path"], verify_crc=False)
            cb = lambda f, msg: self._emit_progress_sync(loop, writer, job_id, "separate", f, msg)  # noqa: E731
            force_dsp = bool(params.get("force_dsp", False))
            vocal, backing, backend, warnings = await asyncio.to_thread(
                run_separation,
                audio,
                sr,
                params.get("model_path"),
                self.governor,
                cb,
                cancel_check,
                force_dsp,
            )
            voc_ref = write_shm_array(vocal, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_voc")
            bak_ref = write_shm_array(backing, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_bak")
            # Enforce strict stage residency: release separator model immediately.
            self.governor.evict_all()
            return {
                "vocal": voc_ref,
                "backing": bak_ref,
                "backend": backend,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        if method == "run_dereverb":
            t0 = time.perf_counter()
            audio, sr, _ = read_shm_array(params["input_shm_path"], verify_crc=False)
            strength = float(params.get("strength", 0.55))
            cb = lambda f, msg: self._emit_progress_sync(loop, writer, job_id, "de_reverb", f, msg)  # noqa: E731
            force_dsp = bool(params.get("force_dsp", False))
            lead, bed, backend, warnings = await asyncio.to_thread(
                run_dereverb,
                audio,
                sr,
                strength,
                params.get("model_path"),
                self.governor,
                cb,
                cancel_check,
                force_dsp,
            )
            lead_ref = write_shm_array(lead, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_dry")
            bed_ref = write_shm_array(bed, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_hrm")
            self.governor.evict_all()
            return {
                "lead_dry": lead_ref,
                "harmony_bed": bed_ref,
                "backend": backend,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        if method == "run_extract_pitch":
            t0 = time.perf_counter()
            audio, sr, _ = read_shm_array(params["input_shm_path"], verify_crc=False)
            hop = int(params.get("hop_samples", 480))
            p_method = str(params.get("method", "yin_fft"))
            cb = lambda f, msg: self._emit_progress_sync(loop, writer, job_id, "pitch_extract", f, msg)  # noqa: E731
            f0, conf, backend, warnings = await asyncio.to_thread(
                run_pitch_extract, audio, sr, p_method, hop, params.get("model_path"), self.governor, cb, cancel_check
            )
            f0_ref = write_shm_array(f0, sr, LAYOUT_F0_CURVE_F32, prefix="veora_f0")
            conf_ref = write_shm_array(conf, sr, LAYOUT_F0_CURVE_F32, prefix="veora_conf")
            self.governor.evict_all()
            return {
                "f0": f0_ref,
                "confidence": conf_ref,
                "hop_samples": hop,
                "sample_rate": sr,
                "backend": backend,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        if method == "run_voice_convert":
            t0 = time.perf_counter()
            vocal, sr, _ = read_shm_array(params["vocal_shm_path"], verify_crc=False)
            src_f0, _, _ = read_shm_array(params["source_f0_shm_path"], verify_crc=False)
            tgt_f0, _, _ = read_shm_array(params["target_f0_shm_path"], verify_crc=False)
            ref_path = params.get("reference_shm_path")
            ref_audio = None
            if ref_path:
                ref_audio, _, _ = read_shm_array(ref_path, verify_crc=False)
            cb = lambda f, msg: self._emit_progress_sync(loop, writer, job_id, "voice_convert", f, msg)  # noqa: E731
            conv, backend, warnings = await asyncio.to_thread(
                run_voice_convert,
                vocal=vocal,
                sample_rate=sr,
                engine=str(params.get("engine", "acoustic_morph")),
                source_f0=src_f0,
                target_f0=tgt_f0,
                hop_samples=int(params.get("hop_samples", 480)),
                semitones=float(params.get("semitones", 0.0)),
                auto_transpose=bool(params.get("auto_transpose", False)),
                index_rate=float(params.get("index_rate", 0.5)),
                protect=float(params.get("protect", 0.33)),
                formant_shift=float(params.get("formant_shift", 1.0)),
                model_path=params.get("model_path"),
                index_path=params.get("index_path"),
                contentvec_path=params.get("contentvec_path"),
                reference_vocal=ref_audio,
                governor=self.governor,
                progress_cb=cb,
                cancel_check=cancel_check,
            )
            conv_ref = write_shm_array(conv, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_conv")
            self.governor.evict_all()
            return {
                "converted_vocal": conv_ref,
                "backend": backend,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        if method == "synthesize_phrase_tile":
            t0 = time.perf_counter()
            vocal, sr, _ = read_shm_array(params["vocal_shm_path"], verify_crc=False)
            src_f0, _, _ = read_shm_array(params["source_f0_shm_path"], verify_crc=False)
            tgt_f0, _, _ = read_shm_array(params["target_f0_shm_path"], verify_crc=False)
            keep_warm = bool(params.get("keep_warm", True))
            cb = lambda f, msg: self._emit_progress_sync(loop, writer, job_id, "voice_convert", f, msg)  # noqa: E731
            tile_wav, backend, warnings = await asyncio.to_thread(
                self.tile_engine.synthesize_phrase_tile,
                vocal=vocal,
                sample_rate=sr,
                source_f0=src_f0,
                target_f0=tgt_f0,
                hop_samples=int(params.get("hop_samples", 480)),
                stars=list(params.get("stars") or []),
                expression=dict(params.get("expression") or {}),
                index_rate=float(params.get("index_rate", 0.60)),
                protect=float(params.get("protect", 0.33)),
                formant_shift=float(params.get("formant_shift", 1.0)),
                force_dsp=bool(params.get("force_dsp", False)),
                keep_warm=keep_warm,
                progress_cb=cb,
                cancel_check=cancel_check,
            )
            tile_ref = write_shm_array(tile_wav, sr, LAYOUT_PLANAR_AUDIO_F32, prefix="veora_tile")
            if not keep_warm:
                self.tile_engine.evict_all()
                self.governor.evict_all()
            return {
                "tile_audio": tile_ref,
                "backend": backend,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        raise ValueError(f"Unknown RPC method: {method}")

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        import json

        try:
            while True:
                try:
                    len_bytes = await reader.readexactly(4)
                except asyncio.IncompleteReadError:
                    break
                frame_len = LEN_STRUCT.unpack(len_bytes)[0]
                if frame_len == 0 or frame_len > 64 * 1024 * 1024:
                    break
                payload = await reader.readexactly(frame_len)
                req = json.loads(payload.decode("utf-8"))
                req_id = req.get("id")
                method = str(req.get("method", ""))
                params = req.get("params") or {}
                try:
                    res = await self._dispatch(method, params, writer)
                    await self._send_frame(writer, {"jsonrpc": "2.0", "id": req_id, "result": res})
                except Exception as exc:
                    code = -32001 if "cancelled" in str(exc) else -32000
                    await self._send_frame(
                        writer,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": code, "message": str(exc)},
                        },
                    )
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def serve(self) -> None:
        sock: Path | None = None
        if self.tcp_addr is not None:
            host, port_str = self.tcp_addr.rsplit(":", 1)
            server = await asyncio.start_server(self.handle_client, host=host, port=int(port_str))
        else:
            assert self.socket_path is not None
            sock = Path(self.socket_path)
            if sock.exists():
                sock.unlink()
            server = await asyncio.start_unix_server(self.handle_client, path=self.socket_path)
            os.chmod(self.socket_path, 0o600)

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass

        async with server:
            await self.stop_event.wait()
        if sock is not None and sock.exists():
            sock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Veora isolated inference daemon")
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--socket", help="Unix domain socket path")
    transport.add_argument("--tcp", help="Loopback TCP bind address (host:port)")
    args = parser.parse_args()
    server = WorkerServer(socket_path=args.socket, tcp_addr=args.tcp)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
