from __future__ import annotations

import os
from pathlib import Path

import numpy as np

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
from veora_infer.vram_governor import VramGovernor


def _make_vocal_mix(sr: int = 48000, seconds: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    vocal = 0.35 * np.sin(2.0 * np.pi * 330.0 * t) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
    pad_l = 0.12 * np.sin(2.0 * np.pi * 130.81 * t)
    pad_r = 0.12 * np.sin(2.0 * np.pi * 196.0 * t)
    mix = np.stack([vocal + pad_l, vocal + pad_r], axis=0).astype(np.float32)
    ref = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    return mix, np.stack([ref, ref], axis=0)


def test_shm_audio_and_f0_roundtrip() -> None:
    arr = np.random.default_rng(42).standard_normal((2, 4096), dtype=np.float32)
    ref = write_shm_array(arr, 48000, LAYOUT_PLANAR_AUDIO_F32, compute_crc=True, prefix="veora_test")
    try:
        loaded, sr, layout = read_shm_array(ref["path"], verify_crc=True)
        assert sr == 48000
        assert layout == LAYOUT_PLANAR_AUDIO_F32
        assert np.array_equal(loaded, arr)
    finally:
        Path(ref["path"]).unlink(missing_ok=True)

    f0 = np.linspace(110.0, 440.0, 200, dtype=np.float32)
    f0_ref = write_shm_array(f0, 48000, LAYOUT_F0_CURVE_F32, compute_crc=True, prefix="veora_test_f0")
    try:
        loaded_f0, sr, layout = read_shm_array(f0_ref["path"], verify_crc=True)
        assert sr == 48000
        assert layout == LAYOUT_F0_CURVE_F32
        assert np.array_equal(loaded_f0, f0)
    finally:
        Path(f0_ref["path"]).unlink(missing_ok=True)


def test_vram_governor_and_oom_circuit_breaker() -> None:
    gov = VramGovernor()
    info = gov.hardware_info()
    assert info["vram_total_mb"] > 0
    assert info["vram_budget_mb"] <= info["vram_total_mb"]

    attempts: list[tuple[int, str]] = []

    def flaky_fn(chunk_frames: int, device: str) -> str:
        attempts.append((chunk_frames, device))
        if device == "gpu":
            raise RuntimeError("HIP out of memory")
        return f"ok:{chunk_frames}:{device}"

    res, warnings = gov.run_with_oom_circuit_breaker(
        flaky_fn,
        initial_chunk_frames=96000,
        min_chunk_frames=24000,
        preferred_device="gpu",
    )
    assert res == "ok:24000:cpu"
    assert len(attempts) == 4
    assert any("falling back to CPU" in w for w in warnings)


def test_full_worker_pipeline_stages() -> None:
    gov = VramGovernor()
    sr = 48000
    mix, ref = _make_vocal_mix(sr, seconds=1.2)
    noop_cb = lambda _f, _m: None  # noqa: E731
    never_cancel = lambda: False  # noqa: E731

    vocal, backing, sep_backend, _ = run_separation(
        mix, sr, None, gov, noop_cb, never_cancel, force_dsp=True
    )
    assert vocal.shape == mix.shape
    assert backing.shape == mix.shape
    assert np.max(np.abs((vocal + backing) - mix)) < 1e-4
    assert sep_backend

    dry, hrm, dr_backend, _ = run_dereverb(
        vocal, sr, 0.5, None, gov, noop_cb, never_cancel, force_dsp=True
    )
    assert dry.shape == vocal.shape
    assert hrm.shape == vocal.shape
    assert dr_backend

    f0, conf, f0_backend, _ = run_pitch_extract(dry, sr, "yin_fft", 480, None, gov, noop_cb, never_cancel)
    voiced = f0[f0 > 0]
    assert voiced.size > 50
    assert abs(float(np.median(voiced)) - 330.0) < 3.0
    assert f0_backend

    target_f0 = f0 * (2.0 ** (3.0 / 12.0))
    conv, vc_backend, _ = run_voice_convert(
        vocal=dry,
        sample_rate=sr,
        engine="seed_vc",
        source_f0=f0,
        target_f0=target_f0,
        hop_samples=480,
        semitones=3.0,
        index_rate=0.5,
        protect=0.33,
        formant_shift=1.08,
        model_path=None,
        index_path=None,
        contentvec_path=None,
        reference_vocal=ref,
        governor=gov,
        progress_cb=noop_cb,
        cancel_check=never_cancel,
    )
    assert conv.shape == dry.shape
    assert np.all(np.isfinite(conv))
    assert float(np.std(conv)) > 0.05
    assert vc_backend

    # Verify fundamental energy shifted cleanly up +3 semitones (330 Hz -> ~392 Hz).
    spec = np.abs(np.fft.rfft(conv[0]))
    freqs = np.fft.rfftfreq(conv.shape[1], 1.0 / sr)
    band = (freqs >= 250.0) & (freqs <= 550.0)
    peak_hz = float(freqs[band][np.argmax(spec[band])])
    assert abs(peak_hz - 392.4) < 8.0, f"expected fundamental peak ~392.4 Hz, got {peak_hz:.2f} Hz"
    assert os.getpid() > 0


def test_worker_server_tcp_ping_and_shutdown() -> None:
    import asyncio
    import json
    import socket
    import struct

    from veora_infer.server import WorkerServer

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def _run() -> None:
        server = WorkerServer(tcp_addr=f"127.0.0.1:{port}")
        task = asyncio.create_task(server.serve())
        reader = writer = None
        for _ in range(100):
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                break
            except OSError:
                await asyncio.sleep(0.02)
        assert reader is not None and writer is not None

        async def _rpc(req_id: int, method: str) -> dict:
            payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": {}}).encode("utf-8")
            writer.write(struct.pack(">I", len(payload)) + payload)
            await writer.drain()
            len_bytes = await reader.readexactly(4)
            (frame_len,) = struct.unpack(">I", len_bytes)
            body = await reader.readexactly(frame_len)
            return json.loads(body.decode("utf-8"))

        try:
            ping_resp = await _rpc(1, "ping")
            assert ping_resp["result"] == {"ok": True}
            shut_resp = await _rpc(2, "shutdown")
            assert shut_resp["result"] == {"ok": True}
        finally:
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(_run())
