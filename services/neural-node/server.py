#!/usr/bin/env python3
"""Veora Reference Studio GPU Neural Node (HTTP/1.1, Zero-Dependency Stdlib).

Implements 100% of the `veora-core::neural_bridge` contract:
  - GET  /health
  - POST /v1/separate       (BS-RoFormer vocal/backing separation)
  - POST /v1/convert        (RMVPE + RVC v2 48k / Seed-VC zero-shot)
  - POST /v1/train          (Async RVC v2 48k GPU training job submission)
  - GET  /v1/train/{job_id} (Live training progress & artifact polling)

Ironclad Honesty Rule:
  Never fakes neural conversion with DSP filters. Any studio engine that is not
  installed or configured reports `false` in `/health` capabilities and returns
  HTTP 503 with an explicit diagnostic message if invoked.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERSION = "0.2.0"
MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB JSON control payload cap
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
DEFAULT_BS_ROFORMER_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


@dataclass
class RunnerConfig:
    api_token: Optional[str] = None
    sep_cmd: Optional[str] = None
    rvc_cmd: Optional[str] = None
    seedvc_cmd: Optional[str] = None
    train_cmd: Optional[str] = None
    models_dir: Path = field(default_factory=lambda: Path.home() / ".local/share/veora/models")

    @classmethod
    def from_env(cls, api_token: Optional[str] = None) -> "RunnerConfig":
        token = api_token if api_token is not None else os.environ.get("VEORA_NODE_TOKEN")
        if token is not None and not token.strip():
            token = None
        return cls(
            api_token=token,
            sep_cmd=os.environ.get("VEORA_SEP_CMD") or None,
            rvc_cmd=os.environ.get("VEORA_RVC_CMD") or None,
            seedvc_cmd=os.environ.get("VEORA_SEEDVC_CMD") or None,
            train_cmd=os.environ.get("VEORA_TRAIN_CMD") or None,
            models_dir=Path(
                os.environ.get("VEORA_MODELS_DIR", str(Path.home() / ".local/share/veora/models"))
            ),
        )


def detect_hardware() -> Tuple[str, float]:
    """Detect NVIDIA or AMD ROCm GPU name & VRAM without requiring PyTorch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                first = out.splitlines()[0].split(",")
                name = first[0].strip()
                vram_gb = round(float(first[1].strip()) / 1024.0, 2) if len(first) > 1 else 0.0
                return name, vram_gb
        except Exception:
            pass
    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi:
        return "AMD ROCm GPU", 0.0
    return "CPU (no GPU detected)", 0.0


def detect_capabilities(cfg: RunnerConfig) -> Dict[str, bool]:
    has_audio_sep = bool(cfg.sep_cmd or shutil.which("audio-separator"))
    has_rvc = bool(cfg.rvc_cmd or shutil.which("rvc-cli"))
    has_seedvc = bool(cfg.seedvc_cmd or shutil.which("seed-vc"))
    has_train = bool(cfg.train_cmd)
    return {
        "bs_roformer": has_audio_sep,
        "rmvpe": has_rvc or has_train,
        "rvc_v2_48k": has_rvc,
        "seed_vc": has_seedvc,
        "uvr_dereverb": has_audio_sep,
        "rvc_v2_train": has_train,
    }


def expand_argv_template(template: str, variables: Dict[str, Any]) -> List[str]:
    """Safely expand `{key}` placeholders inside a shell-tokenized argv template (never shell=True)."""
    tokens = shlex.split(template)
    expanded: List[str] = []
    for tok in tokens:
        val = tok
        for k, v in variables.items():
            val = val.replace("{" + k + "}", "" if v is None else str(v))
        expanded.append(val)
    return expanded


MAX_LOSS_HISTORY = 240
MAX_TRACKED_JOBS = 128


@dataclass
class TrainJob:
    job_id: str
    voice_name: str
    state: str = "queued"
    current_epoch: int = 0
    total_epochs: int = 200
    progress: float = 0.0
    loss_g: Optional[float] = None
    loss_d: Optional[float] = None
    mel_loss: Optional[float] = None
    eta_secs: Optional[int] = None
    model_path: Optional[str] = None
    index_path: Optional[str] = None
    sample_preview_path: Optional[str] = None
    message: str = "queued"
    warnings: List[str] = field(default_factory=list)
    loss_history: List[Dict[str, Any]] = field(default_factory=list)


class NeuralNodeState:
    def __init__(self, cfg: RunnerConfig) -> None:
        self.cfg = cfg
        self.device, self.vram_gb = detect_hardware()
        self._lock = threading.Lock()
        self._jobs: Dict[str, TrainJob] = {}
        self._procs: Dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()

    def health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": self.device,
            "vram_gb": self.vram_gb,
            "version": VERSION,
            "capabilities": detect_capabilities(self.cfg),
        }

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return asdict(job) if job else None

    def cancel_train_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        proc: Optional[subprocess.Popen[str]] = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.state in ("completed", "failed", "cancelled"):
                return asdict(job)
            self._cancelled.add(job_id)
            job.state = "cancelled"
            job.eta_secs = None
            job.message = "cancelled by user"
            proc = self._procs.get(job_id)
            snapshot = asdict(job)

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            except OSError:
                pass

        return self.get_job(job_id) or snapshot

    def submit_train_job(self, req: Dict[str, Any]) -> Dict[str, Any]:
        voice_name = str(req.get("voice_name", "")).strip()
        dataset_dir = str(req.get("dataset_dir", "")).strip()
        if not voice_name:
            raise ValueError("voice_name must not be empty")
        if not dataset_dir or not Path(dataset_dir).is_dir():
            raise ValueError(f"dataset_dir not found: '{dataset_dir}'")

        total_epochs = max(1, int(req.get("total_epochs", 200)))
        sample_rate = int(req.get("sample_rate", 48000))
        f0_method = str(req.get("f0_method", "rmvpe"))
        batch_size = max(1, int(req.get("batch_size", 8)))
        save_every = max(1, int(req.get("save_every_epoch", 50)))
        build_index = bool(req.get("build_faiss_index", True))
        job_id = f"train_{uuid.uuid4().hex[:12]}"

        job = TrainJob(
            job_id=job_id,
            voice_name=voice_name,
            state="queued",
            current_epoch=0,
            total_epochs=total_epochs,
            progress=0.0,
            message="queued for GPU RVC v2 48k training",
        )
        with self._lock:
            if len(self._jobs) >= MAX_TRACKED_JOBS:
                for old_id in list(self._jobs.keys()):
                    if len(self._jobs) < MAX_TRACKED_JOBS:
                        break
                    if self._jobs[old_id].state in ("completed", "failed", "cancelled"):
                        self._jobs.pop(old_id, None)
                        self._cancelled.discard(old_id)
            self._jobs[job_id] = job
            snapshot = asdict(job)

        t = threading.Thread(
            target=self._run_train_worker,
            args=(
                job_id,
                voice_name,
                dataset_dir,
                sample_rate,
                f0_method,
                total_epochs,
                batch_size,
                save_every,
                build_index,
            ),
            daemon=True,
        )
        t.start()
        return snapshot

    def _run_train_worker(
        self,
        job_id: str,
        voice_name: str,
        dataset_dir: str,
        sample_rate: int,
        f0_method: str,
        total_epochs: int,
        batch_size: int,
        save_every: int,
        build_index: bool,
    ) -> None:
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", voice_name).strip("_") or "voice"
        out_dir = self.cfg.models_dir / "characters" / safe_slug
        out_dir.mkdir(parents=True, exist_ok=True)
        default_pth = out_dir / f"{safe_slug}_{sample_rate // 1000}k.pth"
        default_idx = out_dir / f"{safe_slug}_{sample_rate // 1000}k.index"

        argv = expand_argv_template(
            self.cfg.train_cmd or "",
            {
                "job_id": job_id,
                "voice_name": voice_name,
                "dataset_dir": dataset_dir,
                "output_dir": str(out_dir),
                "model_out": str(default_pth),
                "index_out": str(default_idx),
                "sample_rate": sample_rate,
                "f0_method": f0_method,
                "epochs": total_epochs,
                "batch_size": batch_size,
                "save_every": save_every,
                "build_index": "1" if build_index else "0",
            },
        )
        started = time.monotonic()
        with self._lock:
            if job_id in self._cancelled:
                job = self._jobs[job_id]
                job.state = "cancelled"
                job.eta_secs = None
                job.message = "cancelled by user before launch"
                return
            self._jobs[job_id].state = "preprocessing"
            self._jobs[job_id].message = "launching GPU training runner"

        try:
            with subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                with self._lock:
                    self._procs[job_id] = proc
                    early_cancel = job_id in self._cancelled
                if early_cancel:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                assert proc.stdout is not None
                last_lines: List[str] = []
                try:
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if not line:
                            continue
                        last_lines.append(line)
                        if len(last_lines) > 20:
                            last_lines.pop(0)
                        self._parse_train_progress_line(job_id, line, started)
                    rc = proc.wait()
                finally:
                    with self._lock:
                        self._procs.pop(job_id, None)
            with self._lock:
                job = self._jobs[job_id]
                if job_id in self._cancelled or job.state == "cancelled":
                    job.state = "cancelled"
                    job.eta_secs = None
                    if not job.message or "cancelled" not in job.message.lower():
                        job.message = "cancelled by user"
                elif rc == 0:
                    if not job.model_path and default_pth.is_file():
                        job.model_path = str(default_pth)
                    if not job.index_path and default_idx.is_file():
                        job.index_path = str(default_idx)
                    if not job.model_path:
                        job.state = "failed"
                        job.message = "training exited 0 but no .pth model artifact was produced"
                    else:
                        job.state = "completed"
                        job.current_epoch = job.total_epochs
                        job.progress = 1.0
                        job.eta_secs = 0
                        job.message = f"completed in {time.monotonic() - started:.1f}s"
                else:
                    job.state = "failed"
                    job.eta_secs = None
                    tail = " | ".join(last_lines[-3:]) if last_lines else f"exit code {rc}"
                    job.message = f"training runner failed (rc={rc}): {tail}"
        except Exception as exc:
            with self._lock:
                self._procs.pop(job_id, None)
                job = self._jobs[job_id]
                if job_id in self._cancelled or job.state == "cancelled":
                    job.state = "cancelled"
                    job.eta_secs = None
                else:
                    job.state = "failed"
                    job.eta_secs = None
                    job.message = f"training runner exception: {exc}"

    def _parse_train_progress_line(self, job_id: str, line: str, started: float) -> None:
        with self._lock:
            if job_id in self._cancelled:
                return
            job = self._jobs[job_id]
            m_state = re.match(
                r"^STATE\s+(preprocessing|extracting_f0|training|indexing|completed|failed|cancelled)\b(.*)$",
                line,
                re.IGNORECASE,
            )
            if m_state:
                job.state = m_state.group(1).lower()
                rest = m_state.group(2).strip()
                if rest:
                    job.message = rest
                return

            m_epoch = re.search(r"EPOCH\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
            if m_epoch:
                cur = int(m_epoch.group(1))
                tot = max(1, int(m_epoch.group(2)))
                job.state = "training"
                job.current_epoch = cur
                job.total_epochs = tot
                job.progress = min(1.0, max(0.0, cur / tot))
                elapsed = max(0.001, time.monotonic() - started)
                if cur > 0 and cur < tot:
                    job.eta_secs = int((elapsed / cur) * (tot - cur))
                elif cur >= tot:
                    job.eta_secs = 0
                m_lg = re.search(r"LOSS_G=([0-9.eE+-]+)", line, re.IGNORECASE)
                m_ld = re.search(r"LOSS_D=([0-9.eE+-]+)", line, re.IGNORECASE)
                m_mel = re.search(r"(?:MEL_LOSS|LOSS_MEL)=([0-9.eE+-]+)", line, re.IGNORECASE)
                if m_lg:
                    try:
                        val = float(m_lg.group(1))
                        if math.isfinite(val):
                            job.loss_g = val
                    except ValueError:
                        pass
                if m_ld:
                    try:
                        val = float(m_ld.group(1))
                        if math.isfinite(val):
                            job.loss_d = val
                    except ValueError:
                        pass
                if m_mel:
                    try:
                        val = float(m_mel.group(1))
                        if math.isfinite(val):
                            job.mel_loss = val
                    except ValueError:
                        pass
                if job.loss_g is not None or job.loss_d is not None or job.mel_loss is not None:
                    point = {
                        "epoch": cur,
                        "loss_g": job.loss_g,
                        "loss_d": job.loss_d,
                        "mel_loss": job.mel_loss,
                    }
                    if job.loss_history and job.loss_history[-1]["epoch"] == cur:
                        job.loss_history[-1] = point
                    else:
                        job.loss_history.append(point)
                        if len(job.loss_history) > MAX_LOSS_HISTORY:
                            # Retain first point + stride-decimated tail so convergence shape stays intact
                            job.loss_history = [job.loss_history[0]] + job.loss_history[-(MAX_LOSS_HISTORY - 1) :]
                job.message = line
                return

            m_art = re.match(r"^ARTIFACT\s+(.+)$", line)
            if m_art:
                for kv in shlex.split(m_art.group(1)):
                    if kv.startswith("model="):
                        job.model_path = kv.split("=", 1)[1]
                    elif kv.startswith("index="):
                        job.index_path = kv.split("=", 1)[1]
                    elif kv.startswith("preview="):
                        job.sample_preview_path = kv.split("=", 1)[1]


def make_handler(state: NeuralNodeState):
    class NeuralNodeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("VEORA_NODE_QUIET") == "1":
                return
            super().log_message(format, *args)

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            expected = state.cfg.api_token
            if not expected:
                return True
            auth = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not auth.startswith(prefix):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "missing Bearer token"})
                return False
            supplied = auth[len(prefix) :].strip()
            if not hmac.compare_digest(supplied, expected):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "invalid Bearer token"})
                return False
            return True

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return None
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"},
                )
                return None
            data = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(data.decode("utf-8"))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                return None
            if not isinstance(obj, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                return None
            return obj

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, state.health_payload())
                return
            if path.startswith("/v1/train/"):
                job_id = path[len("/v1/train/") :]
                if not JOB_ID_RE.match(job_id) or ".." in job_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid job_id '{job_id}'"})
                    return
                job = state.get_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"job '{job_id}' not found"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route '{path}'"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0]
            body = self._read_json_body()
            if body is None:
                return

            if path == "/v1/separate":
                self._handle_separate(body)
                return
            if path == "/v1/convert":
                self._handle_convert(body)
                return
            if path == "/v1/train":
                self._handle_train_submit(body)
                return
            if path.startswith("/v1/train/") and path.endswith("/cancel"):
                job_id = path[len("/v1/train/") : -len("/cancel")]
                if not JOB_ID_RE.match(job_id) or ".." in job_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid job_id '{job_id}'"})
                    return
                job = state.cancel_train_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"job '{job_id}' not found"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route '{path}'"})

        def _handle_separate(self, req: Dict[str, Any]) -> None:
            caps = detect_capabilities(state.cfg)
            if not caps["bs_roformer"]:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": (
                            "BS-RoFormer separation backend is not installed on this node "
                            "(install `audio-separator` or set VEORA_SEP_CMD). "
                            "Refusing to fake neural separation with DSP."
                        )
                    },
                )
                return
            in_wav = str(req.get("input_wav_path", "")).strip()
            out_dir = str(req.get("output_dir", "")).strip()
            model = str(req.get("model", "bs-roformer")).strip() or "bs-roformer"
            if not in_wav or not Path(in_wav).is_file():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"input_wav_path not found: '{in_wav}'"})
                return
            if not out_dir:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "output_dir must not be empty"})
                return
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            vocal_out = out_path / "vocal_bs_roformer.wav"
            backing_out = out_path / "backing_bs_roformer.wav"

            t0 = time.monotonic()
            if state.cfg.sep_cmd:
                argv = expand_argv_template(
                    state.cfg.sep_cmd,
                    {
                        "input": in_wav,
                        "output_dir": str(out_path),
                        "vocal_out": str(vocal_out),
                        "backing_out": str(backing_out),
                        "model": model,
                    },
                )
            else:
                ckpt = DEFAULT_BS_ROFORMER_CKPT if model == "bs-roformer" else model
                argv = [
                    "audio-separator",
                    in_wav,
                    "--model_filename",
                    ckpt,
                    "--output_dir",
                    str(out_path),
                    "--output_format",
                    "WAV",
                ]
            res = subprocess.run(argv, capture_output=True, text=True)
            if res.returncode != 0:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"separation runner failed (rc={res.returncode}): {res.stderr.strip()[:500]}"},
                )
                return

            # Locate produced stems (either explicit targets or audio-separator naming convention)
            if not vocal_out.is_file():
                candidates = sorted(out_path.glob("*Vocals*.wav")) + sorted(out_path.glob("*vocal*.wav"))
                if candidates:
                    vocal_out = candidates[0]
            if not backing_out.is_file():
                candidates = (
                    sorted(out_path.glob("*Instrumental*.wav"))
                    + sorted(out_path.glob("*backing*.wav"))
                    + sorted(out_path.glob("*No_Vocals*.wav"))
                )
                if candidates:
                    backing_out = candidates[0]
            if not vocal_out.is_file() or not backing_out.is_file():
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "separation runner exited 0 but did not produce vocal & backing WAVs"},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "vocal_path": str(vocal_out),
                    "backing_path": str(backing_out),
                    "model_used": model,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "warnings": [],
                },
            )

        def _handle_convert(self, req: Dict[str, Any]) -> None:
            engine = str(req.get("engine", "rvc_v2")).strip().lower()
            caps = detect_capabilities(state.cfg)
            if engine == "rvc_v2" and not caps["rvc_v2_48k"]:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": (
                            "RVC v2 48k backend is not installed on this node "
                            "(set VEORA_RVC_CMD or install rvc-cli). Refusing to fake conversion."
                        )
                    },
                )
                return
            if engine == "seed_vc" and not caps["seed_vc"]:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": (
                            "Seed-VC zero-shot backend is not installed on this node "
                            "(set VEORA_SEEDVC_CMD or install seed-vc). Refusing to fake conversion."
                        )
                    },
                )
                return
            if engine not in ("rvc_v2", "seed_vc"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"unsupported engine '{engine}'"})
                return

            in_wav = str(req.get("vocal_wav_path", "")).strip()
            out_wav = str(req.get("output_wav_path", "")).strip()
            if not in_wav or not Path(in_wav).is_file():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"vocal_wav_path not found: '{in_wav}'"})
                return
            if not out_wav:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "output_wav_path must not be empty"})
                return
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

            model_path = req.get("model_path")
            index_path = req.get("index_path")
            ref_clip = req.get("reference_clip_path")
            f0_method = str(req.get("f0_method", "rmvpe"))
            transpose = int(req.get("transpose", 0))
            index_rate = float(req.get("index_rate", 0.72))
            protect = float(req.get("protect", 0.35))
            formant_shift = float(req.get("formant_shift", 0.0))

            if engine == "rvc_v2" and not (model_path and str(model_path).strip()):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "rvc_v2 requires model_path (.pth)"})
                return
            if engine == "seed_vc" and not (ref_clip and Path(str(ref_clip)).is_file()):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"seed_vc requires an existing reference_clip_path: '{ref_clip}'"},
                )
                return

            t0 = time.monotonic()
            cmd_tmpl = state.cfg.rvc_cmd if engine == "rvc_v2" else state.cfg.seedvc_cmd
            if not cmd_tmpl:
                cmd_tmpl = (
                    "rvc-cli --input {input} --output {output} --model {model} --f0 {f0_method} --transpose {transpose}"
                    if engine == "rvc_v2"
                    else "seed-vc --source {input} --target {ref} --output {output} --semi-tone-shift {transpose}"
                )
            argv = expand_argv_template(
                cmd_tmpl,
                {
                    "input": in_wav,
                    "output": out_wav,
                    "model": model_path or "",
                    "index": index_path or "",
                    "ref": ref_clip or "",
                    "f0_method": f0_method,
                    "transpose": transpose,
                    "index_rate": f"{index_rate:.3f}",
                    "protect": f"{protect:.3f}",
                    "formant_shift": f"{formant_shift:.3f}",
                },
            )
            res = subprocess.run(argv, capture_output=True, text=True)
            if res.returncode != 0:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"{engine} runner failed (rc={res.returncode}): {res.stderr.strip()[:500]}"},
                )
                return
            if not Path(out_wav).is_file():
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"{engine} runner exited 0 but did not write '{out_wav}'"},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "output_wav_path": out_wav,
                    "engine_used": f"{engine}-studio-48k",
                    "f0_method_used": f0_method,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "warnings": [],
                },
            )

        def _handle_train_submit(self, req: Dict[str, Any]) -> None:
            caps = detect_capabilities(state.cfg)
            if not caps["rvc_v2_train"]:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": (
                            "RVC v2 48k training backend is not configured on this node "
                            "(set VEORA_TRAIN_CMD)."
                        )
                    },
                )
                return
            try:
                job = state.submit_train_job(req)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, job)

    return NeuralNodeHandler


def create_server(host: str, port: int, cfg: RunnerConfig) -> ThreadingHTTPServer:
    state = NeuralNodeState(cfg)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main() -> None:
    parser = argparse.ArgumentParser(description="Veora Studio GPU Neural Node Server")
    parser.add_argument("--host", default=os.environ.get("VEORA_NODE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("VEORA_NODE_PORT", "18480")))
    parser.add_argument("--token", default=None, help="Optional Bearer API token")
    args = parser.parse_args()

    cfg = RunnerConfig.from_env(api_token=args.token)
    srv = create_server(args.host, args.port, cfg)
    actual_host, actual_port = srv.server_address[:2]
    print(f"VEORA_NEURAL_NODE_READY http://{actual_host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
