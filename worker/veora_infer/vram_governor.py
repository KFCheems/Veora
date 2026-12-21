"""VRAM Governor: live GPU telemetry (ROCm / CUDA / Host), stage residency eviction,
adaptive chunk sizing, and 3-step OOM circuit breaker with CPU fallback."""

from __future__ import annotations

import gc
import json
import platform
import re
import subprocess
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def _try_import(name: str) -> Any | None:
    try:
        return __import__(name)
    except Exception:
        return None


def _probe_rocm_smi() -> tuple[str, int, int] | None:
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        )
        data = json.loads(out)
        # Prefer discrete GPU with largest VRAM (e.g., RX 7900 XT 20 GB over Raphael iGPU 512 MB).
        best_total = 0
        best_used = 0
        best_card = "AMD ROCm GPU"
        for card, info in data.items():
            if not isinstance(info, dict):
                continue
            total_b = int(info.get("VRAM Total Memory (B)", 0))
            used_b = int(info.get("VRAM Total Used Memory (B)", 0))
            if total_b > best_total:
                best_total = total_b
                best_used = used_b
                best_card = f"AMD ROCm {card}"
        if best_total > 0:
            # Query PCI model code for descriptive name if possible.
            try:
                p_out = subprocess.check_output(
                    ["rocm-smi", "--showproductname"],
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    text=True,
                )
                m = re.search(r"Card Model:\s*(\S+)", p_out)
                if m and m.group(1) != "N/A":
                    if m.group(1).lower() == "0x744c":
                        best_card = "AMD Radeon RX 7900 Series (gfx1100)"
                    else:
                        best_card = f"AMD Radeon ({m.group(1)})"
            except Exception:
                pass
            return best_card, best_total // (1024 * 1024), best_used // (1024 * 1024)
    except Exception:
        return None
    return None


def _probe_nvidia_smi() -> tuple[str, int, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        )
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            return parts[0], int(parts[1]), int(parts[2])
    except Exception:
        return None
    return None


def _probe_host_ram_mb() -> tuple[int, int]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            txt = f.read()
        total = int(re.search(r"MemTotal:\s+(\d+)", txt).group(1)) // 1024
        avail = int(re.search(r"MemAvailable:\s+(\d+)", txt).group(1)) // 1024
        return total, max(0, total - avail)
    except Exception:
        return 8192, 0


def select_best_torch_device() -> str:
    """Select the discrete GPU with the largest VRAM (e.g., RX 7900 XT 20 GB over 512 MB iGPU)."""
    torch = _try_import("torch")
    if torch is None:
        return "cpu"
    try:
        if not torch.cuda.is_available():
            return "cpu"
        count = int(torch.cuda.device_count())
        if count <= 0:
            return "cpu"
        best_idx = 0
        best_mem = -1
        for i in range(count):
            mem = int(torch.cuda.get_device_properties(i).total_memory)
            if mem > best_mem:
                best_mem = mem
                best_idx = i
        torch.cuda.set_device(best_idx)
        return f"cuda:{best_idx}"
    except Exception:
        return "cpu"


class VramGovernor:
    """Enforces strict VRAM budgets and single-stage model residency."""

    def __init__(self) -> None:
        self._torch = _try_import("torch")
        self._ort = _try_import("onnxruntime")
        self._faiss = _try_import("faiss")
        self._stage_cache: dict[str, Any] = {}
        self._budget_override_mb: int | None = None

    def hardware_info(self) -> dict[str, Any]:
        backend = "cpu"
        device_name = platform.processor() or "CPU (AVX)"
        total_mb, used_mb = _probe_host_ram_mb()

        if self._torch is not None:
            try:
                if self._torch.cuda.is_available():
                    is_hip = getattr(self._torch.version, "hip", None) is not None
                    backend = "rocm" if is_hip else "cuda"
                    best_dev = select_best_torch_device()
                    dev_idx = int(best_dev.split(":")[1]) if ":" in best_dev else 0
                    props = self._torch.cuda.get_device_properties(dev_idx)
                    device_name = str(props.name)
                    free_b, total_b = self._torch.cuda.mem_get_info(dev_idx)
                    total_mb = int(total_b // (1024 * 1024))
                    used_mb = int((total_b - free_b) // (1024 * 1024))
            except Exception:
                pass

        if backend == "cpu":
            nv = _probe_nvidia_smi()
            if nv is not None:
                backend = "cuda"
                device_name, total_mb, used_mb = nv
            else:
                rocm = _probe_rocm_smi()
                if rocm is not None:
                    backend = "rocm"
                    device_name, total_mb, used_mb = rocm

        # Default safety budget reserves 15% of total VRAM for OS compositor / DAW GPU canvas.
        default_budget = max(512, int(total_mb * 0.85))
        budget_mb = (
            min(total_mb, max(512, self._budget_override_mb))
            if self._budget_override_mb is not None
            else default_budget
        )

        return {
            "backend": backend,
            "device_name": device_name,
            "vram_total_mb": int(total_mb),
            "vram_used_mb": int(used_mb),
            "vram_budget_mb": int(budget_mb),
            "has_torch": self._torch is not None,
            "has_onnxruntime": self._ort is not None,
            "has_faiss": self._faiss is not None,
            "python_version": platform.python_version(),
        }

    def set_budget_mb(self, max_vram_mb: int) -> dict[str, Any]:
        self._budget_override_mb = max(512, int(max_vram_mb))
        return self.hardware_info()

    def register_stage_model(self, stage_key: str, model_obj: Any) -> None:
        # Evict every other stage before registering a new heavy model.
        self.evict_except(stage_key)
        self._stage_cache[stage_key] = model_obj

    def get_stage_model(self, stage_key: str) -> Any | None:
        return self._stage_cache.get(stage_key)

    def evict_except(self, keep_key: str | None) -> None:
        stale = [k for k in list(self._stage_cache.keys()) if k != keep_key]
        for k in stale:
            self._stage_cache.pop(k, None)
        if stale:
            self._flush_gpu_cache()

    def evict_all(self) -> dict[str, Any]:
        self._stage_cache.clear()
        self._flush_gpu_cache()
        return self.hardware_info()

    def _flush_gpu_cache(self) -> None:
        gc.collect()
        if self._torch is not None:
            try:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
                    self._torch.cuda.ipc_collect()
            except Exception:
                pass

    def adaptive_chunk_frames(
        self,
        sample_rate: int,
        base_chunk_sec: float = 12.0,
        min_chunk_sec: float = 3.0,
    ) -> int:
        info = self.hardware_info()
        avail_mb = max(256, info["vram_budget_mb"] - info["vram_used_mb"])
        if avail_mb >= 6000:
            sec = base_chunk_sec
        elif avail_mb >= 3000:
            sec = base_chunk_sec * 0.65
        else:
            sec = min_chunk_sec
        return max(int(sample_rate * min_chunk_sec), int(sample_rate * sec))

    def run_with_oom_circuit_breaker(
        self,
        fn: Callable[[int, str], T],
        initial_chunk_frames: int,
        min_chunk_frames: int,
        preferred_device: str = "gpu",
    ) -> tuple[T, list[str]]:
        """Execute a chunked workload, halving chunk size up to 3 times on OOM before falling back to CPU."""
        warnings: list[str] = []
        chunk = max(min_chunk_frames, initial_chunk_frames)
        device = preferred_device

        for attempt in range(4):
            try:
                return fn(chunk, device), warnings
            except (MemoryError, RuntimeError) as exc:
                msg = str(exc).lower()
                is_oom = isinstance(exc, MemoryError) or (
                    "out of memory" in msg or "hip error" in msg or "cuda error" in msg
                )
                if not is_oom or attempt == 3:
                    raise
                self._flush_gpu_cache()
                if chunk > min_chunk_frames:
                    next_chunk = max(min_chunk_frames, chunk // 2)
                    warnings.append(
                        f"VRAM pressure detected; halved chunk size {chunk} -> {next_chunk} (retry {attempt + 1})"
                    )
                    chunk = next_chunk
                else:
                    device = "cpu"
                    warnings.append("GPU OOM circuit breaker tripped; gracefully falling back to CPU.")
        raise RuntimeError("unreachable")
