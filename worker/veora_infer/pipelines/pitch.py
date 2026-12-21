"""Stage 3A: High-precision F0 pitch contour extraction.

Default neural engine: Pure-PyTorch `RMVPE` (`rmvpe.pt`) running on ROCm/CUDA GPU
at exact 100 Hz (480-sample hop at 48 kHz), with automatic weight download & caching.
Also supports custom ONNX RMVPE/FCPE and fast vectorized `yin_fft` DSP fallback.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from veora_infer.vram_governor import VramGovernor


def _extract_yin_fft(
    mono: np.ndarray,
    sample_rate: int,
    hop_samples: int,
    f0_min: float = 65.0,
    f0_max: float = 1050.0,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sr = float(sample_rate)
    hop = max(1, int(hop_samples))
    n = mono.shape[0]
    num_frames = (n + hop - 1) // hop
    f0 = np.zeros(num_frames, dtype=np.float32)
    conf = np.zeros(num_frames, dtype=np.float32)
    if n == 0:
        return f0, conf

    win_len = int(np.clip(round(sr * 0.042), 512, 2048))
    w = win_len // 2
    nfft = 1 << (win_len * 2 - 1).bit_length()
    tau_min = max(4, int(np.floor(sr / max(80.0, f0_max))))
    tau_max = min(w - 2, int(np.ceil(sr / max(40.0, f0_min))))
    threshold = 0.15

    for idx in range(num_frames):
        if (idx & 127) == 0:
            if cancel_check and cancel_check():
                raise RuntimeError("cancelled")
            if progress_cb:
                progress_cb(min(0.95, idx / max(1, num_frames)), "Extracting F0 (YIN-FFT)")

        center = idx * hop
        start = max(0, center - w)
        end = min(n, start + win_len)
        seg = mono[start:end]
        seg_w = seg.shape[0] // 2
        if seg_w <= tau_max + 2:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.004:
            continue

        seg64 = seg.astype(np.float64, copy=False)
        x = seg64[:seg_w]
        spec_x = np.fft.rfft(x, n=nfft)
        spec_seg = np.fft.rfft(seg64, n=nfft)
        ac = np.fft.irfft(spec_seg * np.conj(spec_x), n=nfft)[: tau_max + 2]

        prefix = np.zeros(seg64.shape[0] + 1, dtype=np.float64)
        np.cumsum(seg64 * seg64, out=prefix[1:])
        e0 = prefix[seg_w]
        taus = np.arange(1, tau_max + 1)
        e_tau = prefix[taus + seg_w] - prefix[taus]
        diff = np.empty(tau_max + 1, dtype=np.float64)
        diff[0] = 0.0
        diff[1:] = np.maximum(0.0, e0 + e_tau - 2.0 * ac[1 : tau_max + 1])

        running = np.cumsum(diff[1:])
        cmnd = np.ones(tau_max + 1, dtype=np.float64)
        valid = running > 1e-12
        cmnd[1:][valid] = diff[1:][valid] * taus[valid] / running[valid]

        sub = cmnd[tau_min:tau_max]
        below = np.nonzero(sub < threshold)[0]
        if below.size > 0:
            t = int(below[0]) + tau_min
            while t + 1 < tau_max and cmnd[t + 1] < cmnd[t]:
                t += 1
            if cmnd[t] > 0.08:
                t_oct = t * 2
                if t_oct < tau_max - 2:
                    lo_o = max(tau_min, t_oct - 4)
                    hi_o = min(tau_max, t_oct + 5)
                    local_o = int(np.argmin(cmnd[lo_o:hi_o])) + lo_o
                    if cmnd[local_o] < cmnd[t] * 0.55 and cmnd[local_o] < 0.05:
                        t = local_o
        else:
            t = int(np.argmin(sub)) + tau_min
            if cmnd[t] >= 0.36:
                continue

        y_m, y_0, y_p = cmnd[max(0, t - 1)], cmnd[t], cmnd[min(tau_max, t + 1)]
        denom = 2.0 * (y_m - 2.0 * y_0 + y_p)
        shift = float(np.clip((y_m - y_p) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
        freq = sr / max(1.0, float(t) + shift)
        if f0_min <= freq <= f0_max:
            f0[idx] = float(freq)
            conf[idx] = float(np.clip(1.0 - y_0, 0.0, 1.0))

    raw = f0.copy()
    for i in range(num_frames):
        if raw[i] <= 0.0:
            continue
        neighborhood = raw[max(0, i - 2) : min(num_frames, i + 3)]
        voiced = neighborhood[neighborhood > 0.0]
        if voiced.size >= 3:
            med = float(np.median(voiced))
            if abs(raw[i] / med - 1.0) > 0.25:
                f0[i] = med

    if progress_cb:
        progress_cb(1.0, "Pitch extraction complete")
    return f0, conf


def _extract_rmvpe_onnx(
    mono: np.ndarray,
    sample_rate: int,
    hop_samples: int,
    model_path: Path,
    governor: VramGovernor,
) -> tuple[np.ndarray, np.ndarray]:
    import onnxruntime as ort

    mono_16k = resample_poly(mono, 16000, sample_rate).astype(np.float32) if sample_rate != 16000 else mono
    cache_key = f"f0:{model_path}"
    sess = governor.get_stage_model(cache_key)
    if sess is None:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        governor.register_stage_model(cache_key, sess)

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    raw_out = sess.run([out_name], {in_name: mono_16k[np.newaxis, :]})[0].reshape(-1).astype(np.float32)

    target_len = (mono.shape[0] + hop_samples - 1) // hop_samples
    x_src = np.linspace(0.0, 1.0, num=max(1, raw_out.shape[0]), dtype=np.float32)
    x_dst = np.linspace(0.0, 1.0, num=max(1, target_len), dtype=np.float32)
    f0 = np.interp(x_dst, x_src, raw_out).astype(np.float32)
    f0[f0 < 50.0] = 0.0
    conf = np.where(f0 > 0.0, 0.92, 0.0).astype(np.float32)
    return f0, conf


def _extract_rmvpe_torch(
    mono: np.ndarray,
    sample_rate: int,
    hop_samples: int,
    model_path: str | None,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
) -> tuple[np.ndarray, np.ndarray, str]:
    from veora_infer.character_catalog import ensure_rmvpe_weight
    from veora_infer.models.rmvpe import RMVPEExtractor

    progress_cb(0.15, "加载 RMVPE 神经音高模型")
    pt_path = Path(model_path) if (model_path and model_path.endswith(".pt") and Path(model_path).is_file()) else ensure_rmvpe_weight()
    cache_key = f"rmvpe_pt:{pt_path}"
    extractor = governor.get_stage_model(cache_key)
    if extractor is None:
        extractor = RMVPEExtractor(pt_path)
        governor.register_stage_model(cache_key, extractor)

    progress_cb(0.45, f"RMVPE ({extractor.device}) 提取 100 Hz 音高曲线...")
    f0, conf = extractor.infer_audio(mono, sample_rate, target_hop_samples=hop_samples, thred=0.03)
    progress_cb(1.0, "RMVPE 音高提取完成")
    return f0, conf, f"rmvpe-torch:{extractor.device}"


def run_pitch_extract(
    vocal: np.ndarray,
    sample_rate: int,
    method: str,
    hop_samples: int,
    model_path: str | None,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    mono = np.mean(vocal, axis=0).astype(np.float32, copy=False) if vocal.ndim == 2 else vocal.astype(np.float32)
    warnings: list[str] = []

    if method in ("rmvpe", "fcpe"):
        if model_path and Path(model_path).is_file() and Path(model_path).suffix.lower() == ".onnx" and governor.hardware_info()["has_onnxruntime"]:
            try:
                f0, conf = _extract_rmvpe_onnx(mono, sample_rate, hop_samples, Path(model_path), governor)
                progress_cb(1.0, f"{method.upper()} ONNX complete")
                return f0, conf, f"{method}-onnx:{Path(model_path).name}", warnings
            except Exception as exc:
                warnings.append(f"{method.upper()} ONNX failed ({exc}); trying PyTorch RMVPE.")

        if governor.hardware_info()["has_torch"]:
            try:
                f0, conf, backend = _extract_rmvpe_torch(mono, sample_rate, hop_samples, model_path, governor, progress_cb)
                return f0, conf, backend, warnings
            except Exception as exc:
                warnings.append(f"RMVPE PyTorch failed ({exc}); falling back to YIN-FFT.")
        else:
            warnings.append("PyTorch not installed; using YIN-FFT 100 Hz extractor.")

    f0, conf = _extract_yin_fft(
        mono,
        sample_rate,
        hop_samples,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    return f0, conf, "yin-fft-v1", warnings
