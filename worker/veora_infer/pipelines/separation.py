"""Stage 1: Vocal/Backing Stem Separation.

Default neural engine: `audio-separator` BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)
running on ROCm/CUDA GPU when available, with immediate VRAM eviction via `VramGovernor`.
Also supports custom ONNX checkpoints and fast vectorized Mid-Side Wiener DSP (used when
`force_dsp=True` or `audio-separator` is not installed).
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, resample_poly, stft

from veora_infer.vram_governor import VramGovernor, select_best_torch_device

DEFAULT_BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def _separator_model_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) / "veora" / "models" / "separator" if xdg else Path.home() / ".local/share/veora/models/separator"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _separate_audio_separator(
    audio: np.ndarray,
    sample_rate: int,
    model_name: str,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    from audio_separator.separator import Separator

    warnings: list[str] = []
    if cancel_check():
        raise RuntimeError("cancelled")

    stereo = audio if audio.shape[0] >= 2 else np.vstack([audio, audio])
    stereo = stereo[:2].astype(np.float32, copy=False)
    total_frames = stereo.shape[1]

    device = select_best_torch_device()
    progress_cb(0.12, f"加载 BS-RoFormer 神经分离模型 ({model_name} @ {device})")
    with tempfile.TemporaryDirectory(prefix="veora_sep_") as td:
        in_wav = Path(td) / "input.wav"
        sf.write(str(in_wav), stereo.T, sample_rate, subtype="FLOAT")

        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(_separator_model_dir()),
            output_dir=td,
            output_format="WAV",
            output_single_stem=None,
            sample_rate=sample_rate,
            use_autocast=True,
        )
        sep.load_model(model_filename=model_name)
        progress_cb(0.35, "BS-RoFormer GPU 人声伴奏分离中...")
        out_files = sep.separate(str(in_wav))

        vocal_file = None
        inst_file = None
        for f in out_files:
            p = Path(f) if Path(f).is_absolute() else Path(td) / f
            low = p.name.lower()
            if "vocal" in low and "no vocal" not in low and "instrumental" not in low:
                vocal_file = p
            elif "instrument" in low or "no vocal" in low or "other" in low:
                inst_file = p

        if vocal_file is None or not vocal_file.is_file():
            raise RuntimeError(f"audio-separator did not emit a vocal stem (outputs={out_files})")

        voc_data, voc_sr = sf.read(str(vocal_file), dtype="float32", always_2d=True)
        voc = voc_data.T
        if voc_sr != sample_rate:
            voc = resample_poly(voc, sample_rate, voc_sr, axis=1).astype(np.float32)
        if voc.shape[0] == 1:
            voc = np.vstack([voc, voc])
        voc = voc[:2]

        if inst_file is not None and inst_file.is_file():
            bak_data, bak_sr = sf.read(str(inst_file), dtype="float32", always_2d=True)
            bak = bak_data.T
            if bak_sr != sample_rate:
                bak = resample_poly(bak, sample_rate, bak_sr, axis=1).astype(np.float32)
            if bak.shape[0] == 1:
                bak = np.vstack([bak, bak])
            bak = bak[:2]
        else:
            bak = None

        # Align exact sample lengths cleanly.
        if voc.shape[1] < total_frames:
            voc = np.pad(voc, ((0, 0), (0, total_frames - voc.shape[1])))
        else:
            voc = voc[:, :total_frames]

        if bak is not None:
            if bak.shape[1] < total_frames:
                bak = np.pad(bak, ((0, 0), (0, total_frames - bak.shape[1])))
            else:
                bak = bak[:, :total_frames]
        else:
            bak = stereo - voc

        del sep
        governor.evict_all()
        progress_cb(1.0, "BS-RoFormer 神经分离完成")
        return voc.astype(np.float32), bak.astype(np.float32), f"bs-roformer:{model_name}", warnings


def _select_ort_providers(device: str) -> list[str]:
    if device == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        order = [
            "ROCMExecutionProvider",
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
        return [p for p in order if p in avail] or ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


def _separate_onnx(
    audio: np.ndarray,
    sample_rate: int,
    model_path: Path,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    import onnxruntime as ort

    warnings: list[str] = []
    cache_key = f"sep:{model_path}"

    def _run_chunked(chunk_frames: int, device: str) -> tuple[np.ndarray, np.ndarray]:
        sess = governor.get_stage_model(cache_key)
        if sess is None or device == "cpu":
            providers = _select_ort_providers(device)
            sess = ort.InferenceSession(str(model_path), providers=providers)
            governor.register_stage_model(cache_key, sess)

        in_meta = sess.get_inputs()[0]
        in_name = in_meta.name
        in_shape = in_meta.shape
        out_name = sess.get_outputs()[0].name

        channels, total_frames = audio.shape
        stereo = audio if channels >= 2 else np.vstack([audio, audio])
        stereo = stereo[:2].astype(np.float32, copy=False)

        if len(in_shape) == 3:
            seg = int(in_shape[2]) if isinstance(in_shape[2], int) and in_shape[2] > 0 else chunk_frames
            hop = max(1, seg // 2)
            out_voc = np.zeros_like(stereo)
            win_acc = np.zeros((1, total_frames), dtype=np.float32)
            fade = np.maximum(np.hanning(seg).astype(np.float32), 1e-4)

            pos = 0
            while pos < total_frames:
                if cancel_check():
                    raise RuntimeError("cancelled")
                end = min(total_frames, pos + seg)
                chunk = np.zeros((2, seg), dtype=np.float32)
                chunk[:, : end - pos] = stereo[:, pos:end]
                pred = sess.run([out_name], {in_name: chunk[np.newaxis, :, :]})[0][0]
                out_voc[:, pos:end] += pred[:, : end - pos] * fade[: end - pos]
                win_acc[:, pos:end] += fade[: end - pos]
                pos += hop
                progress_cb(min(0.98, pos / max(1, total_frames)), "ONNX neural separation")
            vocal = out_voc / np.maximum(win_acc, 1e-5)
            return vocal.astype(np.float32), (stereo - vocal).astype(np.float32)

        n_fft = 6144
        hop_length = 1024
        freq_bins = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 3072
        dim_t = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else 256
        seg_samples = hop_length * (dim_t - 1)
        seg_hop = max(hop_length, seg_samples // 2)
        out_voc = np.zeros_like(stereo)
        win_acc = np.zeros((1, total_frames), dtype=np.float32)
        window = np.hanning(n_fft).astype(np.float32)
        xfade = np.hanning(seg_samples).astype(np.float32)

        pos = 0
        while pos < total_frames:
            if cancel_check():
                raise RuntimeError("cancelled")
            end = min(total_frames, pos + seg_samples)
            chunk = np.zeros((2, seg_samples), dtype=np.float32)
            chunk[:, : end - pos] = stereo[:, pos:end]
            _, _, zl = stft(chunk[0], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length, window=window)
            _, _, zr = stft(chunk[1], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length, window=window)
            zl = zl[:freq_bins, :dim_t]
            zr = zr[:freq_bins, :dim_t]
            spec_in = np.stack([zl.real, zl.imag, zr.real, zr.imag], axis=0)[np.newaxis, :, :, :].astype(np.float32)
            pred = sess.run([out_name], {in_name: spec_in})[0][0]
            full_l = np.zeros((n_fft // 2 + 1, pred.shape[2]), dtype=np.complex64)
            full_r = np.zeros((n_fft // 2 + 1, pred.shape[2]), dtype=np.complex64)
            full_l[:freq_bins] = pred[0] + 1j * pred[1]
            full_r[:freq_bins] = pred[2] + 1j * pred[3]
            _, vl = istft(full_l, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length, window=window)
            _, vr = istft(full_r, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length, window=window)
            vl = vl[: end - pos]
            vr = vr[: end - pos]
            w = xfade[: end - pos]
            out_voc[0, pos:end] += vl * w
            out_voc[1, pos:end] += vr * w
            win_acc[:, pos:end] += w
            pos += seg_hop
            progress_cb(min(0.98, pos / max(1, total_frames)), "ONNX MDX-Net separation")

        vocal = out_voc / np.maximum(win_acc, 1e-5)
        return vocal.astype(np.float32), (stereo - vocal).astype(np.float32)

    init_chunk = governor.adaptive_chunk_frames(sample_rate, base_chunk_sec=10.0, min_chunk_sec=4.0)
    (vocal, backing), oom_warnings = governor.run_with_oom_circuit_breaker(
        _run_chunked, init_chunk, int(sample_rate * 3.0)
    )
    warnings.extend(oom_warnings)
    return vocal, backing, f"onnx:{model_path.name}", warnings


def _separate_dsp_wiener(
    audio: np.ndarray,
    sample_rate: int,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized STFT Mid-Side + Vocal-Band Harmonic Wiener soft-mask separation."""
    stereo = audio if audio.shape[0] >= 2 else np.vstack([audio, audio])
    stereo = stereo[:2].astype(np.float32, copy=False)
    total_frames = stereo.shape[1]

    n_fft = 2048
    hop = 512
    progress_cb(0.15, "Computing stereo STFT")
    freqs, _, zl = stft(stereo[0], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, zr = stft(stereo[1], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    if cancel_check():
        raise RuntimeError("cancelled")

    progress_cb(0.45, "Applying Mid-Side Wiener vocal mask")
    mid = 0.5 * (zl + zr)
    side = 0.5 * (zl - zr)
    mid_p = (mid.real**2 + mid.imag**2).astype(np.float32)
    side_p = (side.real**2 + side.imag**2).astype(np.float32)

    prior = np.ones_like(freqs, dtype=np.float32)
    prior[freqs < 90.0] = 0.02
    band_low = (freqs >= 90.0) & (freqs < 220.0)
    prior[band_low] = (freqs[band_low] - 90.0) / 130.0
    band_hi = (freqs > 5200.0) & (freqs <= 11000.0)
    prior[band_hi] = 1.0 - 0.55 * ((freqs[band_hi] - 5200.0) / 5800.0)
    prior[freqs > 11000.0] = 0.30
    prior = prior[:, np.newaxis]

    ratio = mid_p / (mid_p + 1.45 * side_p + 1e-12)
    mask = np.clip((ratio * prior) ** 1.25, 0.0, 1.0)
    v_spec = mid * mask

    progress_cb(0.78, "Reconstructing phase-aligned stems")
    _, vl = istft(v_spec, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    vl = vl[:total_frames].astype(np.float32)
    if vl.shape[0] < total_frames:
        vl = np.pad(vl, (0, total_frames - vl.shape[0]))
    vocal = np.stack([vl, vl], axis=0)
    backing = (stereo - vocal).astype(np.float32)
    progress_cb(1.0, "Separation complete")
    return vocal, backing


def run_separation(
    audio: np.ndarray,
    sample_rate: int,
    model_path: str | None,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
    force_dsp: bool = False,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    warnings: list[str] = []
    if force_dsp:
        vocal, backing = _separate_dsp_wiener(audio, sample_rate, progress_cb, cancel_check)
        return vocal, backing, "dsp-midside-wiener-v1", warnings

    if model_path:
        p = Path(model_path)
        if p.is_file() and p.suffix.lower() == ".onnx" and governor.hardware_info()["has_onnxruntime"]:
            try:
                return _separate_onnx(audio, sample_rate, p, governor, progress_cb, cancel_check)
            except RuntimeError as exc:
                if "cancelled" in str(exc):
                    raise
                warnings.append(f"ONNX separation failed ({exc}); falling back to BS-RoFormer/DSP.")

    # Default neural separator: audio-separator BS-RoFormer on GPU.
    try:
        __import__("audio_separator")
        sep_name = Path(model_path).name if (model_path and model_path.endswith(".ckpt")) else DEFAULT_BS_ROFORMER_MODEL
        return _separate_audio_separator(audio, sample_rate, sep_name, governor, progress_cb, cancel_check)
    except ImportError:
        warnings.append("audio-separator not installed; using built-in DSP Mid-Side Wiener engine.")
    except RuntimeError as exc:
        if "cancelled" in str(exc):
            raise
        warnings.append(f"BS-RoFormer failed ({exc}); using built-in DSP Mid-Side Wiener engine.")
    except Exception as exc:
        warnings.append(f"BS-RoFormer failed ({exc}); using built-in DSP Mid-Side Wiener engine.")

    vocal, backing = _separate_dsp_wiener(audio, sample_rate, progress_cb, cancel_check)
    return vocal, backing, "dsp-midside-wiener-v1", warnings
