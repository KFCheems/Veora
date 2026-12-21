"""Stage 2: De-Reverb & Harmony Isolation.

Default neural engine: `audio-separator` UVR-DeEcho-DeReverb (`UVR-DeEcho-DeReverb.pth`)
running on ROCm/CUDA GPU when available, cleanly stripping room reverb and echo tails
prior to RMVPE F0 extraction and RVC v2 singing conversion.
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

DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEFAULT_DEREVERB_MODEL = "UVR-DeEcho-DeReverb.pth"


def _separator_model_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) / "veora" / "models" / "separator" if xdg else Path.home() / ".local/share/veora/models/separator"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _pick_trailing_stem(files: list[Path], tag_prefix: str) -> Path | None:
    tp = tag_prefix.lower()
    for p in files:
        parts = p.name.lower().rsplit("_(", 1)
        if len(parts) == 2 and parts[1].startswith(tp):
            return p
    return None


def _load_align_stereo(path: Path, sample_rate: int, total_frames: int) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    arr = data.T
    if sr != sample_rate:
        arr = resample_poly(arr, sample_rate, sr, axis=1).astype(np.float32)
    if arr.shape[0] == 1:
        arr = np.vstack([arr, arr])
    arr = arr[:2]
    if arr.shape[1] < total_frames:
        arr = np.pad(arr, ((0, 0), (0, total_frames - arr.shape[1])))
    else:
        arr = arr[:, :total_frames]
    return arr.astype(np.float32)


def _dereverb_audio_separator(
    vocal: np.ndarray,
    sample_rate: int,
    model_name: str,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    from audio_separator.separator import Separator

    if cancel_check():
        raise RuntimeError("cancelled")

    stereo = vocal if vocal.shape[0] >= 2 else np.vstack([vocal, vocal])
    stereo = stereo[:2].astype(np.float32, copy=False)
    total_frames = stereo.shape[1]
    model_dir = _separator_model_dir()
    device = select_best_torch_device()

    with tempfile.TemporaryDirectory(prefix="veora_dr_") as td:
        td_p = Path(td)
        in_wav = td_p / "vocal.wav"
        sf.write(str(in_wav), stereo.T, sample_rate, subtype="FLOAT")

        # Stage 2A: Split lead vocal from backing harmony via Mel-Band-RoFormer Karaoke (when installed).
        kara_path = model_dir / DEFAULT_KARAOKE_MODEL
        used_karaoke = False
        lead_for_dr = in_wav
        harmony_bed = np.zeros_like(stereo, dtype=np.float32)

        if kara_path.is_file():
            progress_cb(0.10, f"加载 Karaoke RoFormer 和声剥离模型 ({DEFAULT_KARAOKE_MODEL} @ {device})")
            sep_k = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(model_dir),
                output_dir=td,
                output_format="WAV",
                sample_rate=sample_rate,
                use_autocast=True,
            )
            sep_k.load_model(model_filename=DEFAULT_KARAOKE_MODEL)
            progress_cb(0.28, "Mel-Band-RoFormer 剥离叠录和声与伴唱...")
            k_raw = sep_k.separate(str(in_wav))
            k_files = [Path(f) if Path(f).is_absolute() else td_p / f for f in k_raw]
            lead_file = _pick_trailing_stem(k_files, "vocals)") or k_files[0]
            harm_file = _pick_trailing_stem(k_files, "instrumental)") or _pick_trailing_stem(k_files, "no vocal")
            lead_for_dr = lead_file
            if harm_file is not None and harm_file.is_file():
                harmony_bed = _load_align_stereo(harm_file, sample_rate, total_frames)
            del sep_k
            governor.evict_all()
            used_karaoke = True

        if cancel_check():
            raise RuntimeError("cancelled")

        # Stage 2B: Strip room reverb and echo strictly from the isolated lead vocal.
        # NEVER mix the stripped reverb/echo tail back into harmony_bed!
        progress_cb(0.55, f"加载 UVR 去混响模型 ({model_name} @ {device})")
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_dir),
            output_dir=td,
            output_format="WAV",
            sample_rate=sample_rate,
            use_autocast=True,
        )
        sep.load_model(model_filename=model_name)
        progress_cb(0.75, "UVR-DeEcho-DeReverb 剥离残响与延迟尾音...")
        out_files = sep.separate(str(lead_for_dr))
        dr_files = [Path(f) if Path(f).is_absolute() else td_p / f for f in out_files]

        dry_file = (
            _pick_trailing_stem(dr_files, "no reverb)")
            or _pick_trailing_stem(dr_files, "no echo)")
            or _pick_trailing_stem(dr_files, "dry)")
            or next((p for p in dr_files if "no reverb" in p.name.lower() or "dry" in p.name.lower()), None)
            or (dr_files[0] if dr_files else None)
        )
        if dry_file is None or not dry_file.is_file():
            raise RuntimeError(f"UVR de-reverb produced no output files: {out_files}")

        dry = _load_align_stereo(dry_file, sample_rate, total_frames)
        del sep
        governor.evict_all()

        backend = f"karaoke-roformer+uvr-dereverb:{model_name}" if used_karaoke else f"uvr-dereverb:{model_name}"
        progress_cb(1.0, "和声剥离与干声去混响完成" if used_karaoke else "UVR 神经去混响完成")
        return dry, harmony_bed, backend, []


def _dereverb_dsp(
    vocal: np.ndarray,
    sample_rate: int,
    strength: float,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[np.ndarray, np.ndarray]:
    stereo = vocal if vocal.shape[0] >= 2 else np.vstack([vocal, vocal])
    stereo = stereo[:2].astype(np.float32, copy=False)
    total_frames = stereo.shape[1]
    alpha = float(np.clip(strength, 0.0, 0.92))

    n_fft = 2048
    hop = 512
    progress_cb(0.20, "Analyzing vocal reverb tail")
    _, _, zl = stft(stereo[0], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, zr = stft(stereo[1], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")

    mid = 0.5 * (zl + zr)
    power = (mid.real**2 + mid.imag**2).astype(np.float32)
    n_bins, n_frames = power.shape
    reverb_est = np.zeros(n_bins, dtype=np.float32)
    gains = np.ones((n_bins, n_frames), dtype=np.float32)

    decay = 0.86
    for t in range(n_frames):
        if (t & 63) == 0 and cancel_check():
            raise RuntimeError("cancelled")
        p_t = power[:, t]
        g = np.sqrt(np.clip((p_t - alpha * 0.65 * reverb_est) / (p_t + 1e-12), 0.08, 1.0))
        gains[:, t] = g
        reverb_est = np.maximum(reverb_est * decay, p_t * 0.35) + p_t * (1.0 - decay) * 0.2

    progress_cb(0.75, "Extracting dry lead vocal & harmony bed")
    dry_spec = mid * gains
    _, dl = istft(dry_spec, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    dl = dl[:total_frames].astype(np.float32)
    if dl.shape[0] < total_frames:
        dl = np.pad(dl, (0, total_frames - dl.shape[0]))
    lead_dry = np.stack([dl, dl], axis=0)
    harmony_bed = (stereo - lead_dry).astype(np.float32)
    progress_cb(1.0, "De-reverb complete")
    return lead_dry, harmony_bed


def run_dereverb(
    vocal: np.ndarray,
    sample_rate: int,
    strength: float,
    model_path: str | None,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
    force_dsp: bool = False,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    warnings: list[str] = []
    if force_dsp:
        lead, bed = _dereverb_dsp(vocal, sample_rate, strength, progress_cb, cancel_check)
        return lead, bed, "dsp-spectral-dereverb-v1", warnings

    if model_path:
        p = Path(model_path)
        if p.is_file() and p.suffix.lower() == ".onnx" and governor.hardware_info()["has_onnxruntime"]:
            from veora_infer.pipelines.separation import _separate_onnx

            try:
                lead, bed, backend, w = _separate_onnx(
                    vocal, sample_rate, p, governor, progress_cb, cancel_check
                )
                return lead, bed, f"uvr-{backend}", w
            except RuntimeError as exc:
                if "cancelled" in str(exc):
                    raise
                warnings.append(f"UVR ONNX failed ({exc}); trying audio-separator.")

    try:
        __import__("audio_separator")
        dr_name = Path(model_path).name if (model_path and model_path.endswith(".pth")) else DEFAULT_DEREVERB_MODEL
        return _dereverb_audio_separator(vocal, sample_rate, dr_name, governor, progress_cb, cancel_check)
    except ImportError:
        warnings.append("audio-separator not installed; using built-in spectral late-reverb suppressor.")
    except RuntimeError as exc:
        if "cancelled" in str(exc):
            raise
        warnings.append(f"UVR de-reverb failed ({exc}); using built-in spectral de-reverb.")
    except Exception as exc:
        warnings.append(f"UVR de-reverb failed ({exc}); using built-in spectral de-reverb.")

    lead, bed = _dereverb_dsp(vocal, sample_rate, strength, progress_cb, cancel_check)
    return lead, bed, "dsp-spectral-dereverb-v1", warnings
