"""Warm-Residency Phrase Tile Engine & Voice Constellation Star Analyzer.

Keeps active RVC v2 neural synthesizers warm in GPU VRAM (LRU cache bounded by live VRAM
capacity) so phrase-tile re-synthesis during live playback happens in milliseconds instead
of cold-loading weights on every edit. Supports single-star neural synthesis, GCC-PHAT
phase-aligned multi-star hybrid blending, and pure vectorized SciPy/NumPy archetype morphing.
"""

from __future__ import annotations

import gc
import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import istft, stft

from veora_infer.vram_governor import VramGovernor

CEPSTRAL_BINS = 64


def _extract_cepstral_env_64(mono: np.ndarray, sample_rate: int, n_fft: int = 2048) -> tuple[np.ndarray, float]:
    """Extract a zero-mean 64-bin smooth cepstral log-magnitude envelope + spectral centroid (Hz)."""
    if mono.size < n_fft:
        return np.zeros(CEPSTRAL_BINS, dtype=np.float32), 1800.0

    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float32)
    _, _, spec = stft(mono, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=None)
    mag = np.abs(spec)
    frame_rms = np.sqrt(np.mean(mag * mag, axis=0) + 1e-12)
    active = frame_rms > max(1e-4, float(np.percentile(frame_rms, 35)))
    if not np.any(active):
        active = np.ones(mag.shape[1], dtype=bool)
    mag_act = mag[:, active]

    freqs = np.linspace(0.0, sample_rate * 0.5, mag_act.shape[0], dtype=np.float64)
    mag_sum = float(np.sum(mag_act)) + 1e-12
    centroid_hz = float(np.sum(freqs[:, None] * mag_act) / mag_sum)

    avg_log = np.mean(np.log(mag_act + 1e-5), axis=1)
    cep = np.fft.irfft(avg_log, n=n_fft)
    lifter = 32
    cep[lifter : n_fft - lifter + 1] = 0.0
    env_full = np.fft.rfft(cep, n=n_fft).real.astype(np.float32)

    x_src = np.linspace(0.0, 1.0, env_full.shape[0], dtype=np.float32)
    x_dst = np.linspace(0.0, 1.0, CEPSTRAL_BINS, dtype=np.float32)
    env_64 = np.interp(x_dst, x_src, env_full).astype(np.float32)
    env_64 -= float(np.mean(env_64))
    return env_64, centroid_hz


def analyze_voice_star(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Analyze a vocal sample into Voice Constellation coordinates and cepstral fingerprint."""
    mono = np.mean(audio, axis=0).astype(np.float32) if audio.ndim == 2 else np.asarray(audio, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    env_64, centroid_hz = _extract_cepstral_env_64(mono, sample_rate)

    # Estimate pitch center using fast autocorrelation over active 40 ms windows.
    hop = max(1, int(sample_rate * 0.020))
    win = max(256, int(sample_rate * 0.045))
    min_lag = max(2, int(sample_rate / 980.0))
    max_lag = min(win - 2, int(sample_rate / 70.0))
    midis: list[float] = []
    unvoiced = 0
    total_wins = 0
    for pos in range(0, max(0, mono.shape[0] - win), hop):
        seg = mono[pos : pos + win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.01:
            continue
        total_wins += 1
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n=2 * win)) ** 2)[:max_lag]
        if ac[0] <= 1e-8:
            unvoiced += 1
            continue
        sub = ac[min_lag:max_lag]
        if sub.size == 0:
            unvoiced += 1
            continue
        pk_rel = int(np.argmax(sub))
        peak_val = float(sub[pk_rel] / ac[0])
        if peak_val >= 0.42:
            hz = float(sample_rate) / float(min_lag + pk_rel)
            midis.append(69.0 + 12.0 * math.log2(hz / 440.0))
        else:
            unvoiced += 1

    median_midi = float(np.median(midis)) if midis else None
    breathiness = float(unvoiced / max(1, total_wins))
    brightness_x = float(np.clip((centroid_hz - 900.0) / 4300.0, 0.06, 0.94))
    register_y = float(np.clip((median_midi - 42.0) / 34.0, 0.06, 0.94)) if median_midi is not None else 0.5

    return {
        "brightness_x": brightness_x,
        "register_y": register_y,
        "median_midi": median_midi,
        "centroid_hz": float(centroid_hz),
        "breathiness": breathiness,
        "cepstral_env": [float(x) for x in env_64.tolist()],
    }


def _gcc_phat_align_and_blend(primary: np.ndarray, secondary: np.ndarray, w_primary: float, w_secondary: float) -> np.ndarray:
    """Align `secondary` to `primary` within ±1024 samples via FFT GCC-PHAT before blending."""
    p_mono = np.mean(primary, axis=0) if primary.ndim == 2 else primary
    s_mono = np.mean(secondary, axis=0) if secondary.ndim == 2 else secondary
    n = min(p_mono.shape[0], s_mono.shape[0])
    if n < 512:
        total = max(1e-6, w_primary + w_secondary)
        return ((primary * w_primary + secondary * w_secondary) / total).astype(np.float32)

    nfft = 1 << int(math.ceil(math.log2(n * 2)))
    pf = np.fft.rfft(p_mono[:n].astype(np.float64), n=nfft)
    sf = np.fft.rfft(s_mono[:n].astype(np.float64), n=nfft)
    cross = pf * np.conj(sf)
    denom = np.maximum(np.abs(cross), 1e-10)
    cc = np.fft.irfft(cross / denom, n=nfft)

    max_lag = min(1024, n // 4)
    pos_cc = cc[: max_lag + 1]
    neg_cc = cc[nfft - max_lag :]
    merged = np.concatenate([neg_cc, pos_cc])
    lag = int(np.argmax(merged)) - max_lag

    shifted = np.zeros_like(secondary)
    if secondary.ndim == 2:
        if lag > 0:
            shifted[:, lag:] = secondary[:, :-lag]
        elif lag < 0:
            shifted[:, :lag] = secondary[:, -lag:]
        else:
            shifted[:] = secondary
    else:
        if lag > 0:
            shifted[lag:] = secondary[:-lag]
        elif lag < 0:
            shifted[:lag] = secondary[-lag:]
        else:
            shifted[:] = secondary

    # Match secondary RMS gently to primary so hybrid stars blend smoothly.
    p_rms = float(np.sqrt(np.mean(p_mono[:n] ** 2))) + 1e-6
    s_rms = float(np.sqrt(np.mean(s_mono[:n] ** 2))) + 1e-6
    gain = float(np.clip(p_rms / s_rms, 0.45, 2.2))
    total = max(1e-6, w_primary + w_secondary)
    return ((primary * w_primary + shifted * gain * w_secondary) / total).astype(np.float32)


def _morph_constellation_dsp(
    vocal: np.ndarray,
    sample_rate: int,
    source_f0: np.ndarray,
    target_f0: np.ndarray,
    hop_samples: int,
    weighted_envs: list[tuple[np.ndarray, float]],
    formant_shift: float,
    protect: float,
    expression: dict[str, float],
) -> np.ndarray:
    """Vectorized NumPy/SciPy constellation vocal morpher for archetypes and DSP fallback."""
    is_stereo = vocal.ndim == 2
    mono = np.mean(vocal, axis=0).astype(np.float32) if is_stereo else np.asarray(vocal, dtype=np.float32)
    total_frames = mono.shape[0]
    if total_frames == 0:
        return vocal.copy()

    n_fft = 2048
    hop = 512
    bins = n_fft // 2 + 1
    win = np.hanning(n_fft).astype(np.float32)
    src_env_64, _ = _extract_cepstral_env_64(mono, sample_rate, n_fft=n_fft)

    blended_64 = np.zeros(CEPSTRAL_BINS, dtype=np.float32)
    w_sum = 0.0
    for env, w in weighted_envs:
        if w > 1e-5 and env.size > 0:
            x_s = np.linspace(0.0, 1.0, env.size, dtype=np.float32)
            x_d = np.linspace(0.0, 1.0, CEPSTRAL_BINS, dtype=np.float32)
            blended_64 += np.interp(x_d, x_s, env.astype(np.float32)) * float(w)
            w_sum += float(w)
    tgt_env_64 = blended_64 / w_sum if w_sum > 1e-5 else src_env_64

    x64 = np.linspace(0.0, 1.0, CEPSTRAL_BINS, dtype=np.float32)
    xbins = np.linspace(0.0, 1.0, bins, dtype=np.float32)
    src_env = np.interp(xbins, x64, src_env_64)
    tgt_env = np.interp(xbins, x64, tgt_env_64)

    _, _, spec = stft(mono, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary="zeros")
    mag = np.abs(spec).astype(np.float32)
    phase = np.angle(spec).astype(np.float32)
    n_t = spec.shape[1]

    expected_dp = (2.0 * np.pi * np.arange(bins, dtype=np.float32) * hop / n_fft)[:, None]
    dp = np.diff(phase, axis=1, prepend=phase[:, :1]) - expected_dp
    dp = (dp + np.pi) % (2.0 * np.pi) - np.pi
    true_dp = expected_dp + dp

    tension = float(np.clip(expression.get("tension", 0.0), -1.0, 1.0))
    breath = float(np.clip(expression.get("breath", 0.15), 0.0, 1.0))
    body = float(np.clip(expression.get("body", 0.0), -1.0, 1.0))
    eff_formant = float(np.clip(formant_shift * (1.0 - body * 0.14), 0.70, 1.42))

    # Warped envelope ratio with tension cry tilt.
    env_idx = np.clip(np.arange(bins, dtype=np.float32) / eff_formant, 0.0, bins - 1)
    warped_tgt = np.interp(env_idx, np.arange(bins, dtype=np.float32), tgt_env)
    freq_norm = np.linspace(0.0, 1.0, bins, dtype=np.float32)
    cry_tilt = tension * np.clip(freq_norm - 0.12, -0.2, 0.6) * 0.42
    env_gain = np.exp(np.clip((warped_tgt - src_env) * 0.85 + cry_tilt, -1.3, 1.3)).astype(np.float32)

    bin_grid = np.arange(bins, dtype=np.float32)
    out_mag = np.zeros_like(mag)
    out_dp = np.zeros_like(true_dp)
    for t in range(n_t):
        f_idx = min(max(0, (t * hop) // max(1, hop_samples)), max(0, target_f0.shape[0] - 1))
        s_hz = float(source_f0[f_idx]) if source_f0.size > f_idx else 0.0
        t_hz = float(target_f0[f_idx]) if target_f0.size > f_idx else 0.0
        if s_hz > 45.0 and t_hz > 45.0:
            ratio = float(np.clip(t_hz / s_hz, 0.45, 2.25))
            src_k = bin_grid / ratio
            out_mag[:, t] = np.interp(src_k, bin_grid, mag[:, t], left=0.0, right=0.0) * env_gain
            out_dp[:, t] = np.interp(src_k, bin_grid, true_dp[:, t], left=0.0, right=0.0) * ratio
        else:
            mix_p = float(np.clip(protect * 1.4, 0.0, 0.85))
            out_mag[:, t] = mag[:, t] * (mix_p + (1.0 - mix_p) * env_gain)
            out_dp[:, t] = true_dp[:, t]

    if breath > 0.05:
        rng = np.random.default_rng(1337)
        lo_k = int(bins * 2200 / max(2201, sample_rate * 0.5))
        hi_k = min(bins, int(bins * 8500 / max(8501, sample_rate * 0.5)))
        if hi_k > lo_k:
            noise = rng.uniform(-1.0, 1.0, size=(hi_k - lo_k, n_t)).astype(np.float32)
            out_mag[lo_k:hi_k] *= np.maximum(0.2, 1.0 + noise * breath * 0.25)

    synth_phase = np.cumsum(out_dp, axis=1)
    out_spec = out_mag * (np.cos(synth_phase) + 1j * np.sin(synth_phase))
    _, y = istft(out_spec, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=True)
    y = y[:total_frames].astype(np.float32)
    if y.shape[0] < total_frames:
        y = np.pad(y, (0, total_frames - y.shape[0]))
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    if is_stereo:
        return np.stack([y, y], axis=0)
    return y[np.newaxis, :]


class WarmTileEngine:
    """LRU warm-residency cache of RVC v2 synthesizers for instant phrase-tile crystallization."""

    def __init__(self, governor: VramGovernor) -> None:
        self.governor = governor
        self._rvc_cache: OrderedDict[str, Any] = OrderedDict()

    def _max_warm_models(self) -> int:
        hw = self.governor.hardware_info()
        return 3 if hw.get("vram_total_mb", 0) >= 8000 else 1

    def _get_or_load_rvc(self, model_path: str, index_path: str | None, contentvec_path: str | None) -> Any:
        from veora_infer.character_catalog import ensure_contentvec_dir
        from veora_infer.models.rvc_v2 import RvcV2Converter

        key = f"{model_path}|{index_path or ''}|{contentvec_path or ''}"
        if key in self._rvc_cache:
            self._rvc_cache.move_to_end(key)
            return self._rvc_cache[key]

        max_items = self._max_warm_models()
        while len(self._rvc_cache) >= max_items:
            self._rvc_cache.popitem(last=False)
            self.governor._flush_gpu_cache()

        cv_dir = Path(contentvec_path) if (contentvec_path and Path(contentvec_path).is_dir()) else ensure_contentvec_dir()
        conv = RvcV2Converter(model_path=Path(model_path), contentvec_dir=cv_dir, index_path=index_path)
        self._rvc_cache[key] = conv
        return conv

    def evict_all(self) -> None:
        self._rvc_cache.clear()
        gc.collect()
        self.governor._flush_gpu_cache()

    def synthesize_phrase_tile(
        self,
        vocal: np.ndarray,
        sample_rate: int,
        source_f0: np.ndarray,
        target_f0: np.ndarray,
        hop_samples: int,
        stars: list[dict[str, Any]],
        expression: dict[str, float],
        index_rate: float = 0.60,
        protect: float = 0.33,
        formant_shift: float = 1.0,
        force_dsp: bool = False,
        keep_warm: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, str, list[str]]:
        """Synthesize a single breath-bounded phrase tile using warm RVC stars or constellation DSP."""
        warnings: list[str] = []
        cb = progress_cb or (lambda _f, _m: None)
        if cancel_check and cancel_check():
            raise RuntimeError("cancelled")

        active_stars = sorted(
            [s for s in stars if float(s.get("weight", 0.0)) >= 0.04],
            key=lambda s: float(s.get("weight", 0.0)),
            reverse=True,
        )
        tension = float(np.clip(expression.get("tension", 0.0), -1.0, 1.0))
        breath = float(np.clip(expression.get("breath", 0.15), 0.0, 1.0))
        body = float(np.clip(expression.get("body", 0.0), -1.0, 1.0))

        # Expression subtly steers RVC protect / formant / index retrieval on neural stars.
        eff_protect = float(np.clip(protect + breath * 0.12 - tension * 0.06, 0.05, 0.50))
        eff_formant = float(np.clip(formant_shift * (1.0 - body * 0.10), 0.75, 1.35))
        eff_index = float(np.clip(index_rate + tension * 0.08 - breath * 0.10, 0.0, 1.0))

        # Gather valid neural RVC stars when torch is present and not forced to DSP.
        has_torch = bool(self.governor.hardware_info().get("has_torch", False))
        rvc_stars = [
            s
            for s in active_stars
            if not force_dsp
            and has_torch
            and s.get("kind") == "rvc_model"
            and s.get("model_path")
            and Path(str(s["model_path"])).is_file()
        ][:2]

        if rvc_stars:
            outputs: list[tuple[np.ndarray, float, str]] = []
            for idx, star in enumerate(rvc_stars):
                if cancel_check and cancel_check():
                    raise RuntimeError("cancelled")
                mp = str(star["model_path"])
                ip = star.get("index_path")
                cvp = star.get("contentvec_path")
                sw = float(star.get("weight", 1.0))
                sf = float(star.get("formant_shift", 1.0))
                cb(0.1 + 0.4 * idx, f"Warm RVC 结晶: {Path(mp).stem}")
                conv = self._get_or_load_rvc(mp, ip, cvp)
                wav, w_list = conv.convert(
                    vocal=vocal,
                    sample_rate=sample_rate,
                    target_f0_hz=target_f0,
                    hop_samples=hop_samples,
                    index_rate=eff_index,
                    protect=eff_protect,
                    formant_shift=float(np.clip(eff_formant * sf, 0.75, 1.35)),
                    source_f0_hz=source_f0,
                    cancel_check=cancel_check,
                )
                warnings.extend(w_list)
                outputs.append((wav, sw, f"warm-rvc:{Path(mp).stem}"))

            if len(outputs) == 1:
                out_wav, _, label = outputs[0]
                if not keep_warm:
                    self.evict_all()
                cb(1.0, "结晶完成")
                return out_wav.astype(np.float32), label, warnings

            # Multi-star hybrid voice: GCC-PHAT align secondary neural voice to primary before blending.
            (wav0, w0, lbl0), (wav1, w1, lbl1) = outputs[0], outputs[1]
            blended = _gcc_phat_align_and_blend(wav0, wav1, w0, w1)
            if not keep_warm:
                self.evict_all()
            cb(1.0, "双星融合结晶完成")
            return blended, f"hybrid({lbl0}+{lbl1})", warnings

        # Fallback / Archetype / Reference Constellation DSP synthesis (zero-weight, deterministic).
        cb(0.25, "星座声道融合结晶")
        weighted_envs: list[tuple[np.ndarray, float]] = []
        avg_formant = 0.0
        w_tot = 0.0
        for s in active_stars:
            w = float(s.get("weight", 0.0))
            env = np.asarray(s.get("cepstral_env") or [], dtype=np.float32)
            weighted_envs.append((env, w))
            avg_formant += float(s.get("formant_shift", 1.0)) * w
            w_tot += w
        if w_tot > 1e-5:
            eff_formant = float(np.clip(eff_formant * (avg_formant / w_tot), 0.72, 1.38))

        out_dsp = _morph_constellation_dsp(
            vocal=vocal,
            sample_rate=sample_rate,
            source_f0=source_f0,
            target_f0=target_f0,
            hop_samples=hop_samples,
            weighted_envs=weighted_envs,
            formant_shift=eff_formant,
            protect=eff_protect,
            expression=expression,
        )
        cb(1.0, "星座结晶完成")
        return out_dsp, "constellation-dsp", warnings
