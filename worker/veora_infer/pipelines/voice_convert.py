"""Stage 3B: Singing Voice Conversion (RVC v2 PyTorch GPU / ONNX / Seed-VC / Acoustic Morph)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import istft, resample_poly, stft

from veora_infer.vram_governor import VramGovernor


def smooth_voiced_f0_log(f0_hz: np.ndarray, sigma: float = 1.8) -> np.ndarray:
    """Apply Gaussian smoothing in log2-Hz space strictly inside contiguous voiced F0 runs."""
    out = np.asarray(f0_hz, dtype=np.float32).copy()
    if sigma <= 0.1 or out.size < 5:
        return out
    voiced = out > 45.0
    n = out.shape[0]
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        if j - i >= 5:
            logf = np.log2(out[i:j])
            out[i:j] = (2.0 ** gaussian_filter1d(logf, sigma=float(sigma), mode="nearest")).astype(np.float32)
        i = j
    return out


def compute_adaptive_octave_mask(
    vocal: np.ndarray,
    sample_rate: int,
    source_f0_hz: np.ndarray,
    hop_samples: int,
    low_threshold_hz: float = 285.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a breath-snapped dual-register +12 st mask and octave-folded F0 curve."""
    f0 = np.asarray(source_f0_hz, dtype=np.float32)
    nf0 = f0.shape[0]
    if nf0 == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    hop = max(1, int(hop_samples))
    fps = float(sample_rate) / float(hop)
    half = max(1, int(round(1.2 * fps)))
    min_voiced = 12 if nf0 >= 24 else 3

    local_med = np.zeros(nf0, dtype=np.float32)
    for i in range(nf0):
        seg = f0[max(0, i - half) : min(nf0, i + half)]
        v = seg[seg > 45.0]
        if v.size >= min_voiced:
            local_med[i] = float(np.median(v))

    idx_v = np.where(local_med > 0.0)[0]
    if idx_v.size == 0:
        return np.zeros(nf0, dtype=np.float32), f0.copy()
    local_med = np.interp(np.arange(nf0, dtype=np.float32), idx_v.astype(np.float32), local_med[idx_v]).astype(
        np.float32
    )

    raw_bin = (local_med < float(low_threshold_hz)).astype(np.float32)
    if nf0 >= 5:
        max_odd = max(1, (nf0 // 2) * 2 - 1)
        med_k = min(max_odd, max(3, int(round(1.8 * fps)) | 1))
        bin_mask = median_filter(raw_bin, size=med_k).astype(np.float32)
    else:
        bin_mask = raw_bin

    mono = np.mean(vocal, axis=0).astype(np.float32) if vocal.ndim == 2 else vocal.astype(np.float32)
    n_mono = mono.shape[0]
    frame_rms = np.zeros(nf0, dtype=np.float32)
    for i in range(nf0):
        s0 = i * hop
        if s0 >= n_mono:
            break
        s1 = min(n_mono, s0 + hop)
        frame_rms[i] = float(np.sqrt(np.mean(mono[s0:s1] * mono[s0:s1]) + 1e-12))

    radius = max(1, int(round(0.35 * fps)))
    transitions = np.where(np.diff(bin_mask) != 0)[0]
    snapped = bin_mask.copy()
    for tr in transitions:
        old_val = bin_mask[tr]
        new_val = bin_mask[tr + 1]
        lo = max(0, int(tr) - radius)
        hi = min(nf0, int(tr) + radius + 1)
        score = frame_rms[lo:hi] + (f0[lo:hi] > 45.0).astype(np.float32) * 0.5
        best = lo + int(np.argmin(score))
        if best > tr:
            snapped[tr : best + 1] = old_val
        else:
            snapped[best : tr + 1] = new_val

    sigma = max(1.0, 0.02 * fps)
    shift_mask_smooth = np.clip(gaussian_filter1d(snapped, sigma=sigma), 0.0, 1.0).astype(np.float32)

    f0_plus12 = np.zeros_like(f0, dtype=np.float32)
    voiced = f0 > 45.0
    if np.any(voiced):
        raw12 = f0[voiced] * 2.0
        folded = np.where(raw12 > 700.0, raw12 * 0.5, raw12)
        f0_plus12[voiced] = np.clip(folded, 50.0, 950.0).astype(np.float32)
    return shift_mask_smooth, f0_plus12


def _scipy_time_stretch(audio: np.ndarray, rate: float, n_fft: int = 1024) -> np.ndarray:
    """Pure-SciPy STFT phase-vocoder time stretch fallback when librosa is unavailable."""
    hop = n_fft // 4
    _, _, spec = stft(audio, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    n_bins, n_frames = spec.shape
    if n_frames < 2:
        return audio.copy()
    time_steps = np.arange(0.0, n_frames - 1, rate, dtype=np.float64)
    phase_advance = np.linspace(0.0, np.pi * hop, n_bins, dtype=np.float64)
    out_spec = np.empty((n_bins, time_steps.size), dtype=np.complex64)
    phase_acc = np.angle(spec[:, 0]).astype(np.float64)
    for idx, step in enumerate(time_steps):
        t0 = int(step)
        t1 = min(t0 + 1, n_frames - 1)
        frac = step - t0
        mag = (1.0 - frac) * np.abs(spec[:, t0]) + frac * np.abs(spec[:, t1])
        dp = np.angle(spec[:, t1]) - np.angle(spec[:, t0]) - phase_advance
        dp -= 2.0 * np.pi * np.round(dp / (2.0 * np.pi))
        out_spec[:, idx] = (mag * np.exp(1j * phase_acc)).astype(np.complex64)
        phase_acc += phase_advance + dp
    _, stretched = istft(out_spec, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return stretched.astype(np.float32)


def preshift_contentvec_guide(audio_16k: np.ndarray, ratio: float) -> np.ndarray:
    """Duration-preserving vocal-tract formant + pitch pre-shift for the 16 kHz ContentVec guide ONLY.

    Never resamples or degrades the 48 kHz HiFiGAN synthesis output.
    """
    src = np.asarray(audio_16k, dtype=np.float32)
    if abs(ratio - 1.0) <= 0.02 or src.size < 512:
        return src.copy()
    rate = 1.0 / float(ratio)
    try:
        import librosa

        stretched = librosa.effects.time_stretch(src, rate=rate, n_fft=1024).astype(np.float32)
    except Exception:
        stretched = _scipy_time_stretch(src, rate=rate, n_fft=1024)
    dn = max(1, int(round(float(ratio) * 1000.0)))
    shifted = resample_poly(stretched, 1000, dn).astype(np.float32)
    shifted = np.nan_to_num(shifted, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if shifted.shape[0] < src.shape[0]:
        shifted = np.pad(shifted, (0, src.shape[0] - shifted.shape[0]))
    else:
        shifted = shifted[: src.shape[0]]
    return shifted


def _trim_silence_vad(mono: np.ndarray, sample_rate: int, max_seconds: float = 12.0) -> np.ndarray:
    if mono.size == 0:
        return mono
    win = max(128, int(sample_rate * 0.02))
    pad_len = (-mono.shape[0]) % win
    padded = np.pad(mono, (0, pad_len)) if pad_len else mono
    frames = padded.reshape(-1, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-4:
        return mono[: int(sample_rate * max_seconds)]
    active = rms > (peak_rms * 0.14)
    kept = frames[active].reshape(-1)
    if kept.size < int(sample_rate * 0.5):
        return mono[: int(sample_rate * max_seconds)]
    return kept[: int(sample_rate * max_seconds)].astype(np.float32)


def _extract_cepstral_envelope(mono: np.ndarray, n_fft: int = 2048, lifter: int = 34) -> np.ndarray:
    bins = n_fft // 2 + 1
    if mono.shape[0] < n_fft:
        return np.zeros(bins, dtype=np.float32)
    _, _, z = stft(mono, nperseg=n_fft, noverlap=n_fft - n_fft // 4, window="hann")
    mag = np.abs(z)
    energy = np.sqrt(np.mean(mag * mag, axis=0))
    active = mag[:, energy > max(1e-4, float(np.median(energy)) * 0.6)]
    if active.shape[1] == 0:
        active = mag
    avg_log = np.mean(np.log(active + 1e-5), axis=1)
    sym = np.concatenate([avg_log, avg_log[-2:0:-1]])
    cep = np.fft.ifft(sym).real
    cep[lifter : n_fft - lifter + 1] = 0.0
    return np.fft.fft(cep).real[:bins].astype(np.float32)


def _acoustic_morph_dsp(
    vocal: np.ndarray,
    sample_rate: int,
    source_f0: np.ndarray,
    target_f0: np.ndarray,
    hop_samples: int,
    semitones: float,
    protect: float,
    formant_shift: float,
    reference_vocal: np.ndarray | None,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
) -> np.ndarray:
    is_stereo = vocal.ndim == 2 and vocal.shape[0] >= 2
    mono = np.mean(vocal, axis=0).astype(np.float32) if vocal.ndim == 2 else vocal.astype(np.float32)
    total_frames = mono.shape[0]

    n_fft = 2048
    hop = 512
    bins = n_fft // 2 + 1

    progress_cb(0.12, "Analyzing source & reference vocal formants")
    src_env = _extract_cepstral_envelope(mono, n_fft=n_fft, lifter=34)
    if reference_vocal is not None and reference_vocal.size > 0:
        ref_mono = (
            np.mean(reference_vocal, axis=0).astype(np.float32)
            if reference_vocal.ndim == 2
            else reference_vocal.astype(np.float32)
        )
        ref_mono = _trim_silence_vad(ref_mono, sample_rate, max_seconds=12.0)
        ref_env = _extract_cepstral_envelope(ref_mono, n_fft=n_fft, lifter=34)
        timbre_blend = 0.78
    else:
        ref_env = src_env
        timbre_blend = 0.0

    win = np.sqrt(np.hanning(n_fft)).astype(np.float32)
    _, _, z = stft(
        mono,
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        window=win,
        boundary="zeros",
        padded=True,
    )
    n_t = z.shape[1]
    mag = np.abs(z).astype(np.float32)
    phase = np.angle(z).astype(np.float32)

    expected_dp = 2.0 * np.pi * np.arange(bins, dtype=np.float32) * hop / n_fft
    default_ratio = float(2.0 ** (semitones / 12.0))
    f_shift = float(np.clip(formant_shift, 0.70, 1.40))
    prot = float(np.clip(protect, 0.0, 0.5))

    idx_grid = np.arange(bins, dtype=np.float32)
    warped_ref_env = np.interp(np.clip(idx_grid / f_shift, 0.0, bins - 1.0), idx_grid, ref_env).astype(
        np.float32
    )
    env_diff = warped_ref_env - src_env

    out_spec = np.zeros_like(z, dtype=np.complex64)
    prev_ph = np.zeros(bins, dtype=np.float32)
    synth_ph = np.zeros(bins, dtype=np.float32)

    for t in range(n_t):
        if (t & 63) == 0:
            if cancel_check():
                raise RuntimeError("cancelled")
            progress_cb(0.18 + 0.70 * (t / max(1, n_t)), "Synthesizing converted vocal frames")

        center_sample = t * hop
        f0_idx = center_sample // max(1, hop_samples)
        sf0 = float(source_f0[f0_idx]) if f0_idx < source_f0.shape[0] else 0.0
        tf0 = float(target_f0[f0_idx]) if f0_idx < target_f0.shape[0] else 0.0
        voiced = sf0 > 45.0 and tf0 > 45.0

        ratio = (
            float(np.clip(tf0 / sf0, 0.45, 2.25))
            if voiced
            else 1.0 + (default_ratio - 1.0) * float(np.clip(1.0 - prot * 1.8, 0.0, 1.0))
        )

        ph_t = phase[:, t]
        dp = ph_t - prev_ph - expected_dp
        prev_ph = ph_t
        dp -= np.round(dp / (2.0 * np.pi)) * (2.0 * np.pi)
        true_dp = expected_dp + dp

        src_k = idx_grid / ratio
        valid = (src_k >= 0.0) & (src_k < bins - 1.0)
        new_mag = np.zeros(bins, dtype=np.float32)
        new_dp = np.zeros(bins, dtype=np.float32)
        new_mag[valid] = np.interp(src_k[valid], idx_grid, mag[:, t])
        new_dp[valid] = np.interp(src_k[valid], idx_grid, true_dp) * ratio

        if timbre_blend > 0.0:
            strength = timbre_blend if voiced else timbre_blend * (1.0 - prot) * 0.4
            log_gain = np.clip(env_diff * strength, -1.38, 1.38)
            new_mag *= np.exp(log_gain)

        if not voiced and prot > 0.01:
            mix_orig = float(np.clip(prot * 1.4, 0.0, 0.85))
            new_mag = new_mag * (1.0 - mix_orig) + mag[:, t] * mix_orig

        in_e = float(np.sum(mag[:, t] ** 2))
        out_e = float(np.sum(new_mag**2))
        if in_e > 1e-10 and out_e > 1e-10:
            new_mag *= float(np.clip(np.sqrt(in_e / out_e), 0.25, 4.0))

        synth_ph += new_dp
        out_spec[:, t] = new_mag * (np.cos(synth_ph) + 1j * np.sin(synth_ph))

    progress_cb(0.92, "Reconstructing converted waveform")
    _, y = istft(out_spec, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=True)
    y = y[:total_frames].astype(np.float32)
    if y.shape[0] < total_frames:
        y = np.pad(y, (0, total_frames - y.shape[0]))
    progress_cb(1.0, "Voice conversion complete")
    if is_stereo:
        return np.stack([y, y], axis=0)
    return y[np.newaxis, :]


def _run_rvc_v2_torch(
    vocal: np.ndarray,
    sample_rate: int,
    source_f0: np.ndarray | None,
    target_f0: np.ndarray,
    hop_samples: int,
    semitones: float,
    model_path: Path,
    index_path: str | None,
    contentvec_path: str | None,
    index_rate: float,
    protect: float,
    formant_shift: float,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
    auto_transpose: bool = False,
) -> tuple[np.ndarray, str, list[str]]:
    from veora_infer.character_catalog import ensure_contentvec_dir
    from veora_infer.models.rvc_v2 import RvcV2Converter

    cv_dir = Path(contentvec_path) if (contentvec_path and Path(contentvec_path).is_dir()) else ensure_contentvec_dir()
    progress_cb(0.04, f"加载 RVC v2 角色模型 ({model_path.name})")

    cache_key = f"rvc_pt:{model_path}:{index_path or ''}"
    conv = governor.get_stage_model(cache_key)
    if conv is None:
        conv = RvcV2Converter(model_path=model_path, contentvec_dir=cv_dir, index_path=index_path)
        governor.register_stage_model(cache_key, conv)

    if auto_transpose:
        base_f0 = source_f0 if (source_f0 is not None and source_f0.size > 0) else target_f0
        shift_mask_smooth, f0_12 = compute_adaptive_octave_mask(vocal, sample_rate, base_f0, hop_samples)
        frac_low = float(np.mean(shift_mask_smooth > 0.5)) if shift_mask_smooth.size > 0 else 0.0
        if frac_low <= 0.03:
            out, warnings = conv.convert(
                vocal=vocal,
                sample_rate=sample_rate,
                target_f0_hz=target_f0,
                hop_samples=hop_samples,
                index_rate=index_rate,
                protect=protect,
                formant_shift=formant_shift,
                semitones=0.0,
                source_f0_hz=source_f0,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            return out, f"rvc-v2-torch:{conv.device}:{model_path.name}+auto-oct(0st)", warnings
        if frac_low >= 0.97:
            out, warnings = conv.convert(
                vocal=vocal,
                sample_rate=sample_rate,
                target_f0_hz=f0_12,
                hop_samples=hop_samples,
                index_rate=index_rate,
                protect=protect,
                formant_shift=formant_shift,
                semitones=12.0,
                source_f0_hz=source_f0,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            return out, f"rvc-v2-torch:{conv.device}:{model_path.name}+auto-oct(+12st)", warnings

        cb0 = lambda f, msg: progress_cb(0.05 + 0.45 * float(f), f"[高音区 0st] {msg}")  # noqa: E731
        cb1 = lambda f, msg: progress_cb(0.50 + 0.48 * float(f), f"[低音区 +12st] {msg}")  # noqa: E731
        out_0, w0 = conv.convert(
            vocal=vocal,
            sample_rate=sample_rate,
            target_f0_hz=target_f0,
            hop_samples=hop_samples,
            index_rate=index_rate,
            protect=protect,
            formant_shift=formant_shift,
            semitones=0.0,
            source_f0_hz=source_f0,
            progress_cb=cb0,
            cancel_check=cancel_check,
        )
        out_12, w1 = conv.convert(
            vocal=vocal,
            sample_rate=sample_rate,
            target_f0_hz=f0_12,
            hop_samples=hop_samples,
            index_rate=index_rate,
            protect=protect,
            formant_shift=formant_shift,
            semitones=12.0,
            source_f0_hz=source_f0,
            progress_cb=cb1,
            cancel_check=cancel_check,
        )
        nf0 = shift_mask_smooth.shape[0]
        n_samp = min(out_0.shape[1], out_12.shape[1])
        m_samp = np.interp(
            np.arange(n_samp, dtype=np.float32),
            np.arange(nf0, dtype=np.float32) * float(max(1, hop_samples)),
            shift_mask_smooth,
        ).astype(np.float32)
        out = (out_0[:, :n_samp] * (1.0 - m_samp[np.newaxis, :]) + out_12[:, :n_samp] * m_samp[np.newaxis, :]).astype(
            np.float32
        )
        progress_cb(1.0, f"双音区自适应八度锁定完成 (低音升八度占比 {frac_low * 100:.0f}%)")
        return out, f"rvc-v2-torch:{conv.device}:{model_path.name}+auto-oct", [*w0, *w1]

    out, warnings = conv.convert(
        vocal=vocal,
        sample_rate=sample_rate,
        target_f0_hz=target_f0,
        hop_samples=hop_samples,
        index_rate=index_rate,
        protect=protect,
        formant_shift=formant_shift,
        semitones=semitones,
        source_f0_hz=source_f0,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    return out, f"rvc-v2-torch:{conv.device}:{model_path.name}", warnings


def _run_rvc_v2_onnx(
    vocal: np.ndarray,
    sample_rate: int,
    target_f0: np.ndarray,
    model_path: Path,
    contentvec_path: Path,
    index_path: str | None,
    index_rate: float,
    governor: VramGovernor,
) -> tuple[np.ndarray, list[str]]:
    import onnxruntime as ort

    warnings: list[str] = []
    mono = np.mean(vocal, axis=0).astype(np.float32) if vocal.ndim == 2 else vocal.astype(np.float32)
    mono_16k = resample_poly(mono, 16000, sample_rate).astype(np.float32) if sample_rate != 16000 else mono

    hubert_sess = ort.InferenceSession(str(contentvec_path), providers=["CPUExecutionProvider"])
    feats = hubert_sess.run(
        [hubert_sess.get_outputs()[0].name],
        {hubert_sess.get_inputs()[0].name: mono_16k[np.newaxis, :]},
    )[0][0].astype(np.float32)

    if index_path and index_rate > 0.01 and Path(index_path).is_file():
        try:
            import faiss

            idx = faiss.read_index(index_path)
            dists, nns = idx.search(feats, 8)
            weights = 1.0 / np.maximum(dists, 1e-6) ** 2
            weights /= np.sum(weights, axis=1, keepdims=True)
            retrieved = np.sum(
                idx.reconstruct_batch(nns.reshape(-1)).reshape(nns.shape[0], nns.shape[1], -1)
                * weights[:, :, np.newaxis],
                axis=1,
            )
            feats = (1.0 - index_rate) * feats + index_rate * retrieved
        except Exception as exc:
            warnings.append(f"FAISS retrieval skipped ({exc}).")

    feats_100 = np.repeat(feats, 2, axis=0)
    t_len = min(feats_100.shape[0], target_f0.shape[0])
    feats_100 = feats_100[:t_len]
    f0 = target_f0[:t_len].astype(np.float32)

    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
    pitch = np.zeros_like(f0, dtype=np.int64)
    voiced = f0_mel > 0.0
    pitch[voiced] = np.clip(
        np.rint((f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0),
        1,
        255,
    ).astype(np.int64)

    cache_key = f"rvc:{model_path}"
    rvc_sess = governor.get_stage_model(cache_key)
    if rvc_sess is None:
        rvc_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        governor.register_stage_model(cache_key, rvc_sess)

    out = rvc_sess.run(
        [rvc_sess.get_outputs()[0].name],
        {
            "phone": feats_100[np.newaxis, :, :],
            "phone_lengths": np.array([t_len], dtype=np.int64),
            "pitch": pitch[np.newaxis, :],
            "pitchf": f0[np.newaxis, :],
            "ds": np.array([0], dtype=np.int64),
            "rnd": np.random.randn(1, 192, t_len).astype(np.float32),
        },
    )[0].reshape(-1).astype(np.float32)

    target_len = vocal.shape[1] if vocal.ndim == 2 else vocal.shape[0]
    if out.shape[0] != target_len:
        x_s = np.linspace(0.0, 1.0, out.shape[0])
        x_d = np.linspace(0.0, 1.0, target_len)
        out = np.interp(x_d, x_s, out).astype(np.float32)
    return np.stack([out, out], axis=0), warnings


def run_voice_convert(
    vocal: np.ndarray,
    sample_rate: int,
    engine: str,
    source_f0: np.ndarray,
    target_f0: np.ndarray,
    hop_samples: int,
    semitones: float,
    index_rate: float,
    protect: float,
    formant_shift: float,
    model_path: str | None,
    index_path: str | None,
    contentvec_path: str | None,
    reference_vocal: np.ndarray | None,
    governor: VramGovernor,
    progress_cb: Callable[[float, str], None],
    cancel_check: Callable[[], bool],
    auto_transpose: bool = False,
) -> tuple[np.ndarray, str, list[str]]:
    warnings: list[str] = []

    if engine == "rvc_v2" and model_path and Path(model_path).is_file():
        mp = Path(model_path)
        # Primary GPU neural path: pure-PyTorch RVC v2 (.pth / .pt).
        if mp.suffix.lower() in (".pth", ".pt") and governor.hardware_info()["has_torch"]:
            out, backend, w = _run_rvc_v2_torch(
                vocal=vocal,
                sample_rate=sample_rate,
                source_f0=source_f0,
                target_f0=target_f0,
                hop_samples=hop_samples,
                semitones=semitones,
                model_path=mp,
                index_path=index_path,
                contentvec_path=contentvec_path,
                index_rate=index_rate,
                protect=protect,
                formant_shift=formant_shift,
                governor=governor,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                auto_transpose=auto_transpose,
            )
            warnings.extend(w)
            return out, backend, warnings

        # Alternate ONNX RVC path.
        if (
            mp.suffix.lower() == ".onnx"
            and contentvec_path
            and Path(contentvec_path).is_file()
            and governor.hardware_info()["has_onnxruntime"]
        ):
            try:
                progress_cb(0.2, "Running RVC v2 ONNX inference")
                out, w = _run_rvc_v2_onnx(
                    vocal, sample_rate, target_f0, mp, Path(contentvec_path), index_path, index_rate, governor
                )
                warnings.extend(w)
                progress_cb(1.0, "RVC v2 ONNX conversion complete")
                return out, f"rvc-v2-onnx:{mp.name}", warnings
            except Exception as exc:
                warnings.append(f"RVC v2 ONNX runner failed ({exc}); using Acoustic Morph DSP engine.")

    if engine == "seed_vc" and model_path and not Path(model_path).is_file():
        warnings.append("Seed-VC neural checkpoint not installed; using VAD-trimmed cepstral Acoustic Morph engine.")
    elif engine == "rvc_v2" and not model_path:
        warnings.append("RVC v2 checkpoint missing; using Acoustic Morph DSP engine.")

    dsp_target_f0 = target_f0
    if auto_transpose:
        shift_mask_smooth, f0_12 = compute_adaptive_octave_mask(vocal, sample_rate, source_f0, hop_samples)
        n_m = min(shift_mask_smooth.shape[0], target_f0.shape[0], f0_12.shape[0])
        dsp_target_f0 = target_f0.copy()
        dsp_target_f0[:n_m] = np.where(shift_mask_smooth[:n_m] > 0.5, f0_12[:n_m], target_f0[:n_m]).astype(np.float32)

    out = _acoustic_morph_dsp(
        vocal=vocal,
        sample_rate=sample_rate,
        source_f0=source_f0,
        target_f0=dsp_target_f0,
        hop_samples=hop_samples,
        semitones=semitones,
        protect=protect,
        formant_shift=formant_shift,
        reference_vocal=reference_vocal,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    label = "seed-vc-acoustic-morph-v1" if engine == "seed_vc" else "acoustic-morph-cepstral-v1"
    return out, label, warnings
