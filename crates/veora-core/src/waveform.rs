use std::path::Path;

use serde::{Deserialize, Serialize};
use veora_dsp::{decode_audio_file, extract_f0_yin_fft, AudioBuffer, RealtimeLoudnessTracker};

use crate::local_onnx::{extract_f0_rmvpe_local_onnx, probe_local_onnx, LocalOnnxConfig};
use crate::types::WaveformPeaks;
use crate::CoreError;

/// Compact downsampled F0 pitch trajectory overlay (in MIDI notes) aligned to the Mode 1 waveform Canvas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformPitchOverlay {
    pub num_bins: usize,
    pub duration_seconds: f64,
    /// Per-bin median voiced MIDI note (`0.0` = unvoiced / silence).
    pub midi_bins: Vec<f32>,
    /// Auto-scaled Y-axis lower MIDI bound (at least 12 semitones span with `max_midi`).
    pub min_midi: f32,
    /// Auto-scaled Y-axis upper MIDI bound.
    pub max_midi: f32,
    /// Fraction of bins containing voiced pitch (`0.0..=1.0`).
    pub voiced_ratio: f32,
    /// Extraction backend label (`"local-onnx:rmvpe:..."` or `"dsp:yin-fft"`).
    pub backend: String,
}

/// Synchronized multi-stem audition bundle (Master / Converted Vocal / Backing) for zero-drift
/// Web Audio API instant solo switching in Mode 3 and Mode 1 handoff.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StemAuditionWindow {
    pub start_sec: f32,
    pub end_sec: f32,
    pub total_duration_sec: f32,
    pub master_wav_b64: Option<String>,
    pub vocal_wav_b64: Option<String>,
    pub backing_wav_b64: Option<String>,
    pub master_peaks: Option<WaveformPeaks>,
    /// Verified BS.1770-4 loudness (LUFS) of the sliced Master audition window.
    #[serde(default)]
    pub master_lufs: Option<f32>,
    /// Verified BS.1770-4 loudness (LUFS) of the sliced Vocal audition window.
    #[serde(default)]
    pub vocal_lufs: Option<f32>,
    /// Verified BS.1770-4 loudness (LUFS) of the sliced Backing audition window.
    #[serde(default)]
    pub backing_lufs: Option<f32>,
}

/// Synchronized A/B audition window with verified BS.1770-4 loudness telemetry and
/// gain compensation (`match_gain_b_db`) to eliminate loudness bias during blind A/B listening.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbAuditionWindowBundle {
    pub start_sec: f32,
    pub end_sec: f32,
    pub a_wav_b64: String,
    pub b_wav_b64: String,
    pub a_lufs: f32,
    pub b_lufs: f32,
    /// Gain (dB, clamped to `[-12.0, +12.0]`) to apply to B so B matches A's perceived loudness.
    pub match_gain_b_db: f32,
}

/// Build compact min/max peak pyramid bins for 60fps high-DPI Canvas waveform rendering.
pub fn build_waveform_peaks(buffer: &AudioBuffer, num_bins: usize) -> WaveformPeaks {
    let frames = buffer.num_frames();
    let bins = num_bins.clamp(32, 4096);
    let mut min_max = vec![0.0_f32; bins * 2];
    if frames == 0 || buffer.num_channels() == 0 {
        return WaveformPeaks {
            num_bins: bins,
            duration_seconds: 0.0,
            min_max,
        };
    }

    let left = &buffer.channels[0];
    let right = if buffer.num_channels() > 1 {
        &buffer.channels[1]
    } else {
        left
    };

    for b in 0..bins {
        let start = b * frames / bins;
        let end = ((b + 1) * frames / bins).max(start + 1).min(frames);
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        // Stride lightly on very long songs so peak extraction finishes in < 5 ms.
        let step = ((end - start) / 64).max(1);
        let mut i = start;
        while i < end {
            let s = 0.5 * (left[i] + right[i]);
            if s.is_finite() {
                if s < mn {
                    mn = s;
                }
                if s > mx {
                    mx = s;
                }
            }
            i += step;
        }
        if mn.is_finite() && mx.is_finite() {
            min_max[b * 2] = mn.clamp(-1.0, 1.0);
            min_max[b * 2 + 1] = mx.clamp(-1.0, 1.0);
        }
    }

    WaveformPeaks {
        num_bins: bins,
        duration_seconds: buffer.duration_seconds(),
        min_max,
    }
}

/// Extract a compact MIDI pitch contour aligned to `num_bins` for Mode 1 defect waveform overlay.
///
/// Uses local RMVPE ONNX when configured and ready; otherwise uses fast pure-Rust YIN-FFT
/// (transparently labeled in `backend`).
pub fn build_waveform_pitch_overlay(
    buffer: &AudioBuffer,
    num_bins: usize,
    local_onnx_cfg: Option<&LocalOnnxConfig>,
) -> WaveformPitchOverlay {
    let bins = num_bins.clamp(64, 1024);
    let frames = buffer.num_frames();
    let sr = buffer.sample_rate.max(1);
    if frames == 0 || buffer.num_channels() == 0 {
        return WaveformPitchOverlay {
            num_bins: bins,
            duration_seconds: 0.0,
            midi_bins: vec![0.0; bins],
            min_midi: 48.0,
            max_midi: 72.0,
            voiced_ratio: 0.0,
            backend: "dsp:yin-fft".to_string(),
        };
    }

    let mut mono = buffer.to_mono_vec();
    for s in &mut mono {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    // 20 ms hop gives fast (<50 ms) visualization tracking even on full 4-minute tracks.
    let hop_samples = ((sr as usize) / 50).max(160);

    let (f0_hz, backend) = if let Some(cfg) = local_onnx_cfg {
        if probe_local_onnx(cfg).can_run_rmvpe() {
            match extract_f0_rmvpe_local_onnx(&mono, sr, hop_samples, cfg) {
                Ok(res) => (res.f0_hz, res.backend),
                Err(_) => {
                    let yin = extract_f0_yin_fft(&mono, sr, hop_samples, 65.0, 1100.0);
                    (yin.f0_hz, "dsp:yin-fft".to_string())
                }
            }
        } else {
            let yin = extract_f0_yin_fft(&mono, sr, hop_samples, 65.0, 1100.0);
            (yin.f0_hz, "dsp:yin-fft".to_string())
        }
    } else {
        let yin = extract_f0_yin_fft(&mono, sr, hop_samples, 65.0, 1100.0);
        (yin.f0_hz, "dsp:yin-fft".to_string())
    };

    let n_f0 = f0_hz.len();
    let mut midi_bins = vec![0.0_f32; bins];
    let mut voiced_bins = 0usize;
    let mut min_m = f32::INFINITY;
    let mut max_m = f32::NEG_INFINITY;

    if n_f0 > 0 {
        let mut scratch = Vec::with_capacity(16);
        for (b, slot) in midi_bins.iter_mut().enumerate() {
            let start = b * n_f0 / bins;
            let end = ((b + 1) * n_f0 / bins).max(start + 1).min(n_f0);
            scratch.clear();
            for &hz in &f0_hz[start..end] {
                if hz.is_finite() && (50.0..=1400.0).contains(&hz) {
                    let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                    if midi.is_finite() {
                        scratch.push(midi);
                    }
                }
            }
            if !scratch.is_empty() {
                scratch.sort_by(|a, b| a.total_cmp(b));
                let med = scratch[scratch.len() / 2];
                *slot = med;
                voiced_bins += 1;
                if med < min_m {
                    min_m = med;
                }
                if med > max_m {
                    max_m = med;
                }
            }
        }
    }

    let (min_midi, max_midi) = if min_m.is_finite() && max_m.is_finite() {
        let lo = (min_m - 2.0).max(24.0);
        let hi = (max_m + 2.0).min(108.0);
        if hi - lo < 12.0 {
            let mid = 0.5 * (lo + hi);
            ((mid - 6.0).max(24.0), (mid + 6.0).min(108.0))
        } else {
            (lo, hi)
        }
    } else {
        (48.0, 72.0)
    };

    WaveformPitchOverlay {
        num_bins: bins,
        duration_seconds: buffer.duration_seconds(),
        midi_bins,
        min_midi,
        max_midi,
        voiced_ratio: voiced_bins as f32 / bins as f32,
        backend,
    }
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn compute_window_frame_bounds(
    buffer: &AudioBuffer,
    start_sec: f32,
    end_sec: f32,
    pad_sec: f32,
) -> (f32, f32, usize, usize) {
    let total = buffer.num_frames();
    let sr = buffer.sample_rate.max(1);
    if total == 0 || buffer.num_channels() == 0 {
        return (0.0, 0.0, 0, 0);
    }

    let dur = total as f32 / sr as f32;
    let s_clean = if start_sec.is_finite() { start_sec } else { 0.0 };
    let e_clean = if end_sec.is_finite() { end_sec } else { s_clean + 1.0 };
    let p_clean = if pad_sec.is_finite() { pad_sec.clamp(0.0, 5.0) } else { 1.0 };

    let win_start = (s_clean - p_clean).clamp(0.0, dur);
    let win_end = (e_clean.max(s_clean + 0.1) + p_clean).clamp(win_start, (win_start + 20.0).min(dur));

    let f_start = (win_start * sr as f32).floor() as usize;
    let f_end = ((win_end * sr as f32).ceil() as usize).min(total);
    (win_start, win_end, f_start, f_end)
}

/// Measure BS.1770-4 loudness (LUFS) of a frame range `[f_start, f_end)` in zero extra audio copies.
/// Falls back to short-window RMS loudness if the slice is shorter than one 400 ms BS.1770 block.
/// Returns `-70.0` for silence or empty ranges.
fn measure_window_lufs(buffer: &AudioBuffer, f_start: usize, f_end: usize) -> f32 {
    let frames = f_end.saturating_sub(f_start);
    if frames == 0 || buffer.num_channels() == 0 {
        return -70.0;
    }
    let left = &buffer.channels[0];
    let right = if buffer.num_channels() > 1 {
        &buffer.channels[1]
    } else {
        left
    };

    let mut tracker = RealtimeLoudnessTracker::new(buffer.sample_rate.max(1));
    let mut sum_sq = 0.0_f64;
    for i in f_start..f_end {
        let l = if left[i].is_finite() { left[i] } else { 0.0 };
        let r = if right[i].is_finite() { right[i] } else { 0.0 };
        tracker.process_stereo_sample(l, r);
        sum_sq += (l as f64) * (l as f64) + (r as f64) * (r as f64);
    }

    let integrated = tracker.integrated_lufs();
    if integrated.is_finite() && integrated > -69.5 {
        return integrated;
    }
    let momentary = tracker.momentary_lufs();
    if momentary.is_finite() && momentary > -69.5 {
        return momentary;
    }
    let mean_sq = sum_sq / frames as f64;
    if mean_sq > 1e-12 {
        let est = (10.0 * mean_sq.log10() - 0.691) as f32;
        if est.is_finite() && est > -70.0 {
            return est;
        }
    }
    -70.0
}

/// Compute safe loudness-match gain (in dB) to bring `target_lufs` to `reference_lufs`.
/// Returns `0.0` when either signal is silent (`<= -69.0 LUFS`) or non-finite, and clamps
/// compensation to `[-12.0, +12.0]` dB to prevent extreme noise boosts.
pub fn compute_lufs_match_gain_db(reference_lufs: f32, target_lufs: f32) -> f32 {
    if !reference_lufs.is_finite()
        || !target_lufs.is_finite()
        || reference_lufs <= -69.0
        || target_lufs <= -69.0
    {
        return 0.0;
    }
    (reference_lufs - target_lufs).clamp(-12.0, 12.0)
}

fn encode_wav_range_pcm16_b64(buffer: &AudioBuffer, f_start: usize, f_end: usize) -> String {
    let total = buffer.num_frames();
    let sr = buffer.sample_rate.max(1);
    let ch_count = buffer.num_channels().clamp(1, 2);
    if total == 0 || buffer.num_channels() == 0 {
        return String::new();
    }
    let f_start = f_start.min(total);
    let f_end = f_end.min(total);
    let frames = f_end.saturating_sub(f_start);
    if frames == 0 {
        return String::new();
    }

    let data_bytes = (frames * ch_count * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&(ch_count as u16).to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    let byte_rate = sr * (ch_count as u32) * 2;
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&((ch_count * 2) as u16).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    let channels = &buffer.channels[..ch_count];
    for i in f_start..f_end {
        for ch in channels {
            let s = ch[i];
            let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let q = (clamped * 32767.0).round() as i16;
            wav.extend_from_slice(&q.to_le_bytes());
        }
    }
    encode_base64(&wav)
}

/// Slice `[start_sec - pad_sec, end_sec + pad_sec]` (capped at 20 s max for instant IPC) into a
/// compact 16-bit PCM WAV encoded as Base64 for zero-latency Web Audio API A/B blind audition.
pub fn encode_wav_window_pcm16_b64(
    buffer: &AudioBuffer,
    start_sec: f32,
    end_sec: f32,
    pad_sec: f32,
) -> String {
    let (_, _, f_start, f_end) = compute_window_frame_bounds(buffer, start_sec, end_sec, pad_sec);
    encode_wav_range_pcm16_b64(buffer, f_start, f_end)
}

/// Build a synchronized A/B audition window bundle with BS.1770-4 LUFS measurements and
/// clamped loudness-matching gain (`match_gain_b_db`) for bias-free blind A/B evaluation.
pub fn build_ab_audition_window(
    a: &AudioBuffer,
    b: &AudioBuffer,
    start_sec: f32,
    end_sec: f32,
    pad_sec: f32,
) -> AbAuditionWindowBundle {
    let (win_start_a, win_end_a, fa_start, fa_end) =
        compute_window_frame_bounds(a, start_sec, end_sec, pad_sec);
    let (_, _, fb_start, fb_end) = compute_window_frame_bounds(b, start_sec, end_sec, pad_sec);
    let a_lufs = measure_window_lufs(a, fa_start, fa_end);
    let b_lufs = measure_window_lufs(b, fb_start, fb_end);
    let match_gain_b_db = compute_lufs_match_gain_db(a_lufs, b_lufs);

    AbAuditionWindowBundle {
        start_sec: win_start_a,
        end_sec: win_end_a,
        a_wav_b64: encode_wav_range_pcm16_b64(a, fa_start, fa_end),
        b_wav_b64: encode_wav_range_pcm16_b64(b, fb_start, fb_end),
        a_lufs,
        b_lufs,
        match_gain_b_db,
    }
}

/// Memory-bounded sequential A/B audition loader: decodes, slices, measures BS.1770-4 LUFS,
/// and drops track A before decoding track B so peak RAM stays bounded to one track at a time.
pub fn build_ab_audition_window_from_paths(
    a_path: &Path,
    b_path: &Path,
    start_sec: f32,
    end_sec: f32,
    pad_sec: f32,
) -> Result<AbAuditionWindowBundle, CoreError> {
    let (win_start, win_end, a_wav_b64, a_lufs) = {
        let a_buf = decode_audio_file(a_path)?;
        let (ws, we, fa_s, fa_e) = compute_window_frame_bounds(&a_buf, start_sec, end_sec, pad_sec);
        let lufs = measure_window_lufs(&a_buf, fa_s, fa_e);
        let b64 = encode_wav_range_pcm16_b64(&a_buf, fa_s, fa_e);
        (ws, we, b64, lufs)
    };
    let (b_wav_b64, b_lufs) = {
        let b_buf = decode_audio_file(b_path)?;
        let (_, _, fb_s, fb_e) = compute_window_frame_bounds(&b_buf, start_sec, end_sec, pad_sec);
        let lufs = measure_window_lufs(&b_buf, fb_s, fb_e);
        let b64 = encode_wav_range_pcm16_b64(&b_buf, fb_s, fb_e);
        (b64, lufs)
    };

    Ok(AbAuditionWindowBundle {
        start_sec: win_start,
        end_sec: win_end,
        a_wav_b64,
        b_wav_b64,
        a_lufs,
        b_lufs,
        match_gain_b_db: compute_lufs_match_gain_db(a_lufs, b_lufs),
    })
}

/// Build a synchronized `[start_sec, start_sec + window_sec]` (capped at 20 s) PCM16 Base64
/// audition bundle across Master, Converted Vocal, and Backing stems so Web Audio API can start
/// all available stems phase-locked on the same clock and crossfade solo gain instantaneously.
pub fn build_stem_audition_window(
    master: Option<&AudioBuffer>,
    vocal: Option<&AudioBuffer>,
    backing: Option<&AudioBuffer>,
    start_sec: f32,
    window_sec: f32,
    num_bins: usize,
) -> StemAuditionWindow {
    let total_duration_sec = [master, vocal, backing]
        .into_iter()
        .flatten()
        .map(|b| b.duration_seconds() as f32)
        .filter(|d| d.is_finite() && *d > 0.0)
        .fold(0.0_f32, f32::max);

    let win_len = if window_sec.is_finite() {
        window_sec.clamp(1.0, 20.0)
    } else {
        15.0
    };
    let s_clean = if start_sec.is_finite() {
        start_sec.clamp(0.0, (total_duration_sec - 0.1).max(0.0))
    } else {
        0.0
    };
    let e_clean = (s_clean + win_len).min(total_duration_sec);

    let slice_opt = |buf: Option<&AudioBuffer>| -> (Option<String>, Option<f32>) {
        let Some(b) = buf else {
            return (None, None);
        };
        let s = encode_wav_window_pcm16_b64(b, s_clean, e_clean, 0.0);
        if s.is_empty() {
            return (None, None);
        }
        let (_, _, f_start, f_end) = compute_window_frame_bounds(b, s_clean, e_clean, 0.0);
        let lufs = measure_window_lufs(b, f_start, f_end);
        (Some(s), Some(lufs))
    };

    let peaks_src = master.or(vocal).or(backing);
    let master_peaks = peaks_src.map(|b| build_waveform_peaks(b, num_bins.clamp(64, 512)));
    let (master_wav_b64, master_lufs) = slice_opt(master);
    let (vocal_wav_b64, vocal_lufs) = slice_opt(vocal);
    let (backing_wav_b64, backing_lufs) = slice_opt(backing);

    StemAuditionWindow {
        start_sec: s_clean,
        end_sec: e_clean,
        total_duration_sec,
        master_wav_b64,
        vocal_wav_b64,
        backing_wav_b64,
        master_peaks,
        master_lufs,
        vocal_lufs,
        backing_lufs,
    }
}

/// Memory-bounded sequential multi-stem audition loader: decodes, slices, and immediately drops
/// each full-length track one at a time, cutting peak RSS by ~67% compared to holding Master,
/// Vocal, and Backing decoded buffers simultaneously.
pub fn build_stem_audition_window_from_paths(
    master_path: Option<&Path>,
    vocal_path: Option<&Path>,
    backing_path: Option<&Path>,
    start_sec: f32,
    window_sec: f32,
    num_bins: usize,
) -> Result<StemAuditionWindow, CoreError> {
    let win_len = if window_sec.is_finite() {
        window_sec.clamp(1.0, 20.0)
    } else {
        15.0
    };
    let bins = num_bins.clamp(64, 512);
    let mut total_duration_sec = 0.0_f32;
    let mut s_clean: Option<f32> = None;
    let mut e_clean: Option<f32> = None;
    let mut master_peaks: Option<WaveformPeaks> = None;

    let mut process_stem = |path_opt: Option<&Path>| -> Result<(Option<String>, Option<f32>), CoreError> {
        let Some(p) = path_opt.filter(|p| p.is_file()) else {
            return Ok((None, None));
        };
        let buf = decode_audio_file(p)?;
        let dur = buf.duration_seconds() as f32;
        if dur.is_finite() && dur > total_duration_sec {
            total_duration_sec = dur;
        }
        let s = *s_clean.get_or_insert_with(|| {
            if start_sec.is_finite() {
                start_sec.clamp(0.0, (dur - 0.1).max(0.0))
            } else {
                0.0
            }
        });
        let e = *e_clean.get_or_insert_with(|| (s + win_len).min(dur.max(s)));
        if master_peaks.is_none() {
            master_peaks = Some(build_waveform_peaks(&buf, bins));
        }
        let b64 = encode_wav_window_pcm16_b64(&buf, s, e, 0.0);
        let lufs = if b64.is_empty() {
            None
        } else {
            let (_, _, f_start, f_end) = compute_window_frame_bounds(&buf, s, e, 0.0);
            Some(measure_window_lufs(&buf, f_start, f_end))
        };
        // `buf` drops immediately here before the next stem is decoded.
        Ok((if b64.is_empty() { None } else { Some(b64) }, lufs))
    };

    let (master_wav_b64, master_lufs) = process_stem(master_path)?;
    let (vocal_wav_b64, vocal_lufs) = process_stem(vocal_path)?;
    let (backing_wav_b64, backing_lufs) = process_stem(backing_path)?;

    Ok(StemAuditionWindow {
        start_sec: s_clean.unwrap_or(0.0),
        end_sec: e_clean.unwrap_or(0.0),
        total_duration_sec,
        master_wav_b64,
        vocal_wav_b64,
        backing_wav_b64,
        master_peaks,
        master_lufs,
        vocal_lufs,
        backing_lufs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveform_peaks_and_window_pcm16_slice_roundtrip() {
        let sr = 48_000_u32;
        let frames = sr as usize * 3;
        let ch: Vec<f32> = (0..frames)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();

        let peaks = build_waveform_peaks(&buf, 256);
        assert_eq!(peaks.num_bins, 256);
        assert_eq!(peaks.min_max.len(), 512);
        assert!((peaks.duration_seconds - 3.0).abs() < 0.01);
        assert!(peaks.min_max.iter().any(|&v| v > 0.4));

        let b64 = encode_wav_window_pcm16_b64(&buf, 1.0, 1.5, 0.25);
        // RIFF header in Base64 always begins with "UklGR"
        assert!(b64.starts_with("UklGR"));
        assert!(b64.len() > 1000);
    }

    #[test]
    fn waveform_window_slice_clamps_nan_and_caps_20s_duration() {
        let sr = 48_000_u32;
        let frames = sr as usize * 30;
        let ch = vec![0.1_f32; frames];
        let buf = AudioBuffer::from_planar(sr, vec![ch]).unwrap();

        let b64 = encode_wav_window_pcm16_b64(&buf, f32::NAN, f32::INFINITY, f32::NAN);
        assert!(b64.starts_with("UklGR"));
        // Max 20s mono 16-bit 48kHz = 1,920,044 bytes -> <= ~2.57 MB Base64
        assert!(b64.len() <= 2_600_000);
    }

    #[test]
    fn stem_audition_window_synchronizes_all_three_stems_and_clamps_bounds() {
        let sr = 48_000_u32;
        let frames = sr as usize * 25;
        let make_tone = |freq: f32| {
            let ch: Vec<f32> = (0..frames)
                .map(|i| 0.35 * (2.0 * std::f32::consts::PI * freq * (i as f32 / sr as f32)).sin())
                .collect();
            AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap()
        };
        let master = make_tone(440.0);
        let vocal = make_tone(330.0);
        let backing = make_tone(220.0);

        // Request 40s window -> must clamp strictly to 20s
        let win = build_stem_audition_window(
            Some(&master),
            Some(&vocal),
            Some(&backing),
            2.0,
            40.0,
            180,
        );
        assert!((win.total_duration_sec - 25.0).abs() < 0.01);
        assert!((win.start_sec - 2.0).abs() < 0.01);
        assert!((win.end_sec - 22.0).abs() < 0.01);
        assert!(win.master_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.backing_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 180);
    }

    #[test]
    fn stem_audition_window_handles_missing_stems_and_nan_inputs_cleanly() {
        let sr = 48_000_u32;
        let ch = vec![0.25_f32; sr as usize * 4];
        let vocal = AudioBuffer::from_planar(sr, vec![ch]).unwrap();

        let win = build_stem_audition_window(None, Some(&vocal), None, f32::NAN, -5.0, 16);
        assert!(win.start_sec.is_finite() && win.start_sec == 0.0);
        assert!((win.end_sec - 1.0).abs() < 0.01);
        assert!(win.master_wav_b64.is_none());
        assert!(win.backing_wav_b64.is_none());
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        // Falls back to vocal peaks and clamps num_bins floor to 64
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 64);
    }

    #[test]
    fn stem_audition_window_from_paths_decodes_sequentially_and_handles_missing() {
        let tmp = std::env::temp_dir().join(format!("veora_stem_seq_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let sr = 48_000_u32;
        let frames = sr as usize * 3;
        let ch: Vec<f32> = (0..frames)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
        let master_p = tmp.join("master.wav");
        let vocal_p = tmp.join("vocal.wav");
        let missing_p = tmp.join("missing_backing.wav");
        veora_dsp::export_wav(&buf, &master_p, veora_dsp::WavBitDepth::Int24, sr).unwrap();
        veora_dsp::export_wav(&buf, &vocal_p, veora_dsp::WavBitDepth::Int24, sr).unwrap();

        let win = build_stem_audition_window_from_paths(
            Some(&master_p),
            Some(&vocal_p),
            Some(&missing_p),
            0.5,
            2.0,
            128,
        )
        .unwrap();
        assert!((win.total_duration_sec - 3.0).abs() < 0.02);
        assert!((win.start_sec - 0.5).abs() < 0.01);
        assert!((win.end_sec - 2.5).abs() < 0.01);
        assert!(win.master_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.backing_wav_b64.is_none());
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 128);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pitch_overlay_tracks_a4_and_a5_octave_jump_accurately() {
        let sr = 48_000_u32;
        let frames = sr as usize * 2;
        let ch: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let freq = if t < 1.0 { 440.0 } else { 880.0 };
                0.35 * (2.0 * std::f32::consts::PI * freq * t).sin()
            })
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![ch]).unwrap();

        let overlay = build_waveform_pitch_overlay(&buf, 128, None);
        assert_eq!(overlay.num_bins, 128);
        assert_eq!(overlay.midi_bins.len(), 128);
        assert!(overlay.voiced_ratio > 0.75, "voiced_ratio={}", overlay.voiced_ratio);
        // Bin ~32 is around 0.5s (A4 = MIDI 69), bin ~96 is around 1.5s (A5 = MIDI 81)
        assert!(
            (overlay.midi_bins[32] - 69.0).abs() < 1.0,
            "expected ~69.0 MIDI at 0.5s, got {}",
            overlay.midi_bins[32]
        );
        assert!(
            (overlay.midi_bins[96] - 81.0).abs() < 1.0,
            "expected ~81.0 MIDI at 1.5s, got {}",
            overlay.midi_bins[96]
        );
        assert!(overlay.max_midi >= overlay.min_midi + 12.0);
        assert_eq!(overlay.backend, "dsp:yin-fft");
    }

    #[test]
    fn pitch_overlay_survives_nan_silence_and_tiny_buffer() {
        let buf = AudioBuffer::from_planar(48_000, vec![vec![f32::NAN, f32::INFINITY, 0.0, -0.0]]).unwrap();
        let overlay = build_waveform_pitch_overlay(&buf, 16, None);
        // num_bins clamped to >= 64
        assert_eq!(overlay.num_bins, 64);
        assert!(overlay.midi_bins.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(overlay.min_midi.is_finite() && overlay.max_midi.is_finite());
        assert!(overlay.max_midi >= overlay.min_midi + 12.0);
        assert_eq!(overlay.voiced_ratio, 0.0);
    }

    #[test]
    fn red_team_waveform_peaks_caps_bins_and_survives_single_inf_sample() {
        let mut ch = vec![0.4_f32; 512];
        ch[10] = f32::INFINITY;
        ch[11] = f32::NAN;
        ch[12] = -0.35;
        let buf = AudioBuffer::from_planar(48_000, vec![ch]).unwrap();

        let peaks = build_waveform_peaks(&buf, 999_999);
        assert_eq!(peaks.num_bins, 4096);
        assert_eq!(peaks.min_max.len(), 4096 * 2);
        assert!(peaks.min_max.iter().all(|v| v.is_finite()));

        let coarse = build_waveform_peaks(&buf, 32);
        assert_eq!(coarse.num_bins, 32);
        assert!(coarse.min_max[0] <= -0.34, "min={}", coarse.min_max[0]);
        assert!(coarse.min_max[1] >= 0.39, "max={}", coarse.min_max[1]);
    }

    #[test]
    fn ab_audition_window_computes_lufs_match_gain_accurately() {
        let sr = 48_000_u32;
        let frames = sr as usize * 2;
        let ch_a: Vec<f32> = (0..frames)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let ch_b: Vec<f32> = ch_a.iter().map(|&s| s * 0.5).collect(); // -6.02 dB quieter
        let buf_a = AudioBuffer::from_planar(sr, vec![ch_a.clone(), ch_a]).unwrap();
        let buf_b = AudioBuffer::from_planar(sr, vec![ch_b.clone(), ch_b]).unwrap();

        let bundle = build_ab_audition_window(&buf_a, &buf_b, 0.2, 1.5, 0.1);
        assert!(bundle.a_wav_b64.starts_with("UklGR"));
        assert!(bundle.b_wav_b64.starts_with("UklGR"));
        assert!(bundle.a_lufs > bundle.b_lufs + 5.5, "a={} b={}", bundle.a_lufs, bundle.b_lufs);
        assert!(
            (bundle.match_gain_b_db - 6.02).abs() < 0.35,
            "expected ~+6.02 dB match gain, got {}",
            bundle.match_gain_b_db
        );

        let stem = build_stem_audition_window(Some(&buf_a), Some(&buf_b), None, 0.0, 2.0, 64);
        assert!(stem.master_lufs.is_some());
        assert!(stem.vocal_lufs.is_some());
        assert!(stem.backing_lufs.is_none());
        assert!(stem.master_lufs.unwrap() > stem.vocal_lufs.unwrap() + 5.5);
    }

    #[test]
    fn red_team_lufs_match_gain_clamps_extremes_and_ignores_silence() {
        assert_eq!(compute_lufs_match_gain_db(-70.0, -14.0), 0.0);
        assert_eq!(compute_lufs_match_gain_db(-14.0, -70.0), 0.0);
        assert_eq!(compute_lufs_match_gain_db(f32::NAN, -14.0), 0.0);
        assert_eq!(compute_lufs_match_gain_db(-14.0, f32::INFINITY), 0.0);
        assert_eq!(compute_lufs_match_gain_db(-6.0, -40.0), 12.0);
        assert_eq!(compute_lufs_match_gain_db(-40.0, -6.0), -12.0);

        let silent = AudioBuffer::from_planar(48_000, vec![vec![0.0; 24_000]]).unwrap();
        let noisy = AudioBuffer::from_planar(48_000, vec![vec![f32::NAN; 24_000]]).unwrap();
        let bundle = build_ab_audition_window(&silent, &noisy, 0.0, 0.5, 0.0);
        assert_eq!(bundle.a_lufs, -70.0);
        assert_eq!(bundle.b_lufs, -70.0);
        assert_eq!(bundle.match_gain_b_db, 0.0);
    }

    #[test]
    fn red_team_ab_audition_window_handles_mismatched_sample_rates_and_empty_track() {
        let ch_44k: Vec<f32> = (0..44_100)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / 44_100.0)).sin())
            .collect();
        let ch_48k: Vec<f32> = (0..48_000)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / 48_000.0)).sin())
            .collect();
        let buf_a = AudioBuffer::from_planar(44_100, vec![ch_44k]).unwrap();
        let buf_b = AudioBuffer::from_planar(48_000, vec![ch_48k]).unwrap();
        let bundle = build_ab_audition_window(&buf_a, &buf_b, 0.1, 0.9, 0.05);
        assert!(bundle.a_lufs.is_finite() && bundle.b_lufs.is_finite());
        assert!((bundle.match_gain_b_db - 6.02).abs() < 0.45, "got {}", bundle.match_gain_b_db);

        let empty = AudioBuffer::from_planar(48_000, vec![Vec::new()]).unwrap();
        let empty_bundle = build_ab_audition_window(&buf_a, &empty, 0.0, 1.0, 0.0);
        assert!(empty_bundle.b_wav_b64.is_empty());
        assert_eq!(empty_bundle.b_lufs, -70.0);
        assert_eq!(empty_bundle.match_gain_b_db, 0.0);
    }
}
