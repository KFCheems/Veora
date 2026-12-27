use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::phrase::segment_vocal_phrases;
use crate::{AudioBuffer, EPSILON_F32};

/// Default maximum phrase timing correction (±40 ms safety window).
pub const PHRASE_MICRO_ALIGN_DEFAULT_MAX_SHIFT_MS: f32 = 40.0;

/// Hard safety cap for per-phrase timing shift (±40 ms prevents syllable collisions).
pub const PHRASE_MICRO_ALIGN_HARD_CAP_MS: f32 = 40.0;

/// Per-phrase timing estimation and applied shift telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhraseTimingShift {
    pub phrase_id: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub detected_lag_ms: f64,
    pub applied_shift_ms: f64,
    pub confidence: f32,
}

/// Verified report returned by [`micro_align_vocal_phrases_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhraseAlignmentReport {
    pub max_shift_ms: f32,
    pub total_phrases: usize,
    pub aligned_phrases: usize,
    pub mean_abs_shift_ms: f32,
    pub max_abs_shift_ms: f32,
    pub phrases: Vec<PhraseTimingShift>,
}

/// Sub-sample phase alignment result from GCC-PHAT.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignmentResult {
    /// Detected lag of `target` relative to `reference` in samples.
    /// Positive means `target` arrives later than `reference` and should be shifted earlier.
    pub lag_samples: f64,
    /// Detected lag in milliseconds.
    pub lag_ms: f64,
    /// Normalized peak correlation confidence (`0.0..=1.0`).
    pub confidence: f32,
}

/// Fixed-capacity ring delay line for plugin/vocoder delay compensation (PDC).
#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    write_pos: usize,
    delay_samples: usize,
}

impl DelayLine {
    pub fn new(max_delay_samples: usize, delay_samples: usize) -> Self {
        let cap = max_delay_samples.max(delay_samples).max(1) + 1;
        Self {
            buf: vec![0.0; cap],
            write_pos: 0,
            delay_samples: delay_samples.min(cap - 1),
        }
    }

    pub fn set_delay(&mut self, delay_samples: usize) {
        self.delay_samples = delay_samples.min(self.buf.len() - 1);
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    pub fn process(&mut self, sample: f32) -> f32 {
        let cap = self.buf.len();
        self.buf[self.write_pos] = sample;
        let read_pos = (self.write_pos + cap - self.delay_samples) % cap;
        let out = self.buf[read_pos];
        self.write_pos = (self.write_pos + 1) % cap;
        out
    }
}

/// Estimate sub-sample delay between `reference` and `target` using GCC-PHAT
/// (Generalized Cross-Correlation with Phase Transform) on active vocal windows.
pub fn align_sub_sample_gcc_phat(
    reference: &AudioBuffer,
    target: &AudioBuffer,
    max_lag_samples: usize,
) -> AlignmentResult {
    let ref_mono = reference.to_mono_vec();
    let tgt_mono = target.to_mono_vec();
    align_sub_sample_gcc_phat_slices(&ref_mono, &tgt_mono, reference.sample_rate, max_lag_samples)
}

/// Zero-copy mono-slice GCC-PHAT estimator reused by per-phrase micro-alignment
/// to avoid per-phrase `AudioBuffer` / `Vec<f32>` heap allocations.
fn align_sub_sample_gcc_phat_slices(
    ref_mono: &[f32],
    tgt_mono: &[f32],
    sample_rate: u32,
    max_lag_samples: usize,
) -> AlignmentResult {
    let common_len = ref_mono.len().min(tgt_mono.len());
    if common_len < 1024 || max_lag_samples == 0 {
        return AlignmentResult {
            lag_samples: 0.0,
            lag_ms: 0.0,
            confidence: 0.0,
        };
    }

    let nfft = 8192usize;
    let hop = 4096usize;
    let max_lag = max_lag_samples.min(nfft / 2 - 2);
    let sr = sample_rate.max(1) as f64;

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    // Precompute Hann window
    let window: Vec<f32> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (nfft - 1) as f32).cos())
        .collect();

    // Accumulate GCC-PHAT spectrum across active windows (RMS > -45 dBFS).
    let mut cross_acc = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut ref_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut tgt_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut windows_used = 0usize;

    let mut pos = 0usize;
    while pos < common_len && windows_used < 64 {
        let end = (pos + nfft).min(common_len);
        let len = end - pos;

        // Quick RMS energy gate so silence doesn't corrupt PHAT phase.
        let mut energy = 0.0_f32;
        for &s in &ref_mono[pos..end] {
            energy += s * s;
        }
        let rms = (energy / len.max(1) as f32).sqrt();
        if rms > 0.0056 {
            for i in 0..nfft {
                let w = window[i];
                if i < len {
                    ref_buf[i] = Complex::new(ref_mono[pos + i] * w, 0.0);
                    tgt_buf[i] = Complex::new(tgt_mono[pos + i] * w, 0.0);
                } else {
                    ref_buf[i] = Complex::new(0.0, 0.0);
                    tgt_buf[i] = Complex::new(0.0, 0.0);
                }
            }
            fft_fwd.process(&mut ref_buf);
            fft_fwd.process(&mut tgt_buf);

            for i in 0..nfft {
                // Target * conj(Ref): positive lag index means target is delayed relative to ref.
                let g = tgt_buf[i] * ref_buf[i].conj();
                let mag = g.norm();
                if mag > 1.0e-7 {
                    let norm_g = g / (mag + EPSILON_F32);
                    // Mild high-frequency weighting dampens extreme noise bins above 10 kHz.
                    let freq_bin = if i <= nfft / 2 { i } else { nfft - i };
                    let freq_hz = freq_bin as f64 * sr / nfft as f64;
                    let band_w = if (80.0..=8000.0).contains(&freq_hz) {
                        1.0
                    } else {
                        0.15
                    };
                    cross_acc[i] += norm_g * band_w;
                }
            }
            windows_used += 1;
        }
        if end == common_len {
            break;
        }
        pos += hop;
    }

    if windows_used == 0 {
        return AlignmentResult {
            lag_samples: 0.0,
            lag_ms: 0.0,
            confidence: 0.0,
        };
    }

    fft_inv.process(&mut cross_acc);
    let inv_scale = 1.0 / (nfft as f32 * windows_used as f32);

    let mut best_lag: isize = 0;
    let mut best_val = f32::NEG_INFINITY;
    let mut sum_abs = 0.0_f64;
    let mut count = 0usize;

    let read_corr = |lag: isize| -> f32 {
        let idx = ((lag % nfft as isize) + nfft as isize) as usize % nfft;
        cross_acc[idx].re * inv_scale
    };

    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let v = read_corr(lag);
        sum_abs += v.abs() as f64;
        count += 1;
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }

    // 3-point quadratic sub-sample refinement.
    let y_m = read_corr(best_lag - 1) as f64;
    let y_0 = read_corr(best_lag) as f64;
    let y_p = read_corr(best_lag + 1) as f64;
    let denom = y_m - 2.0 * y_0 + y_p;
    let frac = if denom.abs() > 1.0e-12 {
        (0.5 * (y_m - y_p) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let mean_abs = sum_abs / count.max(1) as f64;
    let snr = if mean_abs > 1.0e-9 {
        (best_val as f64 / mean_abs).max(0.0)
    } else {
        0.0
    };
    let confidence = ((snr - 2.0) / 14.0).clamp(0.0, 1.0) as f32;
    let lag_samples = best_lag as f64 + frac;

    AlignmentResult {
        lag_samples,
        lag_ms: lag_samples * 1000.0 / sr,
        confidence,
    }
}

/// Shift a planar `AudioBuffer` by `shift_samples` using exact integer offset +
/// 4-point cubic Hermite fractional interpolation, keeping output frame count identical.
///
/// If `target` lagged `reference` by `+lag_samples`, pass `-lag_samples` to shift it earlier.
pub fn apply_fractional_shift(buffer: &AudioBuffer, shift_samples: f64) -> AudioBuffer {
    let frames = buffer.num_frames();
    if frames == 0 || shift_samples.abs() < 1.0e-5 {
        return buffer.clone();
    }
    let ch_count = buffer.num_channels();
    let mut out_channels = vec![vec![0.0_f32; frames]; ch_count];

    for (ch, dst) in out_channels.iter_mut().enumerate().take(ch_count) {
        let src = &buffer.channels[ch];
        for (i, d) in dst.iter_mut().enumerate() {
            // To shift output earlier (shift_samples < 0), sample from future index (i - shift_samples).
            let src_pos = i as f64 - shift_samples;
            let idx = src_pos.floor() as isize;
            let t = (src_pos - idx as f64) as f32;

            let get = |k: isize| -> f32 {
                if k >= 0 && (k as usize) < frames {
                    src[k as usize]
                } else {
                    0.0
                }
            };

            let y0 = get(idx - 1);
            let y1 = get(idx);
            let y2 = get(idx + 1);
            let y3 = get(idx + 2);

            // Catmull-Rom / cubic Hermite interpolation
            let c0 = y1;
            let c1 = 0.5 * (y2 - y0);
            let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
            let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
            *d = ((c3 * t + c2) * t + c1) * t + c0;
        }
    }

    AudioBuffer {
        sample_rate: buffer.sample_rate,
        channels: out_channels,
    }
}

/// Estimate lag on a 1 kHz (1 ms grid) vocal amplitude/onset envelope using GCC-PHAT.
/// Singer- and pitch-invariant fallback when AI voice conversion changes harmonic phase.
fn estimate_envelope_lag_gcc_phat(
    ref_slice: &[f32],
    tgt_slice: &[f32],
    sample_rate: u32,
    max_lag_ms: f64,
) -> AlignmentResult {
    let common_len = ref_slice.len().min(tgt_slice.len());
    let sr = sample_rate.max(1) as f64;
    let env_hop = ((sr / 1000.0).round() as usize).max(1); // ~1 ms per envelope bin
    let env_sr = sr / env_hop as f64;
    let env_len = common_len / env_hop;
    let max_lag_bins = ((max_lag_ms * env_sr / 1000.0).ceil() as usize).max(1);

    if env_len < max_lag_bins * 4 || env_len < 64 {
        return AlignmentResult {
            lag_samples: 0.0,
            lag_ms: 0.0,
            confidence: 0.0,
        };
    }

    let build_onset_env = |src: &[f32]| -> Vec<f32> {
        let mut env = vec![0.0_f32; env_len];
        let mut prev_rms = 0.0_f32;
        for (idx, dst) in env.iter_mut().enumerate() {
            let start = idx * env_hop;
            let end = (start + env_hop).min(src.len());
            let mut sum_sq = 0.0_f32;
            for &s in &src[start..end] {
                if s.is_finite() {
                    sum_sq += s * s;
                }
            }
            let rms = (sum_sq / (end - start).max(1) as f32).sqrt();
            // Combine smoothed log-envelope + positive onset flux for sharp consonant lock.
            let log_env = (1.0 + 40.0 * rms).ln();
            let flux = (rms - prev_rms).max(0.0) * 12.0;
            prev_rms = rms;
            *dst = log_env + flux;
        }
        // Remove DC mean so correlation focuses strictly on timing contours.
        let mean = env.iter().sum::<f32>() / env.len() as f32;
        for v in &mut env {
            *v -= mean;
        }
        env
    };

    let ref_env = build_onset_env(ref_slice);
    let tgt_env = build_onset_env(tgt_slice);

    let ref_var: f64 = ref_env.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let tgt_var: f64 = tgt_env.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if ref_var < 1.0e-6 || tgt_var < 1.0e-6 {
        return AlignmentResult {
            lag_samples: 0.0,
            lag_ms: 0.0,
            confidence: 0.0,
        };
    }

    let nfft = (env_len * 2).next_power_of_two().clamp(256, 16_384);
    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let mut ref_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut tgt_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let copy_len = env_len.min(nfft / 2);
    for i in 0..copy_len {
        ref_buf[i] = Complex::new(ref_env[i], 0.0);
        tgt_buf[i] = Complex::new(tgt_env[i], 0.0);
    }

    fft_fwd.process(&mut ref_buf);
    fft_fwd.process(&mut tgt_buf);

    // Normalized cross-correlation (stable for smooth onset envelopes without high-freq noise blowup)
    let mut xcorr = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    for i in 0..nfft {
        xcorr[i] = tgt_buf[i] * ref_buf[i].conj();
    }
    fft_inv.process(&mut xcorr);

    let norm_denom = (ref_var * tgt_var).sqrt() * nfft as f64;
    let read_corr = |lag: isize| -> f64 {
        let idx = ((lag % nfft as isize) + nfft as isize) as usize % nfft;
        xcorr[idx].re as f64 / norm_denom
    };

    let bound = max_lag_bins.min(nfft / 2 - 2) as isize;
    let mut best_lag = 0isize;
    let mut best_val = f64::NEG_INFINITY;
    for lag in -bound..=bound {
        let v = read_corr(lag);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }

    let y_m = read_corr(best_lag - 1);
    let y_0 = read_corr(best_lag);
    let y_p = read_corr(best_lag + 1);
    let denom = y_m - 2.0 * y_0 + y_p;
    let frac = if denom.abs() > 1.0e-12 {
        (0.5 * (y_m - y_p) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let lag_bins = best_lag as f64 + frac;
    let lag_ms = lag_bins * 1000.0 / env_sr;
    let lag_samples = lag_ms * sr / 1000.0;
    let confidence = best_val.clamp(0.0, 1.0) as f32;

    AlignmentResult {
        lag_samples,
        lag_ms,
        confidence,
    }
}

/// Phrase-level vocal micro-alignment against `reference_vocal` using hybrid GCC-PHAT
/// (direct phase-coherent GCC-PHAT with singer-invariant 1 kHz onset-envelope fallback),
/// strictly clamped to `±40 ms` and applied with 35 ms Hann-ramped cubic Hermite interpolation
/// across breath-bounded phrase boundaries (zero clicks, single-channel scratch RAM).
pub fn micro_align_vocal_phrases_in_place(
    reference_vocal: &AudioBuffer,
    target_vocal: &mut AudioBuffer,
    max_shift_ms: f32,
) -> PhraseAlignmentReport {
    for ch in &mut target_vocal.channels {
        for s in ch.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
    }

    let clean_max_ms = if max_shift_ms.is_finite() {
        max_shift_ms.clamp(0.0, PHRASE_MICRO_ALIGN_HARD_CAP_MS)
    } else {
        0.0
    };

    let frames = target_vocal.num_frames();
    let channels = target_vocal.num_channels();
    let sr = target_vocal.sample_rate.max(1);

    if clean_max_ms < 0.35
        || frames < 1024
        || channels == 0
        || reference_vocal.num_channels() == 0
        || reference_vocal.num_frames() == 0
    {
        return PhraseAlignmentReport {
            max_shift_ms: clean_max_ms,
            total_phrases: 0,
            aligned_phrases: 0,
            mean_abs_shift_ms: 0.0,
            max_abs_shift_ms: 0.0,
            phrases: Vec::new(),
        };
    }

    // Guard direct callers passing mismatched sample rates (e.g. 44.1 kHz reference vs 48 kHz target).
    let resampled_ref: Option<AudioBuffer> = if reference_vocal.sample_rate.max(1) != sr {
        crate::resampler::resample_buffer(reference_vocal, sr).ok()
    } else {
        None
    };
    let effective_ref = resampled_ref.as_ref().unwrap_or(reference_vocal);
    let common_frames = frames.min(effective_ref.num_frames());
    if common_frames < 1024 {
        return PhraseAlignmentReport {
            max_shift_ms: clean_max_ms,
            total_phrases: 0,
            aligned_phrases: 0,
            mean_abs_shift_ms: 0.0,
            max_abs_shift_ms: 0.0,
            phrases: Vec::new(),
        };
    }

    let mut ref_mono = effective_ref.to_mono_vec();
    for s in &mut ref_mono {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    let tgt_mono = target_vocal.to_mono_vec();

    let phrases = segment_vocal_phrases(&ref_mono[..common_frames], &[], sr, 480);
    if phrases.is_empty() {
        return PhraseAlignmentReport {
            max_shift_ms: clean_max_ms,
            total_phrases: 0,
            aligned_phrases: 0,
            mean_abs_shift_ms: 0.0,
            max_abs_shift_ms: 0.0,
            phrases: Vec::new(),
        };
    }

    let max_lag_samples = ((clean_max_ms as f64) * sr as f64 / 1000.0).round() as usize;
    let mut phrase_shifts_samples = vec![0.0_f64; phrases.len()];
    let mut phrase_reports = Vec::with_capacity(phrases.len());
    let mut aligned_phrases = 0usize;
    let mut sum_abs_ms = 0.0_f64;
    let mut max_abs_ms = 0.0_f64;

    for (idx, p) in phrases.iter().enumerate() {
        let start = p.start_frame.min(common_frames);
        let end = p.end_frame.min(common_frames);
        if end.saturating_sub(start) < 1024 {
            phrase_reports.push(PhraseTimingShift {
                phrase_id: p.id,
                start_sec: p.start_sec,
                end_sec: p.end_sec,
                detected_lag_ms: 0.0,
                applied_shift_ms: 0.0,
                confidence: 0.0,
            });
            continue;
        }

        let mut est = align_sub_sample_gcc_phat_slices(
            &ref_mono[start..end],
            &tgt_mono[start..end],
            sr,
            max_lag_samples,
        );
        if est.confidence < 0.22 {
            let env_est = estimate_envelope_lag_gcc_phat(
                &ref_mono[start..end],
                &tgt_mono[start..end],
                sr,
                clean_max_ms as f64,
            );
            if env_est.confidence > est.confidence {
                est = env_est;
            }
        }

        let clamped_lag_ms = est
            .lag_ms
            .clamp(-(clean_max_ms as f64), clean_max_ms as f64);
        let applied_shift_ms = if est.confidence >= 0.18 && clamped_lag_ms.abs() >= 0.35 {
            aligned_phrases += 1;
            sum_abs_ms += clamped_lag_ms.abs();
            max_abs_ms = max_abs_ms.max(clamped_lag_ms.abs());
            -clamped_lag_ms
        } else {
            0.0
        };
        phrase_shifts_samples[idx] = applied_shift_ms * sr as f64 / 1000.0;

        phrase_reports.push(PhraseTimingShift {
            phrase_id: p.id,
            start_sec: p.start_sec,
            end_sec: p.end_sec,
            detected_lag_ms: est.lag_ms,
            applied_shift_ms,
            confidence: est.confidence,
        });
    }

    if aligned_phrases > 0 {
        let half_fade = ((sr as f64 * 0.0175).round() as usize).max(16); // 35 ms total Hann ramp across phrase boundaries
        let mut scratch = vec![0.0_f32; frames];

        for ch in target_vocal.channels.iter_mut().take(channels) {
            let src = ch.as_slice();
            let mut p_idx = 0usize;
            for (i, dst) in scratch.iter_mut().enumerate() {
                while p_idx + 1 < phrases.len() && i >= phrases[p_idx].end_frame {
                    p_idx += 1;
                }
                let mut shift = phrase_shifts_samples[p_idx];
                let phrase_len = phrases[p_idx]
                    .end_frame
                    .saturating_sub(phrases[p_idx].start_frame);
                let local_half_fade = half_fade.min(phrase_len / 2);
                // Smoothly Hann-blend shift across the 35 ms breath-valley boundary with neighbor phrase
                // (clamped to half the phrase length so left and right ramps never collide on short phrases).
                if p_idx > 0 && local_half_fade > 0 {
                    let b = phrases[p_idx].start_frame;
                    if i < b.saturating_add(local_half_fade) {
                        let dist = i.saturating_sub(b);
                        let alpha = 0.5 + 0.5 * (dist as f64 / local_half_fade as f64);
                        let w = 0.5 - 0.5 * (std::f64::consts::PI * alpha).cos();
                        shift = phrase_shifts_samples[p_idx - 1] * (1.0 - w) + shift * w;
                    }
                }
                if p_idx + 1 < phrases.len() && local_half_fade > 0 {
                    let b = phrases[p_idx].end_frame;
                    if i + local_half_fade > b {
                        let dist = b.saturating_sub(i);
                        let alpha = 0.5 - 0.5 * (dist as f64 / local_half_fade as f64);
                        let w = 0.5 - 0.5 * (std::f64::consts::PI * alpha).cos();
                        shift = shift * (1.0 - w) + phrase_shifts_samples[p_idx + 1] * w;
                    }
                }

                let src_pos = i as f64 - shift;
                let base = src_pos.floor() as isize;
                let t = (src_pos - base as f64) as f32;
                let get = |k: isize| -> f32 {
                    if k >= 0 && (k as usize) < frames {
                        src[k as usize]
                    } else {
                        0.0
                    }
                };
                let y0 = get(base - 1);
                let y1 = get(base);
                let y2 = get(base + 1);
                let y3 = get(base + 2);
                let c0 = y1;
                let c1 = 0.5 * (y2 - y0);
                let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
                let val = ((c3 * t + c2) * t + c1) * t + c0;
                *dst = if val.is_finite() { val } else { 0.0 };
            }
            ch.copy_from_slice(&scratch);
        }
    }

    PhraseAlignmentReport {
        max_shift_ms: clean_max_ms,
        total_phrases: phrases.len(),
        aligned_phrases,
        mean_abs_shift_ms: if aligned_phrases > 0 {
            (sum_abs_ms / aligned_phrases as f64) as f32
        } else {
            0.0
        },
        max_abs_shift_ms: max_abs_ms as f32,
        phrases: phrase_reports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pulsed_vocal(sr: u32, secs: f32, f0_hz: f32, pulse_rate_hz: f32) -> AudioBuffer {
        let frames = (sr as f32 * secs) as usize;
        let mut ch = vec![0.0_f32; frames];
        for (i, sample) in ch.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            // Create distinct syllable bursts separated by breath valleys
            let env = ((2.0 * std::f32::consts::PI * pulse_rate_hz * t).sin()).max(0.0).powf(2.0);
            let carrier = 0.55 * (2.0 * std::f32::consts::PI * f0_hz * t).sin()
                + 0.30 * (2.0 * std::f32::consts::PI * (f0_hz * 2.0) * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * (f0_hz * 3.0) * t).sin();
            *sample = 0.35 * env * carrier;
        }
        AudioBuffer {
            sample_rate: sr,
            channels: vec![ch.clone(), ch],
        }
    }

    #[test]
    fn phrase_micro_alignment_recovers_drag_and_clamps_to_40ms() {
        let sr = 48_000u32;
        let reference = make_pulsed_vocal(sr, 2.2, 261.63, 2.5);
        // Simulate +18 ms drag on the converted vocal
        let drag_samples = 0.018 * sr as f64;
        let mut target = apply_fractional_shift(&reference, drag_samples);

        let before = align_sub_sample_gcc_phat(&reference, &target, (0.045 * sr as f64) as usize);
        assert!(
            (before.lag_ms - 18.0).abs() < 1.5,
            "expected ~18 ms initial lag, got {:.2} ms",
            before.lag_ms
        );

        let report = micro_align_vocal_phrases_in_place(&reference, &mut target, 40.0);
        assert!(report.aligned_phrases >= 1, "expected alignment: {:?}", report);
        assert!(report.max_abs_shift_ms <= PHRASE_MICRO_ALIGN_HARD_CAP_MS + 1e-4);

        let after = align_sub_sample_gcc_phat(&reference, &target, (0.045 * sr as f64) as usize);
        assert!(
            after.lag_ms.abs() < 1.5,
            "expected residual lag < 1.5 ms after alignment, got {:.2} ms",
            after.lag_ms
        );
        assert!(target.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
    }

    #[test]
    fn red_team_phrase_micro_alignment_handles_cross_timbre_envelope_and_nan_safely() {
        let sr = 48_000u32;
        // Reference sings at 220 Hz, converted target sings an octave higher (440 Hz) + 22 ms late
        let reference = make_pulsed_vocal(sr, 2.2, 220.0, 2.0);
        let raw_target = make_pulsed_vocal(sr, 2.2, 440.0, 2.0);
        let mut target = apply_fractional_shift(&raw_target, 0.022 * sr as f64);
        target.channels[0][100] = f32::NAN;
        target.channels[1][200] = f32::INFINITY;

        // Pass oversized max_shift_ms (999.0) -> must clamp safely to 40.0 ms
        let report = micro_align_vocal_phrases_in_place(&reference, &mut target, 999.0);
        assert_eq!(report.max_shift_ms, PHRASE_MICRO_ALIGN_HARD_CAP_MS);
        assert!(report.aligned_phrases >= 1, "expected envelope fallback alignment: {:?}", report);
        assert!(report.max_abs_shift_ms <= PHRASE_MICRO_ALIGN_HARD_CAP_MS + 1e-4);
        assert!(target.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));

        // Pass NaN max_shift_ms -> safe no-op report
        let rep_nan = micro_align_vocal_phrases_in_place(&reference, &mut target, f32::NAN);
        assert_eq!(rep_nan.aligned_phrases, 0);
        assert_eq!(rep_nan.max_shift_ms, 0.0);
    }

    #[test]
    fn red_team_phrase_micro_alignment_handles_mismatched_sample_rates_and_short_phrases() {
        // 44.1 kHz reference vs 48 kHz target delayed by +15 ms
        let reference_44k = make_pulsed_vocal(44_100, 2.2, 261.63, 2.5);
        let reference_48k = crate::resampler::resample_buffer(&reference_44k, 48_000).unwrap();
        let mut target_48k = apply_fractional_shift(&reference_48k, 0.015 * 48_000.0);

        let report = micro_align_vocal_phrases_in_place(&reference_44k, &mut target_48k, 40.0);
        assert!(
            report.aligned_phrases >= 1,
            "expected mismatched-SR alignment to succeed: {:?}",
            report
        );
        let after = align_sub_sample_gcc_phat(&reference_48k, &target_48k, (0.045 * 48_000.0) as usize);
        assert!(
            after.lag_ms.abs() < 2.0,
            "expected residual lag < 2.0 ms after mismatched-SR alignment, got {:.2} ms",
            after.lag_ms
        );
        assert!(target_48k.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
    }
}
