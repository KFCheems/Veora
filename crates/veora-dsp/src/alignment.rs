use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::{AudioBuffer, EPSILON_F32};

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
    let sr = reference.sample_rate.max(1) as f64;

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
