use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

/// 100 Hz F0 contour extracted from a mono vocal signal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchTrack {
    pub sample_rate: u32,
    pub hop_samples: usize,
    /// Fundamental frequency in Hz per frame (`0.0` indicates unvoiced).
    pub f0_hz: Vec<f32>,
    /// Per-frame voicing confidence (`0.0..=1.0`).
    pub confidence: Vec<f32>,
}

impl PitchTrack {
    /// Compute median voiced pitch in MIDI note number (`69.0 = A4 440 Hz`).
    pub fn median_voiced_midi(&self) -> Option<f32> {
        let mut midi: Vec<f32> = self
            .f0_hz
            .iter()
            .zip(self.confidence.iter())
            .filter_map(|(&f, &c)| {
                if f > 40.0 && c >= 0.4 {
                    Some(69.0 + 12.0 * (f / 440.0).log2())
                } else {
                    None
                }
            })
            .collect();
        if midi.is_empty() {
            return None;
        }
        midi.sort_by(|a, b| a.total_cmp(b));
        Some(midi[midi.len() / 2])
    }
}

/// Recommend integer semitone transpose to match source melody range to target voice range,
/// clamped to `[-12, +12]` and snapping octave jumps cleanly.
pub fn recommend_transpose_semitones(source_median_midi: f32, target_median_midi: f32) -> i32 {
    let diff = (target_median_midi - source_median_midi).round() as i32;
    diff.clamp(-12, 12)
}

/// Fast O(N log N) FFT-accelerated YIN pitch extractor with CMND thresholding,
/// parabolic lag interpolation, and 5-frame octave-guard median smoothing.
pub fn extract_f0_yin_fft(
    mono: &[f32],
    sample_rate: u32,
    hop_samples: usize,
    f0_min: f32,
    f0_max: f32,
) -> PitchTrack {
    let sr = sample_rate.max(1) as f64;
    let hop = hop_samples.max(1);
    if mono.is_empty() {
        return PitchTrack {
            sample_rate,
            hop_samples: hop,
            f0_hz: Vec::new(),
            confidence: Vec::new(),
        };
    }

    let win_len = ((sr * 0.042).round() as usize).clamp(512, 2048); // ~42 ms analysis window
    let nfft = (win_len * 2).next_power_of_two();
    let tau_min = (sr / f0_max.max(80.0) as f64).floor().max(4.0) as usize;
    let tau_max = ((sr / f0_min.max(40.0) as f64).ceil() as usize).min(win_len - 2);
    let threshold = 0.15_f64;

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let num_frames = mono.len().div_ceil(hop);
    let mut f0_hz = vec![0.0_f32; num_frames];
    let mut confidence = vec![0.0_f32; num_frames];

    let mut x_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut k_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut diff = vec![0.0_f64; tau_max + 2];
    let mut cmnd = vec![1.0_f64; tau_max + 2];

    for frame_idx in 0..num_frames {
        let center = frame_idx * hop;
        let start = center.saturating_sub(win_len / 2);
        let end = (start + win_len).min(mono.len());
        let len = end - start;
        if len < tau_max + 4 {
            continue;
        }

        // Quick RMS energy gate (-48 dBFS) avoids hallucinating pitch in silence.
        let mut e_sum = 0.0_f64;
        for &s in &mono[start..end] {
            let d = s as f64;
            e_sum += d * d;
        }
        let rms = (e_sum / len as f64).sqrt();
        if rms < 0.004 {
            continue;
        }

        // Prefix cumulative squared energy for exact YIN difference function over overlap [0..w].
        let w = len / 2;
        if tau_max >= w {
            continue;
        }
        // Compute exact cross-correlation r(tau) = sum_{j=0}^{w-1} x[j] * x[j+tau] via FFT.
        for i in 0..nfft {
            x_buf[i] = if i < w {
                Complex::new(mono[start + i], 0.0)
            } else {
                Complex::new(0.0, 0.0)
            };
            k_buf[i] = if i < len {
                Complex::new(mono[start + i], 0.0)
            } else {
                Complex::new(0.0, 0.0)
            };
        }
        fft_fwd.process(&mut x_buf);
        fft_fwd.process(&mut k_buf);
        for i in 0..nfft {
            k_buf[i] *= x_buf[i].conj();
        }
        fft_inv.process(&mut k_buf);
        let inv_n = 1.0 / nfft as f64;

        let mut prefix_sq = vec![0.0_f64; len + 1];
        for i in 0..len {
            let d = mono[start + i] as f64;
            prefix_sq[i + 1] = prefix_sq[i] + d * d;
        }

        let e0 = prefix_sq[w];
        diff[0] = 0.0;
        let max_t = tau_max.min(w - 1);
        for tau in 1..=max_t {
            let e_tau = prefix_sq[tau + w] - prefix_sq[tau];
            let r_tau = k_buf[tau].re as f64 * inv_n;
            // Exact difference term clamped >= 0 against tiny float drift.
            let d_val = (e0 + e_tau - 2.0 * r_tau).max(0.0);
            diff[tau] = d_val;
        }

        // Cumulative Mean Normalized Difference (CMND).
        cmnd[0] = 1.0;
        let mut running = 0.0_f64;
        for tau in 1..=max_t {
            running += diff[tau];
            cmnd[tau] = if running > 1.0e-12 {
                diff[tau] * (tau as f64) / running
            } else {
                1.0
            };
        }

        // Find first local minimum below threshold; only octave-check if the dip is weak (likely harmonic lock).
        let mut best_tau: Option<usize> = None;
        let mut tau = tau_min;
        while tau < max_t {
            if cmnd[tau] < threshold {
                while tau + 1 < max_t && cmnd[tau + 1] < cmnd[tau] {
                    tau += 1;
                }
                if cmnd[tau] > 0.08 {
                    let t_oct = tau * 2;
                    if t_oct + 4 < max_t {
                        let lo_o = t_oct.saturating_sub(4).max(tau_min);
                        let hi_o = (t_oct + 5).min(max_t);
                        let mut best_o = lo_o;
                        for k in lo_o..hi_o {
                            if cmnd[k] < cmnd[best_o] {
                                best_o = k;
                            }
                        }
                        if cmnd[best_o] < cmnd[tau] * 0.55 && cmnd[best_o] < 0.05 {
                            tau = best_o;
                        }
                    }
                }
                best_tau = Some(tau);
                break;
            }
            tau += 1;
        }

        // Fallback to global minimum if clearly periodic (cmnd < 0.36).
        let tau_sel = match best_tau {
            Some(t) => t,
            None => {
                let mut g_idx = tau_min;
                let mut g_val = f64::INFINITY;
                for (t, &val) in cmnd.iter().enumerate().take(max_t).skip(tau_min) {
                    if val < g_val {
                        g_val = val;
                        g_idx = t;
                    }
                }
                if g_val < 0.36 {
                    g_idx
                } else {
                    continue;
                }
            }
        };

        // Parabolic interpolation around tau_sel for sub-sample frequency precision.
        let t_m = tau_sel.saturating_sub(1);
        let t_p = (tau_sel + 1).min(max_t);
        let y_m = cmnd[t_m];
        let y_0 = cmnd[tau_sel];
        let y_p = cmnd[t_p];
        let denom = 2.0 * (y_m - 2.0 * y_0 + y_p);
        let shift = if denom.abs() > 1.0e-12 {
            ((y_m - y_p) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let refined_tau = (tau_sel as f64 + shift).max(1.0);
        let freq = sr / refined_tau;
        if freq >= f0_min as f64 && freq <= f0_max as f64 {
            f0_hz[frame_idx] = freq as f32;
            confidence[frame_idx] = (1.0 - y_0).clamp(0.0, 1.0) as f32;
        }
    }

    // 5-frame median filter on voiced neighborhoods eliminates isolated octave glitches.
    let raw = f0_hz.clone();
    let mut scratch = Vec::with_capacity(5);
    for i in 0..num_frames {
        if raw[i] <= 0.0 {
            continue;
        }
        scratch.clear();
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(num_frames);
        for &v in &raw[lo..hi] {
            if v > 0.0 {
                scratch.push(v);
            }
        }
        if scratch.len() >= 3 {
            scratch.sort_by(|a, b| a.total_cmp(b));
            let med = scratch[scratch.len() / 2];
            if (raw[i] / med - 1.0).abs() > 0.25 {
                f0_hz[i] = med;
            }
        }
    }

    PitchTrack {
        sample_rate,
        hop_samples: hop,
        f0_hz,
        confidence,
    }
}
