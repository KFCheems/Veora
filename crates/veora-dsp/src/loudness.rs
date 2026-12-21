use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::{AudioBuffer, DspError};

/// Complete ITU-R BS.1770-4 / EBU R128 loudness report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoudnessReport {
    pub integrated_lufs: f32,
    pub loudness_range_lu: f32,
    pub max_momentary_lufs: f32,
    pub max_short_term_lufs: f32,
    pub sample_peak_dbfs: f32,
}

#[derive(Debug, Clone)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadF64 {
    /// Stage 1 BS.1770-4 K-weighting high-shelf pre-filter for arbitrary sample rate.
    fn bs1770_stage1_shelf(sample_rate: f64) -> Self {
        let f0 = 1681.974450955533_f64;
        let g_db = 3.999843853973347_f64;
        let q = 0.7071752369554196_f64;

        let k = (PI * f0 / sample_rate).tan();
        let vh = 10.0_f64.powf(g_db / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        let b0 = (vh + vb * k / q + k * k) / a0;
        let b1 = 2.0 * (k * k - vh) / a0;
        let b2 = (vh - vb * k / q + k * k) / a0;
        let a1 = 2.0 * (k * k - 1.0) / a0;
        let a2 = (1.0 - k / q + k * k) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Stage 2 BS.1770-4 RLB high-pass filter for arbitrary sample rate.
    fn bs1770_stage2_hp(sample_rate: f64) -> Self {
        let f0 = 38.13547087602444_f64;
        let q = 0.5003270373238773_f64;
        let k = (PI * f0 / sample_rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let b0 = 1.0 / a0;
        let b1 = -2.0 / a0;
        let b2 = 1.0 / a0;
        let a1 = 2.0 * (k * k - 1.0) / a0;
        let a2 = (1.0 - k / q + k * k) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

#[inline]
fn mean_square_to_lufs(mean_sq: f64) -> f64 {
    if mean_sq <= 1.0e-15 {
        -120.0
    } else {
        -0.691 + 10.0 * mean_sq.log10()
    }
}

/// Measure ITU-R BS.1770-4 / EBU R128 loudness metrics on an entire `AudioBuffer`.
pub fn measure_loudness(buffer: &AudioBuffer) -> Result<LoudnessReport, DspError> {
    if buffer.sample_rate == 0 {
        return Err(DspError::InvalidSampleRate(0));
    }
    let ch_count = buffer.num_channels();
    let frames = buffer.num_frames();
    if ch_count == 0 || frames == 0 {
        return Ok(LoudnessReport {
            integrated_lufs: -120.0,
            loudness_range_lu: 0.0,
            max_momentary_lufs: -120.0,
            max_short_term_lufs: -120.0,
            sample_peak_dbfs: -120.0,
        });
    }

    let sr = buffer.sample_rate as f64;
    let step_samples = ((sr * 0.1).round() as usize).max(1); // 100 ms hop

    // Filter each channel through K-weighting stages and sum weighted squared energy per 100 ms bin.
    let mut hop_energies: Vec<f64> = Vec::with_capacity(frames / step_samples + 2);
    let mut ch_filters: Vec<(BiquadF64, BiquadF64)> = (0..ch_count)
        .map(|_| {
            (
                BiquadF64::bs1770_stage1_shelf(sr),
                BiquadF64::bs1770_stage2_hp(sr),
            )
        })
        .collect();

    let mut frame = 0usize;
    let mut total_weighted_sq = 0.0_f64;
    let mut bin_sum = 0.0_f64;
    let mut bin_count = 0usize;

    while frame < frames {
        let mut frame_energy = 0.0_f64;
        for (ch_idx, (s1, s2)) in ch_filters.iter_mut().enumerate() {
            let x = buffer.channels[ch_idx][frame] as f64;
            let w = match (ch_count, ch_idx) {
                (6, 3) => 0.0,          // LFE excluded per BS.1770-4
                (6, 4) | (6, 5) => 1.41, // Surrounds +1.5 dB
                _ => 1.0,
            };
            let y = s2.process(s1.process(x));
            frame_energy += w * y * y;
        }
        total_weighted_sq += frame_energy;
        bin_sum += frame_energy;
        bin_count += 1;
        if bin_count == step_samples {
            hop_energies.push(bin_sum / step_samples as f64);
            bin_sum = 0.0;
            bin_count = 0;
        }
        frame += 1;
    }

    // Handle audio shorter than 400 ms cleanly.
    if hop_energies.len() < 4 {
        let mean_sq = total_weighted_sq / frames as f64;
        let lufs = mean_square_to_lufs(mean_sq) as f32;
        return Ok(LoudnessReport {
            integrated_lufs: lufs,
            loudness_range_lu: 0.0,
            max_momentary_lufs: lufs,
            max_short_term_lufs: lufs,
            sample_peak_dbfs: buffer.peak_dbfs(),
        });
    }

    // 400 ms Momentary blocks (4 x 100 ms hops, 75% overlap).
    let mut momentary_ms = Vec::with_capacity(hop_energies.len() - 3);
    let mut max_momentary_ms = 0.0_f64;
    for win in hop_energies.windows(4) {
        let ms = 0.25 * (win[0] + win[1] + win[2] + win[3]);
        if ms > max_momentary_ms {
            max_momentary_ms = ms;
        }
        momentary_ms.push(ms);
    }

    // Absolute gate: -70 LUFS.
    let abs_thresh_ms = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let mut abs_sum = 0.0_f64;
    let mut abs_cnt = 0usize;
    for &ms in &momentary_ms {
        if ms > abs_thresh_ms {
            abs_sum += ms;
            abs_cnt += 1;
        }
    }

    let integrated_lufs = if abs_cnt == 0 {
        -120.0
    } else {
        let l_abs = mean_square_to_lufs(abs_sum / abs_cnt as f64);
        let rel_thresh_db = l_abs - 10.0;
        let rel_thresh_ms = 10.0_f64.powf((rel_thresh_db + 0.691) / 10.0);

        let mut rel_sum = 0.0_f64;
        let mut rel_cnt = 0usize;
        for &ms in &momentary_ms {
            if ms > abs_thresh_ms && ms > rel_thresh_ms {
                rel_sum += ms;
                rel_cnt += 1;
            }
        }
        if rel_cnt == 0 {
            l_abs as f32
        } else {
            mean_square_to_lufs(rel_sum / rel_cnt as f64) as f32
        }
    };

    // 3.0 s Short-Term blocks (30 x 100 ms hops) for max short-term and EBU R128 LRA.
    let mut max_short_term_ms = max_momentary_ms;
    let mut short_term_lufs: Vec<f64> = Vec::new();
    if hop_energies.len() >= 30 {
        for win in hop_energies.windows(30) {
            let ms = win.iter().sum::<f64>() / 30.0;
            if ms > max_short_term_ms {
                max_short_term_ms = ms;
            }
            if ms > abs_thresh_ms {
                short_term_lufs.push(mean_square_to_lufs(ms));
            }
        }
    }

    let loudness_range_lu = if short_term_lufs.len() >= 2 {
        let lin_avg = short_term_lufs
            .iter()
            .map(|&l| 10.0_f64.powf((l + 0.691) / 10.0))
            .sum::<f64>()
            / short_term_lufs.len() as f64;
        let rel_lra_gate = mean_square_to_lufs(lin_avg) - 20.0;
        let mut gated: Vec<f64> = short_term_lufs
            .into_iter()
            .filter(|&l| l >= rel_lra_gate)
            .collect();
        if gated.len() >= 2 {
            gated.sort_by(|a, b| a.total_cmp(b));
            let p10 = gated[((gated.len() - 1) as f64 * 0.10).round() as usize];
            let p95 = gated[((gated.len() - 1) as f64 * 0.95).round() as usize];
            (p95 - p10).max(0.0) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };

    Ok(LoudnessReport {
        integrated_lufs,
        loudness_range_lu,
        max_momentary_lufs: mean_square_to_lufs(max_momentary_ms) as f32,
        max_short_term_lufs: mean_square_to_lufs(max_short_term_ms) as f32,
        sample_peak_dbfs: buffer.peak_dbfs(),
    })
}

/// Zero-allocation real-time EBU R128 loudness tracker for stereo playback telemetry.
pub struct RealtimeLoudnessTracker {
    s1_l: BiquadF64,
    s2_l: BiquadF64,
    s1_r: BiquadF64,
    s2_r: BiquadF64,
    hop_samples: usize,
    cur_bin_sum: f64,
    cur_bin_count: usize,
    /// Circular buffer of the last 30 x 100 ms energy hops (3.0 s).
    hops: [f64; 30],
    hop_pos: usize,
    hops_filled: usize,
    /// Running integrated estimator using fixed log-power histogram (1000 bins from -70 to +30 LUFS).
    hist_counts: [u64; 1000],
    hist_energy: [f64; 1000],
    momentary_lufs: f32,
    short_term_lufs: f32,
    integrated_lufs: f32,
}

impl RealtimeLoudnessTracker {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f64;
        Self {
            s1_l: BiquadF64::bs1770_stage1_shelf(sr),
            s2_l: BiquadF64::bs1770_stage2_hp(sr),
            s1_r: BiquadF64::bs1770_stage1_shelf(sr),
            s2_r: BiquadF64::bs1770_stage2_hp(sr),
            hop_samples: ((sr * 0.1).round() as usize).max(1),
            cur_bin_sum: 0.0,
            cur_bin_count: 0,
            hops: [0.0; 30],
            hop_pos: 0,
            hops_filled: 0,
            hist_counts: [0; 1000],
            hist_energy: [0.0; 1000],
            momentary_lufs: -120.0,
            short_term_lufs: -120.0,
            integrated_lufs: -120.0,
        }
    }

    pub fn reset(&mut self) {
        self.s1_l.reset();
        self.s2_l.reset();
        self.s1_r.reset();
        self.s2_r.reset();
        self.cur_bin_sum = 0.0;
        self.cur_bin_count = 0;
        self.hops = [0.0; 30];
        self.hop_pos = 0;
        self.hops_filled = 0;
        self.hist_counts = [0; 1000];
        self.hist_energy = [0.0; 1000];
        self.momentary_lufs = -120.0;
        self.short_term_lufs = -120.0;
        self.integrated_lufs = -120.0;
    }

    #[inline]
    pub fn process_stereo_sample(&mut self, left: f32, right: f32) {
        let yl = self.s2_l.process(self.s1_l.process(left as f64));
        let yr = self.s2_r.process(self.s1_r.process(right as f64));
        self.cur_bin_sum += yl * yl + yr * yr;
        self.cur_bin_count += 1;

        if self.cur_bin_count >= self.hop_samples {
            let bin_ms = self.cur_bin_sum / self.hop_samples as f64;
            self.cur_bin_sum = 0.0;
            self.cur_bin_count = 0;

            self.hops[self.hop_pos] = bin_ms;
            self.hop_pos = (self.hop_pos + 1) % 30;
            if self.hops_filled < 30 {
                self.hops_filled += 1;
            }

            if self.hops_filled >= 4 {
                let mut m_sum = 0.0;
                for i in 0..4 {
                    let idx = (self.hop_pos + 30 - 1 - i) % 30;
                    m_sum += self.hops[idx];
                }
                let m_ms = m_sum * 0.25;
                let m_lufs = mean_square_to_lufs(m_ms);
                self.momentary_lufs = m_lufs as f32;

                if m_lufs > -70.0 {
                    let b = (((m_lufs + 70.0) * 10.0) as isize).clamp(0, 999) as usize;
                    self.hist_counts[b] += 1;
                    self.hist_energy[b] += m_ms;
                    self.update_integrated();
                }
            }

            if self.hops_filled >= 4 {
                let count = self.hops_filled.min(30);
                let mut s_sum = 0.0;
                for i in 0..count {
                    let idx = (self.hop_pos + 30 - 1 - i) % 30;
                    s_sum += self.hops[idx];
                }
                self.short_term_lufs = mean_square_to_lufs(s_sum / count as f64) as f32;
            }
        }
    }

    fn update_integrated(&mut self) {
        let mut abs_sum = 0.0_f64;
        let mut abs_cnt = 0u64;
        for b in 0..1000 {
            if self.hist_counts[b] > 0 {
                abs_sum += self.hist_energy[b];
                abs_cnt += self.hist_counts[b];
            }
        }
        if abs_cnt == 0 {
            return;
        }
        let l_abs = mean_square_to_lufs(abs_sum / abs_cnt as f64);
        let rel_gate_bin = (((l_abs - 10.0 + 70.0) * 10.0).ceil() as isize).clamp(0, 999) as usize;
        let mut rel_sum = 0.0_f64;
        let mut rel_cnt = 0u64;
        for b in rel_gate_bin..1000 {
            if self.hist_counts[b] > 0 {
                rel_sum += self.hist_energy[b];
                rel_cnt += self.hist_counts[b];
            }
        }
        if rel_cnt > 0 {
            self.integrated_lufs = mean_square_to_lufs(rel_sum / rel_cnt as f64) as f32;
        }
    }

    #[inline]
    pub fn momentary_lufs(&self) -> f32 {
        self.momentary_lufs
    }

    #[inline]
    pub fn short_term_lufs(&self) -> f32 {
        self.short_term_lufs
    }

    #[inline]
    pub fn integrated_lufs(&self) -> f32 {
        self.integrated_lufs
    }
}
