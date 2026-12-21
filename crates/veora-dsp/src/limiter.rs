use std::collections::VecDeque;

use crate::resampler::{bessel_i0, sinc};
use crate::{db_to_linear, linear_to_db, AudioBuffer};

const OVERSAMPLE_FACTOR: usize = 4;
const TAPS_PER_PHASE: usize = 12;

/// 4x oversampled polyphase Kaiser-Sinc FIR interpolator for ITU-R BS.1770-4 True Peak detection.
#[derive(Debug, Clone)]
pub struct TruePeakDetector4x {
    phases: [[f64; TAPS_PER_PHASE]; OVERSAMPLE_FACTOR],
    hist_l: [f64; TAPS_PER_PHASE],
    hist_r: [f64; TAPS_PER_PHASE],
    pos: usize,
}

impl Default for TruePeakDetector4x {
    fn default() -> Self {
        Self::new()
    }
}

impl TruePeakDetector4x {
    pub fn new() -> Self {
        let beta = 6.5_f64;
        let inv_i0 = 1.0 / bessel_i0(beta);
        let half = (TAPS_PER_PHASE / 2) as f64;
        let mut phases = [[0.0_f64; TAPS_PER_PHASE]; OVERSAMPLE_FACTOR];

        for (p, phase_taps) in phases.iter_mut().enumerate() {
            let frac = p as f64 / OVERSAMPLE_FACTOR as f64;
            let mut sum = 0.0_f64;
            for (t, tap) in phase_taps.iter_mut().enumerate() {
                let x = (t as f64 - (half - 1.0)) - frac;
                let w_pos = x / half;
                let w = if w_pos.abs() >= 1.0 {
                    0.0
                } else {
                    bessel_i0(beta * (1.0 - w_pos * w_pos).max(0.0).sqrt()) * inv_i0
                };
                let h = sinc(x) * w;
                *tap = h;
                sum += h;
            }
            if sum.abs() > 1.0e-12 {
                let inv = 1.0 / sum;
                for tap in phase_taps.iter_mut() {
                    *tap *= inv;
                }
            }
        }

        Self {
            phases,
            hist_l: [0.0; TAPS_PER_PHASE],
            hist_r: [0.0; TAPS_PER_PHASE],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hist_l = [0.0; TAPS_PER_PHASE];
        self.hist_r = [0.0; TAPS_PER_PHASE];
        self.pos = 0;
    }

    /// Push one stereo sample and return the maximum 4x-interpolated true peak magnitude.
    #[inline]
    pub fn push_stereo(&mut self, left: f32, right: f32) -> f32 {
        self.hist_l[self.pos] = left as f64;
        self.hist_r[self.pos] = right as f64;

        let mut max_peak = (left.abs()).max(right.abs()) as f64;
        // Phase 0 aligns to sample at center; evaluate all 4 sub-sample phases.
        for phase in &self.phases {
            let mut acc_l = 0.0_f64;
            let mut acc_r = 0.0_f64;
            let mut idx = (self.pos + 1) % TAPS_PER_PHASE;
            for &tap in phase.iter().rev() {
                acc_l += self.hist_l[idx] * tap;
                acc_r += self.hist_r[idx] * tap;
                idx = (idx + 1) % TAPS_PER_PHASE;
            }
            let p = acc_l.abs().max(acc_r.abs());
            if p > max_peak {
                max_peak = p;
            }
        }

        self.pos = (self.pos + 1) % TAPS_PER_PHASE;
        max_peak as f32
    }
}

/// Measure 4x oversampled True Peak in dBTP over an entire buffer (including tail flush).
pub fn measure_true_peak_dbtp(buffer: &AudioBuffer) -> f32 {
    let frames = buffer.num_frames();
    let ch = buffer.num_channels();
    if frames == 0 || ch == 0 {
        return -120.0;
    }
    let mut det = TruePeakDetector4x::new();
    let mut max_peak = 0.0_f32;
    let left = &buffer.channels[0];
    let right = if ch > 1 { &buffer.channels[1] } else { left };

    for i in 0..frames {
        let p = det.push_stereo(left[i], right[i]);
        if p > max_peak {
            max_peak = p;
        }
    }
    for _ in 0..TAPS_PER_PHASE {
        let p = det.push_stereo(0.0, 0.0);
        if p > max_peak {
            max_peak = p;
        }
    }
    linear_to_db(max_peak)
}

const DET_DELAY: usize = TAPS_PER_PHASE / 2;

/// Zero-allocation brickwall True Peak limiter with 4x oversampled ISP detection,
/// 5 ms lookahead monotonic-deque sliding-window peak solver, and program-dependent release.
pub struct TruePeakLimiter {
    lookahead_samples: usize,
    ceiling_lin: f32,
    detector: TruePeakDetector4x,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_pos: usize,
    delay_tp: Vec<f32>,
    delay_tp_pos: usize,
    /// Monotonic decreasing deque of `(sample_index, required_gain_reduction_peak)`.
    mono_q: VecDeque<(u64, f32)>,
    sample_counter: u64,
    smooth_gain: f32,
    env_energy: f32,
    attack_coeff: f32,
    release_fast_coeff: f32,
    release_slow_coeff: f32,
    current_gr_db: f32,
    recent_true_peak: f32,
}

impl TruePeakLimiter {
    pub fn new(sample_rate: u32, ceiling_dbtp: f32) -> Self {
        let sr = sample_rate.max(1) as f32;
        let lookahead_samples = ((sr * 0.005).round() as usize).max(16); // 5 ms (240 samples @ 48 kHz)
        let attack_coeff = (-7.5 / lookahead_samples as f32).exp();
        let release_fast_coeff = (-1.0 / (sr * 0.045)).exp();
        let release_slow_coeff = (-1.0 / (sr * 0.180)).exp();

        Self {
            lookahead_samples,
            // 0.25 dB mastering headroom guards inter-sample overshoot across external BS.1770 oversamplers.
            ceiling_lin: db_to_linear(ceiling_dbtp - 0.25),
            detector: TruePeakDetector4x::new(),
            delay_l: vec![0.0; lookahead_samples + DET_DELAY],
            delay_r: vec![0.0; lookahead_samples + DET_DELAY],
            delay_pos: 0,
            delay_tp: vec![0.0; lookahead_samples],
            delay_tp_pos: 0,
            mono_q: VecDeque::with_capacity(lookahead_samples + 16),
            sample_counter: 0,
            smooth_gain: 1.0,
            env_energy: 0.0,
            attack_coeff,
            release_fast_coeff,
            release_slow_coeff,
            current_gr_db: 0.0,
            recent_true_peak: 0.0,
        }
    }

    pub fn set_ceiling_dbtp(&mut self, ceiling_dbtp: f32) {
        self.ceiling_lin = db_to_linear(ceiling_dbtp - 0.25);
    }

    pub fn latency_samples(&self) -> usize {
        self.delay_l.len()
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.current_gr_db
    }

    pub fn recent_true_peak_dbtp(&self) -> f32 {
        linear_to_db(self.recent_true_peak)
    }

    pub fn reset_peak_hold(&mut self) {
        self.recent_true_peak = 0.0;
    }

    pub fn reset(&mut self) {
        self.detector.reset();
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_pos = 0;
        self.delay_tp.fill(0.0);
        self.delay_tp_pos = 0;
        self.mono_q.clear();
        self.sample_counter = 0;
        self.smooth_gain = 1.0;
        self.env_energy = 0.0;
        self.current_gr_db = 0.0;
        self.recent_true_peak = 0.0;
    }

    /// Process one stereo sample in-place with zero allocations.
    #[inline]
    pub fn process_stereo(&mut self, left: &mut f32, right: &mut f32) {
        let in_l = *left;
        let in_r = *right;

        // 1. Measure 4x oversampled peak of the incoming sample (FIR group delay = DET_DELAY).
        let tp = self.detector.push_stereo(in_l, in_r).max(in_l.abs().max(in_r.abs()));

        // 2. Push into monotonic decreasing queue over the lookahead + FIR window (O(1) amortized).
        let idx = self.sample_counter;
        self.sample_counter += 1;
        while let Some(&(_, val)) = self.mono_q.back() {
            if val <= tp {
                self.mono_q.pop_back();
            } else {
                break;
            }
        }
        self.mono_q.push_back((idx, tp));

        let min_valid_idx = idx.saturating_sub((self.lookahead_samples + 12) as u64);
        while let Some(&(front_idx, _)) = self.mono_q.front() {
            if front_idx < min_valid_idx {
                self.mono_q.pop_front();
            } else {
                break;
            }
        }

        let window_peak = self.mono_q.front().map_or(tp, |&(_, v)| v);
        let target_gain = if window_peak > self.ceiling_lin && window_peak > 1.0e-6 {
            self.ceiling_lin / window_peak
        } else {
            1.0
        };

        // 3. Smooth gain envelope with fast lookahead attack (>99.94% within window) and adaptive release.
        let gr_amount = (1.0 - target_gain).clamp(0.0, 1.0);
        self.env_energy = self.env_energy * 0.999 + gr_amount * 0.001;
        let rel_coeff = if self.env_energy > 0.12 {
            self.release_slow_coeff
        } else {
            self.release_fast_coeff
        };

        if target_gain < self.smooth_gain {
            let next = target_gain + (self.smooth_gain - target_gain) * self.attack_coeff;
            self.smooth_gain = next;
        } else {
            self.smooth_gain = target_gain + (self.smooth_gain - target_gain) * rel_coeff;
        }

        // 4. Read time-aligned delayed sample and delayed 4x true peak estimate.
        let delay_len = self.delay_l.len();
        let dl = self.delay_l[self.delay_pos];
        let dr = self.delay_r[self.delay_pos];
        self.delay_l[self.delay_pos] = in_l;
        self.delay_r[self.delay_pos] = in_r;
        self.delay_pos = (self.delay_pos + 1) % delay_len;

        let delayed_tp = self.delay_tp[self.delay_tp_pos];
        self.delay_tp[self.delay_tp_pos] = tp;
        self.delay_tp_pos = (self.delay_tp_pos + 1) % self.lookahead_samples;

        let sample_tp = delayed_tp.max(dl.abs().max(dr.abs()));
        let effective_gain = if sample_tp * self.smooth_gain > self.ceiling_lin {
            self.ceiling_lin / sample_tp.max(1.0e-6)
        } else {
            self.smooth_gain
        };

        let mut out_l = dl * effective_gain;
        let mut out_r = dr * effective_gain;

        // Hard safety clamp against instantaneous sample peaks.
        let max_c = self.ceiling_lin;
        out_l = out_l.clamp(-max_c, max_c);
        out_r = out_r.clamp(-max_c, max_c);

        self.current_gr_db = linear_to_db(effective_gain.max(1.0e-4));
        let out_tp = out_l.abs().max(out_r.abs());
        if out_tp > self.recent_true_peak {
            self.recent_true_peak = out_tp;
        }

        *left = out_l;
        *right = out_r;
    }

    /// Process an entire stereo buffer offline, compensating the exact lookahead + detector latency.
    pub fn process_buffer_offline(&mut self, buffer: &mut AudioBuffer) {
        self.reset();
        let frames = buffer.num_frames();
        if frames == 0 || buffer.num_channels() == 0 {
            return;
        }
        let is_stereo = buffer.num_channels() >= 2;
        let la = self.latency_samples();

        let mut out_l = Vec::with_capacity(frames);
        let mut out_r = Vec::with_capacity(frames);

        for i in 0..(frames + la) {
            let mut l = if i < frames { buffer.channels[0][i] } else { 0.0 };
            let mut r = if i < frames {
                if is_stereo {
                    buffer.channels[1][i]
                } else {
                    l
                }
            } else {
                0.0
            };
            self.process_stereo(&mut l, &mut r);
            if i >= la {
                out_l.push(l);
                out_r.push(r);
            }
        }

        buffer.channels[0] = out_l;
        if is_stereo {
            buffer.channels[1] = out_r;
        }
    }
}
