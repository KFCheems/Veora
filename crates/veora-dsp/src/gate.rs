use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::{db_to_linear, linear_to_db, AudioBuffer};

/// Dual-threshold hysteresis vocal gate parameters for pre-VC silence & bleed cleanup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateParams {
    pub enabled: bool,
    /// Open threshold in dBFS (e.g. `-42.0`).
    pub open_db: f32,
    /// Close threshold in dBFS (must be <= `open_db`, e.g. `-48.0`).
    pub close_db: f32,
    /// Hold duration in ms after falling below `close_db`.
    pub hold_ms: f32,
    /// Lookahead duration in ms so vocal onsets are never clipped.
    pub lookahead_ms: f32,
    /// Deep floor attenuation in dB during silent non-breath spans.
    pub floor_db: f32,
    /// Gentle breath preservation floor in dB for pre-onset inhalations (2.5-9 kHz).
    pub breath_floor_db: f32,
}

impl Default for GateParams {
    fn default() -> Self {
        Self {
            enabled: true,
            open_db: -42.0,
            close_db: -48.0,
            hold_ms: 120.0,
            lookahead_ms: 15.0,
            floor_db: -78.0,
            breath_floor_db: -18.0,
        }
    }
}

#[derive(Debug, Clone)]
struct SimpleBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl SimpleBiquad {
    fn highpass(sr: f64, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cos_w) * 0.5 / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: (1.0 + cos_w) * 0.5 / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn bandpass(sr: f64, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha) / a0,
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
}

/// Pre-conversion vocal cleaner: 30 Hz 24 dB/oct Butterworth sub-sonic HPF,
/// dual-threshold hysteresis gate with 15 ms lookahead, and breath-band preservation.
pub struct VocalHysteresisGate {
    params: GateParams,
}

impl VocalHysteresisGate {
    pub fn new(params: GateParams) -> Self {
        Self { params }
    }

    /// Process a vocal buffer cleanly offline (zero onset clipping via lookahead).
    pub fn process_buffer(&self, buffer: &AudioBuffer) -> AudioBuffer {
        if !self.params.enabled || buffer.num_frames() == 0 {
            return buffer.clone();
        }
        let sr = buffer.sample_rate.max(1) as f64;
        let frames = buffer.num_frames();
        let ch_count = buffer.num_channels();

        // 1. Sub-sonic cleanup: 30 Hz 24 dB/oct Butterworth HPF (2 cascaded 2nd-order sections).
        let mut cleaned = buffer.channels.clone();
        for ch in &mut cleaned {
            let mut hp1 = SimpleBiquad::highpass(sr, 30.0, 0.5411961);
            let mut hp2 = SimpleBiquad::highpass(sr, 30.0, 1.3065630);
            for s in ch.iter_mut() {
                let y = hp2.process(hp1.process(*s as f64));
                *s = y as f32;
            }
        }

        // 2. Build detector envelopes from mono mix: vocal core (120-4500 Hz) & breath (2500-9000 Hz).
        let mut mono = vec![0.0_f32; frames];
        let inv_ch = 1.0_f32 / ch_count as f32;
        for ch in &cleaned {
            for (dst, &s) in mono.iter_mut().zip(ch.iter()) {
                *dst += s * inv_ch;
            }
        }

        let mut vocal_bp = SimpleBiquad::bandpass(sr, 950.0, 0.45);
        let mut breath_bp = SimpleBiquad::bandpass(sr, 5200.0, 0.9);
        let win = ((sr * 0.010).round() as usize).max(16); // 10 ms RMS window

        let mut vocal_env = vec![0.0_f32; frames];
        let mut breath_env = vec![0.0_f32; frames];
        let mut v_sq = vec![0.0_f64; frames + 1];
        let mut b_sq = vec![0.0_f64; frames + 1];
        for i in 0..frames {
            let v = vocal_bp.process(mono[i] as f64);
            let b = breath_bp.process(mono[i] as f64);
            v_sq[i + 1] = v_sq[i] + v * v;
            b_sq[i + 1] = b_sq[i] + b * b;
        }
        for i in 0..frames {
            let lo = i.saturating_sub(win / 2);
            let hi = (i + win / 2).min(frames);
            let n = (hi - lo).max(1) as f64;
            vocal_env[i] = ((v_sq[hi] - v_sq[lo]) / n).sqrt() as f32;
            breath_env[i] = ((b_sq[hi] - b_sq[lo]) / n).sqrt() as f32;
        }

        // 3. Dual-threshold hysteresis state machine.
        let open_db = self.params.open_db;
        let close_db = self.params.close_db.min(open_db - 1.0);
        let hold_samples = ((sr * self.params.hold_ms as f64 / 1000.0).round() as usize).max(1);
        let lookahead = ((sr * self.params.lookahead_ms as f64 / 1000.0).round() as usize).min(frames);
        let pre_breath_window = ((sr * 0.250).round() as usize).max(1);
        let floor_lin = db_to_linear(self.params.floor_db);
        let breath_lin = db_to_linear(self.params.breath_floor_db);

        let mut raw_open = vec![false; frames];
        let mut is_open = false;
        let mut hold_left = 0usize;

        for i in 0..frames {
            let db = linear_to_db(vocal_env[i]);
            if !is_open {
                if db >= open_db {
                    is_open = true;
                    hold_left = hold_samples;
                }
            } else if db >= close_db {
                hold_left = hold_samples;
            } else if hold_left > 0 {
                hold_left -= 1;
            } else {
                is_open = false;
            }
            raw_open[i] = is_open;
        }

        // 4. Mark pre-onset windows for natural breath preservation.
        let mut pre_onset = vec![false; frames];
        let mut next_open = usize::MAX;
        for i in (0..frames).rev() {
            if raw_open[i] {
                next_open = i;
            }
            if !raw_open[i] && next_open != usize::MAX && next_open - i <= pre_breath_window {
                pre_onset[i] = true;
            }
        }

        // 5. Apply lookahead expansion and cosine-smoothed attack/release gain envelope.
        let attack_coeff = 1.0 - (-1.0 / (sr as f32 * 0.008)).exp();
        let release_coeff = 1.0 - (-1.0 / (sr as f32 * 0.095)).exp();
        let mut gain = floor_lin;

        let mut out_gain = vec![floor_lin; frames];
        for i in 0..frames {
            let la_open = raw_open[i] || raw_open[(i + lookahead).min(frames - 1)];
            let target = if la_open {
                1.0
            } else if pre_onset[i] && linear_to_db(breath_env[i]) > (open_db - 18.0) {
                breath_lin
            } else {
                floor_lin
            };

            let coeff = if target > gain {
                attack_coeff
            } else {
                release_coeff
            };
            gain += (target - gain) * coeff;
            out_gain[i] = gain;
        }

        for ch in &mut cleaned {
            for (s, &g) in ch.iter_mut().zip(out_gain.iter()) {
                *s *= g;
            }
        }

        AudioBuffer {
            sample_rate: buffer.sample_rate,
            channels: cleaned,
        }
    }
}
