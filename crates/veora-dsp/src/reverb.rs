use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ReverbParams {
    pub enabled: bool,
    /// Pre-delay in milliseconds (`0.0..=80.0`) keeping dry vocal articulation forward.
    pub pre_delay_ms: f32,
    /// Decay time RT60 in seconds (`0.3..=5.0`).
    pub decay_seconds: f32,
    /// High-frequency damping (`0.0..=0.85`).
    pub damping: f32,
    /// Wet mix (`0.0..=0.65`).
    pub mix: f32,
    /// Room size multiplier (`0.6..=1.5`).
    pub size: f32,
}

impl Default for ReverbParams {
    fn default() -> Self {
        Self {
            enabled: true,
            pre_delay_ms: 28.0,
            decay_seconds: 1.05,
            damping: 0.25,
            mix: 0.08,
            size: 0.90,
        }
    }
}

/// Prime-ratio base delay times (in seconds) across 8 FDN lines (mutually prime feel).
const BASE_DELAYS_SEC: [f64; 8] = [
    0.02971, 0.03383, 0.03797, 0.04159, 0.04621, 0.05087, 0.05563, 0.06113,
];

/// Fast exact 8-point orthonormal Walsh-Hadamard transform (`H_8 / sqrt(8)`).
#[inline]
fn hadamard8_inplace(x: &mut [f64; 8]) {
    // Stage 1
    for i in (0..8).step_by(2) {
        let a = x[i];
        let b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
    }
    // Stage 2
    for i in (0..8).step_by(4) {
        for j in 0..2 {
            let a = x[i + j];
            let b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
    }
    // Stage 3
    for j in 0..4 {
        let a = x[j];
        let b = x[j + 4];
        x[j] = a + b;
        x[j + 4] = a - b;
    }
    let norm = 1.0 / (8.0_f64).sqrt();
    for v in x.iter_mut() {
        *v *= norm;
    }
}

/// Zero-allocation 8-channel Walsh-Hadamard Feedback Delay Network (FDN) vocal reverb.
/// Includes pre-delay, 180 Hz input HPF, 8.2 kHz input LPF, and per-line high-frequency damping.
pub struct HadamardFdnReverb {
    sample_rate: f64,
    pre_delay_buf: Vec<f64>,
    pre_delay_pos: usize,
    lines: [Vec<f64>; 8],
    pos: [usize; 8],
    active_lens: [usize; 8],
    damp_state: [f64; 8],
    in_hp_x1: f64,
    in_hp_y1: f64,
    in_hp_r: f64,
    in_lp_y1: f64,
    in_lp_a: f64,
    last_size: f32,
}

impl HadamardFdnReverb {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f64;
        let max_pre = ((sr * 0.100).ceil() as usize).max(16);
        let max_scale = 1.6_f64;
        let lines = std::array::from_fn(|i| {
            let cap = ((BASE_DELAYS_SEC[i] * max_scale * sr).ceil() as usize).max(32);
            vec![0.0_f64; cap]
        });
        let active_lens = std::array::from_fn(|i| {
            ((BASE_DELAYS_SEC[i] * sr).round() as usize)
                .clamp(16, lines[i].len() - 1)
        });

        let hp_r = (-2.0 * PI * 180.0 / sr).exp();
        let lp_a = 1.0 - (-2.0 * PI * 8200.0 / sr).exp();

        Self {
            sample_rate: sr,
            pre_delay_buf: vec![0.0; max_pre],
            pre_delay_pos: 0,
            lines,
            pos: [0; 8],
            active_lens,
            damp_state: [0.0; 8],
            in_hp_x1: 0.0,
            in_hp_y1: 0.0,
            in_hp_r: hp_r,
            in_lp_y1: 0.0,
            in_lp_a: lp_a,
            last_size: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.pre_delay_buf.fill(0.0);
        self.pre_delay_pos = 0;
        for line in &mut self.lines {
            line.fill(0.0);
        }
        self.pos = [0; 8];
        self.damp_state = [0.0; 8];
        self.in_hp_x1 = 0.0;
        self.in_hp_y1 = 0.0;
        self.in_lp_y1 = 0.0;
    }

    fn update_size(&mut self, size: f32) {
        let s = size.clamp(0.55, 1.55);
        if (s - self.last_size).abs() < 0.005 {
            return;
        }
        self.last_size = s;
        for (i, &base_sec) in BASE_DELAYS_SEC.iter().enumerate() {
            let cap = self.lines[i].len();
            self.active_lens[i] =
                ((base_sec * s as f64 * self.sample_rate).round() as usize)
                    .clamp(16, cap - 1);
            if self.pos[i] >= self.active_lens[i] {
                self.pos[i] = 0;
            }
        }
    }

    /// Process stereo vocal sample in-place with zero heap allocations.
    #[inline]
    pub fn process_stereo(&mut self, left: &mut f32, right: &mut f32, params: &ReverbParams) {
        if !params.enabled || params.mix <= 0.001 {
            return;
        }
        self.update_size(params.size);

        let dry_l = *left as f64;
        let dry_r = *right as f64;
        let mono_in = 0.5 * (dry_l + dry_r);

        // Input Abbey-Road-style conditioning: 180 Hz HPF + 8.2 kHz LPF.
        let hp = mono_in - self.in_hp_x1 + self.in_hp_r * self.in_hp_y1;
        self.in_hp_x1 = mono_in;
        self.in_hp_y1 = hp;
        self.in_lp_y1 += (hp - self.in_lp_y1) * self.in_lp_a;
        let cond = self.in_lp_y1;

        // Pre-delay ring buffer.
        let pre_len = self.pre_delay_buf.len();
        let pre_samples = ((params.pre_delay_ms as f64 * 0.001 * self.sample_rate).round() as usize)
            .min(pre_len - 1);
        self.pre_delay_buf[self.pre_delay_pos] = cond;
        let read_pre = (self.pre_delay_pos + pre_len - pre_samples) % pre_len;
        let delayed_in = self.pre_delay_buf[read_pre];
        self.pre_delay_pos = (self.pre_delay_pos + 1) % pre_len;

        // Read all 8 delay taps and apply per-line RT60 feedback decay + HF damping.
        let rt60 = params.decay_seconds.clamp(0.2, 6.0) as f64;
        let damp = params.damping.clamp(0.0, 0.85) as f64;
        let mut taps = [0.0_f64; 8];
        for (i, tap) in taps.iter_mut().enumerate() {
            let y = self.lines[i][self.pos[i]];
            self.damp_state[i] = y * (1.0 - damp) + self.damp_state[i] * damp;
            *tap = self.damp_state[i];
        }

        // Stereo decorrelated output tap sum.
        let wet_l = 0.35 * (taps[0] - taps[2] + taps[4] - taps[6]);
        let wet_r = 0.35 * (taps[1] - taps[3] + taps[5] - taps[7]);

        // Orthogonal feedback mix + inject pre-delayed input.
        hadamard8_inplace(&mut taps);
        for (i, &tap) in taps.iter().enumerate() {
            let delay_sec = self.active_lens[i] as f64 / self.sample_rate;
            let gain = 10.0_f64.powf(-3.0 * delay_sec / rt60).min(0.985);
            let sign = if i % 2 == 0 { 0.85 } else { -0.85 };
            self.lines[i][self.pos[i]] = tap * gain + delayed_in * sign;
            self.pos[i] = (self.pos[i] + 1) % self.active_lens[i];
        }

        let mix = params.mix.clamp(0.0, 0.75) as f64;
        *left = (dry_l * (1.0 - mix * 0.35) + wet_l * mix) as f32;
        *right = (dry_r * (1.0 - mix * 0.35) + wet_r * mix) as f32;
    }
}
