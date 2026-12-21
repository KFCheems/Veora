//! Glottal & Vocal-Tract Expression Processor (zero-allocation real-time physical layer).
//!
//! Translates human performance gestures directly into vocal physics:
//! - `tension`: `-1.0` relaxed/breathy tilt <-> `+1.0` pressed/cry glottal harmonic drive + F3 ring
//! - `breath`: `0.0..=1.0` aspirated air turbulence gated smoothly to voiced/onset vocal envelopes
//! - `body`: `-1.0` bright crystalline small-tract <-> `+1.0` deep resonant chest cavity
//! - `warmth`: `0.0..=1.0` gentle analog harmonic silk & low-mid fullness

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ExpressionParams {
    /// `-1.0` (whisper / relaxed) .. `+1.0` (belt / cry emotional tension).
    pub tension: f32,
    /// `0.0` (pure modal) .. `1.0` (intimate aspirated breathiness).
    pub breath: f32,
    /// `-1.0` (small/bright vocal tract) .. `+1.0` (large/dark chest resonance).
    pub body: f32,
    /// `0.0` (dry linear) .. `1.0` (warm tube-like even harmonic body).
    pub warmth: f32,
}

impl Default for ExpressionParams {
    fn default() -> Self {
        Self {
            tension: 0.0,
            breath: 0.15,
            body: 0.0,
            warmth: 0.2,
        }
    }
}

#[derive(Clone, Copy)]
struct MonoBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl MonoBiquad {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn set_peak(&mut self, sr: f64, freq_hz: f64, q: f64, gain_db: f64) {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(40.0, sr * 0.45) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.25));
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos_w0) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    fn set_high_shelf(&mut self, sr: f64, freq_hz: f64, gain_db: f64) {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(400.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * 0.5 * 2.0_f64.sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Real-time glottal tension, vocal-tract formant body, and aspirated breath synthesizer.
pub struct GlottalExpressionProcessor {
    sample_rate: f64,
    f1_body: MonoBiquad,
    f3_cry: MonoBiquad,
    tilt_shelf: MonoBiquad,
    env_sq: f64,
    env_att: f64,
    env_rel: f64,
    whisper_lp: f64,
    dc_x1: f64,
    dc_y1: f64,
    // Deterministic XorShift32 PRNG + pink/bandpass air noise state.
    rng: u32,
    pink_b0: f32,
    pink_b1: f32,
    air_hp_x1: f32,
    air_hp_y1: f32,
    air_lp_y1: f32,
    last_params: ExpressionParams,
    initialized: bool,
}

impl GlottalExpressionProcessor {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f64;
        Self {
            sample_rate: sr,
            f1_body: MonoBiquad::identity(),
            f3_cry: MonoBiquad::identity(),
            tilt_shelf: MonoBiquad::identity(),
            env_sq: 0.0,
            env_att: 1.0 - (-1.0 / (sr * 0.006)).exp(),
            env_rel: 1.0 - (-1.0 / (sr * 0.085)).exp(),
            whisper_lp: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            rng: 0x5EED_C0DE,
            pink_b0: 0.0,
            pink_b1: 0.0,
            air_hp_x1: 0.0,
            air_hp_y1: 0.0,
            air_lp_y1: 0.0,
            last_params: ExpressionParams::default(),
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.f1_body.reset();
        self.f3_cry.reset();
        self.tilt_shelf.reset();
        self.env_sq = 0.0;
        self.whisper_lp = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.pink_b0 = 0.0;
        self.pink_b1 = 0.0;
        self.air_hp_x1 = 0.0;
        self.air_hp_y1 = 0.0;
        self.air_lp_y1 = 0.0;
    }

    fn update_filters(&mut self, p: ExpressionParams) {
        let body = p.body.clamp(-1.0, 1.0) as f64;
        let tension = p.tension.clamp(-1.0, 1.0) as f64;
        let warmth = p.warmth.clamp(0.0, 1.0) as f64;

        // F1 chest/body resonance (~460 Hz): positive body deepens chest, negative thins/lifts.
        let f1_gain = body * 5.2 + warmth * 1.4 - tension.max(0.0) * 1.2;
        self.f1_body.set_peak(self.sample_rate, 460.0, 1.15, f1_gain);

        // F3 singer's formant cry ring (~2950 Hz): rises sharply with emotional cry/tension.
        let f3_gain = tension * 4.2 - body * 1.6;
        self.f3_cry.set_peak(self.sample_rate, 2950.0, 1.45, f3_gain);

        // High-frequency air/brightness shelf (~7.8 kHz).
        let shelf_gain = -body * 3.8 + tension * 1.8 - warmth * 0.9;
        self.tilt_shelf
            .set_high_shelf(self.sample_rate, 7800.0, shelf_gain);

        self.last_params = p;
        self.initialized = true;
    }

    #[inline]
    fn next_air_sample(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let white = ((x as i32) as f32) * (1.0 / 2_147_483_648.0);
        // Light pinking + 2.2 kHz - 7.8 kHz vocal aspiration bandpass.
        self.pink_b0 = 0.92 * self.pink_b0 + white * 0.08;
        self.pink_b1 = 0.65 * self.pink_b1 + white * 0.35;
        let pink = self.pink_b0 + self.pink_b1;
        let hp_r = (-2.0 * std::f32::consts::PI * 2200.0 / self.sample_rate as f32).exp();
        let hp = pink - self.air_hp_x1 + hp_r * self.air_hp_y1;
        self.air_hp_x1 = pink;
        self.air_hp_y1 = hp;
        let lp_a = 1.0 - (-2.0 * std::f32::consts::PI * 7800.0 / self.sample_rate as f32).exp();
        self.air_lp_y1 += (hp - self.air_lp_y1) * lp_a;
        self.air_lp_y1
    }

    /// Process a single mono vocal sample in real time with zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, input: f32, params: &ExpressionParams) -> f32 {
        if !self.initialized
            || (params.tension - self.last_params.tension).abs() > 0.004
            || (params.body - self.last_params.body).abs() > 0.004
            || (params.warmth - self.last_params.warmth).abs() > 0.004
        {
            self.update_filters(*params);
        }

        let x = input as f64;
        // Track RMS envelope for breath gating & dynamic bloom.
        let sq = x * x;
        let coeff = if sq > self.env_sq {
            self.env_att
        } else {
            self.env_rel
        };
        self.env_sq += (sq - self.env_sq) * coeff;
        let rms = self.env_sq.sqrt();

        // Filter chain: F1 body -> F3 cry formant -> air shelf.
        let mut y = self.f1_body.process(x);
        y = self.f3_cry.process(y);
        y = self.tilt_shelf.process(y);

        // Glottal tension shaping: negative softens highs (whisper tilt), positive adds asymmetric drive.
        let tension = params.tension.clamp(-1.0, 1.0) as f64;
        if tension < -0.02 {
            let mix = (-tension).clamp(0.0, 1.0) * 0.55;
            let lp_a = 1.0 - (-2.0 * PI * 3200.0 / self.sample_rate).exp();
            self.whisper_lp += (y - self.whisper_lp) * lp_a;
            y = y * (1.0 - mix) + self.whisper_lp * mix;
        } else if tension > 0.02 {
            let drive = 1.0 + tension * 1.45;
            let bias = tension * 0.06;
            let shaped = ((y * drive + bias).tanh() - bias.tanh()) / drive.tanh().max(0.2);
            y = y * (1.0 - tension * 0.55) + shaped * (tension * 0.55);
        }

        // Subtle analog warmth even-harmonic saturation.
        let warmth = params.warmth.clamp(0.0, 1.0) as f64;
        if warmth > 0.02 {
            let w_drive = 1.0 + warmth * 0.65;
            let w_bias = warmth * 0.04;
            let w_sig = ((y * w_drive + w_bias).tanh() - w_bias.tanh()) / w_drive.tanh().max(0.2);
            y = y * (1.0 - warmth * 0.25) + w_sig * (warmth * 0.25);
        }

        // DC blocker removing asymmetric waveshaping offset.
        let dc_out = y - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = y;
        self.dc_y1 = dc_out;
        y = dc_out;

        // Aspirated breath turbulence strictly gated above -52 dBFS so silence stays dead quiet.
        let breath = params.breath.clamp(0.0, 1.0);
        if breath > 0.02 && rms > 0.0025 {
            let air = self.next_air_sample();
            // Gentle bloom on softer syllables, tucked cleanly during loud peaks.
            let gate = (((rms - 0.0025) / 0.03).clamp(0.0, 1.0)) as f32;
            let env_scale = gate * (rms.min(0.18) as f32) * (1.0 / (1.0 + (rms as f32) * 3.0));
            y += (air * env_scale * breath * 1.35) as f64;
        }

        y as f32
    }
}
