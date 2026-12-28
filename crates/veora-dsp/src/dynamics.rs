use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::{db_to_linear, linear_to_db};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeEsserParams {
    pub enabled: bool,
    pub freq_hz: f32,
    pub threshold_db: f32,
    pub max_reduction_db: f32,
}

impl Default for DeEsserParams {
    fn default() -> Self {
        Self {
            enabled: true,
            freq_hz: 6600.0,
            threshold_db: -17.0,
            max_reduction_db: 4.5,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VocalCompressorParams {
    pub enabled: bool,
    pub threshold_db: f32,
    pub ratio: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
}

impl Default for VocalCompressorParams {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold_db: -18.0,
            ratio: 2.4,
            knee_db: 6.0,
            attack_ms: 14.0,
            release_ms: 95.0,
            makeup_db: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PocketDuckerParams {
    pub enabled: bool,
    /// Center frequency of dynamic presence dip in backing track (default 2800 Hz).
    pub freq_hz: f32,
    /// Maximum attenuation depth in dB (positive value, e.g. `2.4` = up to -2.4 dB cut).
    pub depth_db: f32,
    pub threshold_db: f32,
    /// When true, carve only the Mid (center) channel of the backing track so stereo Side
    /// guitars/synths/pads stay 100% intact and wide (and cuts biquad CPU in half).
    #[serde(default)]
    pub mid_only: bool,
}

impl Default for PocketDuckerParams {
    fn default() -> Self {
        Self {
            enabled: true,
            freq_hz: 2800.0,
            depth_db: 2.4,
            threshold_db: -28.0,
            mid_only: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Bq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Bq {
    fn butterworth_lp(sr: f64, freq: f64) -> Self {
        let f = freq.clamp(100.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / std::f64::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 - cos_w) * 0.5 / a0,
            b1: (1.0 - cos_w) / a0,
            b2: (1.0 - cos_w) * 0.5 / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butterworth_hp(sr: f64, freq: f64) -> Self {
        let f = freq.clamp(100.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / std::f64::consts::SQRT_2;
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

    fn set_peaking(&mut self, sr: f64, freq: f64, q: f64, gain_db: f64) {
        let f = freq.clamp(200.0, sr * 0.42);
        let w0 = 2.0 * PI * f / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a = 10.0_f64.powf(gain_db / 40.0);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = -2.0 * cos_w / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = -2.0 * cos_w / a0;
        self.a2 = (1.0 - alpha / a) / a0;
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

/// Phase-coherent 3-band 4th-order Linkwitz-Riley vocal De-Esser.
/// Only compresses the targeted sibilance band (`~5.3-9.8 kHz`), passing both
/// fundamental/presence (`< f_lo`) and crystal air (`> f_hi`) 100% uncompressed.
pub struct SplitBandDeEsser {
    sample_rate: f64,
    last_freq: f32,
    // Low/High crossover at f_lo (~0.80 * freq_hz)
    lp_lo_l1: Bq,
    lp_lo_l2: Bq,
    lp_lo_r1: Bq,
    lp_lo_r2: Bq,
    hp_lo_l1: Bq,
    hp_lo_l2: Bq,
    hp_lo_r1: Bq,
    hp_lo_r2: Bq,
    // Sibilance/Air crossover at f_hi (~1.48 * freq_hz)
    lp_hi_l1: Bq,
    lp_hi_l2: Bq,
    lp_hi_r1: Bq,
    lp_hi_r2: Bq,
    hp_hi_l1: Bq,
    hp_hi_l2: Bq,
    hp_hi_r1: Bq,
    hp_hi_r2: Bq,
    // Phase-matching allpass (LR4 LP_hi + HP_hi) applied to the low band
    ap_lp_l1: Bq,
    ap_lp_l2: Bq,
    ap_lp_r1: Bq,
    ap_lp_r2: Bq,
    ap_hp_l1: Bq,
    ap_hp_l2: Bq,
    ap_hp_r1: Bq,
    ap_hp_r2: Bq,
    env: f32,
    att_c: f32,
    rel_c: f32,
    gr_db: f32,
}

impl SplitBandDeEsser {
    pub fn new(sample_rate: u32, freq_hz: f32) -> Self {
        let sr = sample_rate.max(1) as f64;
        let f_center = freq_hz.clamp(3800.0, 9500.0) as f64;
        let f_lo = (f_center * 0.80).clamp(3200.0, 7500.0);
        let f_hi = (f_center * 1.48).clamp(f_lo + 1200.0, 12000.0);
        Self {
            sample_rate: sr,
            last_freq: freq_hz,
            lp_lo_l1: Bq::butterworth_lp(sr, f_lo),
            lp_lo_l2: Bq::butterworth_lp(sr, f_lo),
            lp_lo_r1: Bq::butterworth_lp(sr, f_lo),
            lp_lo_r2: Bq::butterworth_lp(sr, f_lo),
            hp_lo_l1: Bq::butterworth_hp(sr, f_lo),
            hp_lo_l2: Bq::butterworth_hp(sr, f_lo),
            hp_lo_r1: Bq::butterworth_hp(sr, f_lo),
            hp_lo_r2: Bq::butterworth_hp(sr, f_lo),
            lp_hi_l1: Bq::butterworth_lp(sr, f_hi),
            lp_hi_l2: Bq::butterworth_lp(sr, f_hi),
            lp_hi_r1: Bq::butterworth_lp(sr, f_hi),
            lp_hi_r2: Bq::butterworth_lp(sr, f_hi),
            hp_hi_l1: Bq::butterworth_hp(sr, f_hi),
            hp_hi_l2: Bq::butterworth_hp(sr, f_hi),
            hp_hi_r1: Bq::butterworth_hp(sr, f_hi),
            hp_hi_r2: Bq::butterworth_hp(sr, f_hi),
            ap_lp_l1: Bq::butterworth_lp(sr, f_hi),
            ap_lp_l2: Bq::butterworth_lp(sr, f_hi),
            ap_lp_r1: Bq::butterworth_lp(sr, f_hi),
            ap_lp_r2: Bq::butterworth_lp(sr, f_hi),
            ap_hp_l1: Bq::butterworth_hp(sr, f_hi),
            ap_hp_l2: Bq::butterworth_hp(sr, f_hi),
            ap_hp_r1: Bq::butterworth_hp(sr, f_hi),
            ap_hp_r2: Bq::butterworth_hp(sr, f_hi),
            env: 0.0,
            att_c: (-1.0 / (sr as f32 * 0.0018)).exp(),
            rel_c: (-1.0 / (sr as f32 * 0.035)).exp(),
            gr_db: 0.0,
        }
    }

    fn copy_coeffs(dst: &mut Bq, src: &Bq) {
        dst.b0 = src.b0;
        dst.b1 = src.b1;
        dst.b2 = src.b2;
        dst.a1 = src.a1;
        dst.a2 = src.a2;
    }

    fn update_crossover(&mut self, freq_hz: f32) {
        let f = freq_hz.clamp(3800.0, 9500.0);
        if (f - self.last_freq).abs() < 1.0 {
            return;
        }
        self.last_freq = f;
        let sr = self.sample_rate;
        let f_lo = (f as f64 * 0.80).clamp(3200.0, 7500.0);
        let f_hi = (f as f64 * 1.48).clamp(f_lo + 1200.0, 12000.0);

        let lp_lo = Bq::butterworth_lp(sr, f_lo);
        let hp_lo = Bq::butterworth_hp(sr, f_lo);
        let lp_hi = Bq::butterworth_lp(sr, f_hi);
        let hp_hi = Bq::butterworth_hp(sr, f_hi);

        for d in [&mut self.lp_lo_l1, &mut self.lp_lo_l2, &mut self.lp_lo_r1, &mut self.lp_lo_r2] {
            Self::copy_coeffs(d, &lp_lo);
        }
        for d in [&mut self.hp_lo_l1, &mut self.hp_lo_l2, &mut self.hp_lo_r1, &mut self.hp_lo_r2] {
            Self::copy_coeffs(d, &hp_lo);
        }
        for d in [
            &mut self.lp_hi_l1,
            &mut self.lp_hi_l2,
            &mut self.lp_hi_r1,
            &mut self.lp_hi_r2,
            &mut self.ap_lp_l1,
            &mut self.ap_lp_l2,
            &mut self.ap_lp_r1,
            &mut self.ap_lp_r2,
        ] {
            Self::copy_coeffs(d, &lp_hi);
        }
        for d in [
            &mut self.hp_hi_l1,
            &mut self.hp_hi_l2,
            &mut self.hp_hi_r1,
            &mut self.hp_hi_r2,
            &mut self.ap_hp_l1,
            &mut self.ap_hp_l2,
            &mut self.ap_hp_r1,
            &mut self.ap_hp_r2,
        ] {
            Self::copy_coeffs(d, &hp_hi);
        }
    }

    pub fn reset(&mut self) {
        for f in [
            &mut self.lp_lo_l1,
            &mut self.lp_lo_l2,
            &mut self.lp_lo_r1,
            &mut self.lp_lo_r2,
            &mut self.hp_lo_l1,
            &mut self.hp_lo_l2,
            &mut self.hp_lo_r1,
            &mut self.hp_lo_r2,
            &mut self.lp_hi_l1,
            &mut self.lp_hi_l2,
            &mut self.lp_hi_r1,
            &mut self.lp_hi_r2,
            &mut self.hp_hi_l1,
            &mut self.hp_hi_l2,
            &mut self.hp_hi_r1,
            &mut self.hp_hi_r2,
            &mut self.ap_lp_l1,
            &mut self.ap_lp_l2,
            &mut self.ap_lp_r1,
            &mut self.ap_lp_r2,
            &mut self.ap_hp_l1,
            &mut self.ap_hp_l2,
            &mut self.ap_hp_r1,
            &mut self.ap_hp_r2,
        ] {
            f.reset();
        }
        self.env = 0.0;
        self.gr_db = 0.0;
    }

    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.gr_db
    }

    #[inline]
    pub fn process_stereo(&mut self, left: &mut f32, right: &mut f32, params: &DeEsserParams) {
        if !params.enabled {
            self.gr_db = 0.0;
            return;
        }
        self.update_crossover(params.freq_hz);

        let l_in = *left as f64;
        let r_in = *right as f64;

        // 1. Split low (< f_lo) and upper (>= f_lo) via LR4 crossover.
        let low_l = self.lp_lo_l2.process(self.lp_lo_l1.process(l_in));
        let low_r = self.lp_lo_r2.process(self.lp_lo_r1.process(r_in));
        let high_sum_l = self.hp_lo_l2.process(self.hp_lo_l1.process(l_in));
        let high_sum_r = self.hp_lo_r2.process(self.hp_lo_r1.process(r_in));

        // 2. Split upper into sibilance band (f_lo..f_hi) and uncompressed air band (> f_hi).
        let sib_l = self.lp_hi_l2.process(self.lp_hi_l1.process(high_sum_l));
        let sib_r = self.lp_hi_r2.process(self.lp_hi_r1.process(high_sum_r));
        let air_l = self.hp_hi_l2.process(self.hp_hi_l1.process(high_sum_l));
        let air_r = self.hp_hi_r2.process(self.hp_hi_r1.process(high_sum_r));

        // 3. Phase-match low band with the same LR4 crossover network (LP_hi + HP_hi allpass).
        let low_ap_l = self.ap_lp_l2.process(self.ap_lp_l1.process(low_l))
            + self.ap_hp_l2.process(self.ap_hp_l1.process(low_l));
        let low_ap_r = self.ap_lp_r2.process(self.ap_lp_r1.process(low_r))
            + self.ap_hp_r2.process(self.ap_hp_r1.process(low_r));

        // 4. Detect envelope strictly on the sibilance band.
        let det = (sib_l.abs().max(sib_r.abs())) as f32;
        let c = if det > self.env { self.att_c } else { self.rel_c };
        self.env = det + (self.env - det) * c;

        let env_db = linear_to_db(self.env);
        let over_db = (env_db - params.threshold_db).max(0.0);
        let gr_db = -(over_db * 0.72).min(params.max_reduction_db.max(0.0));
        let gain = db_to_linear(gr_db) as f64;

        self.gr_db = gr_db;
        *left = (low_ap_l + sib_l * gain + air_l) as f32;
        *right = (low_ap_r + sib_r * gain + air_r) as f32;
    }
}

/// Stereo-linked soft-knee optical/VCA feed-forward compressor.
pub struct VocalCompressor {
    sample_rate: f32,
    env_db: f32,
    gr_db: f32,
}

impl VocalCompressor {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate: sample_rate.max(1) as f32,
            env_db: -120.0,
            gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.env_db = -120.0;
        self.gr_db = 0.0;
    }

    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.gr_db
    }

    #[inline]
    pub fn process_stereo(
        &mut self,
        left: &mut f32,
        right: &mut f32,
        params: &VocalCompressorParams,
    ) {
        if !params.enabled {
            self.gr_db = 0.0;
            return;
        }
        let peak = left.abs().max(right.abs());
        let level_db = linear_to_db(peak);

        let att_c = (-1.0 / (self.sample_rate * (params.attack_ms.max(0.5) / 1000.0))).exp();
        let rel_c = (-1.0 / (self.sample_rate * (params.release_ms.max(10.0) / 1000.0))).exp();

        let coeff = if level_db > self.env_db { att_c } else { rel_c };
        self.env_db = level_db + (self.env_db - level_db) * coeff;

        let th = params.threshold_db;
        let ratio = params.ratio.max(1.0);
        let knee = params.knee_db.max(0.0);
        let diff = self.env_db - th;

        let gr_db = if 2.0 * diff <= -knee {
            0.0
        } else if 2.0 * diff.abs() < knee {
            let x = diff + knee * 0.5;
            (1.0 / ratio - 1.0) * (x * x) / (2.0 * knee)
        } else {
            (1.0 / ratio - 1.0) * diff
        };

        let total_gain = db_to_linear(gr_db + params.makeup_db);
        self.gr_db = gr_db;
        *left *= total_gain;
        *right *= total_gain;
    }
}

/// Vocal-envelope-driven dynamic bell attenuation on the backing track (`1.5-4.5 kHz`)
/// so the converted lead vocal sits effortlessly inside the mix without pumping lows/highs.
pub struct SidechainPocketDucker {
    sample_rate: f64,
    vocal_env: f32,
    att_c: f32,
    rel_c: f32,
    bell_l: Bq,
    bell_r: Bq,
    update_countdown: usize,
    last_mid_only: bool,
    gr_db: f32,
}

impl SidechainPocketDucker {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f64;
        Self {
            sample_rate: sr,
            vocal_env: 0.0,
            att_c: (-1.0 / (sr as f32 * 0.015)).exp(),
            rel_c: (-1.0 / (sr as f32 * 0.140)).exp(),
            bell_l: Bq::default(),
            bell_r: Bq::default(),
            update_countdown: 0,
            last_mid_only: true,
            gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.vocal_env = 0.0;
        self.bell_l.reset();
        self.bell_r.reset();
        self.update_countdown = 0;
        self.last_mid_only = true;
        self.gr_db = 0.0;
    }

    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.gr_db
    }

    #[inline]
    pub fn process_stereo(
        &mut self,
        vocal_mono_sidechain: f32,
        backing_l: &mut f32,
        backing_r: &mut f32,
        params: &PocketDuckerParams,
    ) {
        if !params.enabled || !params.depth_db.is_finite() || params.depth_db <= 0.01 {
            self.gr_db = 0.0;
            return;
        }
        let sc = if vocal_mono_sidechain.is_finite() {
            vocal_mono_sidechain.abs()
        } else {
            0.0
        };
        let c = if sc > self.vocal_env {
            self.att_c
        } else {
            self.rel_c
        };
        self.vocal_env = sc + (self.vocal_env - sc) * c;

        let thresh = if params.threshold_db.is_finite() {
            params.threshold_db.clamp(-72.0, 0.0)
        } else {
            -28.0
        };
        let freq_hz = if params.freq_hz.is_finite() {
            params.freq_hz.clamp(400.0, 8000.0)
        } else {
            2800.0
        };
        let depth = params.depth_db.clamp(0.0, 8.0);
        let sc_db = linear_to_db(self.vocal_env);
        let drive = ((sc_db - thresh) / 16.0).clamp(0.0, 1.0);
        let cut_db = -drive * depth;
        self.gr_db = cut_db;

        // Recompute peaking biquad every 32 samples (~0.66 ms @ 48 kHz) or immediately if `mid_only` toggles.
        if self.update_countdown == 0 || params.mid_only != self.last_mid_only {
            self.update_countdown = 32;
            self.last_mid_only = params.mid_only;
            self.bell_l
                .set_peaking(self.sample_rate, freq_hz as f64, 0.85, cut_db as f64);
            if !params.mid_only {
                self.bell_r.b0 = self.bell_l.b0;
                self.bell_r.b1 = self.bell_l.b1;
                self.bell_r.b2 = self.bell_l.b2;
                self.bell_r.a1 = self.bell_l.a1;
                self.bell_r.a2 = self.bell_l.a2;
            }
        } else {
            self.update_countdown -= 1;
        }

        let bl = if backing_l.is_finite() { *backing_l as f64 } else { 0.0 };
        let br = if backing_r.is_finite() { *backing_r as f64 } else { 0.0 };
        if params.mid_only {
            let mid = 0.5 * (bl + br);
            let side = 0.5 * (bl - br);
            let mid_out = self.bell_l.process(mid);
            *backing_l = (mid_out + side) as f32;
            *backing_r = (mid_out - side) as f32;
        } else {
            *backing_l = self.bell_l.process(bl) as f32;
            *backing_r = self.bell_r.process(br) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mid_side_pocket_ducker_carves_center_and_preserves_stereo_side_bit_exact() {
        let sr = 48_000u32;
        let frames = 9_600usize; // 200 ms @ 48 kHz
        let params = PocketDuckerParams {
            enabled: true,
            freq_hz: 2800.0,
            depth_db: 4.5,
            threshold_db: -32.0,
            mid_only: true,
        };

        // 1) Pure stereo Side signal (L = +s, R = -s) must pass through untouched even under loud vocal sidechain.
        let mut ducker_side = SidechainPocketDucker::new(sr);
        let mut side_out_energy = 0.0_f64;
        let mut side_in_energy = 0.0_f64;
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let s = 0.25 * (2.0 * std::f32::consts::PI * 2800.0 * t).sin();
            let mut l = s;
            let mut r = -s;
            ducker_side.process_stereo(0.45, &mut l, &mut r, &params);
            assert!((l - s).abs() < 1e-6 && (r - (-s)).abs() < 1e-6, "side signal was altered at frame {i}");
            if i > frames / 2 {
                side_in_energy += (s * s) as f64;
                side_out_energy += (l * l) as f64;
            }
        }
        assert!((side_out_energy - side_in_energy).abs() < 1e-6);

        // 2) Pure Mid signal (L = +s, R = +s) at 2800 Hz must be attenuated cleanly.
        let mut ducker_mid = SidechainPocketDucker::new(sr);
        let mut mid_in_energy = 0.0_f64;
        let mut mid_out_energy = 0.0_f64;
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let s = 0.25 * (2.0 * std::f32::consts::PI * 2800.0 * t).sin();
            let mut l = s;
            let mut r = s;
            ducker_mid.process_stereo(0.45, &mut l, &mut r, &params);
            if i > frames / 2 {
                mid_in_energy += (s * s) as f64;
                mid_out_energy += (l * l) as f64;
            }
        }
        assert!(ducker_mid.gain_reduction_db() < -3.0, "expected strong Mid cut, got {} dB", ducker_mid.gain_reduction_db());
        assert!(
            mid_out_energy < mid_in_energy * 0.55,
            "expected Mid attenuation >2.5 dB, ratio={}",
            mid_out_energy / mid_in_energy
        );
    }

    #[test]
    fn red_team_pocket_ducker_sanitizes_nan_sidechain_and_params() {
        let mut ducker = SidechainPocketDucker::new(48_000);
        let bad = PocketDuckerParams {
            enabled: true,
            freq_hz: f32::NAN,
            depth_db: f32::INFINITY,
            threshold_db: f32::NEG_INFINITY,
            mid_only: true,
        };
        let mut l = 0.2_f32;
        let mut r = -0.1_f32;
        ducker.process_stereo(f32::NAN, &mut l, &mut r, &bad);
        assert!(l.is_finite() && r.is_finite());

        let nan_depth = PocketDuckerParams {
            depth_db: f32::NAN,
            ..bad
        };
        ducker.process_stereo(0.5, &mut l, &mut r, &nan_depth);
        assert_eq!(ducker.gain_reduction_db(), 0.0);
        assert!(l.is_finite() && r.is_finite());

        // Switching mid_only true -> false mid-countdown with NaN/Inf backing samples must not mute R or poison biquad state.
        let mut ducker_sw = SidechainPocketDucker::new(48_000);
        let p_mid = PocketDuckerParams::default();
        let p_lr = PocketDuckerParams { mid_only: false, ..p_mid };
        let mut ml = 0.25_f32;
        let mut mr = 0.25_f32;
        ducker_sw.process_stereo(0.4, &mut ml, &mut mr, &p_mid);
        let mut bad_l = f32::NAN;
        let mut bad_r = f32::INFINITY;
        ducker_sw.process_stereo(0.4, &mut bad_l, &mut bad_r, &p_lr);
        assert!(bad_l.is_finite() && bad_r.is_finite());
        let mut clean_l = 0.25_f32;
        let mut clean_r = 0.25_f32;
        ducker_sw.process_stereo(0.4, &mut clean_l, &mut clean_r, &p_lr);
        assert!(clean_l.is_finite() && clean_r.is_finite());
        assert!(clean_r.abs() > 0.05, "bell_r must not have stale zero coeffs after mid_only toggle: {clean_r}");
    }
}
