use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EqBandType {
    HighPass24,
    LowShelf,
    Peak,
    HighShelf,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EqBandParams {
    pub enabled: bool,
    pub band_type: EqBandType,
    pub freq_hz: f32,
    pub gain_db: f32,
    pub q: f32,
}

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    fn from_band(sample_rate: f64, band: &EqBandParams, hp_q_override: Option<f64>) -> Self {
        if !band.enabled {
            return Self::identity();
        }
        let freq = (band.freq_hz as f64).clamp(15.0, sample_rate * 0.48);
        let q = hp_q_override.unwrap_or((band.q as f64).clamp(0.15, 18.0));
        let gain_db = (band.gain_db as f64).clamp(-24.0, 24.0);

        let w0 = 2.0 * PI * freq / sample_rate;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / (2.0 * q);
        let a = 10.0_f64.powf(gain_db / 40.0);

        match band.band_type {
            EqBandType::HighPass24 => {
                let a0 = 1.0 + alpha;
                Self {
                    b0: (1.0 + cos_w) * 0.5 / a0,
                    b1: -(1.0 + cos_w) / a0,
                    b2: (1.0 + cos_w) * 0.5 / a0,
                    a1: -2.0 * cos_w / a0,
                    a2: (1.0 - alpha) / a0,
                }
            }
            EqBandType::Peak => {
                let a0 = 1.0 + alpha / a;
                Self {
                    b0: (1.0 + alpha * a) / a0,
                    b1: -2.0 * cos_w / a0,
                    b2: (1.0 - alpha * a) / a0,
                    a1: -2.0 * cos_w / a0,
                    a2: (1.0 - alpha / a) / a0,
                }
            }
            EqBandType::LowShelf => {
                let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
                let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
                Self {
                    b0: a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
                    b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
                    b2: a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                    a1: -2.0 * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
                    a2: ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                }
            }
            EqBandType::HighShelf => {
                let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
                let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
                Self {
                    b0: a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
                    b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
                    b2: a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                    a1: 2.0 * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
                    a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                }
            }
        }
    }

    #[inline]
    fn mag_sq_at(&self, freq_hz: f64, sample_rate: f64) -> f64 {
        let w = 2.0 * PI * freq_hz / sample_rate;
        let cos_w = w.cos();
        let sin_w = w.sin();
        let cos_2w = 2.0 * cos_w * cos_w - 1.0;
        let sin_2w = 2.0 * sin_w * cos_w;

        let num_re = self.b0 + self.b1 * cos_w + self.b2 * cos_2w;
        let num_im = -self.b1 * sin_w - self.b2 * sin_2w;
        let den_re = 1.0 + self.a1 * cos_w + self.a2 * cos_2w;
        let den_im = -self.a1 * sin_w - self.a2 * sin_2w;

        let num = num_re * num_re + num_im * num_im;
        let den = (den_re * den_re + den_im * den_im).max(1.0e-18);
        num / den
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn process(&mut self, x: f64, c: &BiquadCoeffs) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// Default studio balanced vocal 4-band EQ curve:
/// Band 0: 100 Hz 24 dB/oct HPF (clean sub-bass rumble)
/// Band 1: 280 Hz -1.5 dB Q=1.2 (clear boxy low-mid mud without thinning)
/// Band 2: 3.4 kHz +0.6 dB Q=1.0 (gentle presence without harshness)
/// Band 3: 11.0 kHz +1.4 dB Q=0.65 (smooth transparent air without shrillness)
pub fn default_vocal_eq_bands() -> [EqBandParams; 4] {
    [
        EqBandParams {
            enabled: true,
            band_type: EqBandType::HighPass24,
            freq_hz: 100.0,
            gain_db: 0.0,
            q: 0.707,
        },
        EqBandParams {
            enabled: true,
            band_type: EqBandType::Peak,
            freq_hz: 280.0,
            gain_db: -1.5,
            q: 1.2,
        },
        EqBandParams {
            enabled: true,
            band_type: EqBandType::Peak,
            freq_hz: 3400.0,
            gain_db: 0.6,
            q: 1.0,
        },
        EqBandParams {
            enabled: true,
            band_type: EqBandType::HighShelf,
            freq_hz: 11000.0,
            gain_db: 1.4,
            q: 0.65,
        },
    ]
}

/// Zero-allocation 4-band stereo parametric EQ with `f64` Transposed Direct Form II state.
pub struct ParametricEq4Band {
    sample_rate: f64,
    bands: [EqBandParams; 4],
    /// Each band may have 2 cascaded sections (`HighPass24` uses both; others use slot 0 + identity).
    coeffs: [[BiquadCoeffs; 2]; 4],
    state_l: [[BiquadState; 2]; 4],
    state_r: [[BiquadState; 2]; 4],
}

impl ParametricEq4Band {
    pub fn new(sample_rate: u32, bands: [EqBandParams; 4]) -> Self {
        let mut eq = Self {
            sample_rate: sample_rate.max(1) as f64,
            bands,
            coeffs: [[BiquadCoeffs::identity(); 2]; 4],
            state_l: [[BiquadState::default(); 2]; 4],
            state_r: [[BiquadState::default(); 2]; 4],
        };
        eq.recompute_coeffs();
        eq
    }

    pub fn update_bands(&mut self, bands: &[EqBandParams; 4]) {
        let mut changed = false;
        for (a, b) in self.bands.iter().zip(bands.iter()) {
            if a.enabled != b.enabled
                || a.band_type != b.band_type
                || (a.freq_hz - b.freq_hz).abs() > 1.0e-2
                || (a.gain_db - b.gain_db).abs() > 1.0e-3
                || (a.q - b.q).abs() > 1.0e-3
            {
                changed = true;
                break;
            }
        }
        if changed {
            self.bands = *bands;
            self.recompute_coeffs();
        }
    }

    fn recompute_coeffs(&mut self) {
        for (i, band) in self.bands.iter().enumerate() {
            if band.band_type == EqBandType::HighPass24 {
                self.coeffs[i][0] = BiquadCoeffs::from_band(self.sample_rate, band, Some(0.5411961));
                self.coeffs[i][1] = BiquadCoeffs::from_band(self.sample_rate, band, Some(1.3065630));
            } else {
                self.coeffs[i][0] = BiquadCoeffs::from_band(self.sample_rate, band, None);
                self.coeffs[i][1] = BiquadCoeffs::identity();
            }
        }
    }

    pub fn reset(&mut self) {
        self.state_l = [[BiquadState::default(); 2]; 4];
        self.state_r = [[BiquadState::default(); 2]; 4];
    }

    #[inline]
    pub fn process_stereo(&mut self, left: &mut f32, right: &mut f32) {
        let mut l = *left as f64;
        let mut r = *right as f64;
        for i in 0..4 {
            l = self.state_l[i][0].process(l, &self.coeffs[i][0]);
            l = self.state_l[i][1].process(l, &self.coeffs[i][1]);
            r = self.state_r[i][0].process(r, &self.coeffs[i][0]);
            r = self.state_r[i][1].process(r, &self.coeffs[i][1]);
        }
        *left = l as f32;
        *right = r as f32;
    }

    /// Evaluate exact combined magnitude response in dB across arbitrary frequencies (for UI overlay).
    pub fn frequency_response_db(&self, freqs_hz: &[f32]) -> Vec<f32> {
        freqs_hz
            .iter()
            .map(|&f| {
                let mut mag_sq = 1.0_f64;
                for i in 0..4 {
                    mag_sq *= self.coeffs[i][0].mag_sq_at(f as f64, self.sample_rate);
                    mag_sq *= self.coeffs[i][1].mag_sq_at(f as f64, self.sample_rate);
                }
                (10.0 * mag_sq.max(1.0e-12).log10()) as f32
            })
            .collect()
    }
}
