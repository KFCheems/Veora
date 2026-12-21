use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};

use crate::linear_to_db;

pub const SPECTRUM_BANDS: usize = 64;

/// Zero-allocation 64-band log-spaced FFT spectrum analyzer (`20 Hz - 20 kHz`) with smooth ballistics.
pub struct SpectrumAnalyzer {
    nfft: usize,
    ring: Vec<f32>,
    write_pos: usize,
    window: Vec<f32>,
    fft_buf: Vec<Complex<f32>>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    band_ranges: Vec<(usize, usize)>,
    levels_db: [f32; SPECTRUM_BANDS],
    samples_since_fft: usize,
}

impl SpectrumAnalyzer {
    pub fn new(sample_rate: u32) -> Self {
        let nfft = 2048usize;
        let sr = sample_rate.max(1) as f32;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(nfft);
        let window: Vec<f32> = (0..nfft)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos())
            .collect();

        let min_f = 24.0_f32;
        let max_f = (sr * 0.48).min(20_000.0);
        let ratio = max_f / min_f;
        let mut band_ranges = Vec::with_capacity(SPECTRUM_BANDS);
        for b in 0..SPECTRUM_BANDS {
            let f0 = min_f * ratio.powf(b as f32 / SPECTRUM_BANDS as f32);
            let f1 = min_f * ratio.powf((b + 1) as f32 / SPECTRUM_BANDS as f32);
            let k0 = ((f0 * nfft as f32 / sr).floor() as usize).clamp(1, nfft / 2 - 1);
            let k1 = ((f1 * nfft as f32 / sr).ceil() as usize).clamp(k0 + 1, nfft / 2);
            band_ranges.push((k0, k1));
        }

        Self {
            nfft,
            ring: vec![0.0; nfft],
            write_pos: 0,
            window,
            fft_buf: vec![Complex::new(0.0, 0.0); nfft],
            fft,
            band_ranges,
            levels_db: [-90.0; SPECTRUM_BANDS],
            samples_since_fft: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
        self.levels_db.fill(-90.0);
        self.samples_since_fft = 0;
    }

    #[inline]
    pub fn push_mono(&mut self, sample: f32) {
        self.ring[self.write_pos] = sample;
        self.write_pos = (self.write_pos + 1) % self.nfft;
        self.samples_since_fft += 1;
        if self.samples_since_fft >= 512 {
            self.samples_since_fft = 0;
            self.compute();
        }
    }

    fn compute(&mut self) {
        for i in 0..self.nfft {
            let idx = (self.write_pos + i) % self.nfft;
            self.fft_buf[i] = Complex::new(self.ring[idx] * self.window[i], 0.0);
        }
        self.fft.process(&mut self.fft_buf);

        let scale = 2.0 / (self.nfft as f32 * 0.5); // Hann coherent gain compensation
        for (b, &(k0, k1)) in self.band_ranges.iter().enumerate() {
            let mut max_mag = 0.0_f32;
            for c in self.fft_buf.iter().take(k1).skip(k0) {
                let m = c.norm() * scale;
                if m > max_mag {
                    max_mag = m;
                }
            }
            let db = linear_to_db(max_mag).clamp(-90.0, 6.0);
            if db > self.levels_db[b] {
                self.levels_db[b] = self.levels_db[b] * 0.25 + db * 0.75;
            } else {
                self.levels_db[b] = self.levels_db[b] * 0.84 + db * 0.16;
            }
        }
    }

    pub fn bands_db(&self) -> &[f32; SPECTRUM_BANDS] {
        &self.levels_db
    }
}

/// Stereo phase correlation meter (`-1.0` out-of-phase, `0.0` wide, `+1.0` mono coherent).
#[derive(Debug, Clone)]
pub struct StereoCorrelationMeter {
    num: f64,
    ll: f64,
    rr: f64,
    coeff: f64,
    value: f32,
}

impl StereoCorrelationMeter {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f64;
        Self {
            num: 0.0,
            ll: 0.0,
            rr: 0.0,
            coeff: (-1.0 / (sr * 0.12)).exp(),
            value: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.num = 0.0;
        self.ll = 0.0;
        self.rr = 0.0;
        self.value = 1.0;
    }

    #[inline]
    pub fn push_stereo(&mut self, left: f32, right: f32) {
        let l = left as f64;
        let r = right as f64;
        let c = self.coeff;
        self.num = self.num * c + (l * r) * (1.0 - c);
        self.ll = self.ll * c + (l * l) * (1.0 - c);
        self.rr = self.rr * c + (r * r) * (1.0 - c);
        let denom = (self.ll * self.rr).sqrt();
        self.value = if denom > 1.0e-10 {
            (self.num / denom).clamp(-1.0, 1.0) as f32
        } else {
            1.0
        };
    }

    #[inline]
    pub fn value(&self) -> f32 {
        self.value
    }
}
