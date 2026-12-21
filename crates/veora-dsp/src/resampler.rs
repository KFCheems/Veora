use crate::{AudioBuffer, DspError};

/// Modified Bessel function of the first kind, order 0 (`I0(x)`), for Kaiser window synthesis.
#[inline]
pub(crate) fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = x * 0.5;
    let half_x_sq = half_x * half_x;
    for k in 1..40 {
        term *= half_x_sq / ((k * k) as f64);
        sum += term;
        if term < sum * 1.0e-16 {
            break;
        }
    }
    sum
}

/// Kaiser-windowed sinc prototype kernel value.
#[inline]
pub(crate) fn sinc(x: f64) -> f64 {
    if x.abs() < 1.0e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// High-precision Kaiser-windowed polyphase Sinc resampler with `f64` tap synthesis
/// and explicit group-delay (PDC) reporting.
///
/// Uses `num_phases = 256` with linear tap interpolation between adjacent phases, yielding
/// sub-120 dB alias rejection and smooth arbitrary ratio support (e.g., 44.1 kHz <-> 48 kHz,
/// 48 kHz <-> 16 kHz, 96 kHz -> 48 kHz).
pub struct PolyphaseSincResampler {
    in_sr: u32,
    out_sr: u32,
    taps_per_phase: usize,
    num_phases: usize,
    /// Flattened phase table: `[phase][tap]`.
    phases: Vec<Vec<f64>>,
    ratio: f64, // in_sr / out_sr (input samples consumed per output sample)
    half_taps: usize,
}

impl PolyphaseSincResampler {
    /// Construct a resampler. Recommended `taps_per_phase`: 64 (fast/clean) or 128 (mastering).
    pub fn new(in_sr: u32, out_sr: u32, taps_per_phase: usize) -> Result<Self, DspError> {
        if in_sr == 0 || out_sr == 0 {
            return Err(DspError::InvalidSampleRate(if in_sr == 0 { in_sr } else { out_sr }));
        }
        let taps = taps_per_phase.max(16) & !1; // force even
        let half_taps = taps / 2;
        let num_phases = 256usize;
        let beta = 10.0_f64; // ~100-120 dB stopband attenuation
        let inv_i0_beta = 1.0 / bessel_i0(beta);
        let cutoff = (out_sr as f64 / in_sr as f64).min(1.0) * 0.94;

        let mut phases = Vec::with_capacity(num_phases + 1);
        for p in 0..=num_phases {
            let frac = p as f64 / num_phases as f64;
            let mut kernel = Vec::with_capacity(taps);
            let mut sum = 0.0_f64;
            for t in 0..taps {
                let x = (t as f64 - (half_taps as f64 - 1.0)) - frac;
                let window_pos = x / half_taps as f64;
                let w = if window_pos.abs() >= 1.0 {
                    0.0
                } else {
                    bessel_i0(beta * (1.0 - window_pos * window_pos).max(0.0).sqrt()) * inv_i0_beta
                };
                let h = cutoff * sinc(cutoff * x) * w;
                kernel.push(h);
                sum += h;
            }
            if sum.abs() > 1.0e-12 {
                let inv_sum = 1.0 / sum;
                for h in &mut kernel {
                    *h *= inv_sum;
                }
            }
            phases.push(kernel);
        }

        Ok(Self {
            in_sr,
            out_sr,
            taps_per_phase: taps,
            num_phases,
            phases,
            ratio: in_sr as f64 / out_sr as f64,
            half_taps,
        })
    }

    /// Filter group delay in input samples.
    #[inline]
    pub fn pdc_input_samples(&self) -> usize {
        self.half_taps - 1
    }

    /// Filter group delay in output samples.
    #[inline]
    pub fn pdc_output_samples(&self) -> f64 {
        (self.half_taps - 1) as f64 / self.ratio
    }

    /// Resample a single mono channel with phase-centered zero-latency output trimming.
    pub fn process_mono(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.in_sr == self.out_sr {
            return input.to_vec();
        }
        let out_len = ((input.len() as f64) * (self.out_sr as f64) / (self.in_sr as f64))
            .round()
            .max(1.0) as usize;
        let mut out = vec![0.0_f32; out_len];
        let taps = self.taps_per_phase;
        let half_minus_1 = (self.half_taps - 1) as isize;
        let in_len = input.len() as isize;
        let num_phases_f = self.num_phases as f64;

        for (i, dst) in out.iter_mut().enumerate() {
            let pos = i as f64 * self.ratio;
            let base = pos.floor() as isize;
            let frac = pos - base as f64;

            let phase_pos = frac * num_phases_f;
            let p0 = phase_pos.floor() as usize;
            let p_alpha = phase_pos - p0 as f64;
            let p1 = (p0 + 1).min(self.num_phases);
            let k0 = &self.phases[p0];
            let k1 = &self.phases[p1];

            let start = base - half_minus_1;
            let mut acc = 0.0_f64;

            // Fast interior path without bounds checks
            if start >= 0 && start + (taps as isize) <= in_len {
                let s = &input[start as usize..(start as usize + taps)];
                for t in 0..taps {
                    let h = k0[t] + (k1[t] - k0[t]) * p_alpha;
                    acc += (s[t] as f64) * h;
                }
            } else {
                for t in 0..taps {
                    let idx = start + t as isize;
                    let sample = if idx >= 0 && idx < in_len {
                        input[idx as usize] as f64
                    } else {
                        0.0
                    };
                    let h = k0[t] + (k1[t] - k0[t]) * p_alpha;
                    acc += sample * h;
                }
            }
            *dst = acc as f32;
        }
        out
    }

    /// Resample an entire planar `AudioBuffer`.
    pub fn process_buffer(&self, buffer: &AudioBuffer) -> Result<AudioBuffer, DspError> {
        if buffer.sample_rate == self.out_sr {
            return Ok(buffer.clone());
        }
        let channels = buffer
            .channels
            .iter()
            .map(|ch| self.process_mono(ch))
            .collect();
        AudioBuffer::from_planar(self.out_sr, channels)
    }
}

/// Convenience function using a 128-tap mastering-grade Kaiser polyphase sinc resampler.
pub fn resample_buffer(buffer: &AudioBuffer, target_sr: u32) -> Result<AudioBuffer, DspError> {
    if buffer.sample_rate == target_sr {
        return Ok(buffer.clone());
    }
    let resampler = PolyphaseSincResampler::new(buffer.sample_rate, target_sr, 128)?;
    resampler.process_buffer(buffer)
}
