use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::{AudioBuffer, DspError, EPSILON_F32};

/// Parameters for the built-in zero-weight Acoustic Voice Morpher DSP engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphParams {
    pub semitones: f32,
    /// Consonant/unvoiced protection (`0.0..=0.5`, higher preserves original articulation).
    pub protect: f32,
    /// Formant/timbre shift multiplier (`0.75..=1.35`, automatically influenced by reference).
    pub formant_shift: f32,
    /// Timbre transfer blend from reference dry vocal (`0.0..=1.0`).
    pub timbre_blend: f32,
    /// Hop size corresponding to `target_f0_hz` (usually 480 @ 48 kHz).
    pub f0_hop_samples: usize,
}

impl Default for MorphParams {
    fn default() -> Self {
        Self {
            semitones: 0.0,
            protect: 0.33,
            formant_shift: 1.0,
            timbre_blend: 0.72,
            f0_hop_samples: 480,
        }
    }
}

/// Extract a smooth cepstral log-magnitude spectral envelope from a vocal signal.
fn extract_cepstral_envelope(mono: &[f32], nfft: usize, liftering_order: usize) -> Vec<f32> {
    let bins = nfft / 2 + 1;
    let hop = nfft / 4;
    if mono.len() < nfft {
        return vec![0.0_f32; bins];
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let win: Vec<f32> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos())
        .collect();

    let mut avg_log_mag = vec![0.0_f64; bins];
    let mut frames_used = 0usize;
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];

    let mut pos = 0usize;
    while pos + nfft <= mono.len() {
        let mut energy = 0.0_f32;
        for i in 0..nfft {
            let s = mono[pos + i];
            energy += s * s;
            buf[i] = Complex::new(s * win[i], 0.0);
        }
        let rms = (energy / nfft as f32).sqrt();
        if rms > 0.01 {
            fft_fwd.process(&mut buf);
            for (k, c) in buf.iter().take(bins).enumerate() {
                avg_log_mag[k] += (c.norm() + 1.0e-5).ln() as f64;
            }
            frames_used += 1;
        }
        pos += hop;
    }

    if frames_used == 0 {
        return vec![0.0_f32; bins];
    }

    // Build symmetric log-spectrum -> IFFT -> real cepstrum lifter -> FFT back to smooth envelope.
    for k in 0..bins {
        let v = (avg_log_mag[k] / frames_used as f64) as f32;
        buf[k] = Complex::new(v, 0.0);
        if k > 0 && k < nfft / 2 {
            buf[nfft - k] = Complex::new(v, 0.0);
        }
    }
    fft_inv.process(&mut buf);
    let inv_n = 1.0 / nfft as f32;
    for c in &mut buf {
        *c *= inv_n;
    }

    for c in buf.iter_mut().take(nfft - liftering_order + 1).skip(liftering_order) {
        *c = Complex::new(0.0, 0.0);
    }
    fft_fwd.process(&mut buf);
    buf.iter().take(bins).map(|c| c.re).collect()
}

/// Built-in zero-weight Acoustic Voice Morpher.
/// Performs phase-vocoder pitch shifting guided by `source_f0_hz` / `target_f0_hz`,
/// smooth cepstral spectral-envelope (formant/timbre) transfer from `reference_vocal`,
/// consonant transient preservation (`protect`), and frame-wise RMS matching.
pub fn morph_vocal_acoustic(
    source_vocal: &AudioBuffer,
    reference_vocal: Option<&AudioBuffer>,
    source_f0_hz: &[f32],
    target_f0_hz: &[f32],
    params: &MorphParams,
) -> Result<AudioBuffer, DspError> {
    if source_vocal.num_frames() == 0 {
        return Err(DspError::EmptyBuffer);
    }
    let sr = source_vocal.sample_rate;
    let frames = source_vocal.num_frames();
    let mono = source_vocal.to_mono_vec();

    let nfft = 2048usize;
    let hop = 512usize;
    let bins = nfft / 2 + 1;
    let lifter = 34usize;

    // Extract source and optional reference cepstral spectral envelopes.
    let src_env = extract_cepstral_envelope(&mono, nfft, lifter);
    let ref_env = reference_vocal
        .map(|r| extract_cepstral_envelope(&r.to_mono_vec(), nfft, lifter))
        .unwrap_or_else(|| src_env.clone());

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let win: Vec<f32> = (0..nfft)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos()).sqrt())
        .collect();

    let mut out = vec![0.0_f32; frames + nfft];
    let mut norm = vec![0.0_f32; frames + nfft];

    let mut in_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut out_spec = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut prev_phase = vec![0.0_f32; bins];
    let mut synth_phase = vec![0.0_f32; bins];

    let default_ratio = 2.0_f32.powf(params.semitones / 12.0);
    let formant_shift = params.formant_shift.clamp(0.70, 1.40);
    let blend = params.timbre_blend.clamp(0.0, 1.0);
    let protect = params.protect.clamp(0.0, 0.5);
    let f0_hop = params.f0_hop_samples.max(1);
    let expected_dphase: Vec<f32> = (0..bins)
        .map(|k| 2.0 * PI * k as f32 * hop as f32 / nfft as f32)
        .collect();

    let mut pos = 0usize;
    while pos < frames {
        // Determine exact frame pitch ratio from user-edited F0 contour vs source F0.
        let center_sample = pos + nfft / 2;
        let f0_idx = center_sample / f0_hop;
        let src_f0 = source_f0_hz.get(f0_idx).copied().unwrap_or(0.0);
        let tgt_f0 = target_f0_hz.get(f0_idx).copied().unwrap_or(0.0);
        let voiced = src_f0 > 45.0 && tgt_f0 > 45.0;
        let pitch_ratio = if voiced {
            (tgt_f0 / src_f0).clamp(0.45, 2.25)
        } else {
            // Unvoiced consonants stay mostly unshifted when protect is enabled.
            1.0 + (default_ratio - 1.0) * (1.0 - protect * 1.8).clamp(0.0, 1.0)
        };

        let mut in_energy = 0.0_f32;
        for i in 0..nfft {
            let s = if pos + i < frames { mono[pos + i] } else { 0.0 };
            in_energy += s * s;
            in_buf[i] = Complex::new(s * win[i], 0.0);
        }
        fft_fwd.process(&mut in_buf);

        // Compute instantaneous frequencies & magnitudes from analysis frame.
        let mut mag = vec![0.0_f32; bins];
        let mut true_dphase = vec![0.0_f32; bins];
        for k in 0..bins {
            let c = in_buf[k];
            mag[k] = c.norm();
            let ph = c.im.atan2(c.re);
            let mut dp = ph - prev_phase[k] - expected_dphase[k];
            prev_phase[k] = ph;
            dp -= (dp / (2.0 * PI)).round() * (2.0 * PI);
            true_dphase[k] = expected_dphase[k] + dp;
        }

        // Shift bins by pitch_ratio with phase accumulation & reference spectral-envelope transfer.
        let mut new_mag = vec![0.0_f32; bins];
        let mut new_dphase = vec![0.0_f32; bins];
        for k in 0..bins {
            let src_k = k as f32 / pitch_ratio;
            let k0 = src_k.floor() as isize;
            if k0 >= 0 && (k0 as usize) + 1 < bins {
                let u = k0 as usize;
                let frac = src_k - u as f32;
                new_mag[k] = mag[u] * (1.0 - frac) + mag[u + 1] * frac;
                new_dphase[k] = (true_dphase[u] * (1.0 - frac) + true_dphase[u + 1] * frac) * pitch_ratio;
            }
        }

        // Apply formant shift & cepstral timbre ratio clamped to [-12 dB, +12 dB] for natural sound.
        if voiced || blend > 0.0 {
            let timbre_strength = if voiced { blend } else { blend * (1.0 - protect) * 0.4 };
            for k in 0..bins {
                let env_k = (k as f32 / formant_shift).clamp(0.0, (bins - 1) as f32);
                let ek0 = env_k.floor() as usize;
                let ek1 = (ek0 + 1).min(bins - 1);
                let ef = env_k - ek0 as f32;
                let r_e = ref_env[ek0] * (1.0 - ef) + ref_env[ek1] * ef;
                let s_e = src_env[k];
                let log_gain = ((r_e - s_e) * timbre_strength).clamp(-1.38, 1.38); // ~ +/- 12 dB
                new_mag[k] *= log_gain.exp();
            }
        }

        // Mild consonant clarity blend on unvoiced high-frequency energy.
        if !voiced && protect > 0.01 {
            let mix_orig = (protect * 1.4).clamp(0.0, 0.85);
            for k in 0..bins {
                new_mag[k] = new_mag[k] * (1.0 - mix_orig) + mag[k] * mix_orig;
            }
        }

        for k in 0..bins {
            synth_phase[k] += new_dphase[k];
            let (s, c) = synth_phase[k].sin_cos();
            let v = Complex::new(new_mag[k] * c, new_mag[k] * s);
            out_spec[k] = v;
            if k > 0 && k < nfft / 2 {
                out_spec[nfft - k] = v.conj();
            }
        }

        fft_inv.process(&mut out_spec);
        let inv_n = 1.0 / nfft as f32;

        // Frame-wise RMS matching preserves exact singing dynamics.
        let mut out_energy = 0.0_f32;
        for i in 0..nfft {
            let y = out_spec[i].re * inv_n * win[i];
            out_energy += y * y;
        }
        let rms_gain = if out_energy > EPSILON_F32 && in_energy > EPSILON_F32 {
            (in_energy / out_energy).sqrt().clamp(0.25, 4.0)
        } else {
            1.0
        };

        for i in 0..nfft {
            let y = out_spec[i].re * inv_n * win[i] * rms_gain;
            out[pos + i] += y;
            norm[pos + i] += win[i] * win[i];
        }

        pos += hop;
    }

    let mut final_mono = vec![0.0_f32; frames];
    for i in 0..frames {
        final_mono[i] = if norm[i] > 1.0e-5 {
            out[i] / norm[i]
        } else {
            out[i]
        };
    }

    // Return stereo planar buffer preserving source channel count.
    if source_vocal.num_channels() >= 2 {
        AudioBuffer::from_planar(sr, vec![final_mono.clone(), final_mono])
    } else {
        AudioBuffer::from_planar(sr, vec![final_mono])
    }
}
