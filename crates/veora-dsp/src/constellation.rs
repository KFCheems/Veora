//! Voice Constellation: continuous multi-voice gravitational timbre field.
//!
//! Every voice (RVC v2 neural checkpoint, reference dry vocal, or built-in physical vocal-tract
//! archetype) becomes a Star located by its acoustic fingerprint `(brightness_x, register_y)`.
//! Moving an actor's Identity Orb across the constellation computes smooth Gaussian RBF blend
//! weights for both real-time physical morphing and multi-star neural synthesis.

use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::{extract_f0_yin_fft, AudioBuffer, DspError, MorphParams, EPSILON_F32, F0_HOP_SAMPLES};

/// Compact spectral-envelope resolution stored per voice star (mapped across 0..nyquist).
pub const CEPSTRAL_BINS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceFingerprint {
    /// Normalized spectral brightness (`0.0` dark/warm .. `1.0` bright/crystalline).
    pub brightness_x: f32,
    /// Normalized pitch register (`0.0` deep bass/baritone .. `1.0` high soprano).
    pub register_y: f32,
    pub median_midi: Option<f32>,
    pub centroid_hz: f32,
    pub breathiness: f32,
    /// Smooth 64-bin log-magnitude cepstral envelope.
    pub cepstral_env: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchetypeStarSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub color: &'static str,
    pub x: f32,
    pub y: f32,
    pub formant_shift: f32,
    pub cepstral_env: Vec<f32>,
}

fn synth_archetype_envelope(f1_bin: f32, f2_bin: f32, f3_bin: f32, tilt: f32) -> Vec<f32> {
    let mut env = vec![0.0_f32; CEPSTRAL_BINS];
    for (k, val) in env.iter_mut().enumerate() {
        let kf = k as f32;
        let g1 = (-((kf - f1_bin) / 2.2).powi(2)).exp() * 1.15;
        let g2 = (-((kf - f2_bin) / 3.8).powi(2)).exp() * 0.85;
        let g3 = (-((kf - f3_bin) / 4.5).powi(2)).exp() * 0.65;
        let spectral_tilt = (kf / CEPSTRAL_BINS as f32) * tilt;
        *val = g1 + g2 + g3 + spectral_tilt;
    }
    // Zero-mean normalize so cross-voice envelope ratios stay cleanly balanced.
    let mean = env.iter().sum::<f32>() / CEPSTRAL_BINS as f32;
    for v in &mut env {
        *v -= mean;
    }
    env
}

/// Four built-in physical vocal-tract archetype Stars anchoring the Voice Constellation.
pub fn builtin_voice_archetypes() -> Vec<ArchetypeStarSpec> {
    vec![
        ArchetypeStarSpec {
            id: "archetype-crystal-soprano",
            name: "Crystal Soprano",
            color: "#46d6c9",
            x: 0.78,
            y: 0.82,
            formant_shift: 1.14,
            cepstral_env: synth_archetype_envelope(2.2, 6.2, 11.2, 0.32),
        },
        ArchetypeStarSpec {
            id: "archetype-velvet-alto",
            name: "Velvet Alto",
            color: "#f0a34b",
            x: 0.36,
            y: 0.48,
            formant_shift: 0.96,
            cepstral_env: synth_archetype_envelope(1.6, 4.3, 8.6, -0.35),
        },
        ArchetypeStarSpec {
            id: "archetype-obsidian-baritone",
            name: "Obsidian Baritone",
            color: "#9b7bf7",
            x: 0.24,
            y: 0.18,
            formant_shift: 0.82,
            cepstral_env: synth_archetype_envelope(1.2, 3.2, 7.0, -0.68),
        },
        ArchetypeStarSpec {
            id: "archetype-airy-whisper",
            name: "Airy Whisper",
            color: "#e8647c",
            x: 0.84,
            y: 0.34,
            formant_shift: 1.05,
            cepstral_env: synth_archetype_envelope(1.7, 5.2, 13.0, 0.62),
        },
    ]
}

fn extract_cepstral_env_64(mono: &[f32], nfft: usize) -> (Vec<f32>, f32) {
    let bins = nfft / 2 + 1;
    let hop = nfft / 4;
    if mono.len() < nfft {
        return (vec![0.0_f32; CEPSTRAL_BINS], 1800.0);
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
    let mut num_c = 0.0_f64;
    let mut den_c = 0.0_f64;

    let mut pos = 0usize;
    while pos + nfft <= mono.len() {
        let mut energy = 0.0_f32;
        for i in 0..nfft {
            let s = mono[pos + i];
            energy += s * s;
            buf[i] = Complex::new(s * win[i], 0.0);
        }
        if (energy / nfft as f32).sqrt() > 0.008 {
            fft_fwd.process(&mut buf);
            for (k, c) in buf.iter().take(bins).enumerate() {
                let mag = c.norm();
                avg_log_mag[k] += (mag + 1.0e-5).ln() as f64;
                num_c += (k as f64) * (mag as f64);
                den_c += mag as f64;
            }
            frames_used += 1;
        }
        pos += hop;
    }

    if frames_used == 0 {
        return (vec![0.0_f32; CEPSTRAL_BINS], 1800.0);
    }

    let centroid_bin = if den_c > 1.0e-9 { num_c / den_c } else { 0.0 };
    let centroid_hz = (centroid_bin * 24_000.0 / (bins - 1).max(1) as f64) as f32;

    // Lifter real cepstrum to isolate smooth vocal-tract formant envelope.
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
    let lifter = 32usize;
    for c in buf.iter_mut().take(nfft - lifter + 1).skip(lifter) {
        *c = Complex::new(0.0, 0.0);
    }
    fft_fwd.process(&mut buf);

    let full_env: Vec<f32> = buf.iter().take(bins).map(|c| c.re).collect();
    let mut env_64 = vec![0.0_f32; CEPSTRAL_BINS];
    for (i, dst) in env_64.iter_mut().enumerate() {
        let t = i as f32 / (CEPSTRAL_BINS - 1) as f32;
        let idx = (t * (bins - 1) as f32).clamp(0.0, (bins - 1) as f32);
        let i0 = idx.floor() as usize;
        let i1 = (i0 + 1).min(bins - 1);
        let frac = idx - i0 as f32;
        *dst = full_env[i0] * (1.0 - frac) + full_env[i1] * frac;
    }
    let mean = env_64.iter().sum::<f32>() / CEPSTRAL_BINS as f32;
    for v in &mut env_64 {
        *v -= mean;
    }
    (env_64, centroid_hz)
}

/// Analyze any vocal buffer into a normalized Constellation acoustic fingerprint.
pub fn extract_voice_fingerprint(buf: &AudioBuffer) -> VoiceFingerprint {
    let mono = buf.to_mono_vec();
    let (env_64, raw_centroid_hz) = extract_cepstral_env_64(&mono, 2048);
    // Scale centroid to actual buffer sample rate.
    let centroid_hz = (raw_centroid_hz * (buf.sample_rate as f32 / 48_000.0)).clamp(150.0, 14_000.0);
    let pitch = extract_f0_yin_fft(&mono, buf.sample_rate, F0_HOP_SAMPLES, 65.0, 1050.0);
    let median_midi = pitch.median_voiced_midi();

    let total_f = pitch.f0_hz.len().max(1) as f32;
    let voiced_f = pitch.f0_hz.iter().filter(|&&f| f > 45.0).count() as f32;
    let breathiness = (1.0 - voiced_f / total_f).clamp(0.0, 1.0);

    // Map spectral centroid (900..5200 Hz) -> brightness_x in [0.06, 0.94].
    let brightness_x = ((centroid_hz - 900.0) / 4300.0).clamp(0.06, 0.94);
    // Map median MIDI (42..76 ~ F#2..E5) -> register_y in [0.06, 0.94].
    let register_y = median_midi
        .map(|m| ((m - 42.0) / 34.0).clamp(0.06, 0.94))
        .unwrap_or(0.5);

    VoiceFingerprint {
        brightness_x,
        register_y,
        median_midi,
        centroid_hz,
        breathiness,
        cepstral_env: env_64,
    }
}

/// Compute normalized Gaussian RBF gravitational weights from an actor's Identity Orb `(orb_x, orb_y)`
/// to every Star in the Voice Constellation. Snaps exactly to `1.0` when within `0.025` of a Star.
pub fn compute_constellation_weights(
    orb_x: f32,
    orb_y: f32,
    stars: &[(String, f32, f32)],
) -> Vec<(String, f32)> {
    if stars.is_empty() {
        return Vec::new();
    }
    let ox = orb_x.clamp(0.0, 1.0);
    let oy = orb_y.clamp(0.0, 1.0);

    let mut closest_idx = None;
    let mut closest_d = f32::MAX;
    for (idx, (_, sx, sy)) in stars.iter().enumerate() {
        let d = ((ox - sx).powi(2) + (oy - sy).powi(2)).sqrt();
        if d < closest_d {
            closest_d = d;
            closest_idx = Some(idx);
        }
    }
    if closest_d < 0.025 {
        if let Some(ci) = closest_idx {
            return stars
                .iter()
                .enumerate()
                .map(|(i, (id, _, _))| (id.clone(), if i == ci { 1.0 } else { 0.0 }))
                .collect();
        }
    }

    let sigma_sq = 0.085_f32; // ~0.29 radius gravitational field
    let mut raw = Vec::with_capacity(stars.len());
    let mut sum = 0.0_f32;
    for (id, sx, sy) in stars {
        let dist_sq = (ox - sx).powi(2) + (oy - sy).powi(2);
        let w = (-dist_sq / (2.0 * sigma_sq)).exp();
        sum += w;
        raw.push((id.clone(), w));
    }
    if sum <= 1.0e-8 {
        let eq = 1.0 / stars.len() as f32;
        return raw.into_iter().map(|(id, _)| (id, eq)).collect();
    }
    for (_, w) in &mut raw {
        *w /= sum;
    }
    raw
}

fn resample_env(env: &[f32], bins: usize) -> Vec<f32> {
    if env.is_empty() {
        return vec![0.0_f32; bins];
    }
    let mut out = vec![0.0_f32; bins];
    let last_in = (env.len() - 1) as f32;
    let last_out = (bins - 1).max(1) as f32;
    for (k, dst) in out.iter_mut().enumerate() {
        let idx = (k as f32 / last_out) * last_in;
        let i0 = idx.floor() as usize;
        let i1 = (i0 + 1).min(env.len() - 1);
        let frac = idx - i0 as f32;
        *dst = env[i0] * (1.0 - frac) + env[i1] * frac;
    }
    out
}

/// Pure-Rust continuous N-star constellation vocal morpher with optional per-frame
/// glottal tension / breath / body curve modulation (used for deterministic synthesis
/// and zero-latency DSP fallback when neural checkpoints are absent).
#[allow(clippy::too_many_arguments)]
pub fn morph_vocal_constellation(
    source_vocal: &AudioBuffer,
    weighted_envelopes: &[(&[f32], f32)],
    source_f0_hz: &[f32],
    target_f0_hz: &[f32],
    tension_curve: Option<&[f32]>,
    breath_curve: Option<&[f32]>,
    body_curve: Option<&[f32]>,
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

    let (src_env_64, _) = extract_cepstral_env_64(&mono, nfft);
    let src_env = resample_env(&src_env_64, bins);

    // Blend N constellation star envelopes by their RBF weights.
    let mut blended_64 = vec![0.0_f32; CEPSTRAL_BINS];
    let mut w_sum = 0.0_f32;
    for (env, w) in weighted_envelopes {
        if *w <= 1.0e-5 || env.is_empty() {
            continue;
        }
        let res = resample_env(env, CEPSTRAL_BINS);
        for (dst, r) in blended_64.iter_mut().zip(res.iter()) {
            *dst += *r * *w;
        }
        w_sum += *w;
    }
    let ref_env = if w_sum > 1.0e-5 {
        for v in &mut blended_64 {
            *v /= w_sum;
        }
        resample_env(&blended_64, bins)
    } else {
        src_env.clone()
    };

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
    let base_formant = params.formant_shift.clamp(0.70, 1.40);
    let blend = params.timbre_blend.clamp(0.0, 1.0);
    let protect = params.protect.clamp(0.0, 0.5);
    let f0_hop = params.f0_hop_samples.max(1);
    let expected_dphase: Vec<f32> = (0..bins)
        .map(|k| 2.0 * PI * k as f32 * hop as f32 / nfft as f32)
        .collect();

    let mut pos = 0usize;
    let mut rng: u32 = 0xC057_E11A;
    while pos < frames {
        let center = pos + nfft / 2;
        let f0_idx = center / f0_hop;
        let src_f0 = source_f0_hz.get(f0_idx).copied().unwrap_or(0.0);
        let tgt_f0 = target_f0_hz.get(f0_idx).copied().unwrap_or(0.0);
        let tension = tension_curve
            .and_then(|c| c.get(f0_idx).copied())
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0);
        let breath = breath_curve
            .and_then(|c| c.get(f0_idx).copied())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let body = body_curve
            .and_then(|c| c.get(f0_idx).copied())
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0);

        let voiced = src_f0 > 45.0 && tgt_f0 > 45.0;
        let pitch_ratio = if voiced {
            (tgt_f0 / src_f0).clamp(0.45, 2.25)
        } else {
            1.0 + (default_ratio - 1.0) * (1.0 - protect * 1.8).clamp(0.0, 1.0)
        };
        let formant_shift = (base_formant * (1.0 - body * 0.14)).clamp(0.70, 1.42);

        let mut in_energy = 0.0_f32;
        for i in 0..nfft {
            let s = if pos + i < frames { mono[pos + i] } else { 0.0 };
            in_energy += s * s;
            in_buf[i] = Complex::new(s * win[i], 0.0);
        }
        fft_fwd.process(&mut in_buf);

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

        let mut new_mag = vec![0.0_f32; bins];
        let mut new_dphase = vec![0.0_f32; bins];
        for k in 0..bins {
            let src_k = k as f32 / pitch_ratio;
            let k0 = src_k.floor() as isize;
            if k0 >= 0 && (k0 as usize) + 1 < bins {
                let u = k0 as usize;
                let frac = src_k - u as f32;
                new_mag[k] = mag[u] * (1.0 - frac) + mag[u + 1] * frac;
                new_dphase[k] =
                    (true_dphase[u] * (1.0 - frac) + true_dphase[u + 1] * frac) * pitch_ratio;
            }
        }

        if voiced || blend > 0.0 {
            let timbre_strength = if voiced {
                blend
            } else {
                blend * (1.0 - protect) * 0.4
            };
            for k in 0..bins {
                let env_k = (k as f32 / formant_shift).clamp(0.0, (bins - 1) as f32);
                let ek0 = env_k.floor() as usize;
                let ek1 = (ek0 + 1).min(bins - 1);
                let ef = env_k - ek0 as f32;
                let r_e = ref_env[ek0] * (1.0 - ef) + ref_env[ek1] * ef;
                let s_e = src_env[k];
                // Subtle tension cry spectral tilt (+3 kHz emphasis).
                let freq_norm = k as f32 / (bins - 1) as f32;
                let cry_tilt = tension * (freq_norm - 0.12).clamp(-0.2, 0.6) * 0.42;
                let log_gain = ((r_e - s_e) * timbre_strength + cry_tilt).clamp(-1.35, 1.35);
                new_mag[k] *= log_gain.exp();
            }
        }

        // Aspiration turbulence blend in upper band when phrase breath curve rises.
        if breath > 0.05 && in_energy > 1.0e-5 {
            let low_k = (bins * 2200) / (sr as usize / 2).max(2201);
            let high_k = ((bins * 8500) / (sr as usize / 2).max(8501)).min(bins);
            for mag_bin in new_mag.iter_mut().take(high_k).skip(low_k) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                let noise = ((rng as f32) / u32::MAX as f32) * 2.0 - 1.0;
                *mag_bin *= (1.0 + noise * breath * 0.28).max(0.2);
            }
        }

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

    if source_vocal.num_channels() >= 2 {
        AudioBuffer::from_planar(sr, vec![final_mono.clone(), final_mono])
    } else {
        AudioBuffer::from_planar(sr, vec![final_mono])
    }
}
