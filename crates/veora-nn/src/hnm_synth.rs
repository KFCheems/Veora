//! Differentiable-style Neural Harmonic-Plus-Noise (HNM) Vocal Synthesizer.
//!
//! Replaces blurry phase-vocoder pitch shifting with true phase-continuous additive harmonics
//! colored in real time by multi-star latent-interpolated `VoiceDnaNet` vocal-tract predictions,
//! summed with a crisp aperiodic consonant/breath residual — AND supports `synthesize_from_void_phrase`
//! to sing directly from a melody ribbon with zero input audio!

use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};
use veora_dsp::{AudioBuffer, ExpressionParams, F0_HOP_SAMPLES};

use crate::distill::{bark_bin_freqs, bark_vowel_cepstrum, hz_to_bark, spectrum_to_bark_env};
use crate::voice_net::{VoiceDnaCapsule, VOICE_BARK_BINS, VOICE_GLOTTAL_DIM, VOICE_IN_DIM};
use crate::NnError;

const MAX_HARMONICS: usize = 56;

#[derive(Debug, Clone)]
pub struct HnmSynthParams {
    pub protect: f32,
    pub formant_shift: f32,
    pub vibrato_depth: f32,
    pub expression: ExpressionParams,
    pub f0_hop_samples: usize,
}

impl Default for HnmSynthParams {
    fn default() -> Self {
        Self {
            protect: 0.35,
            formant_shift: 1.0,
            vibrato_depth: 0.15,
            expression: ExpressionParams::default(),
            f0_hop_samples: F0_HOP_SAMPLES,
        }
    }
}

#[inline]
fn sample_bark_env(bark: &[f32; VOICE_BARK_BINS], freq_hz: f32, min_b: f32, max_b: f32) -> f32 {
    let norm = ((hz_to_bark(freq_hz) - min_b) / (max_b - min_b).max(1.0e-4)).clamp(0.0, 1.0);
    let idx = norm * (VOICE_BARK_BINS - 1) as f32;
    let i0 = idx.floor() as usize;
    let i1 = (i0 + 1).min(VOICE_BARK_BINS - 1);
    let frac = idx - i0 as f32;
    bark[i0] * (1.0 - frac) + bark[i1] * frac
}

/// Evaluate blended multi-star `VoiceDnaNet` vocal-tract envelope & glottal profile directly
/// in neural output space (eliminating comb filtering and phase cancellation between stars!).
fn predict_blended_voice(
    capsules: &[(&VoiceDnaCapsule, f32)],
    input: &[f32; VOICE_IN_DIM],
) -> ([f32; VOICE_BARK_BINS], [f32; VOICE_GLOTTAL_DIM], f32, f32) {
    let mut env = [0.0_f32; VOICE_BARK_BINS];
    let mut glottal = [0.0_f32; VOICE_GLOTTAL_DIM];
    let mut formant_scale = 0.0_f32;
    let mut vib_hz = 0.0_f32;
    let mut w_sum = 0.0_f32;

    for &(cap, w) in capsules {
        if w <= 1.0e-4 {
            continue;
        }
        let (e, g) = cap.net.forward(input);
        for k in 0..VOICE_BARK_BINS {
            env[k] += e[k] * w;
        }
        for k in 0..VOICE_GLOTTAL_DIM {
            glottal[k] += g[k] * w;
        }
        formant_scale += cap.meta.formant_scale * w;
        vib_hz += cap.meta.natural_vibrato_hz * w;
        w_sum += w;
    }

    if w_sum > 1.0e-5 {
        let inv = 1.0 / w_sum;
        for v in &mut env {
            *v *= inv;
        }
        for v in &mut glottal {
            *v *= inv;
        }
        (env, glottal, formant_scale * inv, vib_hz * inv)
    } else {
        (env, [0.75, 0.0, 0.5, 0.25], 1.0, 5.2)
    }
}

/// Synthesize a vocal phrase via pure-Rust Neural Harmonic-Plus-Noise (HNM) synthesis.
pub fn synthesize_hnm_phrase(
    source_vocal: &AudioBuffer,
    capsules: &[(&VoiceDnaCapsule, f32)],
    source_f0_hz: &[f32],
    target_f0_hz: &[f32],
    tension_curve: Option<&[f32]>,
    breath_curve: Option<&[f32]>,
    params: &HnmSynthParams,
) -> Result<AudioBuffer, NnError> {
    let frames = source_vocal.num_frames();
    if frames == 0 {
        return Err(NnError::EmptyAudio);
    }
    let sr = source_vocal.sample_rate;
    let sr_f = sr as f32;
    let hop = params.f0_hop_samples.max(120);
    let mono = source_vocal.to_mono_vec();

    let nfft = 2048usize;
    let bins = nfft / 2 + 1;
    let bark_freqs = bark_bin_freqs(VOICE_BARK_BINS);
    let min_b = hz_to_bark(70.0);
    let max_b = hz_to_bark(15_500.0);

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let win: Vec<f32> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos())
        .collect();
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut mag = vec![0.0_f32; bins];

    let mut out = vec![0.0_f32; frames];
    let mut phases = [0.0_f32; MAX_HARMONICS];
    let mut prev_amps = [0.0_f32; MAX_HARMONICS];
    let mut prev_f0 = 0.0_f32;
    let mut rng: u32 = 0x484E_4D56;
    let mut noise_hp_x1 = 0.0_f32;
    let mut noise_hp_y1 = 0.0_f32;
    let mut noise_lp_y1 = 0.0_f32;

    let num_hops = frames.div_ceil(hop);
    for h_idx in 0..num_hops {
        let start = h_idx * hop;
        let end = (start + hop).min(frames);
        let seg_len = end - start;
        if seg_len == 0 {
            continue;
        }

        // Gather centered analysis window for Bark envelope & vowel extraction.
        let center = start + seg_len / 2;
        let win_start = center.saturating_sub(nfft / 2);
        let mut in_e = 0.0_f32;
        for i in 0..nfft {
            let s = mono.get(win_start + i).copied().unwrap_or(0.0);
            fft_buf[i] = Complex::new(s * win[i], 0.0);
        }
        for &s in &mono[start..end] {
            in_e += s * s;
        }
        let frame_rms = (in_e / seg_len as f32).sqrt();
        fft_fwd.process(&mut fft_buf);
        for (k, c) in fft_buf.iter().take(bins).enumerate() {
            mag[k] = c.norm();
        }
        let src_bark = spectrum_to_bark_env(&mag, sr, &bark_freqs);
        let vowel = bark_vowel_cepstrum(&src_bark);

        let src_f0 = source_f0_hz.get(h_idx).copied().unwrap_or(0.0);
        let raw_tgt_f0 = target_f0_hz.get(h_idx).copied().unwrap_or(src_f0);
        let tension = (params.expression.tension
            + tension_curve.and_then(|c| c.get(h_idx)).copied().unwrap_or(0.0) * 0.75)
            .clamp(-1.0, 1.0);
        let breath_extra = (params.expression.breath
            + breath_curve.and_then(|c| c.get(h_idx)).copied().unwrap_or(0.0) * 0.65)
            .clamp(0.0, 1.0);
        let body = params.expression.body.clamp(-1.0, 1.0);

        let voiced = src_f0 > 45.0 && raw_tgt_f0 > 45.0 && frame_rms > 0.004;
        if !voiced {
            // Preserve crisp unvoiced consonants/breaths directly!
            let p_scale = (0.65 + params.protect * 0.7).clamp(0.5, 1.0);
            for i in 0..seg_len {
                out[start + i] = mono[start + i] * p_scale;
            }
            prev_amps.fill(0.0);
            prev_f0 = 0.0;
            continue;
        }

        // Evaluate blended neural VoiceDnaNet speaker coloration for this exact pitch & vowel.
        let tgt_midi = 69.0 + 12.0 * (raw_tgt_f0 / 440.0).log2();
        let mut nn_in = [0.0_f32; VOICE_IN_DIM];
        nn_in[0] = ((tgt_midi - 56.0) / 16.0).clamp(-1.8, 1.8);
        nn_in[1] = ((frame_rms.max(1.0e-4).log10() + 2.2) / 1.5).clamp(0.0, 1.5);
        nn_in[2] = 1.0;
        nn_in[3] = tension * 0.6;
        nn_in[4..18].copy_from_slice(&vowel);

        let (tgt_bark, tgt_glottal, star_formant, vib_hz) = predict_blended_voice(capsules, &nn_in);
        let eff_formant = (params.formant_shift * star_formant * (1.0 - body * 0.14)).clamp(0.68, 1.48);
        let target_hnr = tgt_glottal[0].clamp(0.25, 0.96);

        // Gentle target natural vibrato micro-modulation.
        let t_hop = start as f32 / sr_f;
        let vib_cents = params.vibrato_depth.clamp(0.0, 1.0) * 14.0;
        let tgt_f0 = raw_tgt_f0 * 2.0_f32.powf((vib_cents * (2.0 * PI * vib_hz * t_hop).sin()) / 1200.0);
        let f0_start = if prev_f0 > 45.0 { prev_f0 } else { tgt_f0 };

        // Compute target harmonic amplitudes combining source vowel harmonics × neural speaker envelope.
        let mut cur_amps = [0.0_f32; MAX_HARMONICS];
        let nyq_cap = sr_f * 0.44;
        let bin_hz = sr_f / nfft as f32;
        let fft_norm = 4.0 / nfft as f32;
        for (idx, amp_slot) in cur_amps.iter_mut().enumerate() {
            let k = (idx + 1) as f32;
            let f_src = k * src_f0;
            let f_tgt = k * tgt_f0;
            if f_tgt >= nyq_cap {
                break;
            }
            // Extract peak source harmonic magnitude near `k * src_f0`.
            let b_center = (f_src / bin_hz).round() as isize;
            let mut pk = 0.0_f32;
            for d in -2..=2 {
                let bi = (b_center + d).clamp(0, (bins - 1) as isize) as usize;
                if mag[bi] > pk {
                    pk = mag[bi];
                }
            }
            // Neural vocal-tract transfer ratio (warped by formant shift) + glottal cry formant.
            let warp_f = (f_tgt / eff_formant).clamp(70.0, 15_500.0);
            let s_env = sample_bark_env(&src_bark, f_src.clamp(70.0, 15_500.0), min_b, max_b);
            let t_env = sample_bark_env(&tgt_bark, warp_f, min_b, max_b);
            let cry_boost = tension * (-((f_tgt - 2950.0) / 850.0).powi(2)).exp() * 0.45;
            let ratio = ((t_env - s_env) * 0.65 + cry_boost).clamp(-1.35, 1.35).exp();
            // Natural harmonic roll-off keeps high harmonics silky rather than metallic.
            let rolloff = 1.0 / (1.0 + 0.012 * k * k * (1.0 - tension * 0.35));
            *amp_slot = pk * fft_norm * ratio * rolloff;
        }

        // Synthesize phase-continuous additive harmonics + gated aspirated consonant/breath residual.
        let mut harm_e = 0.0_f32;
        let inv_seg = 1.0 / seg_len as f32;
        let asp_mix = ((1.0 - target_hnr) * 0.42 + breath_extra * 0.24).clamp(0.0, 0.55);
        for i in 0..seg_len {
            let alpha = i as f32 * inv_seg;
            let inst_f0 = f0_start + (tgt_f0 - f0_start) * alpha;
            let mut s = 0.0_f32;
            for h in 0..MAX_HARMONICS {
                let amp = prev_amps[h] + (cur_amps[h] - prev_amps[h]) * alpha;
                if amp > 1.0e-5 {
                    phases[h] = (phases[h] + 2.0 * PI * inst_f0 * (h + 1) as f32 / sr_f) % (2.0 * PI);
                    s += amp * phases[h].sin();
                }
            }
            harm_e += s * s;
            out[start + i] = s;
        }

        // Energy-match synthesized harmonics to source frame RMS while blending consonant/breath texture.
        let harm_rms = (harm_e / seg_len as f32).sqrt();
        let gain = if harm_rms > 1.0e-6 {
            (frame_rms / harm_rms).clamp(0.0, 4.0)
        } else {
            0.0
        };
        let hp_r = (-2.0 * PI * 2400.0 / sr_f).exp();
        let lp_a = 1.0 - (-2.0 * PI * 8600.0 / sr_f).exp();
        for i in 0..seg_len {
            let h_sig = out[start + i] * gain;
            // Deterministic aspirated air residual shaped smoothly by vocal frame RMS.
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let white = ((rng as f32) / u32::MAX as f32) * 2.0 - 1.0;
            let hp = white - noise_hp_x1 + hp_r * noise_hp_y1;
            noise_hp_x1 = white;
            noise_hp_y1 = hp;
            noise_lp_y1 += (hp - noise_lp_y1) * lp_a;

            let orig_hi = mono[start + i];
            let crisp_consonant = orig_hi * (params.protect * 0.22);
            let air = noise_lp_y1 * frame_rms * asp_mix * 0.65;
            let raw_s = h_sig * (1.0 - params.protect * 0.14) + crisp_consonant + air;
            out[start + i] = if raw_s.abs() > 0.85 {
                raw_s.signum() * (0.85 + 0.12 * ((raw_s.abs() - 0.85) / 0.12).tanh())
            } else {
                raw_s
            };
        }

        prev_amps = cur_amps;
        prev_f0 = tgt_f0;
    }

    if source_vocal.num_channels() >= 2 {
        Ok(AudioBuffer::from_planar(sr, vec![out.clone(), out])?)
    } else {
        Ok(AudioBuffer::from_planar(sr, vec![out])?)
    }
}

/// 5-vowel formant center frequencies (`Ah, Eh, Ee, Oh, Oo`) for pure Void Mode singing synthesis.
fn vowel_formants(vowel_01: f32) -> (f32, f32, f32) {
    let table: [(f32, f32, f32); 5] = [
        (730.0, 1090.0, 2440.0), // Ah
        (530.0, 1840.0, 2480.0), // Eh
        (290.0, 2290.0, 3010.0), // Ee
        (570.0, 840.0, 2410.0),  // Oh
        (320.0, 870.0, 2240.0),  // Oo
    ];
    let p = (vowel_01.clamp(0.0, 1.0)) * 4.0;
    let i0 = (p.floor() as usize).min(4);
    let i1 = (i0 + 1).min(4);
    let f = p - i0 as f32;
    let l = |a: f32, b: f32| a + (b - a) * f;
    (
        l(table[i0].0, table[i1].0),
        l(table[i0].1, table[i1].1),
        l(table[i0].2, table[i1].2),
    )
}

/// **Sing From Void**: pure zero-input neural singing synthesis from a melody F0 ribbon,
/// vowel trajectory, glottal emotion curves, and blended `VoiceDnaCapsule`s.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_from_void_phrase(
    duration_frames: usize,
    sample_rate: u32,
    capsules: &[(&VoiceDnaCapsule, f32)],
    target_f0_hz: &[f32],
    vowel_curve: &[f32],
    tension_curve: &[f32],
    breath_curve: &[f32],
    params: &HnmSynthParams,
) -> Result<AudioBuffer, NnError> {
    if duration_frames == 0 {
        return Err(NnError::EmptyAudio);
    }
    let sr_f = sample_rate as f32;
    let hop = params.f0_hop_samples.max(120);
    let min_b = hz_to_bark(70.0);
    let max_b = hz_to_bark(15_500.0);

    let mut out = vec![0.0_f32; duration_frames];
    let mut phases = [0.0_f32; MAX_HARMONICS];
    let mut prev_amps = [0.0_f32; MAX_HARMONICS];
    let mut prev_f0 = 0.0_f32;
    let mut env_smooth = 0.0_f32;
    let mut rng: u32 = 0x701D_5146;
    let mut hp_x1 = 0.0_f32;
    let mut hp_y1 = 0.0_f32;
    let mut lp_y1 = 0.0_f32;

    let num_hops = duration_frames.div_ceil(hop);
    for h_idx in 0..num_hops {
        let start = h_idx * hop;
        let end = (start + hop).min(duration_frames);
        let seg_len = end - start;
        if seg_len == 0 {
            continue;
        }
        let raw_f0 = target_f0_hz.get(h_idx).copied().unwrap_or(0.0);
        if raw_f0 < 45.0 {
            for slot in &mut out[start..end] {
                env_smooth *= 0.996;
                *slot = 0.0;
            }
            prev_amps.fill(0.0);
            prev_f0 = 0.0;
            continue;
        }

        let vowel_pos = vowel_curve.get(h_idx).copied().unwrap_or(0.15);
        let tension = (params.expression.tension
            + tension_curve.get(h_idx).copied().unwrap_or(0.0) * 0.75)
            .clamp(-1.0, 1.0);
        let breath = (params.expression.breath
            + breath_curve.get(h_idx).copied().unwrap_or(0.0) * 0.65)
            .clamp(0.0, 1.0);
        let body = params.expression.body.clamp(-1.0, 1.0);

        let midi = 69.0 + 12.0 * (raw_f0 / 440.0).log2();
        let mut nn_in = [0.0_f32; VOICE_IN_DIM];
        nn_in[0] = ((midi - 56.0) / 16.0).clamp(-1.8, 1.8);
        nn_in[1] = 0.75;
        nn_in[2] = 1.0;
        nn_in[3] = tension * 0.55;
        nn_in[4] = vowel_pos - 0.5;
        let (tgt_bark, tgt_glottal, star_formant, vib_hz) = predict_blended_voice(capsules, &nn_in);
        let eff_formant = (params.formant_shift * star_formant * (1.0 - body * 0.14)).clamp(0.68, 1.48);
        let (f1, f2, f3) = vowel_formants(vowel_pos);
        let f1s = f1 * eff_formant;
        let f2s = f2 * eff_formant;
        let f3s = f3 * eff_formant;

        let t_hop = start as f32 / sr_f;
        let vib_cents = (params.vibrato_depth.clamp(0.0, 1.0) * 18.0).max(5.0);
        let tgt_f0 = raw_f0 * 2.0_f32.powf((vib_cents * (2.0 * PI * vib_hz * t_hop).sin()) / 1200.0);
        let f0_start = if prev_f0 > 45.0 { prev_f0 } else { tgt_f0 };

        let mut cur_amps = [0.0_f32; MAX_HARMONICS];
        let nyq_cap = sr_f * 0.44;
        for (idx, slot) in cur_amps.iter_mut().enumerate() {
            let k = (idx + 1) as f32;
            let f_hz = k * tgt_f0;
            if f_hz >= nyq_cap {
                break;
            }
            // LF-inspired glottal source tilt + 3 vowel formants + neural VoiceDnaNet speaker coloring.
            let glottal_slope = 1.0 / k.powf(1.25 - tension * 0.30);
            let res_v = (-((f_hz - f1s) / 140.0).powi(2)).exp() * 1.15
                + (-((f_hz - f2s) / 220.0).powi(2)).exp() * 0.85
                + (-((f_hz - f3s) / 360.0).powi(2)).exp() * (0.48 + tension.max(0.0) * 0.38);
            let neural_env = sample_bark_env(&tgt_bark, (f_hz / eff_formant).clamp(70.0, 15_500.0), min_b, max_b);
            *slot = glottal_slope * (0.14 + res_v) * (neural_env * 0.38).clamp(-0.9, 0.9).exp();
        }

        let inv_seg = 1.0 / seg_len as f32;
        let hp_r = (-2.0 * PI * 2100.0 / sr_f).exp();
        let lp_a = 1.0 - (-2.0 * PI * 7600.0 / sr_f).exp();
        let asp_mix = ((1.0 - tgt_glottal[0].clamp(0.2, 0.95)) * 0.32 + breath * 0.25).clamp(0.0, 0.55);

        for i in 0..seg_len {
            let alpha = i as f32 * inv_seg;
            env_smooth += (0.28 - env_smooth) * 0.0025;
            let inst_f0 = f0_start + (tgt_f0 - f0_start) * alpha;
            let mut s = 0.0_f32;
            for h in 0..MAX_HARMONICS {
                let amp = prev_amps[h] + (cur_amps[h] - prev_amps[h]) * alpha;
                if amp > 1.0e-5 {
                    phases[h] = (phases[h] + 2.0 * PI * inst_f0 * (h + 1) as f32 / sr_f) % (2.0 * PI);
                    s += amp * phases[h].sin();
                }
            }
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let white = ((rng as f32) / u32::MAX as f32) * 2.0 - 1.0;
            let hp = white - hp_x1 + hp_r * hp_y1;
            hp_x1 = white;
            hp_y1 = hp;
            lp_y1 += (hp - lp_y1) * lp_a;

            out[start + i] = ((s * 0.65 + lp_y1 * asp_mix * 0.14) * env_smooth * 1.8).clamp(-0.95, 0.95);
        }
        prev_amps = cur_amps;
        prev_f0 = tgt_f0;
    }

    Ok(AudioBuffer::from_planar(sample_rate, vec![out.clone(), out])?)
}
