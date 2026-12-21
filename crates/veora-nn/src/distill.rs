//! On-device instant Voice DNA distillation (`5–30 s vocal -> ~62 KB .vvoice in < 1 s on CPU`).

use std::f32::consts::PI;
use std::time::Instant;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use veora_dsp::{
    dereverb_and_harmony_dsp, extract_f0_yin_fft, resample_buffer, separate_stems_dsp, AudioBuffer,
    F0_HOP_SAMPLES, INTERNAL_SAMPLE_RATE,
};

use crate::voice_net::{
    TrainingFrame, VoiceDnaCapsule, VoiceDnaMetadata, VoiceDnaNet, VOICE_BARK_BINS, VOICE_IN_DIM,
};
use crate::NnError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillationReport {
    pub elapsed_ms: u64,
    pub trained_frames: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub capsule_bytes: usize,
    pub median_midi: Option<f32>,
    pub centroid_hz: f32,
    pub vibrato_hz: f32,
    pub mean_hnr: f32,
}

/// Convert Hz to Bark critical-band scale (Zwicker approximation).
#[inline]
pub fn hz_to_bark(hz: f32) -> f32 {
    13.0 * (0.00076 * hz).atan() + 3.5 * ((hz / 7500.0).powi(2)).atan()
}

/// Inverse center frequencies for 64 Bark-spaced bins covering `70 Hz .. 15.5 kHz`.
pub fn bark_bin_freqs(bins: usize) -> Vec<f32> {
    let min_b = hz_to_bark(70.0);
    let max_b = hz_to_bark(15_500.0);
    (0..bins)
        .map(|i| {
            let target_b = min_b + (i as f32 / (bins - 1).max(1) as f32) * (max_b - min_b);
            // Invert monotonically via quick binary search.
            let mut lo = 60.0_f32;
            let mut hi = 16_000.0_f32;
            for _ in 0..16 {
                let mid = 0.5 * (lo + hi);
                if hz_to_bark(mid) < target_b {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        })
        .collect()
}

/// Sample a linear magnitude spectrum onto 64 zero-mean Bark log-magnitude bins.
pub fn spectrum_to_bark_env(mag: &[f32], sample_rate: u32, bark_freqs: &[f32]) -> [f32; VOICE_BARK_BINS] {
    let mut env = [0.0_f32; VOICE_BARK_BINS];
    let n_bins = mag.len().max(1);
    let nyquist = sample_rate as f32 * 0.5;
    let bin_hz = nyquist / (n_bins - 1).max(1) as f32;

    for (k, &f) in bark_freqs.iter().enumerate().take(VOICE_BARK_BINS) {
        let bw = (f * 0.14).max(35.0);
        let lo = (((f - bw) / bin_hz).floor() as isize).max(0) as usize;
        let hi = (((f + bw) / bin_hz).ceil() as usize).min(n_bins - 1);
        let mut sum = 0.0_f32;
        let mut cnt = 0usize;
        for &m in &mag[lo..=hi] {
            sum += m;
            cnt += 1;
        }
        let avg = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        env[k] = (avg + 1.0e-5).ln();
    }
    let mean = env.iter().sum::<f32>() / VOICE_BARK_BINS as f32;
    for v in &mut env {
        *v -= mean;
    }
    env
}

/// Extract 14 low-order DCT-II cepstral coefficients summarizing vowel shape independently of speaker tilt.
pub fn bark_vowel_cepstrum(bark_env: &[f32; VOICE_BARK_BINS]) -> [f32; 14] {
    let mut c = [0.0_f32; 14];
    let norm = (2.0 / VOICE_BARK_BINS as f32).sqrt();
    for (m, dst) in c.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (k, &val) in bark_env.iter().enumerate() {
            let ang = PI * (m as f32 + 1.0) * (k as f32 + 0.5) / VOICE_BARK_BINS as f32;
            acc += val * ang.cos();
        }
        *dst = (acc * norm * 0.25).clamp(-2.0, 2.0);
    }
    c
}

/// Estimate harmonic-to-noise ratio (`0.0..=1.0`) for a frame using normalized autocorrelation peak.
pub fn frame_hnr(frame: &[f32], sample_rate: u32, f0_hz: f32) -> f32 {
    if f0_hz < 45.0 || frame.len() < 128 {
        return 0.15;
    }
    let lag = (sample_rate as f32 / f0_hz).round() as usize;
    if lag < 4 || lag + 32 >= frame.len() {
        return 0.4;
    }
    let n = frame.len() - lag;
    let mut num = 0.0_f32;
    let mut d0 = 0.0_f32;
    let mut d1 = 0.0_f32;
    for i in 0..n {
        let a = frame[i];
        let b = frame[i + lag];
        num += a * b;
        d0 += a * a;
        d1 += b * b;
    }
    let den = (d0 * d1).sqrt();
    if den < 1.0e-8 {
        0.15
    } else {
        (num / den).clamp(0.0, 1.0)
    }
}

fn estimate_vibrato(f0_hz: &[f32], hop_sec: f32) -> (f32, f32) {
    let mut best_hz = 5.2_f32;
    let mut best_cents = 14.0_f32;
    let mut i = 0usize;
    let mut run_vals: Vec<f32> = Vec::new();
    while i < f0_hz.len() {
        if f0_hz[i] < 45.0 {
            i += 1;
            continue;
        }
        run_vals.clear();
        while i < f0_hz.len() && f0_hz[i] >= 45.0 {
            run_vals.push(69.0 + 12.0 * (f0_hz[i] / 440.0).log2());
            i += 1;
        }
        if run_vals.len() >= 40 {
            let mean = run_vals.iter().sum::<f32>() / run_vals.len() as f32;
            let centered: Vec<f32> = run_vals.iter().map(|v| (v - mean) * 100.0).collect();
            let rms_cents = (centered.iter().map(|c| c * c).sum::<f32>() / centered.len() as f32).sqrt();
            if rms_cents > 4.0 && rms_cents < 80.0 {
                // Count zero crossings as lightweight vibrato rate estimator (3.5..8.5 Hz band).
                let mut zc = 0usize;
                for w in centered.windows(2) {
                    if (w[0] <= 0.0 && w[1] > 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                        zc += 1;
                    }
                }
                let dur_sec = centered.len() as f32 * hop_sec;
                let rate = (zc as f32 * 0.5) / dur_sec.max(0.2);
                if (3.0..=9.0).contains(&rate) {
                    best_hz = rate;
                    best_cents = rms_cents.clamp(5.0, 45.0);
                }
            }
        }
    }
    (best_hz, best_cents)
}

/// Distill a portable ~62 KB `.vvoice` Neural Voice DNA Capsule from any audio clip in `< 1 s` on CPU.
pub fn distill_voice_capsule(
    audio: &AudioBuffer,
    name: &str,
    auto_separate: bool,
) -> Result<(VoiceDnaCapsule, DistillationReport), NnError> {
    if audio.num_frames() == 0 {
        return Err(NnError::EmptyAudio);
    }
    let t0 = Instant::now();
    let mut cleaned = audio.to_stereo();
    cleaned.sanitize_and_remove_dc();
    let work_buf = if cleaned.sample_rate != INTERNAL_SAMPLE_RATE {
        resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?
    } else {
        cleaned
    };
    let vocal_buf = if auto_separate {
        let sep = separate_stems_dsp(&work_buf)?;
        let dr = dereverb_and_harmony_dsp(&sep.vocal, 0.5)?;
        dr.lead_dry
    } else {
        work_buf
    };

    let mono = vocal_buf.to_mono_vec();
    let sr = vocal_buf.sample_rate;
    let hop = F0_HOP_SAMPLES;
    let pitch = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1050.0);
    let f0_hz = &pitch.f0_hz;
    let median_midi = pitch.median_voiced_midi();

    let mut voiced_midis: Vec<f32> = f0_hz
        .iter()
        .filter(|&&h| h > 45.0)
        .map(|&h| 69.0 + 12.0 * (h / 440.0).log2())
        .collect();
    voiced_midis.sort_by(|a, b| a.total_cmp(b));
    let tessitura_spread = if voiced_midis.len() >= 10 {
        let p10 = voiced_midis[voiced_midis.len() / 10];
        let p90 = voiced_midis[voiced_midis.len() * 9 / 10];
        (p90 - p10).clamp(2.0, 24.0)
    } else {
        6.0
    };

    let (vib_hz, vib_cents) = estimate_vibrato(f0_hz, hop as f32 / sr as f32);

    // STFT analysis for supervised frame dataset.
    let nfft = 2048usize;
    let bins = nfft / 2 + 1;
    let bark_freqs = bark_bin_freqs(VOICE_BARK_BINS);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(nfft);
    let win: Vec<f32> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos())
        .collect();
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
    let mut mag = vec![0.0_f32; bins];

    let mut all_frames: Vec<TrainingFrame> = Vec::new();
    let mut avg_bark = [0.0_f64; VOICE_BARK_BINS];
    let mut centroid_num = 0.0_f64;
    let mut centroid_den = 0.0_f64;
    let mut hnr_sum = 0.0_f64;
    let mut hnr_cnt = 0usize;

    let mut f_idx = 0usize;
    while f_idx * hop + nfft <= mono.len() {
        let pos = f_idx * hop;
        let slice = &mono[pos..pos + nfft];
        let mut e = 0.0_f32;
        for i in 0..nfft {
            let s = slice[i];
            e += s * s;
            fft_buf[i] = Complex::new(s * win[i], 0.0);
        }
        let rms = (e / nfft as f32).sqrt();
        if rms > 0.008 {
            fft.process(&mut fft_buf);
            let mut low_e = 0.0_f32;
            let mut hi_e = 0.0_f32;
            for (k, c) in fft_buf.iter().take(bins).enumerate() {
                let m = c.norm();
                mag[k] = m;
                let hz = k as f32 * (sr as f32 / nfft as f32);
                centroid_num += (hz as f64) * (m as f64);
                centroid_den += m as f64;
                if hz < 1400.0 {
                    low_e += m;
                } else if hz < 9000.0 {
                    hi_e += m;
                }
            }
            let bark = spectrum_to_bark_env(&mag, sr, &bark_freqs);
            for k in 0..VOICE_BARK_BINS {
                avg_bark[k] += bark[k] as f64;
            }
            let vowel = bark_vowel_cepstrum(&bark);
            let hz_f0 = f0_hz.get(f_idx + 2).copied().unwrap_or(0.0);
            let voiced = if hz_f0 > 45.0 { 1.0 } else { 0.0 };
            let midi = if hz_f0 > 45.0 {
                69.0 + 12.0 * (hz_f0 / 440.0).log2()
            } else {
                median_midi.unwrap_or(58.0)
            };
            let hnr = if voiced > 0.5 {
                let h = frame_hnr(&slice[nfft / 4..3 * nfft / 4], sr, hz_f0);
                hnr_sum += h as f64;
                hnr_cnt += 1;
                h
            } else {
                0.15
            };
            let tilt = ((hi_e / (low_e + 1.0e-5)).ln() * 0.35).clamp(-1.5, 1.5);
            let bright = ((centroid_num / centroid_den.max(1.0e-6)) as f32 - 900.0) / 4300.0;
            let mut input = [0.0_f32; VOICE_IN_DIM];
            input[0] = ((midi - 56.0) / 16.0).clamp(-1.8, 1.8);
            input[1] = ((rms.max(1.0e-4).log10() + 2.2) / 1.5).clamp(0.0, 1.5);
            input[2] = voiced;
            input[3] = tilt;
            input[4..18].copy_from_slice(&vowel);

            all_frames.push(TrainingFrame {
                input,
                target_bark_env: bark,
                target_glottal: [hnr, tilt, bright.clamp(0.0, 1.0), 1.0 - hnr],
            });
        }
        f_idx += 1;
    }

    // Fallback synthetic anchor frame if clip was extremely short/quiet.
    let avg_env: Vec<f32> = if !all_frames.is_empty() {
        let inv = 1.0 / all_frames.len() as f64;
        let mut e: Vec<f32> = avg_bark.iter().map(|v| (*v * inv) as f32).collect();
        let mean = e.iter().sum::<f32>() / VOICE_BARK_BINS as f32;
        for v in &mut e {
            *v -= mean;
        }
        e
    } else {
        let dummy = [0.0_f32; VOICE_BARK_BINS];
        all_frames.push(TrainingFrame {
            input: [0.0; VOICE_IN_DIM],
            target_bark_env: dummy,
            target_glottal: [0.7, 0.0, 0.5, 0.3],
        });
        dummy.to_vec()
    };

    // Subsample evenly down to <= 380 frames so CPU distillation completes well under 1 second!
    let max_train = 380usize;
    let train_set: Vec<TrainingFrame> = if all_frames.len() > max_train {
        let step = all_frames.len() as f32 / max_train as f32;
        (0..max_train)
            .map(|i| all_frames[(i as f32 * step) as usize].clone())
            .collect()
    } else {
        all_frames
    };

    let mut net = VoiceDnaNet::new(0x564F_4943_4532_u64 ^ (name.len() as u64 * 2654435761));
    let (init_loss, final_loss) = net.train_dataset(&train_set, 38, 0.012);

    let centroid_hz = if centroid_den > 1.0e-8 {
        (centroid_num / centroid_den) as f32
    } else {
        2200.0
    }
    .clamp(200.0, 12_000.0);
    let mean_hnr = if hnr_cnt > 0 {
        (hnr_sum / hnr_cnt as f64) as f32
    } else {
        0.72
    };
    let brightness_x = ((centroid_hz - 900.0) / 4300.0).clamp(0.06, 0.94);
    let register_y = median_midi
        .map(|m| ((m - 42.0) / 34.0).clamp(0.06, 0.94))
        .unwrap_or(0.5);
    let formant_scale = (0.85 + brightness_x * 0.30).clamp(0.80, 1.25);

    let mut hasher = Sha256::new();
    hasher.update(name.as_bytes());
    for v in &avg_env {
        hasher.update(v.to_le_bytes());
    }
    let digest = format!("{:x}", hasher.finalize());

    let capsule = VoiceDnaCapsule {
        meta: VoiceDnaMetadata {
            star_id: format!("vvoice-{}", &digest[..10]),
            name: name.to_string(),
            color: "#46d6c9".to_string(),
            brightness_x,
            register_y,
            median_midi,
            tessitura_spread,
            centroid_hz,
            natural_vibrato_hz: vib_hz,
            natural_vibrato_cents: vib_cents,
            mean_hnr,
            formant_scale,
            training_loss_initial: init_loss,
            training_loss_final: final_loss,
            trained_frames: train_set.len(),
            cepstral_env: avg_env,
        },
        net,
    };

    let bytes = capsule.encode_vvoice()?.len();
    let report = DistillationReport {
        elapsed_ms: t0.elapsed().as_millis() as u64,
        trained_frames: train_set.len(),
        initial_loss: init_loss,
        final_loss,
        capsule_bytes: bytes,
        median_midi,
        centroid_hz,
        vibrato_hz: vib_hz,
        mean_hnr,
    };
    Ok((capsule, report))
}
