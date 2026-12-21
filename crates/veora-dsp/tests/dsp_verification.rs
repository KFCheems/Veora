use std::f32::consts::PI;

use veora_dsp::*;

fn sine_buffer(sr: u32, ch: usize, frames: usize, freq_hz: f32, amp: f32) -> AudioBuffer {
    let wave: Vec<f32> = (0..frames)
        .map(|i| amp * (2.0 * PI * freq_hz * i as f32 / sr as f32).sin())
        .collect();
    AudioBuffer::from_planar(sr, vec![wave; ch]).unwrap()
}

#[test]
fn test_hygiene_nan_inf_and_dc_removal() {
    let mut buf = sine_buffer(48_000, 2, 48_000, 440.0, 0.5);
    for s in &mut buf.channels[0] {
        *s += 0.15;
    }
    buf.channels[0][100] = f32::NAN;
    buf.channels[0][200] = f32::INFINITY;
    buf.channels[1][300] = f32::NEG_INFINITY;

    let (sanitized, _clipped, dc_before, dc_after) = buf.sanitize_and_remove_dc();
    assert_eq!(sanitized, 3);
    assert!((dc_before - 0.15).abs() < 0.02, "dc_before={dc_before}");
    assert!(dc_after.abs() < 0.005, "dc_after={dc_after}");
    assert!(buf.channels.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn test_bs1770_lufs_accuracy() {
    // A 1 kHz stereo sine with peak amplitude 1.0 (0 dBFS) has RMS -3.01 dBFS per channel.
    // BS.1770-4 defines 1 kHz 0 dBFS stereo (both channels summed) at approx -0.69 dB + 0.0 dB = ~-0.69 LUFS?
    // Wait: let's compute exact BS.1770-4: 0.5 * 2 = 1.0 mean square sum, Stage1 shelf adds ~+0.69 dB at 1 kHz -> -0.01 LUFS?
    // Actually standard AES17: 997 Hz stereo sine at -20 dBFS RMS (amp = 0.1 * sqrt(2)) gives ~-17.0 LUFS for dual mono,
    // and 1000 Hz stereo at amplitude 1.0/sqrt(2) (0.7071 peak) per channel has mean_sq = 0.25 + 0.25 = 0.5 -> -0.691 + 10*log10(0.5) = -3.70 LUFS (before +0.69 dB K-weighting => -3.01 LUFS).
    let amp = std::f32::consts::FRAC_1_SQRT_2; // -3 dBFS peak per channel
    let buf = sine_buffer(48_000, 2, 48_000 * 4, 997.0, amp);
    let report = measure_loudness(&buf).unwrap();
    // Exact ITU-R BS.1770-4 for 997 Hz stereo sine at -3.01 dBFS peak is ~ -3.01 LUFS.
    assert!(
        (report.integrated_lufs - (-3.01)).abs() < 0.20,
        "expected ~-3.01 LUFS, got {}",
        report.integrated_lufs
    );

    // Silence must be deeply below absolute gate.
    let silence = AudioBuffer::zeros(48_000, 2, 48_000 * 2).unwrap();
    let s_rep = measure_loudness(&silence).unwrap();
    assert!(s_rep.integrated_lufs <= -100.0);
}

#[test]
fn test_true_peak_limiter_clamps_intersample_peaks() {
    // Fs/4 sine shifted by pi/4 at +3 dB creates severe inter-sample peaks (> +3 dBTP).
    let sr = 48_000;
    let frames = 48_000;
    let mut wave = vec![0.0_f32; frames];
    for (i, s) in wave.iter_mut().enumerate() {
        *s = 1.45 * (2.0 * PI * 12_000.0 * i as f32 / sr as f32 + PI / 4.0).sin();
    }
    let mut buf = AudioBuffer::from_planar(sr, vec![wave.clone(), wave]).unwrap();
    let raw_tp = measure_true_peak_dbtp(&buf);
    assert!(raw_tp > 2.5, "expected hot ISP input > +2.5 dBTP, got {raw_tp}");

    let mut limiter = TruePeakLimiter::new(sr, -1.0);
    limiter.process_buffer_offline(&mut buf);
    let limited_tp = measure_true_peak_dbtp(&buf);
    assert!(
        limited_tp <= -0.95,
        "expected post-limiter true peak <= -0.95 dBTP, got {limited_tp}"
    );
}

#[test]
fn test_polyphase_sinc_resampler_roundtrip_and_frequency() {
    let input = sine_buffer(44_100, 2, 44_100 * 2, 1000.0, 0.7);
    let up = resample_buffer(&input, 48_000).unwrap();
    assert_eq!(up.sample_rate, 48_000);
    assert!((up.num_frames() as isize - 96_000).abs() <= 2);

    let pitch = extract_f0_yin_fft(&up.channels[0][4800..43200], 48_000, 480, 200.0, 2000.0);
    let valid: Vec<f32> = pitch.f0_hz.into_iter().filter(|&f| f > 0.0).collect();
    assert!(!valid.is_empty());
    let avg = valid.iter().sum::<f32>() / valid.len() as f32;
    assert!((avg - 1000.0).abs() < 2.0, "expected 1000 Hz after resample, got {avg}");
}

#[test]
fn test_gcc_phat_subsample_alignment() {
    let sr = 48_000;
    let frames = 48_000 * 2;
    // Broadband chirp-like vocal harmonic signal for sharp PHAT peak.
    let mut ref_sig = vec![0.0_f32; frames];
    for (i, s) in ref_sig.iter_mut().enumerate().take(frames - 4800).skip(4800) {
        let t = i as f32 / sr as f32;
        *s = 0.4 * (2.0 * PI * (220.0 * t + 140.0 * t * t)).sin()
            + 0.25 * (2.0 * PI * (510.0 * t + 260.0 * t * t)).sin()
            + 0.15 * (2.0 * PI * (1100.0 * t + 400.0 * t * t)).sin();
    }
    let reference = AudioBuffer::from_planar(sr, vec![ref_sig.clone(), ref_sig]).unwrap();
    let true_lag = 137.35_f64;
    let delayed = apply_fractional_shift(&reference, true_lag);

    let result = align_sub_sample_gcc_phat(&reference, &delayed, 1024);
    assert!(
        (result.lag_samples - true_lag).abs() < 0.35,
        "expected lag ~{true_lag}, got {} (conf={})",
        result.lag_samples,
        result.confidence
    );

    // Re-align target and verify residual error collapses near zero.
    let realigned = apply_fractional_shift(&delayed, -result.lag_samples);
    let check = align_sub_sample_gcc_phat(&reference, &realigned, 1024);
    assert!(
        check.lag_samples.abs() < 0.35,
        "expected residual lag < 0.35, got {}",
        check.lag_samples
    );
}

#[test]
fn test_yin_fft_pitch_tracking_accuracy() {
    let sr = 48_000;
    let frames = 48_000;
    let target_hz = 293.66_f32; // D4
    let mut sig = vec![0.0_f32; frames];
    for (i, s) in sig.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        *s = 0.5 * (2.0 * PI * target_hz * t).sin()
            + 0.25 * (2.0 * PI * 2.0 * target_hz * t).sin()
            + 0.12 * (2.0 * PI * 3.0 * target_hz * t).sin();
    }
    let track = extract_f0_yin_fft(&sig, sr, F0_HOP_SAMPLES, 75.0, 900.0);
    let voiced: Vec<f32> = track.f0_hz.iter().copied().filter(|&f| f > 0.0).collect();
    assert!(voiced.len() > 60);
    let median = {
        let mut s = voiced.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    assert!(
        (median - target_hz).abs() < 1.5,
        "expected ~{target_hz} Hz, got {median}"
    );
}

#[test]
fn test_vocal_hysteresis_gate_silences_bleed() {
    let sr = 48_000;
    let frames = 48_000 * 2;
    let mut sig = vec![0.002_f32; frames]; // -54 dBFS bleed
    // Inject loud 440 Hz vocal burst in [0.5s .. 1.1s].
    for (i, s) in sig.iter_mut().enumerate().take(52_800).skip(24_000) {
        *s = 0.35 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin();
    }
    let buf = AudioBuffer::from_planar(sr, vec![sig.clone(), sig]).unwrap();
    let gate = VocalHysteresisGate::new(GateParams::default());
    let out = gate.process_buffer(&buf);

    let silence_rms = (out.channels[0][5000..15000]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / 10_000.0)
        .sqrt();
    let vocal_rms = (out.channels[0][30000..45000]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / 15_000.0)
        .sqrt();

    assert!(
        linear_to_db(silence_rms) < -70.0,
        "silence floor too high: {} dBFS",
        linear_to_db(silence_rms)
    );
    assert!(
        linear_to_db(vocal_rms) > -15.0,
        "vocal attenuated unexpectedly: {} dBFS",
        linear_to_db(vocal_rms)
    );
}

#[test]
fn test_reverb_and_eq_stability() {
    let eq = ParametricEq4Band::new(48_000, eq::default_vocal_eq_bands());
    let resp = eq.frequency_response_db(&[40.0, 260.0, 3200.0, 12000.0]);
    assert!(resp[0] < -10.0, "HPF at 40Hz should cut strongly, got {}", resp[0]);
    assert!(resp[1] < -0.8, "260Hz cut should be negative, got {}", resp[1]);
    assert!(resp[2] > 1.0, "3.2kHz boost should be positive, got {}", resp[2]);
    assert!(resp[3] > 0.8, "12kHz shelf should be positive, got {}", resp[3]);

    let mut reverb = HadamardFdnReverb::new(48_000);
    let params = ReverbParams::default();
    let mut l = 0.8_f32;
    let mut r = 0.8_f32;
    reverb.process_stereo(&mut l, &mut r, &params);
    let mut max_tail = 0.0_f32;
    for _ in 0..48_000 * 3 {
        let mut ol = 0.0_f32;
        let mut or = 0.0_f32;
        reverb.process_stereo(&mut ol, &mut or, &params);
        assert!(ol.is_finite() && or.is_finite());
        max_tail = max_tail.max(ol.abs()).max(or.abs());
    }
    assert!(max_tail > 0.005 && max_tail < 1.5, "unexpected reverb tail peak {max_tail}");
}

#[test]
fn test_lossless_wav_and_flac_export_roundtrip() {
    let dir = std::env::temp_dir().join(format!("veora_dsp_codec_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = sine_buffer(48_000, 2, 24_000, 523.25, 0.5);

    let wav24_path = dir.join("out_24.wav");
    let wav32_path = dir.join("out_32f.wav");
    let flac_path = dir.join("out_24.flac");

    export_wav(&src, &wav24_path, WavBitDepth::Int24, 48_000).unwrap();
    export_wav(&src, &wav32_path, WavBitDepth::Float32, 48_000).unwrap();
    export_flac_24bit(&src, &flac_path, 48_000).unwrap();

    for p in [&wav24_path, &wav32_path, &flac_path] {
        let decoded = decode_audio_file(p).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.num_channels(), 2);
        assert_eq!(decoded.num_frames(), 24_000);
        let max_err = src.channels[0]
            .iter()
            .zip(decoded.channels[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1.0e-4, "roundtrip error for {} too large: {max_err}", p.display());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_stem_separation_reconstruction_and_master_render() {
    let sr = 48_000;
    let frames = 48_000;
    // Center vocal sine + wide stereo chord backing.
    let mut l = vec![0.0_f32; frames];
    let mut r = vec![0.0_f32; frames];
    for i in 0..frames {
        let t = i as f32 / sr as f32;
        let vocal = 0.35 * (2.0 * PI * 440.0 * t).sin();
        let pad_l = 0.15 * (2.0 * PI * 130.8 * t).sin();
        let pad_r = 0.15 * (2.0 * PI * 196.0 * t).sin();
        l[i] = vocal + pad_l;
        r[i] = vocal + pad_r;
    }
    let mix = AudioBuffer::from_planar(sr, vec![l, r]).unwrap();
    let sep = separate_stems_dsp(&mix).unwrap();
    // Exact stem sum reconstruction check.
    let max_sum_err = (0..frames)
        .map(|i| {
            ((sep.vocal.channels[0][i] + sep.backing.channels[0][i]) - mix.channels[0][i]).abs()
        })
        .fold(0.0_f32, f32::max);
    assert!(max_sum_err < 1.0e-3, "stem sum reconstruction error {max_sum_err}");

    let derev = dereverb_and_harmony_dsp(&sep.vocal, 0.5).unwrap();
    let params = MixRackParams::default();
    let (master, _trim) =
        render_master_offline(&mix, &derev.lead_dry, &derev.lead_dry, &sep.backing, &derev.harmony_bed, &params)
            .unwrap();
    assert!(measure_true_peak_dbtp(&master) <= -0.95);
}

#[test]
fn test_three_band_deesser_preserves_air_band() {
    let sr = 48_000;
    let frames = 24_000;
    let params = DeEsserParams::default();

    // 1. Hot 7 kHz sibilance tone must be strongly attenuated by >= 2.0 dB.
    let mut de_sib = SplitBandDeEsser::new(sr, params.freq_hz);
    let mut in_sq = 0.0_f64;
    let mut out_sq = 0.0_f64;
    for i in 0..frames {
        let s = 0.45 * (2.0 * PI * 7000.0 * i as f32 / sr as f32).sin();
        let (mut l, mut r) = (s, s);
        de_sib.process_stereo(&mut l, &mut r, &params);
        if i >= 4800 {
            in_sq += (s * s) as f64;
            out_sq += (l * l) as f64;
        }
    }
    let sib_delta_db = 10.0 * (out_sq / in_sq).log10();
    assert!(
        sib_delta_db <= -2.0,
        "expected 7 kHz sibilance cut <= -2.0 dB, got {sib_delta_db:.2} dB"
    );

    // 2. Crisp 14 kHz air tone must pass virtually untouched (within ±0.6 dB).
    let mut de_air = SplitBandDeEsser::new(sr, params.freq_hz);
    let mut air_in_sq = 0.0_f64;
    let mut air_out_sq = 0.0_f64;
    for i in 0..frames {
        let s = 0.45 * (2.0 * PI * 14_000.0 * i as f32 / sr as f32).sin();
        let (mut l, mut r) = (s, s);
        de_air.process_stereo(&mut l, &mut r, &params);
        if i >= 4800 {
            air_in_sq += (s * s) as f64;
            air_out_sq += (l * l) as f64;
        }
    }
    let air_delta_db = 10.0 * (air_out_sq / air_in_sq).log10();
    assert!(
        air_delta_db.abs() <= 0.6,
        "expected 14 kHz air band preserved within ±0.6 dB, got {air_delta_db:.2} dB"
    );
}
