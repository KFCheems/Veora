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
    assert!(resp[2] > 0.3, "3.2kHz boost should be positive, got {}", resp[2]);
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

    // Also verify wideband hot 24-bit stereo material compresses smaller than or near WAV (no 3x bloat).
    let sr = 48_000_usize;
    let mut left = Vec::with_capacity(sr);
    let mut right = Vec::with_capacity(sr);
    let mut rng: u32 = 0x1234_5678;
    for i in 0..sr {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let noise = ((rng as f32) / u32::MAX as f32 * 2.0 - 1.0) * 0.08;
        let t = i as f32 / sr as f32;
        let tone = 0.35 * (2.0 * PI * 220.0 * t).sin()
            + 0.22 * (2.0 * PI * 660.0 * t).sin()
            + 0.14 * (2.0 * PI * 1760.0 * t).sin()
            + 0.08 * (2.0 * PI * 5280.0 * t).sin();
        left.push((tone + noise).clamp(-0.9, 0.9));
        right.push((tone * 0.92 - noise * 0.5).clamp(-0.9, 0.9));
    }
    let hot = AudioBuffer::from_planar(48_000, vec![left, right]).unwrap();
    let hot_wav = dir.join("hot_24.wav");
    let hot_flac = dir.join("hot_24.flac");
    export_wav(&hot, &hot_wav, WavBitDepth::Int24, 48_000).unwrap();
    export_flac_24bit(&hot, &hot_flac, 48_000).unwrap();
    let wav_size = std::fs::metadata(&hot_wav).unwrap().len();
    let flac_size = std::fs::metadata(&hot_flac).unwrap().len();
    assert!(
        flac_size <= wav_size + 8192,
        "expected wideband 24-bit FLAC ({flac_size} B) <= WAV ({wav_size} B) + 8192"
    );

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

#[test]
fn test_phrase_segmentation_and_scale_detection() {
    let sr = 48_000;
    let total_sec = 7;
    let frames = sr as usize * total_sec;
    // Build a C-major vocal melody with clear breath valleys at ~2.2 s and ~4.8 s.
    let notes = [261.63_f32, 329.63, 392.0, 523.25, 293.66, 392.0, 329.63];
    let mut mono = vec![0.0_f32; frames];
    let mut f0 = vec![0.0_f32; frames / F0_HOP_SAMPLES];
    for (i, s) in mono.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let is_gap = (t > 2.15 && t < 2.38) || (t > 4.70 && t < 4.95);
        if !is_gap {
            let hz = notes[(t as usize).min(notes.len() - 1)];
            let env = if t > 4.9 { 0.6 } else { 0.25 };
            *s = env * (2.0 * PI * hz * t).sin();
            if i / F0_HOP_SAMPLES < f0.len() {
                f0[i / F0_HOP_SAMPLES] = hz;
            }
        }
    }

    let scale = detect_musical_scale(&f0);
    assert_eq!(scale.tonic, 0, "expected C tonic, got {}", scale.label);
    assert_eq!(scale.mode, MusicalMode::Major);
    // In C Major, C4 (60) + 2 diatonic steps = E4 (+4 st); D4 (62) + 2 steps = F4 (+3 st).
    assert!((scale.diatonic_shift_semitones(60.0, 2) - 4.0).abs() < 0.01);
    assert!((scale.diatonic_shift_semitones(62.0, 2) - 3.0).abs() < 0.01);

    let phrases = segment_vocal_phrases(&mono, &f0, sr, F0_HOP_SAMPLES);
    assert!(phrases.len() >= 2, "expected multiple phrases, got {}", phrases.len());
    assert_eq!(phrases.first().unwrap().start_frame, 0);
    assert_eq!(phrases.last().unwrap().end_frame, frames);
    for w in phrases.windows(2) {
        assert_eq!(w[0].end_frame, w[1].start_frame, "phrases must be contiguous");
    }
    assert!(phrases.iter().any(|p| p.energy_rank > 0.9));
}

#[test]
fn test_binaural_spatializer_itd_ild_and_image_rays() {
    let venue = AcousticVenueParams::from_preset(VenuePreset::GlassCathedral);
    let left_pos = StagePosition { x: -2.2, y: 1.4, z: 0.2 };
    let rays = compute_image_source_rays(left_pos, &venue);
    assert_eq!(rays.len(), 6);
    assert!(rays.iter().all(|r| r.delay_ms > 0.5 && r.gain.is_finite()));

    let mut sp_l = BinauralActorSpatializer::new(48_000);
    let mut sp_r = BinauralActorSpatializer::new(48_000);
    let mut e_left_l = 0.0_f64;
    let mut e_left_r = 0.0_f64;
    let mut e_far = 0.0_f64;
    let far_pos = StagePosition { x: 0.0, y: 6.5, z: 0.0 };

    for i in 0..9600 {
        let s = 0.4 * (2.0 * PI * 1800.0 * i as f32 / 48_000.0).sin();
        let (l, r, _late) = sp_l.process_sample(s, left_pos, &venue);
        let (fl, fr, _) = sp_r.process_sample(s, far_pos, &venue);
        if i >= 2400 {
            e_left_l += (l * l) as f64;
            e_left_r += (r * r) as f64;
            e_far += ((fl * fl + fr * fr) * 0.5) as f64;
        }
    }
    assert!(e_left_l > e_left_r * 1.4, "left source must dominate left ear (L={e_left_l}, R={e_left_r})");
    assert!(e_left_l > e_far, "closer source must be louder than far source");
}

#[test]
fn test_glottal_expression_and_live_pitch_shifter() {
    let mut expr = GlottalExpressionProcessor::new(48_000);
    let cry = ExpressionParams { tension: 0.85, breath: 0.45, body: -0.35, warmth: 0.3 };
    let whisper = ExpressionParams { tension: -0.85, breath: 0.8, body: 0.1, warmth: 0.2 };
    for i in 0..4800 {
        let s = 0.3 * (2.0 * PI * 330.0 * i as f32 / 48_000.0).sin();
        let y1 = expr.process_sample(s, &cry);
        assert!(y1.is_finite());
    }
    expr.reset();
    for i in 0..4800 {
        let s = 0.3 * (2.0 * PI * 330.0 * i as f32 / 48_000.0).sin();
        let y2 = expr.process_sample(s, &whisper);
        assert!(y2.is_finite());
    }

    let mut shifter = LivePitchShifter::new(48_000);
    let ratio_up = 2.0_f32.powf(7.0 / 12.0); // perfect fifth (~440 -> ~659 Hz)
    let mut shifted = Vec::with_capacity(48_000);
    for i in 0..48_000 {
        let s = 0.5 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin();
        let y = shifter.process_sample(s, ratio_up);
        assert!(y.is_finite());
        shifted.push(y);
    }
    let pitch = extract_f0_yin_fft(&shifted[9600..38400], 48_000, 480, 200.0, 1200.0);
    let voiced: Vec<f32> = pitch.f0_hz.into_iter().filter(|&f| f > 0.0).collect();
    assert!(!voiced.is_empty());
    let avg = voiced.iter().sum::<f32>() / voiced.len() as f32;
    assert!((avg - 440.0 * ratio_up).abs() < 30.0, "expected ~{} Hz, got {avg}", 440.0 * ratio_up);
}

#[test]
fn test_constellation_weights_and_living_scene_render() {
    let archetypes = builtin_voice_archetypes();
    assert_eq!(archetypes.len(), 4);
    let stars: Vec<(String, f32, f32)> = archetypes
        .iter()
        .map(|a| (a.id.to_string(), a.x, a.y))
        .collect();
    // Exact snap when orb sits directly on a star.
    let snap = compute_constellation_weights(archetypes[0].x, archetypes[0].y, &stars);
    assert!((snap[0].1 - 1.0).abs() < 1.0e-5);
    // Mid-field blend sums cleanly to 1.0.
    let mid = compute_constellation_weights(0.55, 0.55, &stars);
    let sum: f32 = mid.iter().map(|(_, w)| w).sum();
    assert!((sum - 1.0).abs() < 1.0e-4);

    let sr = 48_000;
    let frames = 48_000 * 2;
    let src = sine_buffer(sr, 2, frames, 330.0, 0.45);
    let fp = extract_voice_fingerprint(&src);
    assert!((0.0..=1.0).contains(&fp.brightness_x));
    assert_eq!(fp.cepstral_env.len(), CEPSTRAL_BINS);

    let f0 = vec![330.0_f32; frames / F0_HOP_SAMPLES];
    let morphed = morph_vocal_constellation(
        &src,
        &[(&archetypes[0].cepstral_env, 0.6), (&archetypes[2].cepstral_env, 0.4)],
        &f0,
        &f0,
        None,
        None,
        None,
        &MorphParams::default(),
    )
    .unwrap();
    assert_eq!(morphed.num_frames(), frames);
    assert!(morphed.channels[0].iter().all(|s| s.is_finite()));

    let backing = sine_buffer(sr, 2, frames, 165.0, 0.35);
    let empty = std::sync::Arc::new(AudioBuffer::zeros(sr, 2, frames).unwrap());
    let phrases = segment_vocal_phrases(&src.to_mono_vec(), &f0, sr, F0_HOP_SAMPLES);
    let scene = SceneRuntimeAudio {
        sample_rate: sr,
        duration_frames: frames,
        f0_hop_samples: F0_HOP_SAMPLES,
        scale: detect_musical_scale(&f0),
        venue: AcousticVenueParams::from_preset(VenuePreset::ConcertHall),
        monitor_mode: SceneMonitorMode::LivingStage,
        master_target_lufs: -12.0,
        master_trim_db: 0.0,
        true_peak_ceiling_dbtp: -1.0,
        backing_gain_db: 0.0,
        harmony_bed_gain_db: -6.0,
        original: std::sync::Arc::new(src.clone()),
        lead_dry: std::sync::Arc::new(src),
        backing: std::sync::Arc::new(backing),
        harmony_bed: empty,
        source_f0_hz: std::sync::Arc::new(f0.clone()),
        target_f0_hz: std::sync::Arc::new(f0),
        phrases: std::sync::Arc::new(phrases.clone()),
        tension_curve: std::sync::Arc::new(vec![0.2; frames / F0_HOP_SAMPLES]),
        breath_curve: std::sync::Arc::new(vec![0.1; frames / F0_HOP_SAMPLES]),
        gestures: std::sync::Arc::new(vec![
            GesturePointRuntime {
                time_sec: 0.0,
                actor_idx: 0,
                x: -0.5,
                y: 1.0,
                z: 0.0,
                tension: 0.0,
                breath: 0.1,
                body: 0.0,
            },
            GesturePointRuntime {
                time_sec: 2.0,
                actor_idx: 0,
                x: 0.5,
                y: 1.3,
                z: 0.2,
                tension: 0.6,
                breath: 0.3,
                body: -0.1,
            },
        ]),
        actors: vec![
            ActorRuntimeState {
                actor_id: "lead".into(),
                position: StagePosition { x: 0.0, y: 1.0, z: 0.0 },
                choreography: ChoreographyMode::SlowOrbit,
                gain_db: 1.5,
                muted: false,
                solo: false,
                harmony: HarmonyRole::Lead,
                expression: ExpressionParams::default(),
                phrase_tiles: vec![Some(std::sync::Arc::new(morphed))],
            },
            ActorRuntimeState {
                actor_id: "twin".into(),
                position: StagePosition { x: -1.6, y: 1.9, z: 0.3 },
                choreography: ChoreographyMode::ChorusSurge,
                gain_db: -2.0,
                muted: false,
                solo: false,
                harmony: HarmonyRole::DiatonicThirdUp,
                expression: ExpressionParams { tension: 0.3, breath: 0.25, body: -0.2, warmth: 0.2 },
                phrase_tiles: vec![None; phrases.len()],
            },
        ],
    };

    let orbit_a = StagePosition { x: 1.0, y: 1.4, z: 0.0 }.animated(ChoreographyMode::SlowOrbit, 0.0, 0.5);
    let orbit_b = StagePosition { x: 1.0, y: 1.4, z: 0.0 }.animated(ChoreographyMode::SlowOrbit, 2.5, 0.5);
    assert!((orbit_a.x - orbit_b.x).abs() > 0.2, "SlowOrbit must move actor over time");

    let (master, _trim, stems) = render_scene_offline(&scene, true).unwrap();
    assert_eq!(master.num_frames(), frames);
    assert_eq!(stems.len(), 2);
    assert!(master.channels.iter().flatten().all(|x| x.is_finite()));
    let tp = measure_true_peak_dbtp(&master);
    assert!(tp <= -0.95, "living scene master true peak exceeded ceiling: {tp} dBTP");
}
