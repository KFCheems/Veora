use std::f32::consts::PI;

use veora_dsp::{extract_f0_yin_fft, AudioBuffer, ExpressionParams, F0_HOP_SAMPLES, INTERNAL_SAMPLE_RATE};
use veora_nn::{
    builtin_neural_archetypes, distill_voice_capsule, inspect_safetensors_file,
    synthesize_from_void_phrase, synthesize_hnm_phrase, HnmSynthParams, VoiceDnaCapsule,
};

fn synth_harmonic_vocal(freq_hz: f32, seconds: f32) -> AudioBuffer {
    let frames = (INTERNAL_SAMPLE_RATE as f32 * seconds) as usize;
    let mut wave = vec![0.0_f32; frames];
    for (i, s) in wave.iter_mut().enumerate() {
        let t = i as f32 / INTERNAL_SAMPLE_RATE as f32;
        let vib = 1.0 + 0.007 * (2.0 * PI * 5.3 * t).sin();
        let p = 2.0 * PI * freq_hz * vib * t;
        *s = 0.35 * p.sin() + 0.22 * (2.0 * p).sin() + 0.14 * (3.0 * p).sin() + 0.08 * (5.0 * p).sin();
    }
    AudioBuffer::from_planar(INTERNAL_SAMPLE_RATE, vec![wave.clone(), wave]).unwrap()
}

#[test]
fn test_voice_dna_distillation_convergence_and_vvoice_integrity() {
    let clip = synth_harmonic_vocal(329.63, 2.2);
    let (capsule, report) = distill_voice_capsule(&clip, "TestStar", false).unwrap();

    assert!(report.trained_frames >= 50);
    assert!(
        report.final_loss < report.initial_loss * 0.65,
        "expected AdamW convergence: init={}, final={}",
        report.initial_loss,
        report.final_loss
    );
    assert!(
        report.capsule_bytes > 10_000 && report.capsule_bytes < 150_000,
        "expected compact ~62KB .vvoice capsule, got {} bytes",
        report.capsule_bytes
    );
    assert!(
        report.elapsed_ms < 4000,
        "expected fast CPU distillation, took {} ms",
        report.elapsed_ms
    );

    // Roundtrip encode/decode + CRC32 tamper rejection.
    let mut encoded = capsule.encode_vvoice().unwrap();
    let decoded = VoiceDnaCapsule::decode_vvoice(&encoded).unwrap();
    assert_eq!(decoded.meta.name, "TestStar");
    assert_eq!(decoded.net.param_count(), capsule.net.param_count());

    let last = encoded.len() - 1;
    encoded[last] ^= 0xFF;
    assert!(
        VoiceDnaCapsule::decode_vvoice(&encoded).is_err(),
        "corrupted .vvoice payload must fail CRC32 check"
    );
}

#[test]
fn test_hnm_multistar_synthesis_and_void_singing() {
    let archetypes = builtin_neural_archetypes();
    assert_eq!(archetypes.len(), 4);
    let src = synth_harmonic_vocal(293.66, 1.5); // D4
    let f0 = vec![293.66_f32; src.num_frames() / F0_HOP_SAMPLES];
    let target_f0 = vec![392.00_f32; f0.len()]; // G4 (+5 st)

    let out = synthesize_hnm_phrase(
        &src,
        &[(&archetypes[0], 0.65), (&archetypes[1], 0.35)],
        &f0,
        &target_f0,
        None,
        None,
        &HnmSynthParams {
            protect: 0.35,
            formant_shift: 1.05,
            vibrato_depth: 0.2,
            expression: ExpressionParams { tension: 0.35, breath: 0.25, body: -0.1, warmth: 0.2 },
            f0_hop_samples: F0_HOP_SAMPLES,
        },
    )
    .unwrap();
    assert_eq!(out.num_frames(), src.num_frames());
    assert!(out.channels[0].iter().all(|s| s.is_finite()));
    assert!(out.rms() > 0.05);
    let rms_ratio = out.rms() / src.rms().max(1.0e-6);
    assert!(
        (0.35..=2.0).contains(&rms_ratio),
        "expected HNM output RMS matched to source (ratio 0.35..=2.0), got {rms_ratio:.3} (out={}, src={})",
        out.rms(),
        src.rms()
    );

    let pitch = extract_f0_yin_fft(&out.channels[0][4800..48000], INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 150.0, 900.0);
    let voiced: Vec<f32> = pitch.f0_hz.into_iter().filter(|&f| f > 0.0).collect();
    assert!(!voiced.is_empty());
    let avg = voiced.iter().sum::<f32>() / voiced.len() as f32;
    assert!((avg - 392.0).abs() < 15.0, "expected ~392 Hz HNM output, got {avg}");

    // Pure zero-input Sing From Void synthesis.
    let void_out = synthesize_from_void_phrase(
        INTERNAL_SAMPLE_RATE as usize,
        INTERNAL_SAMPLE_RATE,
        &[(&archetypes[2], 1.0)],
        &vec![220.0_f32; 100],
        &vec![0.15_f32; 100],
        &vec![0.25_f32; 100],
        &vec![0.20_f32; 100],
        &HnmSynthParams::default(),
    )
    .unwrap();
    assert_eq!(void_out.num_frames(), INTERNAL_SAMPLE_RATE as usize);
    assert!(void_out.channels[0].iter().all(|s| s.is_finite()));
    assert!(void_out.rms() > 0.03);
}

#[test]
fn test_pure_rust_safetensors_inspector() {
    let tmp = std::env::temp_dir().join(format!("veora_st_test_{}.safetensors", std::process::id()));
    let header = r#"{"weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"bias":{"dtype":"F32","shape":[4],"data_offsets":[64,80]}}"#;
    let hb = header.as_bytes();
    let mut bytes = Vec::with_capacity(8 + hb.len() + 80);
    bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hb);
    bytes.extend_from_slice(&[0u8; 80]);
    std::fs::write(&tmp, &bytes).unwrap();

    let summary = inspect_safetensors_file(&tmp).unwrap();
    assert_eq!(summary.tensor_count, 2);
    assert_eq!(summary.total_parameters, 36);
    assert_eq!(summary.dtypes, vec!["F16".to_string(), "F32".to_string()]);
    let _ = std::fs::remove_file(&tmp);
}
