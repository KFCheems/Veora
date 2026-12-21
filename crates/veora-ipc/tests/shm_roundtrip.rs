use std::path::PathBuf;

use veora_dsp::AudioBuffer;
use veora_ipc::{InferenceClient, ShmSlab};

#[test]
fn test_shm_slab_roundtrip_crc_and_drop_cleanup() {
    let mut ch0 = vec![0.0_f32; 4096];
    let mut ch1 = vec![0.0_f32; 4096];
    for i in 0..4096 {
        let t = i as f32 / 48_000.0;
        ch0[i] = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5;
        ch1[i] = (2.0 * std::f32::consts::PI * 660.0 * t).cos() * 0.35;
    }
    let src = AudioBuffer::from_planar(48_000, vec![ch0, ch1]).unwrap();
    let slab = ShmSlab::from_audio(&src, true).unwrap();
    let path = slab.path().to_path_buf();
    assert!(path.exists());

    let reader = ShmSlab::open_readonly(&path, false).unwrap();
    let roundtrip = reader.read_audio().unwrap();
    assert_eq!(roundtrip.sample_rate, 48_000);
    assert_eq!(roundtrip.num_channels(), 2);
    assert_eq!(roundtrip.num_frames(), 4096);
    assert_eq!(roundtrip.channels[0], src.channels[0]);
    assert_eq!(roundtrip.channels[1], src.channels[1]);

    drop(reader);
    drop(slab);
    assert!(!path.exists(), "owned shm slab should unlink automatically on drop");
}

#[tokio::test]
async fn test_inference_client_ping_and_hardware_info() {
    let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../worker");
    let client = InferenceClient::new(&worker_dir);
    assert!(client.ping().await.unwrap());
    let hw = client.hardware_info().await.unwrap();
    assert!(hw.vram_total_mb > 0);
    assert!(hw.vram_budget_mb <= hw.vram_total_mb);
    assert!(!hw.python_version.is_empty());
    client.shutdown().await;
}

#[tokio::test]
async fn test_inference_client_phrase_tile_and_star_analysis() {
    use veora_ipc::{PhraseTileRequest, VoiceStarBlendSpec};

    let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../worker");
    let client = InferenceClient::new(&worker_dir);

    let sr = 48_000u32;
    let frames = 48_000usize;
    let wave: Vec<f32> = (0..frames)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 329.63 * i as f32 / sr as f32).sin())
        .collect();
    let audio = AudioBuffer::from_planar(sr, vec![wave.clone(), wave]).unwrap();
    let vocal_slab = ShmSlab::from_audio(&audio, false).unwrap();
    let f0 = vec![329.63_f32; frames / 480];
    let tgt_f0 = vec![415.30_f32; frames / 480];
    let src_f0_slab = ShmSlab::from_f0_curve(&f0, sr).unwrap();
    let tgt_f0_slab = ShmSlab::from_f0_curve(&tgt_f0, sr).unwrap();

    let star = client.analyze_voice_star(vocal_slab.path()).await.unwrap();
    assert!((0.0..=1.0).contains(&star.brightness_x));
    assert_eq!(star.cepstral_env.len(), 64);

    let tile_res = client
        .synthesize_phrase_tile(&PhraseTileRequest {
            job_id: "ipc-tile-test".into(),
            vocal_shm_path: vocal_slab.path().to_string_lossy().into_owned(),
            source_f0_shm_path: src_f0_slab.path().to_string_lossy().into_owned(),
            target_f0_shm_path: tgt_f0_slab.path().to_string_lossy().into_owned(),
            hop_samples: 480,
            stars: vec![VoiceStarBlendSpec {
                id: "star-1".into(),
                kind: "archetype".into(),
                weight: 1.0,
                formant_shift: 1.08,
                model_path: None,
                index_path: None,
                contentvec_path: None,
                cepstral_env: star.cepstral_env,
            }],
            expression: serde_json::json!({ "tension": 0.25, "breath": 0.2, "body": -0.1 }),
            index_rate: 0.55,
            protect: 0.33,
            formant_shift: 1.0,
            force_dsp: true,
            keep_warm: true,
        })
        .await
        .unwrap();

    let out_slab = ShmSlab::open_readonly(std::path::Path::new(&tile_res.tile_audio.path), true).unwrap();
    let out_audio = out_slab.read_audio().unwrap();
    assert_eq!(out_audio.num_frames(), frames);
    assert!(out_audio.channels[0].iter().all(|s| s.is_finite()));

    client.shutdown().await;
}
