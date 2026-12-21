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
