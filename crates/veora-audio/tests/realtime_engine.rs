use std::f32::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use veora_audio::{LoadedStems, RealtimeAudioEngine};
use veora_dsp::{AudioBuffer, MixRackParams, MonitorMode, INTERNAL_SAMPLE_RATE};

#[test]
fn test_realtime_engine_lockfree_playback_and_metering() {
    let engine = RealtimeAudioEngine::new(MixRackParams::default(), true);
    let frames = INTERNAL_SAMPLE_RATE as usize; // 1 second
    let mut wave = vec![0.0_f32; frames];
    for (i, s) in wave.iter_mut().enumerate() {
        *s = 0.85 * (2.0 * PI * 440.0 * i as f32 / INTERNAL_SAMPLE_RATE as f32).sin();
    }
    let buf = Arc::new(AudioBuffer::from_planar(INTERNAL_SAMPLE_RATE, vec![wave.clone(), wave]).unwrap());
    engine.load_stems(LoadedStems {
        original: Arc::clone(&buf),
        converted_vocal: Arc::clone(&buf),
        dry_vocal: Arc::clone(&buf),
        backing: Arc::clone(&buf),
        harmony: Arc::new(AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, frames).unwrap()),
        duration_frames: frames as u64,
    });

    let mut params = engine.current_params();
    params.monitor_mode = MonitorMode::Cover;
    params.master_trim_db = 4.0; // push hot into the 4x True Peak limiter
    engine.update_params(params);

    engine.play();
    thread::sleep(Duration::from_millis(160));
    let meter = engine.poll_meter();
    engine.stop();

    assert!(meter.playhead_frame > 0, "expected playhead to advance");
    assert!(meter.momentary_lufs.is_finite());
    assert!(meter.integrated_lufs.is_finite());
    assert_eq!(meter.spectrum_db.len(), 64);
    assert!(meter.spectrum_db.iter().all(|v| v.is_finite()));
    assert!(
        meter.true_peak_dbtp <= -0.95,
        "expected true peak <= -0.95 dBTP, got {}",
        meter.true_peak_dbtp
    );
}
