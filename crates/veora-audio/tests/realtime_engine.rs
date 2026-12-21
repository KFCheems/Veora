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

#[test]
fn test_living_scene_engine_hotswap_and_spatial_telemetry() {
    use veora_audio::LivingSceneAudioEngine;
    use veora_dsp::{
        detect_musical_scale, segment_vocal_phrases, AcousticVenueParams, ActorRuntimeState,
        ChoreographyMode, ExpressionParams, HarmonyRole, SceneMonitorMode, SceneRuntimeAudio,
        StagePosition, VenuePreset, F0_HOP_SAMPLES,
    };

    let engine = LivingSceneAudioEngine::new(true);
    let frames = INTERNAL_SAMPLE_RATE as usize * 3; // 3 seconds
    let mut wave = vec![0.0_f32; frames];
    for (i, s) in wave.iter_mut().enumerate() {
        *s = 0.5 * (2.0 * PI * 330.0 * i as f32 / INTERNAL_SAMPLE_RATE as f32).sin();
    }
    let buf = Arc::new(
        AudioBuffer::from_planar(INTERNAL_SAMPLE_RATE, vec![wave.clone(), wave.clone()]).unwrap(),
    );
    let empty = Arc::new(AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, frames).unwrap());
    let f0 = vec![330.0_f32; frames / F0_HOP_SAMPLES];
    let phrases = segment_vocal_phrases(&wave, &f0, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES);
    let num_phrases = phrases.len();

    let scene = SceneRuntimeAudio {
        sample_rate: INTERNAL_SAMPLE_RATE,
        duration_frames: frames,
        f0_hop_samples: F0_HOP_SAMPLES,
        scale: detect_musical_scale(&f0),
        venue: AcousticVenueParams::from_preset(VenuePreset::MidnightStudio),
        monitor_mode: SceneMonitorMode::LivingStage,
        master_target_lufs: -12.0,
        master_trim_db: 2.0,
        true_peak_ceiling_dbtp: -1.0,
        backing_gain_db: -3.0,
        harmony_bed_gain_db: -6.0,
        original: Arc::clone(&buf),
        lead_dry: Arc::clone(&buf),
        backing: Arc::clone(&buf),
        harmony_bed: empty,
        source_f0_hz: Arc::new(f0.clone()),
        target_f0_hz: Arc::new(f0),
        phrases: Arc::new(phrases),
        tension_curve: Arc::new(vec![0.0; frames / F0_HOP_SAMPLES]),
        breath_curve: Arc::new(vec![0.1; frames / F0_HOP_SAMPLES]),
        gestures: Arc::new(Vec::new()),
        actors: vec![
            ActorRuntimeState {
                actor_id: "lead".into(),
                position: StagePosition { x: 0.0, y: 1.0, z: 0.0 },
                choreography: ChoreographyMode::SlowOrbit,
                gain_db: 0.0,
                muted: false,
                solo: false,
                harmony: HarmonyRole::Lead,
                expression: ExpressionParams::default(),
                phrase_tiles: vec![None; num_phrases],
            },
            ActorRuntimeState {
                actor_id: "twin".into(),
                position: StagePosition { x: -1.8, y: 1.6, z: 0.2 },
                choreography: ChoreographyMode::BreathingSway,
                gain_db: -2.0,
                muted: false,
                solo: false,
                harmony: HarmonyRole::DiatonicThirdUp,
                expression: ExpressionParams::default(),
                phrase_tiles: vec![None; num_phrases],
            },
        ],
    };

    engine.load_scene(scene);
    engine.play();
    engine.trigger_live_note(Some(392.0));
    thread::sleep(Duration::from_millis(90));
    engine.trigger_live_note(None);

    // Mid-playback live 3D movement + neural tile hot-swap!
    engine.mutate_scene(|sc| {
        sc.actors[0].position = StagePosition { x: 0.9, y: 1.2, z: 0.3 };
        sc.venue = AcousticVenueParams::from_preset(VenuePreset::GlassCathedral);
    });
    engine.hot_swap_actor_tile("lead", 0, Arc::clone(&buf));
    thread::sleep(Duration::from_millis(120));

    let snap = engine.poll_meter();
    engine.stop();

    assert!(snap.playhead_frame > 0, "expected playhead to advance");
    assert_eq!(snap.actors.len(), 2);
    assert!(snap.actors.iter().all(|a| a.rms_level.is_finite()));
    assert!(snap.actors[0].is_neural_active, "expected lead tile hot-swap to activate neural state");
    assert!(
        snap.true_peak_dbtp <= -0.95,
        "expected living scene true peak <= -0.95 dBTP, got {}",
        snap.true_peak_dbtp
    );
}
