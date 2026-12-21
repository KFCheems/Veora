use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use veora_core::{
    sample_gesture_automation, ExportRequest, GestureKeyframe, PipelineOrchestrator, SceneDirector,
    TileStatus,
};
use veora_dsp::{decode_audio_file, ExportBitDepth, VenuePreset};

#[tokio::test]
async fn test_living_scene_end_to_end_direction_crystallize_and_export() {
    let tmp = std::env::temp_dir().join(format!("veora_living_int_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let data_dir = tmp.join("data");
    let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../worker");

    let orch = Arc::new(PipelineOrchestrator::open(&data_dir, &worker_dir).unwrap());
    let director = SceneDirector::new(Arc::clone(&orch));

    // 1. Atomize studio demo into a Living Scene with breath-bounded phrases, scale, and Reference Star.
    let scene = director.create_demo_scene(false, true).await.unwrap();
    assert!(!scene.phrases.is_empty());
    assert!(scene.stars.len() >= 5); // 4 archetypes + demo reference star
    assert!(scene.actors.len() >= 2); // Lead + +3rd Twin

    // 2. Apply Chinese Semantic Direction prompt.
    let outcome = director
        .apply_semantic_direction(&scene.scene_id, "高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂")
        .unwrap();
    assert_eq!(outcome.scene.venue.preset, VenuePreset::GlassCathedral);
    assert!(outcome.scene.actors.len() >= 3);
    assert!(outcome.needs_recrystallize);

    // 3. Record and sample gesture automation.
    let kfs = vec![
        GestureKeyframe {
            time_sec: 0.0,
            actor_id: "actor-lead".into(),
            x: -1.0,
            y: 1.0,
            z: 0.0,
            tension: 0.0,
            breath: 0.2,
            body: 0.0,
            timbre_x: 0.3,
            timbre_y: 0.5,
        },
        GestureKeyframe {
            time_sec: 2.0,
            actor_id: "actor-lead".into(),
            x: 1.0,
            y: 2.0,
            z: 0.4,
            tension: 0.8,
            breath: 0.6,
            body: -0.2,
            timbre_x: 0.7,
            timbre_y: 0.7,
        },
    ];
    let with_g = director
        .record_gesture_keyframes(&scene.scene_id, kfs)
        .unwrap();
    let mid = sample_gesture_automation(&with_g.gestures, "actor-lead", 1.0).unwrap();
    assert!(mid.x.abs() < 0.01);
    assert!((mid.tension - 0.4).abs() < 0.01);

    // 4. Playhead-prioritized streaming crystallization with live tile hot-swap callback.
    let swapped = Arc::new(AtomicUsize::new(0));
    let swapped_cb = Arc::clone(&swapped);
    let cryst = director
        .crystallize_scene_streaming(
            &scene.scene_id,
            1.2,
            Some(0),
            false,
            true,
            move |_aid, _pidx, _buf| {
                swapped_cb.fetch_add(1, Ordering::Relaxed);
            },
        )
        .await
        .unwrap();
    assert!(swapped.load(Ordering::Relaxed) >= cryst.actors.len());
    assert!(cryst
        .actors
        .iter()
        .all(|a| a.tiles.iter().all(|t| t.status == TileStatus::NeuralCrystallized)));

    // 5. Blob GC must protect all living scene blobs & crystallized tiles!
    let stats_before = orch.cache_stats().unwrap();
    let stats_after = orch.gc_cache().unwrap();
    assert_eq!(stats_before.blob_count, stats_after.blob_count);

    // 6. Export lossless 24-bit WAV + spatial actor stems + 24-bit FLAC.
    let wav_out = tmp.join("export/living_master.wav");
    let flac_out = tmp.join("export/living_master.flac");
    let res_wav = director
        .export_scene_master(
            &scene.scene_id,
            &ExportRequest {
                output_path: wav_out.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: true,
            },
        )
        .unwrap();
    assert!(res_wav.true_peak_dbtp <= -0.95);
    assert_eq!(res_wav.stem_paths.len(), cryst.actors.len() + 1); // backing + per-actor spatial stems
    assert!(decode_audio_file(&wav_out).is_ok());

    let res_flac = director
        .export_scene_master(
            &scene.scene_id,
            &ExportRequest {
                output_path: flac_out.to_string_lossy().into_owned(),
                format: ExportBitDepth::Flac24,
                target_sample_rate: 48_000,
                export_stems: false,
            },
        )
        .unwrap();
    assert!(res_flac.file_size_bytes > 1024);
    assert!(decode_audio_file(&flac_out).is_ok());

    let _ = std::fs::remove_dir_all(&tmp);
}
