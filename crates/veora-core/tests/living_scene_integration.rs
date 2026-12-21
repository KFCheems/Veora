use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use veora_core::{
    sample_gesture_automation, ExportRequest, GestureKeyframe, PipelineOrchestrator, SceneDirector,
    TileStatus,
};
use veora_dsp::{decode_audio_file, ChoreographyMode, ExportBitDepth, VenuePreset};

#[test]
fn test_pure_native_living_scene_void_and_vvoice_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("veora_living_native_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let data_dir = tmp.join("data");

    let orch = Arc::new(PipelineOrchestrator::open(&data_dir).unwrap());
    let director = SceneDirector::new(Arc::clone(&orch));

    // 1. Demo scene natively distills a real `.vvoice` capsule from reference vocal!
    let scene = director.create_demo_scene().unwrap();
    assert!(!scene.phrases.is_empty());
    assert!(scene.stars.len() >= 5);
    assert!(scene.actors.len() >= 2);
    let distilled_star = scene
        .stars
        .iter()
        .find(|s| s.capsule_path.is_some())
        .expect("expected distilled .vvoice neural star");
    assert!(distilled_star.capsule_bytes > 10_000 && distilled_star.capsule_bytes < 150_000);

    // 2. Export & re-import `.vvoice` portable capsule.
    let vvoice_out = tmp.join("exported.vvoice");
    let exported_bytes = director
        .export_vvoice_star(&scene.scene_id, &distilled_star.star_id, &vvoice_out)
        .unwrap();
    assert!(exported_bytes > 10_000);
    let reimported = director
        .import_vvoice_star(&scene.scene_id, &vvoice_out)
        .unwrap();
    assert!(!reimported.stars.is_empty());

    // 3. Semantic Director with Choreography.
    let outcome = director
        .apply_semantic_direction(
            &scene.scene_id,
            "高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂 + 环绕轨道",
        )
        .unwrap();
    assert_eq!(outcome.scene.venue.preset, VenuePreset::GlassCathedral);
    assert!(outcome
        .scene
        .actors
        .iter()
        .all(|a| a.choreography == ChoreographyMode::SlowOrbit));

    // 4. Gesture automation record + sample.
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
    let with_g = director.record_gesture_keyframes(&scene.scene_id, kfs).unwrap();
    let mid = sample_gesture_automation(&with_g.gestures, "actor-lead", 1.0).unwrap();
    assert!(mid.x.abs() < 0.01);

    // 5. Parallel multi-core streaming HNM neural crystallization!
    let swapped = Arc::new(AtomicUsize::new(0));
    let swapped_cb = Arc::clone(&swapped);
    let cryst = director
        .crystallize_scene_streaming(&scene.scene_id, 1.0, Some(0), move |_aid, _pidx, _buf| {
            swapped_cb.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
    assert!(swapped.load(Ordering::Relaxed) >= cryst.actors.len());
    assert!(cryst
        .actors
        .iter()
        .all(|a| a.tiles.iter().all(|t| t.status == TileStatus::NeuralCrystallized)));

    // 6. Export portable `.veora.json` capsule + Blob GC integrity.
    let capsule_json = tmp.join("scene.veora.json");
    let json_len = director
        .export_scene_capsule_json(&scene.scene_id, &capsule_json)
        .unwrap();
    assert!(json_len > 500);
    let stats_before = orch.cache_stats().unwrap();
    let stats_after = orch.gc_cache().unwrap();
    assert_eq!(stats_before.blob_count, stats_after.blob_count);

    // 7. Export lossless 24-bit WAV + spatial actor stems + FLAC.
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
    assert_eq!(res_wav.stem_paths.len(), cryst.actors.len() + 1);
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

    // 8. Create From Void zero-input synthesis + export!
    let void_scene = director.create_void_scene(5.0).unwrap();
    assert!(void_scene.is_void_scene);
    let void_cryst = director
        .crystallize_scene_streaming(&void_scene.scene_id, 0.0, Some(0), |_a, _p, _b| {})
        .unwrap();
    let void_wav = tmp.join("export/void_master.wav");
    let void_res = director
        .export_scene_master(
            &void_cryst.scene_id,
            &ExportRequest {
                output_path: void_wav.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: false,
            },
        )
        .unwrap();
    assert!(void_res.true_peak_dbtp <= -0.95);
    assert!(decode_audio_file(&void_wav).unwrap().rms() > 0.02);

    let _ = std::fs::remove_dir_all(&tmp);
}
