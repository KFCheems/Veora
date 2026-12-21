use std::path::PathBuf;

use veora_core::{
    generate_studio_demo_fixtures, PipelineOrchestrator, PitchEditPoint, StageId,
};
use veora_dsp::{decode_audio_file, ExportBitDepth};

#[tokio::test]
async fn test_full_pipeline_live_worker_cache_invalidation_and_export() {
    let tmp = std::env::temp_dir().join(format!("veora_core_int_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let data_dir = tmp.join("data");
    let fixture_dir = tmp.join("fixtures");
    let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../worker");

    let fixtures = generate_studio_demo_fixtures(&fixture_dir).unwrap();
    let orch = PipelineOrchestrator::open(&data_dir, &worker_dir).unwrap();

    // 1. Ingest song + reference dry vocal.
    let p = orch.ingest_source_song(&fixtures.song_path, None).unwrap();
    assert_eq!(p.artifacts.hygiene.as_ref().unwrap().internal_sample_rate, 48_000);
    let p = orch
        .load_reference_vocal(&p.project_id, &fixtures.reference_vocal_path)
        .unwrap();
    assert!(p.reference_vocal.is_some());

    // 2. Run full 6-stage pipeline through the isolated Python veora-infer worker over /dev/shm UDS!
    // Use fast DSP + YIN-FFT explicitly in this synthetic integration test so it stays deterministic.
    let mut cfg = p.config.clone();
    cfg.force_dsp = true;
    cfg.pitch_method = "yin_fft".to_string();
    let mut rx = orch.subscribe_progress();
    let completed = orch
        .run_pipeline(&p.project_id, Some(cfg), true)
        .await
        .unwrap();
    assert!(completed.artifacts.converted_vocal_blob.is_some());
    assert!(completed.artifacts.master_blob.is_some());
    let tp = completed.artifacts.master_true_peak_dbtp.unwrap();
    assert!(tp <= -0.90, "master true peak exceeded ceiling: {tp} dBTP");

    // Verify all stages ran non-cached (except Ingest which was committed on import).
    let mut saw_separate = false;
    let mut saw_vc = false;
    while let Ok(evt) = rx.try_recv() {
        if evt.stage == StageId::Separate {
            saw_separate = true;
            assert!(!evt.cache_hit);
        }
        if evt.stage == StageId::VoiceConvert {
            saw_vc = true;
            assert!(!evt.cache_hit);
        }
    }
    assert!(saw_separate && saw_vc);

    // 3. Re-run identically: Separate, DeReverb, PitchExtract, VoiceConvert must ALL hit cache!
    let mut rx2 = orch.subscribe_progress();
    let _ = orch.run_pipeline(&p.project_id, None, true).await.unwrap();
    let mut cache_hits = 0usize;
    while let Ok(evt) = rx2.try_recv() {
        if evt.cache_hit
            && matches!(
                evt.stage,
                StageId::Separate | StageId::DeReverb | StageId::PitchExtract | StageId::VoiceConvert
            )
        {
            cache_hits += 1;
        }
    }
    assert_eq!(cache_hits, 4, "expected 4 cached stages on identical re-run");

    // 4. Edit F0 pitch contour -> ONLY VoiceConvert & MixMaster must re-run!
    let edit_pts: Vec<PitchEditPoint> = (60..140)
        .map(|idx| PitchEditPoint {
            frame_idx: idx,
            f0_hz: 392.0,
        })
        .collect();
    orch.apply_pitch_edits(&p.project_id, &edit_pts).unwrap();
    let mut rx3 = orch.subscribe_progress();
    let _ = orch.run_pipeline(&p.project_id, None, true).await.unwrap();
    let mut sep_cached = false;
    let mut derev_cached = false;
    let mut pitch_cached = false;
    let mut vc_recomputed = false;
    while let Ok(evt) = rx3.try_recv() {
        match evt.stage {
            StageId::Separate if evt.cache_hit => sep_cached = true,
            StageId::DeReverb if evt.cache_hit => derev_cached = true,
            StageId::PitchExtract if evt.cache_hit => pitch_cached = true,
            StageId::VoiceConvert if !evt.cache_hit && evt.fraction >= 1.0 => vc_recomputed = true,
            _ => {}
        }
    }
    assert!(sep_cached && derev_cached && pitch_cached && vc_recomputed);

    // 5. Simulate crash recovery: insert a stuck 'running' job and reopen DB.
    orch.db
        .record_job_state("crashed-job-001", &p.project_id, "running", "voice_convert")
        .unwrap();
    drop(orch);

    let orch2 = PipelineOrchestrator::open(&data_dir, &worker_dir).unwrap();
    let recoveries = orch2.detect_crash_recovery().unwrap();
    assert_eq!(recoveries.len(), 1);
    assert_eq!(recoveries[0].job_id, "crashed-job-001");
    assert!(recoveries[0].completed_stages.contains(&"separate".to_string()));

    // 6. Export lossless WAV 24-bit and FLAC 24-bit (+ stem pack) and verify roundtrip integrity.
    let wav_out = tmp.join("export/master.wav");
    let flac_out = tmp.join("export/master.flac");
    let wav_res = orch2
        .export_master(
            &p.project_id,
            &veora_core::ExportRequest {
                output_path: wav_out.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: true,
            },
        )
        .unwrap();
    assert_eq!(wav_res.stem_paths.len(), 3);
    assert!(wav_res.true_peak_dbtp <= -0.90);
    assert!(decode_audio_file(&wav_out).is_ok());

    let flac_res = orch2
        .export_master(
            &p.project_id,
            &veora_core::ExportRequest {
                output_path: flac_out.to_string_lossy().into_owned(),
                format: ExportBitDepth::Flac24,
                target_sample_rate: 44_100,
                export_stems: false,
            },
        )
        .unwrap();
    let decoded_flac = decode_audio_file(&flac_out).unwrap();
    assert_eq!(decoded_flac.sample_rate, 44_100);
    assert!(flac_res.file_size_bytes > 1024);

    orch2.worker.shutdown().await;
    let _ = std::fs::remove_dir_all(&tmp);
}
