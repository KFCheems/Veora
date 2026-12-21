mod commands;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use commands::AppState;
use tauri::Emitter;
use tokio::sync::Mutex;
use veora_audio::RealtimeAudioEngine;
use veora_core::PipelineOrchestrator;
use veora_dsp::MixRackParams;

fn resolve_data_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        PathBuf::from(xdg).join("veora")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".local/share/veora")
    } else {
        std::env::temp_dir().join("veora-data")
    }
}

fn resolve_worker_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_worker = manifest_dir.join("../../../worker");
    if repo_worker.is_dir() {
        return repo_worker;
    }
    PathBuf::from("worker")
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    let data_dir = resolve_data_dir();
    let worker_dir = resolve_worker_dir();
    let orch = Arc::new(
        PipelineOrchestrator::open(&data_dir, &worker_dir)
            .expect("initialize Veora PipelineOrchestrator"),
    );
    let recoveries = orch.detect_crash_recovery().unwrap_or_default();
    if !recoveries.is_empty() {
        tracing::info!(
            "detected {} interrupted pipeline job(s) ready for WAL checkpoint recovery",
            recoveries.len()
        );
    }

    let audio = Arc::new(RealtimeAudioEngine::new(MixRackParams::default(), false));
    let app_state = AppState {
        orch: Arc::clone(&orch),
        audio: Arc::clone(&audio),
        active_project_id: Mutex::new(None),
        pending_recoveries: Mutex::new(recoveries),
    };

    let orch_bg = Arc::clone(&orch);
    let audio_bg = Arc::clone(&audio);

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(app_state)
        .setup(move |app| {
            let handle = app.handle().clone();

            // Forward pipeline progress events to WebView.
            let mut rx = orch_bg.subscribe_progress();
            let h_prog = handle.clone();
            tauri::async_runtime::spawn(async move {
                while let Ok(evt) = rx.recv().await {
                    let _ = h_prog.emit("veora://pipeline-progress", evt);
                }
            });

            // Forward 60 Hz real-time telemetry snapshots (never blocks audio thread).
            let h_meter = handle.clone();
            let audio_meter = Arc::clone(&audio_bg);
            tauri::async_runtime::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(16));
                loop {
                    ticker.tick().await;
                    let snap = audio_meter.poll_meter();
                    let _ = h_meter.emit("veora://meters", snap);
                }
            });

            Ok(())
        })
        .on_window_event(move |_window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                let w = Arc::clone(&orch.worker);
                tauri::async_runtime::spawn(async move {
                    w.shutdown().await;
                });
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_bootstrap_state,
            commands::load_source_song,
            commands::load_demo_studio_song,
            commands::load_reference_vocal,
            commands::import_voice_model,
            commands::run_cover_pipeline,
            commands::resume_interrupted_job,
            commands::dismiss_recovery,
            commands::cancel_pipeline,
            commands::update_pitch_edits,
            commands::reset_pitch_edits,
            commands::update_mix_params,
            commands::set_monitor_mode,
            commands::transport_play,
            commands::transport_pause,
            commands::transport_stop,
            commands::transport_seek,
            commands::transport_set_loop,
            commands::get_eq_curve,
            commands::set_vram_budget,
            commands::purge_vram,
            commands::gc_blob_cache,
            commands::export_master_audio,
            commands::resolve_character_model,
            commands::export_music_video,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Veora desktop workstation");
}
