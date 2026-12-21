mod commands;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use commands::AppState;
use tauri::{Emitter, Manager};
use tokio::sync::Mutex;
use veora_audio::{LivingSceneAudioEngine, RealtimeAudioEngine};
use veora_core::{default_data_dir, resolve_worker_dir, PipelineOrchestrator, SceneDirector};
use veora_dsp::MixRackParams;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            let data_dir = default_data_dir();
            let resource_dir = app.path().resource_dir().ok();
            let dev_worker = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../worker");
            let worker_dir = resolve_worker_dir(resource_dir.as_deref(), Some(&dev_worker), &data_dir);
            tracing::info!("Veora v2 data_dir={} worker_dir={}", data_dir.display(), worker_dir.display());

            let orch = Arc::new(
                PipelineOrchestrator::open(&data_dir, &worker_dir)
                    .expect("initialize Veora PipelineOrchestrator"),
            );
            let director = Arc::new(SceneDirector::new(Arc::clone(&orch)));
            let recoveries = orch.detect_crash_recovery().unwrap_or_default();
            if !recoveries.is_empty() {
                tracing::info!(
                    "detected {} interrupted pipeline job(s) ready for WAL checkpoint recovery",
                    recoveries.len()
                );
            }

            let audio = Arc::new(RealtimeAudioEngine::new(MixRackParams::default(), false));
            let scene_audio = Arc::new(LivingSceneAudioEngine::new(false));
            let orch_bg = Arc::clone(&orch);
            let dir_bg = Arc::clone(&director);
            let audio_bg = Arc::clone(&audio);
            let scene_audio_bg = Arc::clone(&scene_audio);

            app.manage(AppState {
                orch,
                director,
                audio,
                scene_audio,
                active_project_id: Mutex::new(None),
                active_scene_id: Mutex::new(None),
                pending_recoveries: Mutex::new(recoveries),
            });

            let handle = app.handle().clone();

            // Forward pipeline progress events to WebView.
            let mut rx = orch_bg.subscribe_progress();
            let h_prog = handle.clone();
            tauri::async_runtime::spawn(async move {
                while let Ok(evt) = rx.recv().await {
                    let _ = h_prog.emit("veora://pipeline-progress", evt);
                }
            });

            // Forward live Dual-Reality phrase tile crystallization updates.
            let mut tile_rx = dir_bg.subscribe_tiles();
            let h_tile = handle.clone();
            tauri::async_runtime::spawn(async move {
                while let Ok(evt) = tile_rx.recv().await {
                    let _ = h_tile.emit("veora://tile-update", evt);
                }
            });

            // Forward 60 Hz real-time telemetry snapshots (never blocks audio threads).
            let h_meter = handle.clone();
            let audio_meter = Arc::clone(&audio_bg);
            let scene_meter = Arc::clone(&scene_audio_bg);
            tauri::async_runtime::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(16));
                loop {
                    ticker.tick().await;
                    let snap = audio_meter.poll_meter();
                    let _ = h_meter.emit("veora://meters", snap);
                    let sc_snap = scene_meter.poll_meter();
                    let _ = h_meter.emit("veora://scene-meters", sc_snap);
                }
            });

            Ok(())
        })
        .on_window_event(move |window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                if let Some(state) = window.try_state::<AppState>() {
                    state.director.cancel_crystallization();
                    let w = Arc::clone(&state.orch.worker);
                    tauri::async_runtime::spawn(async move {
                        w.shutdown().await;
                    });
                }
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
            // Veora v2 Living Acoustic Observatory commands
            commands::get_living_bootstrap,
            commands::load_song_scene,
            commands::load_demo_scene,
            commands::add_reference_star,
            commands::import_model_star,
            commands::resolve_character_star,
            commands::move_actor_stage,
            commands::move_actor_timbre,
            commands::update_actor_expression,
            commands::update_actor_harmony,
            commands::toggle_actor_mute_solo,
            commands::summon_scene_actor,
            commands::remove_scene_actor,
            commands::update_scene_venue,
            commands::set_scene_monitor_mode,
            commands::update_scene_master_settings,
            commands::sculpt_phrase_ribbon,
            commands::prioritize_phrase_crystallize,
            commands::apply_scene_direction,
            commands::record_gesture_keyframes,
            commands::clear_gesture_automation,
            commands::scene_play,
            commands::scene_pause,
            commands::scene_stop,
            commands::scene_seek,
            commands::scene_set_loop,
            commands::export_living_scene_audio,
            commands::export_living_scene_video,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Veora desktop workstation");
}
