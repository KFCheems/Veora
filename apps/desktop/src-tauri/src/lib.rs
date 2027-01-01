mod commands;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use commands::AppState;
use tauri::{Emitter, Manager};
use tokio::sync::Mutex;
use veora_audio::LivingSceneAudioEngine;
use veora_core::{default_data_dir, PipelineOrchestrator, SceneDirector};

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
            tracing::info!("Veora Pure-Native data_dir={}", data_dir.display());

            let orch = Arc::new(
                PipelineOrchestrator::open(&data_dir)
                    .expect("initialize pure-native PipelineOrchestrator"),
            );
            let director = Arc::new(SceneDirector::new(Arc::clone(&orch)));
            let scene_audio = Arc::new(LivingSceneAudioEngine::new(false));
            let dir_bg = Arc::clone(&director);
            let scene_audio_bg = Arc::clone(&scene_audio);

            app.manage(AppState {
                orch,
                director,
                scene_audio,
                active_scene_id: Mutex::new(None),
                batch_queue_cancel: Arc::new(AtomicBool::new(false)),
                batch_queue_running: Arc::new(AtomicBool::new(false)),
                live_vc_session: Arc::new(std::sync::Mutex::new(None)),
            });

            let handle = app.handle().clone();

            let mut tile_rx = dir_bg.subscribe_tiles();
            let h_tile = handle.clone();
            tauri::async_runtime::spawn(async move {
                while let Ok(evt) = tile_rx.recv().await {
                    let _ = h_tile.emit("veora://tile-update", evt);
                }
            });

            let h_meter = handle.clone();
            let scene_meter = Arc::clone(&scene_audio_bg);
            tauri::async_runtime::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(16));
                loop {
                    ticker.tick().await;
                    let sc_snap = scene_meter.poll_meter();
                    let _ = h_meter.emit("veora://scene-meters", sc_snap);
                }
            });

            Ok(())
        })
        .on_window_event(move |window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                if let Some(state) = tauri::Manager::try_state::<AppState>(window) {
                    state.director.cancel_crystallization();
                    state.batch_queue_cancel.store(true, Ordering::Relaxed);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_living_bootstrap,
            commands::load_song_scene,
            commands::load_demo_scene,
            commands::create_void_scene,
            commands::forge_voice_star,
            commands::import_vvoice_star,
            commands::export_vvoice_star,
            commands::move_actor_stage,
            commands::set_actor_choreography,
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
            commands::trigger_live_note,
            commands::scene_play,
            commands::scene_pause,
            commands::scene_stop,
            commands::scene_seek,
            commands::scene_set_loop,
            commands::gc_blob_cache,
            commands::export_living_scene_capsule,
            commands::export_living_scene_audio,
            commands::export_living_scene_video,
            commands::inspect_vocal_qc,
            commands::parse_lyrics_input,
            commands::align_lyrics_local_onnx_cmd,
            commands::export_lyrics_subtitle_cmd,
            commands::inspect_audio_key_and_tempo_cmd,
            commands::get_audio_waveform_peaks,
            commands::get_audio_pitch_overlay,
            commands::read_audio_window_wav_b64,
            commands::read_ab_audition_window_bundle,
            commands::read_multi_stem_audition_window,
            commands::patch_vocal_window,
            commands::quick_patch_vocal_window,
            commands::batch_auto_patch_vocal,
            commands::curate_voice_dataset,
            commands::prune_curated_slices,
            commands::hunt_voice_for_prompt,
            commands::execute_autonomous_cover_cmd,
            commands::execute_batch_cover_queue_cmd,
            commands::cancel_batch_cover_queue,
            commands::auto_tag_character_asset_range,
            commands::download_community_model,
            commands::list_character_assets,
            commands::register_character_asset,
            commands::inspect_character_vault_health,
            commands::update_character_asset,
            commands::remove_character_asset,
            commands::get_neural_bridge_status,
            commands::diagnose_neural_bridge,
            commands::configure_neural_bridge,
            commands::get_local_onnx_status,
            commands::configure_local_onnx,
            commands::clear_local_onnx_session_pool_cmd,
            commands::process_live_vc_chunk_cmd,
            commands::reset_live_vc_session_cmd,
            commands::export_cover_archive_cmd,
            commands::execute_duet_cover_cmd,
            commands::execute_autonomous_duet_cmd,
            commands::export_master_with_preset,
            commands::remix_vocal_with_backing,
            commands::load_studio_session_snapshot,
            commands::save_studio_session_snapshot,
            commands::clear_studio_session_snapshot,
            commands::submit_neural_train_job,
            commands::poll_neural_train_job,
            commands::cancel_neural_train_job,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Veora Pure-Native");
}
