//! Pure-Native Tauri v2 command layer (Zero Python, Zero IPC, Zero PyTorch).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};
use tokio::sync::Mutex;
use veora_audio::{LivingSceneAudioEngine, SceneMeterSnapshot};
use veora_core::{
    align_wav_file_lyrics_local_onnx, batch_auto_patch_vocal_buffer_with_node,
    build_ab_audition_window_from_paths,
    build_stem_audition_window_from_paths, build_waveform_peaks, build_waveform_pitch_overlay,
    cancel_neural_train, clear_local_onnx_session_pool, curate_dataset_files_with_options,
    diagnose_neural_node, download_community_rvc_model, encode_wav_window_pcm16_b64,
    execute_autonomous_cover_with_progress, execute_batch_cover_queue_with_progress,
    execute_duet_cover_file, export_cover_archive_bundle, format_parsed_lyrics_as_ass,
    format_parsed_lyrics_as_lrc, format_parsed_lyrics_as_srt, hunt_voice_waterfall,
    local_onnx_session_pool_stats, poll_neural_train, probe_local_onnx, probe_neural_node,
    prune_curated_dataset_slices, register_trained_voice_to_vault, render_music_video,
    submit_neural_train, surgical_patch_vocal_buffer_with_node, write_lyrics_file_atomic,
    AbAuditionWindowBundle, AssKaraokeStyleOptions,
    AutonomousCoverOutcome,
    AutonomousCoverRequest, AutonomousProgressEvent, BatchAutoPatchRequest, BatchAutoPatchResult,
    BatchCoverQueueItem, BatchCoverQueueOutcome, BatchCoverQueueRequest, CacheStats,
    CharacterAssetCard, CharacterAssetVault, CommunityDownloadOutcome, CommunityDownloadRequest,
    CoverArchiveRequest, CoverArchiveResult, DatasetCurationOutcome, DirectionOutcome,
    DuetCoverOutcome, DuetCoverRequest, ExportRequest, ExportResult, GestureKeyframe,
    HardwareStatus, LiveVcChunkResult, LiveVcPreviewConfig, LiveVcSession, LivingScene,
    LocalOnnxConfig, LocalOnnxCtcAlignResult, LocalOnnxExecutionProvider, LocalOnnxStatus,
    ModelRecord, NeuralDiagnosticsReport, NeuralNodeConfig, NeuralNodeStatus, NeuralTrainJobStatus,
    NeuralTrainRequest, OnnxSessionPoolStats, PipelineOrchestrator, RegisterAssetInput,
    SceneDirector, StemAuditionWindow, SurgicalPatchRequest, SurgicalPatchResult, TrainJobState,
    UpdateAssetInput, VaultHealthReport, VideoExportRequest, VideoExportResult, VoiceHuntPlan,
    VoiceHuntRequest, WaveformPitchOverlay,
};
use veora_dsp::{
    decode_audio_file, export_master_audio_file, export_wav, inspect_vocal_quality,
    remix_vocal_with_backing_file, AcousticVenueParams, ChoreographyMode, CurationConfig,
    ExpressionParams, HarmonyRole, MasterExportRequest, MasterExportResult, SceneMonitorMode,
    StagePosition, StudioHarmonyMode, VocalBackingRemixRequest, VocalBackingRemixResult,
    VocalQualityReport, WavBitDepth,
};
use veora_nn::DistillationReport;

pub struct AppState {
    pub orch: Arc<PipelineOrchestrator>,
    pub director: Arc<SceneDirector>,
    pub scene_audio: Arc<LivingSceneAudioEngine>,
    pub active_scene_id: Mutex<Option<String>>,
    pub batch_queue_cancel: Arc<AtomicBool>,
    pub batch_queue_running: Arc<AtomicBool>,
    pub live_vc_session: Arc<std::sync::Mutex<Option<LiveVcSession>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivingBootstrapState {
    pub scene: Option<LivingScene>,
    pub models: Vec<ModelRecord>,
    pub hardware: HardwareStatus,
    pub cache_stats: CacheStats,
    pub meter: SceneMeterSnapshot,
    pub data_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgeVoiceResult {
    pub scene: LivingScene,
    pub report: DistillationReport,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RibbonEditPoint {
    pub frame_idx: usize,
    pub value: f32,
}

fn spawn_background_crystallize(
    director: Arc<SceneDirector>,
    scene_audio: Arc<LivingSceneAudioEngine>,
    scene_id: String,
    priority_phrase: Option<usize>,
) {
    let playhead = scene_audio.playhead_seconds();
    tokio::task::spawn_blocking(move || {
        let sa = Arc::clone(&scene_audio);
        let _ = director.crystallize_scene_streaming(
            &scene_id,
            playhead,
            priority_phrase,
            move |actor_id, phrase_idx, buf| {
                sa.hot_swap_actor_tile(actor_id, phrase_idx, buf);
            },
        );
    });
}

fn sync_scene_into_audio(state: &AppState, scene: &LivingScene, reset_playhead: bool) {
    if let Ok(rt) = state.director.build_runtime_audio(scene) {
        if reset_playhead {
            state.scene_audio.load_scene(rt);
        } else {
            state.scene_audio.update_scene(rt);
        }
    }
}

async fn active_scene_id(state: &State<'_, AppState>) -> Result<String, String> {
    state
        .active_scene_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "请先载入歌曲、启动演示声场或凭空造声".to_string())
}

#[tauri::command]
pub async fn get_living_bootstrap(state: State<'_, AppState>) -> Result<LivingBootstrapState, String> {
    let sid = match state.active_scene_id.lock().await.clone() {
        Some(id) => Some(id),
        None => {
            let latest = state
                .orch
                .db
                .latest_living_scene_id()
                .map_err(|e| e.to_string())?;
            if let Some(ref id) = latest {
                *state.active_scene_id.lock().await = Some(id.clone());
            }
            latest
        }
    };
    let scene = match sid {
        Some(id) => state
            .orch
            .db
            .get_living_scene(&id)
            .map_err(|e| e.to_string())?,
        None => None,
    };
    if let Some(ref sc) = scene {
        sync_scene_into_audio(&state, sc, true);
    }
    let models = state.orch.db.list_models().map_err(|e| e.to_string())?;
    let ab = state.scene_audio.backend_kind().label().to_string();
    let hardware = state.orch.hardware_status(ab);
    let cache_stats = state.orch.cache_stats().map_err(|e| e.to_string())?;
    let meter = state.scene_audio.poll_meter();
    Ok(LivingBootstrapState {
        scene,
        models,
        hardware,
        cache_stats,
        meter,
        data_dir: state.orch.data_dir.to_string_lossy().into_owned(),
    })
}

#[tauri::command]
pub async fn load_song_scene(path: String, state: State<'_, AppState>) -> Result<LivingScene, String> {
    let director = Arc::clone(&state.director);
    let p = PathBuf::from(&path);
    let scene = tokio::task::spawn_blocking(move || director.create_scene_from_song(&p))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    *state.active_scene_id.lock().await = Some(scene.scene_id.clone());
    sync_scene_into_audio(&state, &scene, true);
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        Some(0),
    );
    Ok(scene)
}

#[tauri::command]
pub async fn load_demo_scene(state: State<'_, AppState>) -> Result<LivingScene, String> {
    let director = Arc::clone(&state.director);
    let scene = tokio::task::spawn_blocking(move || director.create_demo_scene())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    *state.active_scene_id.lock().await = Some(scene.scene_id.clone());
    sync_scene_into_audio(&state, &scene, true);
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        Some(0),
    );
    Ok(scene)
}

#[tauri::command]
pub async fn create_void_scene(
    duration_sec: Option<f64>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let director = Arc::clone(&state.director);
    let dur = duration_sec.unwrap_or(10.0);
    let scene = tokio::task::spawn_blocking(move || director.create_void_scene(dur))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    *state.active_scene_id.lock().await = Some(scene.scene_id.clone());
    sync_scene_into_audio(&state, &scene, true);
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        Some(0),
    );
    Ok(scene)
}

#[tauri::command]
pub async fn forge_voice_star(
    path: String,
    name: Option<String>,
    auto_separate: Option<bool>,
    state: State<'_, AppState>,
) -> Result<ForgeVoiceResult, String> {
    let sid = active_scene_id(&state).await?;
    let director = Arc::clone(&state.director);
    let p = PathBuf::from(&path);
    let voice_name = name.unwrap_or_else(|| {
        p.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("VoiceDNA")
            .to_string()
    });
    let sep = auto_separate.unwrap_or(false);
    let (scene, report) = tokio::task::spawn_blocking(move || {
        director.forge_voice_star(&sid, &p, &voice_name, sep)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        None,
    );
    Ok(ForgeVoiceResult { scene, report })
}

#[tauri::command]
pub async fn import_vvoice_star(
    path: String,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let director = Arc::clone(&state.director);
    let p = PathBuf::from(&path);
    let scene = tokio::task::spawn_blocking(move || director.import_vvoice_star(&sid, &p))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        None,
    );
    Ok(scene)
}

#[tauri::command]
pub async fn export_vvoice_star(
    star_id: String,
    output_path: String,
    state: State<'_, AppState>,
) -> Result<usize, String> {
    let sid = active_scene_id(&state).await?;
    state
        .director
        .export_vvoice_star(&sid, &star_id, PathBuf::from(&output_path).as_path())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn move_actor_stage(
    actor_id: String,
    position: StagePosition,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let aid_rt = actor_id.clone();
    state.scene_audio.mutate_scene(|sc| {
        if let Some(a) = sc.actors.iter_mut().find(|a| a.actor_id == aid_rt) {
            a.position = position.clamped();
        }
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .move_actor_stage(&sid, &actor_id, position)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_actor_choreography(
    actor_id: String,
    mode: ChoreographyMode,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let aid_rt = actor_id.clone();
    state.scene_audio.mutate_scene(|sc| {
        if let Some(a) = sc.actors.iter_mut().find(|a| a.actor_id == aid_rt) {
            a.choreography = mode;
        }
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .set_actor_choreography(&sid, &actor_id, mode)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn move_actor_timbre(
    actor_id: String,
    timbre_x: f32,
    timbre_y: f32,
    crystallize: Option<bool>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .move_actor_timbre(&sid, &actor_id, timbre_x, timbre_y)
        .map_err(|e| e.to_string())?;
    if crystallize.unwrap_or(true) {
        spawn_background_crystallize(
            Arc::clone(&state.director),
            Arc::clone(&state.scene_audio),
            scene.scene_id.clone(),
            None,
        );
    }
    Ok(scene)
}

#[tauri::command]
pub async fn update_actor_expression(
    actor_id: String,
    expression: ExpressionParams,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let aid_rt = actor_id.clone();
    state.scene_audio.mutate_scene(|sc| {
        if let Some(a) = sc.actors.iter_mut().find(|a| a.actor_id == aid_rt) {
            a.expression = expression;
        }
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .update_actor_expression(&sid, &actor_id, expression)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn update_actor_harmony(
    actor_id: String,
    harmony: HarmonyRole,
    gain_db: Option<f32>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .update_actor_harmony(&sid, &actor_id, harmony, gain_db)
        .map_err(|e| e.to_string())?;
    let aid_rt = actor_id.clone();
    state.scene_audio.mutate_scene(|sc| {
        if let Some(a) = sc.actors.iter_mut().find(|a| a.actor_id == aid_rt) {
            a.harmony = harmony;
            if let Some(g) = gain_db {
                a.gain_db = g;
            }
            a.phrase_tiles.fill(None);
        }
    });
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        None,
    );
    Ok(scene)
}

#[tauri::command]
pub async fn toggle_actor_mute_solo(
    actor_id: String,
    muted: Option<bool>,
    solo: Option<bool>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let aid_rt = actor_id.clone();
    state.scene_audio.mutate_scene(|sc| {
        if let Some(a) = sc.actors.iter_mut().find(|a| a.actor_id == aid_rt) {
            if let Some(m) = muted {
                a.muted = m;
            }
            if let Some(s) = solo {
                a.solo = s;
            }
        }
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .toggle_actor_mute_solo(&sid, &actor_id, muted, solo)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn summon_scene_actor(
    name: Option<String>,
    harmony: HarmonyRole,
    position: Option<StagePosition>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .summon_actor(&sid, name, harmony, position)
        .map_err(|e| e.to_string())?;
    sync_scene_into_audio(&state, &scene, false);
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        scene.scene_id.clone(),
        None,
    );
    Ok(scene)
}

#[tauri::command]
pub async fn remove_scene_actor(
    actor_id: String,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .remove_actor(&sid, &actor_id)
        .map_err(|e| e.to_string())?;
    sync_scene_into_audio(&state, &scene, false);
    Ok(scene)
}

#[tauri::command]
pub async fn update_scene_venue(
    venue: AcousticVenueParams,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    state.scene_audio.mutate_scene(|sc| {
        sc.venue = venue;
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .update_venue(&sid, venue)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_scene_monitor_mode(
    mode: SceneMonitorMode,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    state.scene_audio.mutate_scene(|sc| {
        sc.monitor_mode = mode;
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .set_monitor_mode(&sid, mode)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn update_scene_master_settings(
    backing_gain_db: Option<f32>,
    harmony_bed_gain_db: Option<f32>,
    master_target_lufs: Option<f32>,
    true_peak_ceiling_dbtp: Option<f32>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    state.scene_audio.mutate_scene(|sc| {
        if let Some(v) = backing_gain_db {
            sc.backing_gain_db = v;
        }
        if let Some(v) = harmony_bed_gain_db {
            sc.harmony_bed_gain_db = v;
        }
        if let Some(v) = master_target_lufs {
            sc.master_target_lufs = v;
        }
        if let Some(v) = true_peak_ceiling_dbtp {
            sc.true_peak_ceiling_dbtp = v;
        }
    });
    let sid = active_scene_id(&state).await?;
    state
        .director
        .update_master_settings(
            &sid,
            backing_gain_db,
            harmony_bed_gain_db,
            master_target_lufs,
            true_peak_ceiling_dbtp,
        )
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn sculpt_phrase_ribbon(
    layer: String,
    points: Vec<RibbonEditPoint>,
    commit_crystallize: Option<bool>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let tuples: Vec<(usize, f32)> = points.iter().map(|p| (p.frame_idx, p.value)).collect();
    let sid = active_scene_id(&state).await?;
    let (scene, affected) = state
        .director
        .sculpt_phrase_ribbon(&sid, &layer, &tuples)
        .map_err(|e| e.to_string())?;
    let layer_rt = layer.clone();
    let tgt_f0 = Arc::new(scene.target_f0_hz.clone());
    let ten = Arc::new(scene.tension_curve.clone());
    let br = Arc::new(scene.breath_curve.clone());
    let aff_rt = affected.clone();
    state.scene_audio.mutate_scene(|sc| {
        if layer_rt == "pitch" {
            sc.target_f0_hz = tgt_f0;
            for a in &mut sc.actors {
                for &pi in &aff_rt {
                    if let Some(slot) = a.phrase_tiles.get_mut(pi) {
                        *slot = None;
                    }
                }
            }
        } else if layer_rt == "tension" {
            sc.tension_curve = ten;
        } else if layer_rt == "breath" {
            sc.breath_curve = br;
        }
    });
    if commit_crystallize.unwrap_or(true) {
        spawn_background_crystallize(
            Arc::clone(&state.director),
            Arc::clone(&state.scene_audio),
            scene.scene_id.clone(),
            affected.first().copied(),
        );
    }
    Ok(scene)
}

#[tauri::command]
pub async fn prioritize_phrase_crystallize(
    phrase_idx: Option<usize>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let sid = active_scene_id(&state).await?;
    spawn_background_crystallize(
        Arc::clone(&state.director),
        Arc::clone(&state.scene_audio),
        sid,
        phrase_idx,
    );
    Ok(())
}

#[tauri::command]
pub async fn apply_scene_direction(
    prompt: String,
    state: State<'_, AppState>,
) -> Result<DirectionOutcome, String> {
    let sid = active_scene_id(&state).await?;
    let outcome = state
        .director
        .apply_semantic_direction(&sid, &prompt)
        .map_err(|e| e.to_string())?;
    sync_scene_into_audio(&state, &outcome.scene, false);
    if outcome.needs_recrystallize {
        spawn_background_crystallize(
            Arc::clone(&state.director),
            Arc::clone(&state.scene_audio),
            outcome.scene.scene_id.clone(),
            None,
        );
    }
    Ok(outcome)
}

#[tauri::command]
pub async fn record_gesture_keyframes(
    keyframes: Vec<GestureKeyframe>,
    state: State<'_, AppState>,
) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .record_gesture_keyframes(&sid, keyframes)
        .map_err(|e| e.to_string())?;
    sync_scene_into_audio(&state, &scene, false);
    Ok(scene)
}

#[tauri::command]
pub async fn clear_gesture_automation(state: State<'_, AppState>) -> Result<LivingScene, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .clear_gesture_automation(&sid)
        .map_err(|e| e.to_string())?;
    sync_scene_into_audio(&state, &scene, false);
    Ok(scene)
}

#[tauri::command]
pub async fn trigger_live_note(freq_hz: Option<f32>, state: State<'_, AppState>) -> Result<(), String> {
    state.scene_audio.trigger_live_note(freq_hz);
    Ok(())
}

#[tauri::command]
pub async fn scene_play(state: State<'_, AppState>) -> Result<(), String> {
    state.scene_audio.play();
    Ok(())
}

#[tauri::command]
pub async fn scene_pause(state: State<'_, AppState>) -> Result<(), String> {
    state.scene_audio.pause();
    Ok(())
}

#[tauri::command]
pub async fn scene_stop(state: State<'_, AppState>) -> Result<(), String> {
    state.scene_audio.stop();
    Ok(())
}

#[tauri::command]
pub async fn scene_seek(seconds: f64, state: State<'_, AppState>) -> Result<(), String> {
    state.scene_audio.seek_seconds(seconds);
    Ok(())
}

#[tauri::command]
pub async fn scene_set_loop(
    enabled: bool,
    start_sec: f64,
    end_sec: f64,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state.scene_audio.set_loop(enabled, start_sec, end_sec);
    Ok(())
}

#[tauri::command]
pub async fn gc_blob_cache(state: State<'_, AppState>) -> Result<CacheStats, String> {
    state.orch.gc_cache().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_living_scene_capsule(
    output_path: String,
    state: State<'_, AppState>,
) -> Result<usize, String> {
    let sid = active_scene_id(&state).await?;
    state
        .director
        .export_scene_capsule_json(&sid, PathBuf::from(&output_path).as_path())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_living_scene_audio(
    req: ExportRequest,
    state: State<'_, AppState>,
) -> Result<ExportResult, String> {
    let sid = active_scene_id(&state).await?;
    let director = Arc::clone(&state.director);
    tokio::task::spawn_blocking(move || director.export_scene_master(&sid, &req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_living_scene_video(
    output_mp4_path: String,
    aspect_ratio: String,
    cover_image_path: Option<String>,
    state: State<'_, AppState>,
) -> Result<VideoExportResult, String> {
    let sid = active_scene_id(&state).await?;
    let scene = state
        .director
        .load_scene_or_err(&sid)
        .map_err(|e| e.to_string())?;
    let tmp_wav = state.orch.data_dir.join(format!("living_video_{sid}.wav"));
    let tmp_wav_s = tmp_wav.to_string_lossy().into_owned();
    let director = Arc::clone(&state.director);
    let sid_c = sid.clone();
    let wav_res = tokio::task::spawn_blocking(move || {
        director.export_scene_master(
            &sid_c,
            &ExportRequest {
                output_path: tmp_wav_s,
                format: veora_dsp::ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: false,
            },
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let req = VideoExportRequest {
        audio_path: wav_res.master_path.clone(),
        output_mp4_path,
        title: scene.title,
        character_name: format!("{} Actors · {}", scene.actors.len(), scene.scale.label),
        cover_image_path,
        aspect_ratio,
        lufs_display: format!("{:.1} LUFS", wav_res.integrated_lufs),
        true_peak_display: format!("{:.2} dBTP", wav_res.true_peak_dbtp),
        backend_summary: format!("Veora Pure-Native ({:?})", scene.venue.preset),
    };
    let res = tokio::task::spawn_blocking(move || render_music_video(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string());
    let _ = std::fs::remove_file(&tmp_wav);
    res
}

#[tauri::command]
pub async fn inspect_vocal_qc(audio_path: String) -> Result<VocalQualityReport, String> {
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        Ok(inspect_vocal_quality(&audio))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_audio_waveform_peaks(
    audio_path: String,
    num_bins: Option<usize>,
) -> Result<veora_core::WaveformPeaks, String> {
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        Ok(build_waveform_peaks(&audio, num_bins.unwrap_or(480).clamp(64, 2048)))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_audio_pitch_overlay(
    state: State<'_, AppState>,
    audio_path: String,
    num_bins: Option<usize>,
) -> Result<WaveformPitchOverlay, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        let onnx_cfg = LocalOnnxConfig::load(&data_dir).ok();
        Ok(build_waveform_pitch_overlay(
            &audio,
            num_bins.unwrap_or(480).clamp(64, 1024),
            onnx_cfg.as_ref(),
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn read_audio_window_wav_b64(
    audio_path: String,
    start_sec: f32,
    end_sec: f32,
    pad_sec: Option<f32>,
) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        Ok(encode_wav_window_pcm16_b64(
            &audio,
            start_sec,
            end_sec,
            pad_sec.unwrap_or(1.0),
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn read_ab_audition_window_bundle(
    a_path: String,
    b_path: String,
    start_sec: f32,
    end_sec: f32,
    pad_sec: Option<f32>,
) -> Result<AbAuditionWindowBundle, String> {
    tokio::task::spawn_blocking(move || {
        build_ab_audition_window_from_paths(
            std::path::Path::new(&a_path),
            std::path::Path::new(&b_path),
            start_sec,
            end_sec,
            pad_sec.unwrap_or(1.0),
        )
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn read_multi_stem_audition_window(
    master_path: Option<String>,
    vocal_path: Option<String>,
    backing_path: Option<String>,
    start_sec: f32,
    window_sec: Option<f32>,
    num_bins: Option<usize>,
) -> Result<StemAuditionWindow, String> {
    tokio::task::spawn_blocking(move || {
        fn to_path(p: &Option<String>) -> Option<&std::path::Path> {
            p.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(std::path::Path::new)
        }
        build_stem_audition_window_from_paths(
            to_path(&master_path),
            to_path(&vocal_path),
            to_path(&backing_path),
            start_sec,
            window_sec.unwrap_or(15.0),
            num_bins.unwrap_or(240),
        )
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn patch_vocal_window(
    state: State<'_, AppState>,
    audio_path: String,
    output_path: String,
    request: SurgicalPatchRequest,
    voice_capsule_path: Option<String>,
) -> Result<SurgicalPatchResult, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        let capsule = match voice_capsule_path {
            Some(ref p) if !p.trim().is_empty() => Some(
                veora_nn::VoiceDnaCapsule::load_from_file(std::path::Path::new(p))
                    .map_err(|e| e.to_string())?,
            ),
            _ => None,
        };
        let (patched, result) = surgical_patch_vocal_buffer_with_node(
            &audio,
            &request,
            capsule.as_ref(),
            Some(&data_dir),
        )
        .map_err(|e| e.to_string())?;
        export_wav(
            &patched,
            std::path::Path::new(&output_path),
            WavBitDepth::Int24,
            patched.sample_rate,
        )
        .map_err(|e| e.to_string())?;
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

const MAX_MODE1_SNAPSHOTS: usize = 24;

/// Keep at most `max_keep` newest `patch_*.wav` files in `snap_dir` so iterative Mode 1
/// pitch-brush tuning never causes unbounded disk growth.
fn prune_old_mode1_snapshots(snap_dir: &std::path::Path, max_keep: usize) {
    let Ok(entries) = std::fs::read_dir(snap_dir) else {
        return;
    };
    let mut snapshots: Vec<(String, std::path::PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let name = path.file_name()?.to_str()?.to_string();
            if name.starts_with("patch_") && name.ends_with(".wav") {
                Some((name, path))
            } else {
                None
            }
        })
        .collect();
    if snapshots.len() <= max_keep {
        return;
    }
    snapshots.sort_by(|a, b| a.0.cmp(&b.0));
    let remove_count = snapshots.len().saturating_sub(max_keep);
    for (_, old_path) in snapshots.into_iter().take(remove_count) {
        let _ = std::fs::remove_file(old_path);
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct QuickPatchOutcome {
    pub output_path: String,
    pub result: SurgicalPatchResult,
}

#[tauri::command]
pub async fn quick_patch_vocal_window(
    state: State<'_, AppState>,
    audio_path: String,
    request: SurgicalPatchRequest,
    voice_capsule_path: Option<String>,
) -> Result<QuickPatchOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let snap_dir = data_dir.join("mode1_snapshots");
        std::fs::create_dir_all(&snap_dir).map_err(|e| e.to_string())?;
        static SNAP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ts_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = SNAP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_path = snap_dir.join(format!("patch_{ts_ms:016}_{seq:06}.wav"));

        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        let capsule = match voice_capsule_path {
            Some(ref p) if !p.trim().is_empty() => Some(
                veora_nn::VoiceDnaCapsule::load_from_file(std::path::Path::new(p))
                    .map_err(|e| e.to_string())?,
            ),
            _ => None,
        };
        let (patched, result) = surgical_patch_vocal_buffer_with_node(
            &audio,
            &request,
            capsule.as_ref(),
            Some(&data_dir),
        )
        .map_err(|e| e.to_string())?;
        export_wav(
            &patched,
            &out_path,
            WavBitDepth::Int24,
            patched.sample_rate,
        )
        .map_err(|e| e.to_string())?;
        prune_old_mode1_snapshots(&snap_dir, MAX_MODE1_SNAPSHOTS);
        Ok(QuickPatchOutcome {
            output_path: out_path.to_string_lossy().into_owned(),
            result,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn batch_auto_patch_vocal(
    state: State<'_, AppState>,
    audio_path: String,
    output_path: String,
    request: BatchAutoPatchRequest,
    voice_capsule_path: Option<String>,
) -> Result<BatchAutoPatchResult, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let audio = decode_audio_file(std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        let capsule = match voice_capsule_path {
            Some(ref p) if !p.trim().is_empty() => Some(
                veora_nn::VoiceDnaCapsule::load_from_file(std::path::Path::new(p))
                    .map_err(|e| e.to_string())?,
            ),
            _ => None,
        };
        let (patched, result) = batch_auto_patch_vocal_buffer_with_node(
            &audio,
            &request,
            capsule.as_ref(),
            Some(&data_dir),
        )
        .map_err(|e| e.to_string())?;
        export_wav(
            &patched,
            std::path::Path::new(&output_path),
            WavBitDepth::Int24,
            patched.sample_rate,
        )
        .map_err(|e| e.to_string())?;
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn curate_voice_dataset(
    app: AppHandle,
    state: State<'_, AppState>,
    input_paths: Vec<String>,
    output_dir: String,
    voice_name: String,
    config: Option<CurationConfig>,
    forge_vvoice: bool,
    auto_bwe: Option<bool>,
) -> Result<DatasetCurationOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    let enable_auto_bwe = auto_bwe.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        let t0 = std::time::Instant::now();
        let file_count = input_paths.len();
        let _ = app.emit(
            "veora://studio-progress",
            AutonomousProgressEvent {
                mode: "mode2_curate".to_string(),
                stage: "dataset_curation".to_string(),
                status: "running".to_string(),
                progress: 0.15,
                detail: format!("正在并行解码与 67-D 声纹聚类提纯 {file_count} 个原始素材 ({voice_name})"),
                elapsed_ms: 0,
            },
        );
        let paths: Vec<PathBuf> = input_paths.into_iter().map(PathBuf::from).collect();
        let cfg = config.unwrap_or_default();
        let res = curate_dataset_files_with_options(
            &paths,
            std::path::Path::new(&output_dir),
            &voice_name,
            &cfg,
            forge_vvoice,
            Some(&data_dir),
            enable_auto_bwe,
        )
        .map_err(|e| e.to_string());
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        match &res {
            Ok(out) => {
                let _ = app.emit(
                    "veora://studio-progress",
                    AutonomousProgressEvent {
                        mode: "mode2_curate".to_string(),
                        stage: "dataset_curation".to_string(),
                        status: "completed".to_string(),
                        progress: 1.0,
                        detail: format!(
                            "保留 {}/{} 切片 ({:.1} s · 纯度 {:.1}%)",
                            out.curation.accepted_slices,
                            out.curation.candidate_slices,
                            out.curation.accepted_duration_sec,
                            out.curation.mean_speaker_similarity * 100.0
                        ),
                        elapsed_ms,
                    },
                );
            }
            Err(err) => {
                let _ = app.emit(
                    "veora://studio-progress",
                    AutonomousProgressEvent {
                        mode: "mode2_curate".to_string(),
                        stage: "dataset_curation".to_string(),
                        status: "blocked".to_string(),
                        progress: 1.0,
                        detail: err.clone(),
                        elapsed_ms,
                    },
                );
            }
        }
        res
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn prune_curated_slices(
    manifest_path: String,
    excluded_slice_paths: Vec<String>,
) -> Result<DatasetCurationOutcome, String> {
    tokio::task::spawn_blocking(move || {
        prune_curated_dataset_slices(std::path::Path::new(&manifest_path), &excluded_slice_paths)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn hunt_voice_for_prompt(
    state: State<'_, AppState>,
    request: VoiceHuntRequest,
) -> Result<VoiceHuntPlan, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        hunt_voice_waterfall(&request, &data_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn download_community_model(
    state: State<'_, AppState>,
    request: CommunityDownloadRequest,
) -> Result<CommunityDownloadOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        download_community_rvc_model(&request, &data_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn execute_autonomous_cover_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    request: AutonomousCoverRequest,
) -> Result<AutonomousCoverOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        execute_autonomous_cover_with_progress(&request, &data_dir, |evt| {
            let _ = app.emit("veora://studio-progress", evt);
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

struct AtomicFlagResetGuard(Arc<AtomicBool>);

impl Drop for AtomicFlagResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[tauri::command]
pub async fn execute_batch_cover_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    request: BatchCoverQueueRequest,
) -> Result<BatchCoverQueueOutcome, String> {
    if state
        .batch_queue_running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("批量翻唱队列正在运行中，请等待完成或先中止当前队列".to_string());
    }
    state.batch_queue_cancel.store(false, Ordering::SeqCst);
    let cancel_flag = Arc::clone(&state.batch_queue_cancel);
    let running_guard = AtomicFlagResetGuard(Arc::clone(&state.batch_queue_running));
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let _guard = running_guard;
        execute_batch_cover_queue_with_progress(&request, &data_dir, Some(cancel_flag.as_ref()), |evt| {
            let _ = app.emit("veora://studio-progress", evt);
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn cancel_batch_cover_queue(state: State<'_, AppState>) -> Result<bool, String> {
    state.batch_queue_cancel.store(true, Ordering::SeqCst);
    Ok(state.batch_queue_running.load(Ordering::SeqCst))
}

#[tauri::command]
pub async fn auto_tag_character_asset_range(
    state: State<'_, AppState>,
    asset_id: String,
    audio_path: String,
) -> Result<CharacterAssetCard, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let mut vault = CharacterAssetVault::load(&data_dir).map_err(|e| e.to_string())?;
        let tagged = vault
            .auto_tag_asset_range(&asset_id, std::path::Path::new(&audio_path))
            .map_err(|e| e.to_string())?;
        vault.save(&data_dir).map_err(|e| e.to_string())?;
        Ok(tagged)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn list_character_assets(state: State<'_, AppState>) -> Result<Vec<CharacterAssetCard>, String> {
    CharacterAssetVault::load(&state.orch.data_dir)
        .map(|v| v.assets)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn register_character_asset(
    state: State<'_, AppState>,
    input: RegisterAssetInput,
) -> Result<CharacterAssetCard, String> {
    let mut vault = CharacterAssetVault::load(&state.orch.data_dir).map_err(|e| e.to_string())?;
    let card = vault.register_asset(input);
    vault.save(&state.orch.data_dir).map_err(|e| e.to_string())?;
    Ok(card)
}

#[tauri::command]
pub async fn inspect_character_vault_health(
    state: State<'_, AppState>,
    compute_sha256: Option<bool>,
) -> Result<VaultHealthReport, String> {
    let data_dir = state.orch.data_dir.clone();
    let do_sha = compute_sha256.unwrap_or(true);
    tokio::task::spawn_blocking(move || {
        let vault = CharacterAssetVault::load(&data_dir).map_err(|e| e.to_string())?;
        Ok(vault.inspect_health(do_sha))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn update_character_asset(
    state: State<'_, AppState>,
    asset_id: String,
    input: UpdateAssetInput,
) -> Result<CharacterAssetCard, String> {
    let mut vault = CharacterAssetVault::load(&state.orch.data_dir).map_err(|e| e.to_string())?;
    let updated = vault
        .update_asset(&asset_id, input)
        .ok_or_else(|| format!("未找到角色资产: {asset_id}"))?;
    vault.save(&state.orch.data_dir).map_err(|e| e.to_string())?;
    Ok(updated)
}

#[tauri::command]
pub fn remove_character_asset(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<CharacterAssetCard, String> {
    let mut vault = CharacterAssetVault::load(&state.orch.data_dir).map_err(|e| e.to_string())?;
    let removed = vault
        .remove_asset(&asset_id)
        .ok_or_else(|| format!("未找到角色资产: {asset_id}"))?;
    vault.save(&state.orch.data_dir).map_err(|e| e.to_string())?;
    Ok(removed)
}

#[tauri::command]
pub async fn get_neural_bridge_status(
    state: State<'_, AppState>,
    url_override: Option<String>,
) -> Result<NeuralNodeStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let mut cfg = NeuralNodeConfig::load(&data_dir).map_err(|e| e.to_string())?;
        if let Some(url) = url_override {
            if !url.trim().is_empty() {
                cfg.endpoint_url = url.trim().to_string();
            }
        }
        Ok(probe_neural_node(&cfg))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn diagnose_neural_bridge(
    state: State<'_, AppState>,
    url_override: Option<String>,
    run_synthetic_probe: Option<bool>,
) -> Result<NeuralDiagnosticsReport, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let mut cfg = NeuralNodeConfig::load(&data_dir).map_err(|e| e.to_string())?;
        if let Some(url) = url_override {
            if !url.trim().is_empty() {
                cfg.endpoint_url = url.trim().to_string();
            }
        }
        Ok(diagnose_neural_node(&cfg, run_synthetic_probe.unwrap_or(true)))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainPollOutcome {
    pub status: NeuralTrainJobStatus,
    pub registered_asset: Option<CharacterAssetCard>,
}

#[tauri::command]
pub async fn configure_neural_bridge(
    state: State<'_, AppState>,
    config: NeuralNodeConfig,
) -> Result<NeuralNodeStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        config.save(&data_dir).map_err(|e| e.to_string())?;
        Ok(probe_neural_node(&config))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigureLocalOnnxPayload {
    pub enabled: bool,
    pub ort_dylib_path: Option<String>,
    pub separator_model_path: Option<String>,
    pub rmvpe_model_path: Option<String>,
    #[serde(default)]
    pub contentvec_model_path: Option<String>,
    #[serde(default)]
    pub rvc_model_path: Option<String>,
    #[serde(default)]
    pub rvc_index_path: Option<String>,
    #[serde(default)]
    pub rvc_index_rate: Option<f32>,
    #[serde(default)]
    pub session_pool_max_mb: Option<u64>,
    #[serde(default)]
    pub prefer_fp16: Option<bool>,
    #[serde(default)]
    pub bwe_model_path: Option<String>,
    #[serde(default)]
    pub bwe_sample_rate: Option<u32>,
    #[serde(default)]
    pub ctc_align_model_path: Option<String>,
    #[serde(default)]
    pub ctc_vocab_path: Option<String>,
    pub execution_provider: LocalOnnxExecutionProvider,
}

fn normalize_opt_path(v: Option<String>) -> Option<String> {
    v.and_then(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

fn apply_local_onnx_payload(
    base: LocalOnnxConfig,
    payload: ConfigureLocalOnnxPayload,
) -> LocalOnnxConfig {
    let rvc_index_rate = payload
        .rvc_index_rate
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(base.rvc_index_rate);
    let session_pool_max_mb = payload
        .session_pool_max_mb
        .map(|v| v.min(16_384))
        .unwrap_or(base.session_pool_max_mb);
    let prefer_fp16 = payload.prefer_fp16.unwrap_or(base.prefer_fp16);
    let bwe_sample_rate = payload
        .bwe_sample_rate
        .map(|sr| sr.clamp(16_000, 96_000))
        .unwrap_or(base.bwe_sample_rate);
    LocalOnnxConfig {
        enabled: payload.enabled,
        ort_dylib_path: normalize_opt_path(payload.ort_dylib_path),
        separator_model_path: normalize_opt_path(payload.separator_model_path),
        rmvpe_model_path: normalize_opt_path(payload.rmvpe_model_path),
        contentvec_model_path: normalize_opt_path(payload.contentvec_model_path),
        rvc_model_path: normalize_opt_path(payload.rvc_model_path),
        rvc_index_path: normalize_opt_path(payload.rvc_index_path),
        rvc_index_rate,
        session_pool_max_mb,
        prefer_fp16,
        bwe_model_path: normalize_opt_path(payload.bwe_model_path),
        bwe_sample_rate,
        ctc_align_model_path: normalize_opt_path(payload.ctc_align_model_path),
        ctc_vocab_path: normalize_opt_path(payload.ctc_vocab_path),
        execution_provider: payload.execution_provider,
        ..base
    }
}

#[tauri::command]
pub async fn get_local_onnx_status(
    state: State<'_, AppState>,
) -> Result<LocalOnnxStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let cfg = LocalOnnxConfig::load(&data_dir).map_err(|e| e.to_string())?;
        Ok(probe_local_onnx(&cfg))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn align_lyrics_local_onnx_cmd(
    state: State<'_, AppState>,
    audio_path: String,
    plain_lyrics: String,
) -> Result<LocalOnnxCtcAlignResult, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let cfg = LocalOnnxConfig::load(&data_dir).map_err(|e| e.to_string())?;
        align_wav_file_lyrics_local_onnx(std::path::Path::new(&audio_path), &plain_lyrics, &cfg)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportLyricsSubtitleResult {
    pub output_path: String,
    pub format: String,
    pub lines: usize,
    pub bytes: u64,
}

#[tauri::command]
pub async fn export_lyrics_subtitle_cmd(
    parsed_lyrics: veora_core::ParsedLyrics,
    format: String,
    output_path: String,
    title: Option<String>,
    ass_override: Option<String>,
) -> Result<ExportLyricsSubtitleResult, String> {
    tokio::task::spawn_blocking(move || {
        let fmt = format.trim().to_ascii_lowercase();
        let content = match fmt.as_str() {
            "lrc" => format_parsed_lyrics_as_lrc(&parsed_lyrics),
            "srt" => format_parsed_lyrics_as_srt(&parsed_lyrics),
            "ass" => {
                if let Some(ov) = ass_override.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    ov.to_string()
                } else {
                    let opts = AssKaraokeStyleOptions {
                        title: title
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("Veora AI Cover")
                            .to_string(),
                        ..Default::default()
                    };
                    format_parsed_lyrics_as_ass(&parsed_lyrics, None, &opts)
                }
            }
            other => {
                return Err(format!(
                    "unsupported subtitle format '{other}' (expected lrc|srt|ass)"
                ));
            }
        };
        let bytes = write_lyrics_file_atomic(std::path::Path::new(&output_path), &content)
            .map_err(|e| e.to_string())?;
        Ok(ExportLyricsSubtitleResult {
            output_path,
            format: fmt,
            lines: parsed_lyrics.lines.len(),
            bytes,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioKeyTempoReport {
    pub backing_key: veora_dsp::BackingKeyAnalysis,
    pub tempo: veora_dsp::TempoEstimate,
}

#[tauri::command]
pub async fn inspect_audio_key_and_tempo_cmd(
    audio_path: String,
) -> Result<AudioKeyTempoReport, String> {
    tokio::task::spawn_blocking(move || {
        let trimmed = audio_path.trim();
        if trimmed.is_empty() {
            return Err("audio_path must not be empty".to_string());
        }
        let buf = veora_dsp::decode_audio_file(std::path::Path::new(trimmed))
            .map_err(|e| e.to_string())?;
        let backing_key = veora_dsp::detect_backing_key_and_tuning(&buf);
        let tempo = veora_dsp::estimate_tempo_bpm(&buf);
        Ok(AudioKeyTempoReport { backing_key, tempo })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn configure_local_onnx(
    state: State<'_, AppState>,
    payload: ConfigureLocalOnnxPayload,
) -> Result<LocalOnnxStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let base = LocalOnnxConfig::load(&data_dir).unwrap_or_default();
        let cfg = apply_local_onnx_payload(base, payload);
        cfg.save(&data_dir).map_err(|e| e.to_string())?;
        Ok(probe_local_onnx(&cfg))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn clear_local_onnx_session_pool_cmd() -> Result<OnnxSessionPoolStats, String> {
    tokio::task::spawn_blocking(|| {
        let _ = clear_local_onnx_session_pool();
        local_onnx_session_pool_stats()
    })
    .await
    .map_err(|e| e.to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveVcChunkPayload {
    pub audio_pcm16_b64: String,
    #[serde(default)]
    pub config: LiveVcPreviewConfig,
}

#[tauri::command]
pub async fn process_live_vc_chunk_cmd(
    state: State<'_, AppState>,
    payload: LiveVcChunkPayload,
) -> Result<LiveVcChunkResult, String> {
    let data_dir = state.orch.data_dir.clone();
    let session_arc = Arc::clone(&state.live_vc_session);
    tokio::task::spawn_blocking(move || {
        let onnx_cfg = LocalOnnxConfig::load(&data_dir).ok();
        let node_cfg = NeuralNodeConfig::load(&data_dir).ok();
        let clean_cfg = payload.config.sanitized();
        let mut guard = session_arc
            .lock()
            .map_err(|_| "live_vc_session lock poisoned".to_string())?;
        let session = match guard.as_mut() {
            Some(existing) => {
                if *existing.config() != clean_cfg {
                    existing.reconfigure(clean_cfg);
                }
                existing
            }
            None => guard.insert(LiveVcSession::new(clean_cfg)),
        };
        session
            .process_pcm16_b64_chunk(
                &payload.audio_pcm16_b64,
                onnx_cfg.as_ref(),
                node_cfg.as_ref(),
            )
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn reset_live_vc_session_cmd(state: State<'_, AppState>) -> Result<(), String> {
    let session_arc = Arc::clone(&state.live_vc_session);
    tokio::task::spawn_blocking(move || {
        let mut guard = session_arc
            .lock()
            .map_err(|_| "live_vc_session lock poisoned".to_string())?;
        if let Some(session) = guard.as_mut() {
            session.reset();
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn export_cover_archive_cmd(
    request: CoverArchiveRequest,
) -> Result<CoverArchiveResult, String> {
    tokio::task::spawn_blocking(move || {
        export_cover_archive_bundle(&request).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn execute_duet_cover_cmd(
    request: DuetCoverRequest,
) -> Result<DuetCoverOutcome, String> {
    tokio::task::spawn_blocking(move || {
        execute_duet_cover_file(&request).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn execute_autonomous_duet_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    request: veora_core::AutonomousDuetRequest,
) -> Result<veora_core::AutonomousDuetOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        veora_core::execute_autonomous_duet_with_progress(&request, &data_dir, |ev| {
            let _ = app.emit("veora://studio-progress", ev);
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn parse_lyrics_input(
    path: Option<String>,
    raw_text: Option<String>,
    duration_hint_sec: Option<f64>,
) -> Result<veora_core::ParsedLyrics, String> {
    tokio::task::spawn_blocking(move || {
        if let Some(p) = path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            veora_core::parse_lyrics_file(std::path::Path::new(p), duration_hint_sec)
                .map_err(|e| e.to_string())
        } else if let Some(txt) = raw_text.as_deref().filter(|s| !s.trim().is_empty()) {
            veora_core::parse_lyrics_text(txt, duration_hint_sec).map_err(|e| e.to_string())
        } else {
            Err("Provide either a lyrics file path (.lrc/.srt) or raw lyrics text".to_string())
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn export_master_with_preset(
    request: MasterExportRequest,
) -> Result<MasterExportResult, String> {
    tokio::task::spawn_blocking(move || {
        export_master_audio_file(&request).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn remix_vocal_with_backing(
    request: VocalBackingRemixRequest,
) -> Result<VocalBackingRemixResult, String> {
    tokio::task::spawn_blocking(move || {
        remix_vocal_with_backing_file(&request).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

const STUDIO_SESSION_SNAPSHOT_FILE: &str = "studio_session_snapshot.json";
const MAX_PERSISTED_SOURCE_PATHS: usize = 512;
const MAX_PERSISTED_BATCH_ITEMS: usize = 64;

fn default_session_schema_version() -> u32 {
    1
}

fn default_session_tab() -> String {
    "qc_patch".to_string()
}

fn default_session_reverb_wet() -> f32 {
    0.12
}

fn default_session_harmony_gain_db() -> f32 {
    -9.0
}

fn default_session_master_preset() -> String {
    "spotify".to_string()
}

fn default_session_master_format() -> String {
    "flac24".to_string()
}

fn default_session_voice_name() -> String {
    "NewVoice".to_string()
}

fn default_session_train_epochs() -> u32 {
    200
}

fn default_session_true() -> bool {
    true
}

fn default_session_hunt_prompt() -> String {
    "让弦卷心唱《Idol》".to_string()
}

fn default_session_batch_character() -> String {
    "弦卷心".to_string()
}

/// Persisted Three-Mode Studio Workbench session snapshot stored atomically under `{data_dir}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioSessionSnapshot {
    #[serde(default = "default_session_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub saved_at_unix_ms: u64,
    #[serde(default = "default_session_tab")]
    pub active_tab: String,

    // Mode 1: QC, Patch & Backing Remix
    #[serde(default)]
    pub vocal_path: String,
    #[serde(default)]
    pub mode1_backing_path: String,
    #[serde(default)]
    pub capsule_path: String,
    #[serde(default)]
    pub patched_out_path: String,
    #[serde(default)]
    pub remix_vocal_gain_db: f32,
    #[serde(default)]
    pub remix_backing_gain_db: f32,
    #[serde(default = "default_session_reverb_wet")]
    pub remix_reverb_wet: f32,
    #[serde(default)]
    pub remix_harmony_mode: StudioHarmonyMode,
    #[serde(default = "default_session_harmony_gain_db")]
    pub remix_harmony_gain_db: f32,
    #[serde(default = "default_session_master_preset")]
    pub master_preset: String,
    #[serde(default = "default_session_master_format")]
    pub master_format: String,

    // Mode 2: Batch Curation & Remote Training
    #[serde(default)]
    pub curate_inputs: Vec<String>,
    #[serde(default = "default_session_voice_name")]
    pub curate_voice_name: String,
    #[serde(default)]
    pub curate_out_dir: String,
    #[serde(default = "default_session_true")]
    pub forge_vvoice: bool,
    #[serde(default)]
    pub curate_dereverb_lead: bool,
    #[serde(default = "default_session_train_epochs")]
    pub train_epochs: u32,

    // Mode 3: Autonomous Voice Hunter & Batch Queue
    #[serde(default = "default_session_hunt_prompt")]
    pub hunt_prompt: String,
    #[serde(default)]
    pub hunt_ref_path: String,
    #[serde(default)]
    pub auto_song_path: String,
    #[serde(default)]
    pub auto_out_dir: String,
    #[serde(default)]
    pub auto_raw_sources: Vec<String>,
    #[serde(default)]
    pub allow_online: bool,
    #[serde(default)]
    pub allow_public_sourcing: bool,
    #[serde(default = "default_session_true")]
    pub allow_auto_train: bool,
    #[serde(default)]
    pub auto_pre_dereverb: bool,
    #[serde(default)]
    pub auto_harmony_mode: StudioHarmonyMode,
    #[serde(default = "default_session_harmony_gain_db")]
    pub auto_harmony_gain_db: f32,
    #[serde(default = "default_session_batch_character")]
    pub batch_queue_character: String,
    #[serde(default)]
    pub batch_queue_items: Vec<BatchCoverQueueItem>,
    #[serde(default)]
    pub batch_queue_out_dir: String,
    #[serde(default = "default_session_master_preset")]
    pub batch_queue_preset: String,
}

fn sanitize_session_string(s: String) -> String {
    let cleaned: String = s.chars().filter(|&c| c != '\0').collect();
    if cleaned.len() <= 4096 {
        cleaned
    } else {
        let mut end = 4096;
        while end > 0 && !cleaned.is_char_boundary(end) {
            end -= 1;
        }
        cleaned[..end].to_string()
    }
}

fn sanitize_studio_session_snapshot(mut snap: StudioSessionSnapshot) -> StudioSessionSnapshot {
    snap.schema_version = 1;
    if !matches!(snap.active_tab.as_str(), "qc_patch" | "curate" | "hunter") {
        snap.active_tab = default_session_tab();
    }
    if !matches!(
        snap.master_preset.as_str(),
        "spotify" | "apple_music" | "bilibili" | "club" | "custom"
    ) {
        snap.master_preset = default_session_master_preset();
    }
    if !matches!(snap.master_format.as_str(), "wav24" | "wav32f" | "flac24") {
        snap.master_format = default_session_master_format();
    }
    if !matches!(
        snap.batch_queue_preset.as_str(),
        "none" | "spotify" | "apple_music" | "bilibili" | "club" | "custom"
    ) {
        snap.batch_queue_preset = default_session_master_preset();
    }
    snap.vocal_path = sanitize_session_string(snap.vocal_path);
    snap.mode1_backing_path = sanitize_session_string(snap.mode1_backing_path);
    snap.capsule_path = sanitize_session_string(snap.capsule_path);
    snap.patched_out_path = sanitize_session_string(snap.patched_out_path);
    snap.curate_voice_name = sanitize_session_string(snap.curate_voice_name);
    snap.curate_out_dir = sanitize_session_string(snap.curate_out_dir);
    snap.hunt_prompt = sanitize_session_string(snap.hunt_prompt);
    snap.hunt_ref_path = sanitize_session_string(snap.hunt_ref_path);
    snap.auto_song_path = sanitize_session_string(snap.auto_song_path);
    snap.auto_out_dir = sanitize_session_string(snap.auto_out_dir);
    snap.batch_queue_character = sanitize_session_string(snap.batch_queue_character);
    snap.batch_queue_out_dir = sanitize_session_string(snap.batch_queue_out_dir);
    snap.remix_vocal_gain_db = if snap.remix_vocal_gain_db.is_finite() {
        snap.remix_vocal_gain_db.clamp(-18.0, 18.0)
    } else {
        0.0
    };
    snap.remix_backing_gain_db = if snap.remix_backing_gain_db.is_finite() {
        snap.remix_backing_gain_db.clamp(-24.0, 12.0)
    } else {
        0.0
    };
    snap.remix_reverb_wet = if snap.remix_reverb_wet.is_finite() {
        snap.remix_reverb_wet.clamp(0.0, 0.45)
    } else {
        default_session_reverb_wet()
    };
    snap.remix_harmony_gain_db = if snap.remix_harmony_gain_db.is_finite() {
        snap.remix_harmony_gain_db.clamp(-30.0, 6.0)
    } else {
        default_session_harmony_gain_db()
    };
    snap.auto_harmony_gain_db = if snap.auto_harmony_gain_db.is_finite() {
        snap.auto_harmony_gain_db.clamp(-30.0, 6.0)
    } else {
        default_session_harmony_gain_db()
    };
    snap.train_epochs = snap.train_epochs.clamp(10, 2000);
    snap.curate_inputs.truncate(MAX_PERSISTED_SOURCE_PATHS);
    for p in &mut snap.curate_inputs {
        *p = sanitize_session_string(std::mem::take(p));
    }
    snap.auto_raw_sources.truncate(MAX_PERSISTED_SOURCE_PATHS);
    for p in &mut snap.auto_raw_sources {
        *p = sanitize_session_string(std::mem::take(p));
    }
    snap.batch_queue_items.truncate(MAX_PERSISTED_BATCH_ITEMS);
    for item in &mut snap.batch_queue_items {
        item.prompt = sanitize_session_string(std::mem::take(&mut item.prompt));
        item.song_audio_path = sanitize_session_string(std::mem::take(&mut item.song_audio_path));
    }
    snap.saved_at_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    snap
}

fn load_studio_session_snapshot_from_dir(
    data_dir: &std::path::Path,
) -> Result<Option<StudioSessionSnapshot>, String> {
    let path = data_dir.join(STUDIO_SESSION_SNAPSHOT_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let meta = std::fs::metadata(&path).map_err(|e| format!("stat session snapshot: {e}"))?;
    if meta.len() > 4 * 1024 * 1024 {
        return Err("Studio session snapshot exceeds 4 MiB safety limit".to_string());
    }
    let raw = std::fs::read_to_string(&path).map_err(|e| format!("read session snapshot: {e}"))?;
    let mut parsed: StudioSessionSnapshot =
        serde_json::from_str(&raw).map_err(|e| format!("parse session snapshot: {e}"))?;
    let preserved_ts = parsed.saved_at_unix_ms;
    parsed = sanitize_studio_session_snapshot(parsed);
    parsed.saved_at_unix_ms = preserved_ts;
    Ok(Some(parsed))
}

fn save_studio_session_snapshot_to_dir(
    data_dir: &std::path::Path,
    snapshot: StudioSessionSnapshot,
) -> Result<StudioSessionSnapshot, String> {
    std::fs::create_dir_all(data_dir).map_err(|e| format!("create data_dir: {e}"))?;
    let sanitized = sanitize_studio_session_snapshot(snapshot);
    let json = serde_json::to_string_pretty(&sanitized)
        .map_err(|e| format!("serialize session snapshot: {e}"))?;
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dest = data_dir.join(STUDIO_SESSION_SNAPSHOT_FILE);
    let tmp = data_dir.join(format!(
        "{STUDIO_SESSION_SNAPSHOT_FILE}.tmp.{}.{}.{}",
        std::process::id(),
        sanitized.saved_at_unix_ms,
        seq
    ));
    if let Err(e) = std::fs::write(&tmp, json.as_bytes()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write temp session snapshot: {e}"));
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("promote session snapshot: {e}"));
    }
    Ok(sanitized)
}

fn clear_studio_session_snapshot_in_dir(data_dir: &std::path::Path) -> Result<(), String> {
    let dest = data_dir.join(STUDIO_SESSION_SNAPSHOT_FILE);
    if dest.exists() {
        std::fs::remove_file(&dest).map_err(|e| format!("remove session snapshot: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
pub async fn load_studio_session_snapshot(
    state: State<'_, AppState>,
) -> Result<Option<StudioSessionSnapshot>, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || load_studio_session_snapshot_from_dir(&data_dir))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn save_studio_session_snapshot(
    state: State<'_, AppState>,
    snapshot: StudioSessionSnapshot,
) -> Result<StudioSessionSnapshot, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || save_studio_session_snapshot_to_dir(&data_dir, snapshot))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn clear_studio_session_snapshot(state: State<'_, AppState>) -> Result<(), String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || clear_studio_session_snapshot_in_dir(&data_dir))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn submit_neural_train_job(
    app: AppHandle,
    state: State<'_, AppState>,
    request: NeuralTrainRequest,
) -> Result<NeuralTrainJobStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let cfg = NeuralNodeConfig::load(&data_dir).map_err(|e| e.to_string())?;
        let status = submit_neural_train(&cfg, &request).map_err(|e| e.to_string())?;
        let _ = app.emit(
            "veora://studio-progress",
            AutonomousProgressEvent {
                mode: "mode2_train".to_string(),
                stage: "remote_rvc_train".to_string(),
                status: "running".to_string(),
                progress: status.progress.clamp(0.0, 1.0),
                detail: format!(
                    "已提交任务 {} ({:?} · Epoch {}/{})",
                    status.job_id, status.state, status.current_epoch, status.total_epochs
                ),
                elapsed_ms: 0,
            },
        );
        Ok(status)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn poll_neural_train_job(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    aliases: Option<Vec<String>>,
    auto_register_vault: bool,
) -> Result<TrainPollOutcome, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let cfg = NeuralNodeConfig::load(&data_dir).map_err(|e| e.to_string())?;
        let status = poll_neural_train(&cfg, &job_id).map_err(|e| e.to_string())?;
        let registered_asset = if auto_register_vault && status.state == TrainJobState::Completed {
            Some(
                register_trained_voice_to_vault(&data_dir, &status, aliases.unwrap_or_default())
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let evt_status = match status.state {
            TrainJobState::Completed => "completed",
            TrainJobState::Failed | TrainJobState::Cancelled => "blocked",
            _ => "running",
        };
        let _ = app.emit(
            "veora://studio-progress",
            AutonomousProgressEvent {
                mode: "mode2_train".to_string(),
                stage: "remote_rvc_train".to_string(),
                status: evt_status.to_string(),
                progress: status.progress.clamp(0.0, 1.0),
                detail: format!(
                    "{} · {:?} · Epoch {}/{}{}",
                    status.job_id,
                    status.state,
                    status.current_epoch,
                    status.total_epochs,
                    status
                        .loss_g
                        .map(|l| format!(" · loss_g={l:.2}"))
                        .unwrap_or_default()
                ),
                elapsed_ms: 0,
            },
        );
        Ok(TrainPollOutcome {
            status,
            registered_asset,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn cancel_neural_train_job(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
) -> Result<NeuralTrainJobStatus, String> {
    let data_dir = state.orch.data_dir.clone();
    tokio::task::spawn_blocking(move || {
        let cfg = NeuralNodeConfig::load(&data_dir).map_err(|e| e.to_string())?;
        let status = cancel_neural_train(&cfg, &job_id).map_err(|e| e.to_string())?;
        let _ = app.emit(
            "veora://studio-progress",
            AutonomousProgressEvent {
                mode: "mode2_train".to_string(),
                stage: "remote_rvc_train".to_string(),
                status: "blocked".to_string(),
                progress: status.progress.clamp(0.0, 1.0),
                detail: format!(
                    "已中止训练 {} ({:?} · Epoch {}/{})",
                    status.job_id, status.state, status.current_epoch, status.total_epochs
                ),
                elapsed_ms: 0,
            },
        );
        Ok(status)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_mode_desktop_ipc_payloads_deserialize_cleanly() {
        let patch_json = r#"{
            "start_sec": 12.5,
            "end_sec": 13.8,
            "crossfade_ms": 80.0,
            "pitch_shift_semitones": -12.0,
            "deess_amount": 0.45,
            "declip_strength": 0.9,
            "gain_db": -2.5,
            "resynth_with_voice": true,
            "protect": 0.42,
            "formant_shift": 1.0
        }"#;
        let patch: SurgicalPatchRequest = serde_json::from_str(patch_json).unwrap();
        assert_eq!(patch.start_sec, 12.5);
        assert!(patch.resynth_with_voice);

        let curate_json = r#"{
            "min_slice_sec": 1.5,
            "max_slice_sec": 8.0,
            "min_snr_db": 10.0,
            "min_voiced_ratio": 0.3,
            "max_peak_dbfs": -0.2,
            "min_speaker_similarity": 0.72,
            "separate_vocals": false,
            "dereverb_lead": true
        }"#;
        let cfg: CurationConfig = serde_json::from_str(curate_json).unwrap();
        assert!(cfg.dereverb_lead);
        assert!(!cfg.separate_vocals);
    }

    #[test]
    fn voice_hunt_and_vault_register_ipc_payloads_match_ui_schema() {
        let hunt_json = r#"{
            "prompt": "让弦卷心唱《Idol》升2半音",
            "character_override": null,
            "song_override": null,
            "reference_clip_path": null,
            "allow_online_lookup": false
        }"#;
        let req: VoiceHuntRequest = serde_json::from_str(hunt_json).unwrap();
        assert_eq!(req.prompt, "让弦卷心唱《Idol》升2半音");
        assert!(!req.allow_online_lookup);

        let reg_json = r#"{
            "character_name": "弦卷心",
            "aliases": ["Kokoro", "心心"],
            "model_tier": "studio_rvc_v2",
            "model_path": "/models/kokoro.pth",
            "index_path": null,
            "sample_preview_path": null,
            "source_origin": "desktop-manual-register"
        }"#;
        let reg: RegisterAssetInput = serde_json::from_str(reg_json).unwrap();
        assert_eq!(reg.character_name, "弦卷心");
        assert_eq!(reg.aliases.len(), 2);
    }

    #[test]
    fn neural_bridge_ipc_payloads_match_ui_schema() {
        let cfg_json = r#"{
            "endpoint_url": "http://127.0.0.1:18480",
            "api_token": "lan-secret",
            "timeout_secs": 180,
            "fallback_policy": "strict_studio"
        }"#;
        let cfg: NeuralNodeConfig = serde_json::from_str(cfg_json).unwrap();
        assert_eq!(cfg.endpoint_url, "http://127.0.0.1:18480");
        assert_eq!(cfg.timeout_secs, 180);
        assert_eq!(cfg.fallback_policy, veora_core::FallbackPolicy::StrictStudio);

        let train_json = r#"{
            "voice_name": "弦卷心",
            "aliases": ["Kokoro"],
            "dataset_dir": "/tmp/curated/slices",
            "manifest_path": "/tmp/curated/curation_manifest.json",
            "sample_rate": 48000,
            "f0_method": "rmvpe",
            "total_epochs": 200,
            "batch_size": 8,
            "save_every_epoch": 50,
            "build_faiss_index": true
        }"#;
        let train_req: NeuralTrainRequest = serde_json::from_str(train_json).unwrap();
        assert_eq!(train_req.sample_rate, 48_000);
        assert_eq!(train_req.total_epochs, 200);
        assert!(train_req.build_faiss_index);

        let auto_json = r#"{
            "prompt": "让弦卷心唱《Idol》",
            "song_audio_path": "/tmp/idol.wav",
            "output_dir": "/tmp/auto_out",
            "character_override": null,
            "song_override": null,
            "reference_clip_path": null,
            "raw_source_paths": [],
            "allow_online_lookup": false,
            "allow_public_sourcing": true,
            "allow_auto_train": true,
            "train_epochs": 200,
            "run_post_qc": true
        }"#;
        let auto_req: AutonomousCoverRequest = serde_json::from_str(auto_json).unwrap();
        assert_eq!(auto_req.song_audio_path, "/tmp/idol.wav");
        assert!(auto_req.allow_public_sourcing);
        assert!(auto_req.allow_auto_train);
        assert!(auto_req.run_post_qc);

        let batch_json = r#"{
            "min_severity": 0.35,
            "max_defects": 8,
            "crossfade_ms": 60.0,
            "resynth_with_voice": true,
            "protect": 0.42,
            "formant_shift": 1.0,
            "neural_model_path": "/tmp/voice.pth",
            "neural_index_path": null,
            "neural_reference_clip_path": null
        }"#;
        let batch_req: BatchAutoPatchRequest = serde_json::from_str(batch_json).unwrap();
        assert_eq!(batch_req.max_defects, 8);
        assert!(batch_req.resynth_with_voice);

        let dl_json = r#"{
            "repo_id": "owner/kokoro-rvc",
            "character_name": "弦卷心",
            "aliases": ["Kokoro"]
        }"#;
        let dl_req: CommunityDownloadRequest = serde_json::from_str(dl_json).unwrap();
        assert_eq!(dl_req.repo_id, "owner/kokoro-rvc");
        assert_eq!(dl_req.max_file_size_mb, 256);
    }

    #[test]
    fn local_onnx_ipc_payload_and_status_roundtrip() {
        let payload_json = r#"{
            "enabled": true,
            "ort_dylib_path": "  /usr/lib64/libonnxruntime.so  ",
            "separator_model_path": "/models/mel_band_roformer.onnx",
            "rmvpe_model_path": "   ",
            "contentvec_model_path": "/models/contentvec_768.onnx",
            "rvc_model_path": "/models/singer_rvc_v2.onnx",
            "session_pool_max_mb": 4096,
            "prefer_fp16": false,
            "execution_provider": "cuda"
        }"#;
        let payload: ConfigureLocalOnnxPayload = serde_json::from_str(payload_json).unwrap();
        let merged = apply_local_onnx_payload(LocalOnnxConfig::default(), payload);
        assert!(merged.enabled);
        assert_eq!(
            merged.ort_dylib_path.as_deref(),
            Some("/usr/lib64/libonnxruntime.so")
        );
        assert_eq!(
            merged.separator_model_path.as_deref(),
            Some("/models/mel_band_roformer.onnx")
        );
        assert_eq!(merged.rmvpe_model_path, None);
        assert_eq!(
            merged.contentvec_model_path.as_deref(),
            Some("/models/contentvec_768.onnx")
        );
        assert_eq!(
            merged.rvc_model_path.as_deref(),
            Some("/models/singer_rvc_v2.onnx")
        );
        assert_eq!(merged.execution_provider, LocalOnnxExecutionProvider::Cuda);
        assert_eq!(merged.session_pool_max_mb, 4096);
        assert!(!merged.prefer_fp16);
        assert_eq!(merged.separator_sample_rate, 44_100);

        let status = probe_local_onnx(&merged);
        let serialized = serde_json::to_string(&status).unwrap();
        assert!(serialized.contains("\"execution_provider\":\"cuda\""));
        assert!(serialized.contains("\"session_pool_max_mb\":4096"));
        assert!(serialized.contains("\"prefer_fp16\":false"));
        assert!(serialized.contains("\"session_pool\":"));
        assert!(serialized.contains("\"contentvec_model_ready\":false"));
        assert!(serialized.contains("\"rvc_model_ready\":false"));
    }

    #[test]
    fn master_export_preset_ipc_payload_matches_ui_schema() {
        let req_json = r#"{
            "input_path": "/tmp/in.wav",
            "output_path": "/tmp/out.flac",
            "format": "flac24",
            "preset": "apple_music",
            "target_lufs_override": null,
            "true_peak_ceiling_override": null,
            "target_sample_rate": 48000
        }"#;
        let req: MasterExportRequest = serde_json::from_str(req_json).unwrap();
        assert_eq!(req.format, veora_dsp::ExportBitDepth::Flac24);
        assert_eq!(req.preset, veora_dsp::LoudnessPreset::AppleMusic);
        assert_eq!(req.target_sample_rate, Some(48_000));
    }

    #[test]
    fn waveform_pitch_overlay_ipc_serialization_matches_ui_schema() {
        let overlay = WaveformPitchOverlay {
            num_bins: 64,
            duration_seconds: 2.0,
            midi_bins: vec![69.0; 64],
            min_midi: 63.0,
            max_midi: 75.0,
            voiced_ratio: 1.0,
            backend: "dsp:yin-fft".to_string(),
        };
        let json = serde_json::to_string(&overlay).unwrap();
        assert!(json.contains("\"midi_bins\""));
        assert!(json.contains("\"min_midi\":63.0"));
        assert!(json.contains("\"backend\":\"dsp:yin-fft\""));
    }

    #[test]
    fn train_job_telemetry_ipc_serialization_matches_ui_schema() {
        let status = NeuralTrainJobStatus {
            job_id: "train_live01".to_string(),
            voice_name: "Kokoro".to_string(),
            state: TrainJobState::Training,
            current_epoch: 80,
            total_epochs: 200,
            progress: 0.4,
            loss_g: Some(12.3),
            loss_d: Some(1.7),
            mel_loss: Some(16.4),
            eta_secs: Some(320),
            model_path: None,
            index_path: None,
            sample_preview_path: None,
            message: "EPOCH 80/200".to_string(),
            warnings: vec![],
            loss_history: vec![veora_core::TrainLossPoint {
                epoch: 80,
                loss_g: Some(12.3),
                loss_d: Some(1.7),
                mel_loss: Some(16.4),
            }],
        };
        let json = serde_json::to_string(&status).unwrap();
        assert!(json.contains("\"mel_loss\":16.4"));
        assert!(json.contains("\"loss_history\""));
        assert!(json.contains("\"eta_secs\":320"));
    }

    #[test]
    fn prune_old_mode1_snapshots_enforces_bounded_retention() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "veora_snap_prune_{}_{}",
            std::process::id(),
            ts
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 1..=6 {
            std::fs::write(dir.join(format!("patch_000000000000000{i}_00000{i}.wav")), b"wav")
                .unwrap();
        }
        // Unrelated user file must never be touched.
        let keep_note = dir.join("notes.txt");
        std::fs::write(&keep_note, b"keep").unwrap();

        prune_old_mode1_snapshots(&dir, 3);

        assert!(keep_note.is_file());
        assert!(!dir.join("patch_0000000000000001_000001.wav").exists());
        assert!(!dir.join("patch_0000000000000003_000003.wav").exists());
        assert!(dir.join("patch_0000000000000004_000004.wav").is_file());
        assert!(dir.join("patch_0000000000000006_000006.wav").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remix_vocal_with_backing_ipc_schema_roundtrip() {
        let raw = r#"{
            "vocal_path": "/tmp/patched_vocal.wav",
            "backing_path": "/tmp/backing.wav",
            "output_path": "/tmp/remixed.flac",
            "vocal_gain_db": 1.5,
            "backing_gain_db": -2.0,
            "reverb_wet": 0.14,
            "format": "flac24",
            "preset": "spotify"
        }"#;
        let req: VocalBackingRemixRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.vocal_gain_db, 1.5);
        assert_eq!(req.backing_gain_db, -2.0);
        assert!((req.reverb_wet - 0.14).abs() < 1e-6);
    }

    #[test]
    fn batch_cover_queue_resume_ipc_schema_roundtrip() {
        let raw = r#"{
            "items": [
                { "prompt": "让弦卷心唱《Idol》", "song_audio_path": "/tmp/idol.wav" }
            ],
            "output_root_dir": "/tmp/out",
            "skip_completed": true
        }"#;
        let req: BatchCoverQueueRequest = serde_json::from_str(raw).unwrap();
        assert!(req.skip_completed);
        assert_eq!(req.items.len(), 1);
    }

    #[test]
    fn studio_session_snapshot_atomic_roundtrip_and_clear() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "veora_session_snap_test_{}_{}",
            std::process::id(),
            ts
        ));
        std::fs::create_dir_all(&dir).unwrap();

        assert!(load_studio_session_snapshot_from_dir(&dir).unwrap().is_none());

        let raw = r#"{
            "active_tab": "hunter",
            "vocal_path": "/tmp/lead.wav",
            "mode1_backing_path": "/tmp/backing.wav",
            "remix_vocal_gain_db": 1.5,
            "remix_harmony_mode": "third_and_octave",
            "remix_harmony_gain_db": -8.0,
            "curate_inputs": ["/tmp/s1.wav", "/tmp/s2.wav"],
            "train_epochs": 250,
            "hunt_prompt": "让弦卷心唱《打上花火》",
            "batch_queue_items": [
                { "prompt": "让弦卷心唱《Idol》", "song_audio_path": "/tmp/idol.wav" }
            ],
            "batch_queue_out_dir": "/tmp/batch_out"
        }"#;
        let snap: StudioSessionSnapshot = serde_json::from_str(raw).unwrap();
        let saved = save_studio_session_snapshot_to_dir(&dir, snap).unwrap();
        assert!(saved.saved_at_unix_ms > 0);
        assert_eq!(saved.active_tab, "hunter");
        assert_eq!(saved.remix_harmony_mode, StudioHarmonyMode::ThirdAndOctave);

        // Verify zero leftover .tmp files in data_dir.
        let leftover_tmps = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftover_tmps, 0);

        let loaded = load_studio_session_snapshot_from_dir(&dir)
            .unwrap()
            .expect("snapshot should exist");
        assert_eq!(loaded.vocal_path, "/tmp/lead.wav");
        assert_eq!(loaded.batch_queue_items.len(), 1);
        assert_eq!(loaded.train_epochs, 250);
        assert_eq!(loaded.saved_at_unix_ms, saved.saved_at_unix_ms);

        clear_studio_session_snapshot_in_dir(&dir).unwrap();
        assert!(load_studio_session_snapshot_from_dir(&dir).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_session_snapshot_sanitizes_nan_inf_and_caps_oversized_lists() {
        let mut snap: StudioSessionSnapshot = serde_json::from_str("{}").unwrap();
        snap.active_tab = "malicious_tab".to_string();
        snap.master_preset = "invalid_preset".to_string();
        snap.master_format = "exe".to_string();
        snap.batch_queue_preset = "bogus".to_string();
        snap.vocal_path = format!("/tmp/evil\0_{}.wav", "a".repeat(5000));
        snap.remix_vocal_gain_db = f32::NAN;
        snap.remix_backing_gain_db = f32::INFINITY;
        snap.remix_reverb_wet = -99.0;
        snap.remix_harmony_gain_db = f32::NEG_INFINITY;
        snap.train_epochs = 99_999;
        snap.curate_inputs = (0..600).map(|i| format!("/tmp/src_{i}.wav")).collect();
        snap.batch_queue_items = (0..90)
            .map(|i| BatchCoverQueueItem {
                prompt: format!("song {i}"),
                song_audio_path: format!("/tmp/song_{i}.wav"),
                character_override: None,
                song_override: None,
            })
            .collect();

        let clean = sanitize_studio_session_snapshot(snap);
        assert_eq!(clean.active_tab, "qc_patch");
        assert_eq!(clean.master_preset, "spotify");
        assert_eq!(clean.master_format, "flac24");
        assert_eq!(clean.batch_queue_preset, "spotify");
        assert!(!clean.vocal_path.contains('\0'));
        assert!(clean.vocal_path.len() <= 4096);
        assert_eq!(clean.remix_vocal_gain_db, 0.0);
        assert_eq!(clean.remix_backing_gain_db, 0.0);
        assert_eq!(clean.remix_reverb_wet, 0.0);
        assert_eq!(clean.remix_harmony_gain_db, -9.0);
        assert_eq!(clean.train_epochs, 2000);
        assert_eq!(clean.curate_inputs.len(), MAX_PERSISTED_SOURCE_PATHS);
        assert_eq!(clean.batch_queue_items.len(), MAX_PERSISTED_BATCH_ITEMS);
    }

    #[test]
    fn live_vc_chunk_payload_roundtrip_and_vad_gate() {
        let raw_samples = vec![0.0_f32; 4_800];
        let b64 = veora_core::encode_pcm16_mono_b64(&raw_samples);
        let json = serde_json::json!({
            "audio_pcm16_b64": b64,
            "config": {
                "sample_rate": 48000,
                "block_ms": 320,
                "vad_threshold_db": -40.0,
                "semitone_shift": 3.0
            }
        })
        .to_string();
        let payload: LiveVcChunkPayload = serde_json::from_str(&json).unwrap();
        let mut session = LiveVcSession::new(payload.config.sanitized());
        let res = session
            .process_pcm16_b64_chunk(&payload.audio_pcm16_b64, None, None)
            .unwrap();
        assert!(!res.vad_active);
        assert!(res.skipped_silence);
        assert_eq!(res.num_samples, 4_800);
        assert_eq!(res.backend_used, "vad-gate:silence-bypass");
    }

    #[test]
    fn cover_archive_ipc_request_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "veora_ipc_archive_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let vocal = tmp.join("v.wav");
        std::fs::write(&vocal, b"WAV_IPC_BYTES").unwrap();

        let json = serde_json::json!({
            "title": "IPC Archive Test",
            "character_name": "Kiana",
            "output_dir": tmp.join("out").to_string_lossy(),
            "vocal_path": vocal.to_string_lossy(),
            "create_zip": true
        })
        .to_string();
        let req: CoverArchiveRequest = serde_json::from_str(&json).unwrap();
        let res = export_cover_archive_bundle(&req).unwrap();
        assert_eq!(res.stems.len(), 1);
        assert!(res.zip_path.is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
