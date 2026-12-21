use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tauri::State;
use tokio::sync::Mutex;
use veora_audio::{LoadedStems, MeterSnapshot, RealtimeAudioEngine};
use veora_core::{
    generate_studio_demo_fixtures, render_music_video, CacheStats, CrashRecoveryInfo,
    ExportRequest, ExportResult, HardwareStatus, ModelRecord, PipelineConfig, PipelineOrchestrator,
    PitchEditPoint, ProjectSummary, VideoExportRequest, VideoExportResult,
};
use veora_dsp::{MixRackParams, MonitorMode, ParametricEq4Band};

pub struct AppState {
    pub orch: Arc<PipelineOrchestrator>,
    pub audio: Arc<RealtimeAudioEngine>,
    pub active_project_id: Mutex<Option<String>>,
    pub pending_recoveries: Mutex<Vec<CrashRecoveryInfo>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapState {
    pub project: Option<ProjectSummary>,
    pub models: Vec<ModelRecord>,
    pub recoveries: Vec<CrashRecoveryInfo>,
    pub hardware: HardwareStatus,
    pub cache_stats: CacheStats,
    pub meter: MeterSnapshot,
    pub data_dir: String,
}

fn load_project_stems_into_audio(state: &AppState, project: &ProjectSummary) {
    let art = &project.artifacts;
    let get = |h: &Option<String>| -> Option<Arc<veora_dsp::AudioBuffer>> {
        h.as_deref()
            .and_then(|hash| state.orch.blobs.get_buffer(hash).ok())
            .map(Arc::new)
    };
    let Some(orig) = get(&art.ingest_blob) else {
        return;
    };
    let dur = orig.num_frames() as u64;
    let empty_like = || {
        Arc::new(
            veora_dsp::AudioBuffer::zeros(orig.sample_rate, 2, orig.num_frames())
                .expect("valid zeros"),
        )
    };
    let bak = get(&art.backing_blob).unwrap_or_else(empty_like);
    let dry = get(&art.lead_dry_blob).unwrap_or_else(|| Arc::clone(&orig));
    let conv = get(&art.converted_vocal_blob).unwrap_or_else(|| Arc::clone(&dry));
    let hrm = get(&art.harmony_blob).unwrap_or_else(empty_like);

    state.audio.load_stems(LoadedStems {
        original: orig,
        converted_vocal: conv,
        dry_vocal: dry,
        backing: bak,
        harmony: hrm,
        duration_frames: dur,
    });
    state.audio.update_params(project.config.mix_params.clone());
}

#[tauri::command]
pub async fn get_bootstrap_state(state: State<'_, AppState>) -> Result<BootstrapState, String> {
    let pid = match state.active_project_id.lock().await.clone() {
        Some(id) => Some(id),
        None => {
            let latest = state.orch.db.latest_project_id().map_err(|e| e.to_string())?;
            if let Some(ref id) = latest {
                *state.active_project_id.lock().await = Some(id.clone());
            }
            latest
        }
    };
    let project = match pid {
        Some(id) => state.orch.db.get_project(&id).map_err(|e| e.to_string())?,
        None => None,
    };
    if let Some(ref p) = project {
        load_project_stems_into_audio(&state, p);
    }

    let models = state.orch.db.list_models().map_err(|e| e.to_string())?;
    let recoveries = state.pending_recoveries.lock().await.clone();
    let audio_backend = state.audio.backend_kind().label().to_string();
    let hardware = state.orch.hardware_status(audio_backend).await;
    let cache_stats = state.orch.cache_stats().map_err(|e| e.to_string())?;
    let meter = state.audio.poll_meter();

    Ok(BootstrapState {
        project,
        models,
        recoveries,
        hardware,
        cache_stats,
        meter,
        data_dir: state.orch.data_dir.to_string_lossy().into_owned(),
    })
}

#[tauri::command]
pub async fn load_source_song(
    path: String,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let src = PathBuf::from(&path);
    let orch = Arc::clone(&state.orch);
    let project = tokio::task::spawn_blocking(move || orch.ingest_source_song(&src, None))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    *state.active_project_id.lock().await = Some(project.project_id.clone());
    load_project_stems_into_audio(&state, &project);
    Ok(project)
}

#[tauri::command]
pub async fn load_demo_studio_song(state: State<'_, AppState>) -> Result<ProjectSummary, String> {
    let demo_dir = state.orch.data_dir.join("demo_fixtures");
    let orch = Arc::clone(&state.orch);
    let project = tokio::task::spawn_blocking(move || {
        let fixtures = generate_studio_demo_fixtures(&demo_dir)?;
        let p = orch.ingest_source_song(&fixtures.song_path, None)?;
        orch.load_reference_vocal(&p.project_id, &fixtures.reference_vocal_path)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    *state.active_project_id.lock().await = Some(project.project_id.clone());
    load_project_stems_into_audio(&state, &project);
    Ok(project)
}

#[tauri::command]
pub async fn load_reference_vocal(
    path: String,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "请先载入一首源歌曲".to_string())?;
    let orch = Arc::clone(&state.orch);
    let p_buf = PathBuf::from(&path);
    tokio::task::spawn_blocking(move || orch.load_reference_vocal(&pid, &p_buf))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn import_voice_model(
    name: String,
    kind: String,
    weight_path: String,
    index_path: Option<String>,
    state: State<'_, AppState>,
) -> Result<ModelRecord, String> {
    let idx_buf = index_path.map(PathBuf::from);
    state
        .orch
        .models
        .import_model(
            &state.orch.db,
            &state.orch.worker,
            name,
            kind,
            PathBuf::from(&weight_path).as_path(),
            idx_buf.as_deref(),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn run_cover_pipeline(
    config: Option<PipelineConfig>,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "请先拖入歌曲或载入内置声学测试工程".to_string())?;
    let project = state
        .orch
        .run_pipeline(&pid, config, true)
        .await
        .map_err(|e| e.to_string())?;
    load_project_stems_into_audio(&state, &project);
    Ok(project)
}

#[tauri::command]
pub async fn resume_interrupted_job(
    job_id: String,
    project_id: String,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let _ = state.orch.db.clear_interrupted_job(&job_id);
    state
        .pending_recoveries
        .lock()
        .await
        .retain(|r| r.job_id != job_id);
    *state.active_project_id.lock().await = Some(project_id.clone());
    let project = state
        .orch
        .run_pipeline(&project_id, None, true)
        .await
        .map_err(|e| e.to_string())?;
    load_project_stems_into_audio(&state, &project);
    Ok(project)
}

#[tauri::command]
pub async fn dismiss_recovery(job_id: String, state: State<'_, AppState>) -> Result<(), String> {
    state
        .orch
        .db
        .clear_interrupted_job(&job_id)
        .map_err(|e| e.to_string())?;
    state
        .pending_recoveries
        .lock()
        .await
        .retain(|r| r.job_id != job_id);
    Ok(())
}

#[tauri::command]
pub async fn cancel_pipeline(state: State<'_, AppState>) -> Result<(), String> {
    state.orch.cancel_active_job().await;
    Ok(())
}

#[tauri::command]
pub async fn update_pitch_edits(
    edits: Vec<PitchEditPoint>,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "no active project".to_string())?;
    state
        .orch
        .apply_pitch_edits(&pid, &edits)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn reset_pitch_edits(
    semitones: f32,
    state: State<'_, AppState>,
) -> Result<ProjectSummary, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "no active project".to_string())?;
    state
        .orch
        .reset_pitch_edits(&pid, semitones)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn update_mix_params(
    params: MixRackParams,
    state: State<'_, AppState>,
) -> Result<(), String> {
    // 0 ms lock-free hot-swap on real-time audio thread!
    state.audio.update_params(params.clone());
    if let Some(pid) = state.active_project_id.lock().await.clone() {
        if let Ok(Some(mut project)) = state.orch.db.get_project(&pid) {
            project.config.mix_params = params;
            let _ = state.orch.db.upsert_project(&project);
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn set_monitor_mode(
    mode: MonitorMode,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state.audio.set_monitor_mode(mode);
    Ok(())
}

#[tauri::command]
pub async fn transport_play(state: State<'_, AppState>) -> Result<(), String> {
    state.audio.play();
    Ok(())
}

#[tauri::command]
pub async fn transport_pause(state: State<'_, AppState>) -> Result<(), String> {
    state.audio.pause();
    Ok(())
}

#[tauri::command]
pub async fn transport_stop(state: State<'_, AppState>) -> Result<(), String> {
    state.audio.stop();
    Ok(())
}

#[tauri::command]
pub async fn transport_seek(seconds: f64, state: State<'_, AppState>) -> Result<(), String> {
    state.audio.seek_seconds(seconds);
    Ok(())
}

#[tauri::command]
pub async fn transport_set_loop(
    enabled: bool,
    start_sec: f64,
    end_sec: f64,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state.audio.set_loop(enabled, start_sec, end_sec);
    Ok(())
}

#[tauri::command]
pub async fn get_eq_curve(
    params: MixRackParams,
    freqs_hz: Vec<f32>,
) -> Result<Vec<f32>, String> {
    let eq = ParametricEq4Band::new(veora_dsp::INTERNAL_SAMPLE_RATE, params.eq_bands);
    Ok(eq.frequency_response_db(&freqs_hz))
}

#[tauri::command]
pub async fn set_vram_budget(
    max_vram_mb: u64,
    state: State<'_, AppState>,
) -> Result<HardwareStatus, String> {
    let _ = state.orch.worker.set_vram_budget(max_vram_mb).await;
    let ab = state.audio.backend_kind().label().to_string();
    Ok(state.orch.hardware_status(ab).await)
}

#[tauri::command]
pub async fn purge_vram(state: State<'_, AppState>) -> Result<HardwareStatus, String> {
    let _ = state.orch.worker.purge_vram().await;
    let ab = state.audio.backend_kind().label().to_string();
    Ok(state.orch.hardware_status(ab).await)
}

#[tauri::command]
pub async fn gc_blob_cache(state: State<'_, AppState>) -> Result<CacheStats, String> {
    state.orch.gc_cache().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_master_audio(
    req: ExportRequest,
    state: State<'_, AppState>,
) -> Result<ExportResult, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "请先完成歌曲处理".to_string())?;
    let orch = Arc::clone(&state.orch);
    tokio::task::spawn_blocking(move || orch.export_master(&pid, &req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn resolve_character_model(
    query: String,
    state: State<'_, AppState>,
) -> Result<ModelRecord, String> {
    state
        .orch
        .resolve_and_import_character(&query)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_music_video(
    output_mp4_path: String,
    aspect_ratio: String,
    cover_image_path: Option<String>,
    character_name: String,
    state: State<'_, AppState>,
) -> Result<VideoExportResult, String> {
    let pid = state
        .active_project_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "请先完成歌曲处理".to_string())?;
    let project = state
        .orch
        .db
        .get_project(&pid)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "project not found".to_string())?;
    let tmp_wav = state.orch.data_dir.join(format!("video_tmp_{pid}.wav"));
    let orch = Arc::clone(&state.orch);
    let tmp_wav_s = tmp_wav.to_string_lossy().into_owned();
    let wav_res = tokio::task::spawn_blocking(move || {
        orch.export_master(
            &pid,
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

    let backend_summary = project
        .checkpoints
        .iter()
        .find(|c| c.stage_id == "voice_convert")
        .map(|c| c.backend_used.clone())
        .unwrap_or_else(|| "RVC v2".to_string());
    let req = VideoExportRequest {
        audio_path: wav_res.master_path.clone(),
        output_mp4_path,
        title: project.title,
        character_name,
        cover_image_path,
        aspect_ratio,
        lufs_display: format!("{:.1} LUFS", wav_res.integrated_lufs),
        true_peak_display: format!("{:.2} dBTP", wav_res.true_peak_dbtp),
        backend_summary,
    };
    let res = tokio::task::spawn_blocking(move || render_music_video(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string());
    let _ = std::fs::remove_file(&tmp_wav);
    res
}
