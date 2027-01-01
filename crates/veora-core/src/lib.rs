//! Veora pure-native core orchestration plane:
//! - Content-addressed immutable `.vblob` mmap audio cache (atomic write + CRC32)
//! - SQLite WAL crash-recoverable state machine & checkpoint resumption
//! - Deterministic SHA-256 6-stage pure-Rust DAG orchestrator with partial invalidation
//! - Living Scene Director with parallel multi-core `veora-nn` HNM crystallization,
//!   `.vvoice` DNA capsule forging, Void Creation, and Orbital Stage Choreography.

pub mod blob_store;
pub mod bundle;
pub mod conductor;
pub mod dag;
pub mod dataset;
pub mod db;
pub mod director;
pub mod fixtures;
pub mod hunter;
pub mod live_vc;
pub mod local_onnx;
pub mod lyrics;
pub mod models;
pub mod neural_bridge;
pub mod patch;
pub mod scene;
pub mod types;
pub mod video;
pub mod waveform;

use std::path::PathBuf;

pub use blob_store::{BlobMeta, BlobStore};
pub use bundle::{
    export_cover_archive_bundle, sanitize_archive_slug, ArchivedStemEntry, CoverArchiveRequest,
    CoverArchiveResult,
};
pub use conductor::{apply_direction, sample_gesture_automation};
pub use dag::PipelineOrchestrator;
pub use dataset::{
    analyze_dataset_pitch_and_phoneme_coverage, curate_dataset_files,
    curate_dataset_files_with_node, curate_dataset_files_with_options, evaluate_dataset_readiness,
    prune_curated_dataset_slices, DatasetCoverageReport, DatasetCurationOutcome,
    DatasetReadinessGrade, DatasetReadinessReport, DatasetStreamingIngestSummary, PitchBandBucket,
};
pub use db::StateDb;
pub use director::SceneDirector;
pub use fixtures::{generate_studio_demo_fixtures, DemoFixtures};
pub use hunter::{
    analyze_vocal_range_buffer, analyze_vocal_range_file, compose_duet_vocal_buffer,
    download_community_rvc_model, download_public_sourcing_audio, execute_autonomous_cover,
    execute_autonomous_cover_with_progress, execute_batch_cover_queue_with_progress,
    execute_autonomous_duet, execute_autonomous_duet_with_progress, execute_duet_cover_file,
    hunt_voice_waterfall, parse_cover_intent, plan_duet_phrases, plan_duet_phrases_from_lyrics,
    AutonomousDuetOutcome, AutonomousDuetRequest,
    recommend_transpose_semitones, validate_hf_repo_id, AutonomousCoverOutcome,
    AutonomousCoverRequest, AutonomousProgressEvent, AutonomousStageStatus, AutonomousStepReport,
    BatchCoverQueueItem, BatchCoverQueueItemResult, BatchCoverQueueOutcome, BatchCoverQueueRequest,
    CharacterAssetCard, CharacterAssetVault, CommunityDownloadOutcome, CommunityDownloadRequest,
    CommunityModelCandidate, CoverIntent, DuetCoverOutcome, DuetCoverRequest, DuetPhrasePlan,
    DuetRoutingMode, DuetSegment, DuetVoiceRole, HuntTier, LocalModelCandidate, ModelTier,
    PublicSourcingConfig, PublicSourcingOutcome, RegisterAssetInput, SourcingQuerySpec,
    UpdateAssetInput, VaultAssetHealthItem, VaultHealthReport, VocalRangeProfile, VoiceHuntPlan,
    VoiceHuntRequest,
};
pub use live_vc::{
    decode_pcm16_mono_b64, encode_pcm16_mono_b64, run_live_vc_preview_file, LiveVcChunkResult,
    LiveVcPreviewConfig, LiveVcRingBuffer, LiveVcSession, LiveVcStreamSummary, LiveVcVadGate,
    MAX_LIVE_VC_CHUNK_SAMPLES,
};
pub use local_onnx::{
    align_lyrics_local_onnx, align_wav_file_lyrics_local_onnx, clear_local_onnx_session_pool,
    compute_rmvpe_log_mel, convert_vocal_rvc_local_onnx, ctc_viterbi_forced_align,
    decode_rmvpe_salience, enhance_bandwidth_local_onnx, enhance_wav_file_bandwidth_local_onnx,
    extract_contentvec_local_onnx, extract_f0_rmvpe_local_onnx, is_unvoiced_consonant_token,
    local_onnx_session_pool_stats, normalize_overlap_add_in_place, overlap_add_rvc_chunk,
    plan_rvc_chunk_windows, prepare_bwe_chunk_input, prepare_rvc_pitch_tensors, probe_local_onnx,
    quantize_rvc_f0_coarse, reconcile_bwe_chunk_output, resample_f0_contour_to_grid,
    resolve_ort_dylib_path, separate_stems_local_onnx, separate_wav_file_local_onnx,
    upsample_contentvec_2x, AlignedTokenSpan, ConsonantProtectionSpan, CtcVocabulary,
    LocalOnnxBweResult, LocalOnnxConfig, LocalOnnxCtcAlignResult, LocalOnnxExecutionProvider,
    LocalOnnxF0Result, LocalOnnxRvcRequest, LocalOnnxRvcResult, LocalOnnxStatus, OnnxSessionKey,
    OnnxSessionPool, OnnxSessionPoolStats, RvcChunkWindow, RvcFeatureIndex,
};
pub use lyrics::{
    annotate_defects_with_lyrics, format_parsed_lyrics_as_ass, format_parsed_lyrics_as_lrc,
    format_parsed_lyrics_as_srt, parse_lyrics_file, parse_lyrics_text, write_lyrics_file_atomic,
    AnnotatedDefect, AssKaraokeStyleOptions, KaraokeWordSpan, LyricFormat, LyricLine,
    LyricSpeakerTag, ParsedLyrics, MAX_LYRICS_FILE_BYTES, MAX_LYRIC_LINES,
};
pub use models::ModelManager;
pub use neural_bridge::{
    cancel_neural_train, diagnose_neural_node, poll_neural_train, probe_neural_node,
    register_trained_voice_to_vault, request_neural_convert, request_neural_separate,
    submit_neural_train, DiagnosticState, FallbackPolicy, NeuralCapabilities, NeuralConvertRequest,
    NeuralConvertResponse, NeuralDiagnosticCheck, NeuralDiagnosticsReport, NeuralEngineKind,
    NeuralNodeConfig, NeuralNodeHealth, NeuralNodeStatus, NeuralSeparateRequest,
    NeuralSeparateResponse, NeuralTrainJobStatus, NeuralTrainRequest, TrainJobState,
    TrainLossPoint,
};
pub use patch::{
    apply_pitch_brush_to_f0_track, batch_auto_patch_vocal_buffer_with_node,
    effective_pitch_shift_semitones, surgical_patch_vocal_buffer,
    surgical_patch_vocal_buffer_with_node, BatchAutoPatchRequest, BatchAutoPatchResult,
    BatchPatchItemSummary, SurgicalPatchRequest, SurgicalPatchResult,
};
pub use scene::*;
pub use types::*;
pub use video::{render_music_video, VideoExportRequest, VideoExportResult};
pub use waveform::{
    build_ab_audition_window, build_ab_audition_window_from_paths, build_stem_audition_window,
    build_stem_audition_window_from_paths, build_waveform_peaks, build_waveform_pitch_overlay,
    compute_lufs_match_gain_db, encode_wav_window_pcm16_b64, AbAuditionWindowBundle,
    StemAuditionWindow, WaveformPitchOverlay,
};

/// Detect native SIMD acceleration profile at compile/runtime.
pub fn native_simd_profile() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "AVX-512 Native".to_string();
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "AVX2 + FMA Native".to_string();
        }
        "SSE4.2 / Scalar Native".to_string()
    }
    #[cfg(target_arch = "aarch64")]
    {
        "ARM64 NEON Native".to_string()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        format!("{} Native", std::env::consts::ARCH)
    }
}

/// Cross-platform default persistent data directory for Veora projects, cache blobs, and `.vvoice` capsules.
pub fn default_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.is_empty() {
                return PathBuf::from(local).join("Veora");
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.is_empty() {
                return PathBuf::from(appdata).join("Veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("Veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("veora");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home).join(".local/share/veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_data_dir_and_simd_profile() {
        assert!(!default_data_dir().as_os_str().is_empty());
        assert!(!native_simd_profile().is_empty());
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("project not found: {0}")]
    ProjectNotFound(String),
    #[error("model or capsule not found: {0}")]
    ModelNotFound(String),
    #[error("pipeline cancelled")]
    Cancelled,
    #[error("blob integrity error: {0}")]
    Blob(String),
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("dsp error: {0}")]
    Dsp(#[from] veora_dsp::DspError),
    #[error("neural engine error: {0}")]
    Nn(#[from] veora_nn::NnError),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}
