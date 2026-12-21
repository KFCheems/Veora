use serde::{Deserialize, Serialize};
use veora_dsp::{AlignmentResult, ExportBitDepth, HygieneReport, LoudnessReport, MixRackParams};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageId {
    Ingest,
    Separate,
    DeReverb,
    PitchExtract,
    VoiceConvert,
    MixMaster,
}

impl StageId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::Separate => "separate",
            Self::DeReverb => "de_reverb",
            Self::PitchExtract => "pitch_extract",
            Self::VoiceConvert => "voice_convert",
            Self::MixMaster => "mix_master",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Ingest => "前级体检与重采样",
            Self::Separate => "人声伴奏分离",
            Self::DeReverb => "去混响与静音门",
            Self::PitchExtract => "音高曲线提取",
            Self::VoiceConvert => "歌声转换与相位对齐",
            Self::MixMaster => "混音母带与真峰值限幅",
        }
    }

    pub const ALL: [StageId; 6] = [
        Self::Ingest,
        Self::Separate,
        Self::DeReverb,
        Self::PitchExtract,
        Self::VoiceConvert,
        Self::MixMaster,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    Pending,
    Running,
    Cached,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageProgressEvent {
    pub job_id: String,
    pub project_id: String,
    pub stage: StageId,
    pub status: StageStatus,
    pub fraction: f32,
    pub elapsed_ms: u64,
    pub backend: String,
    pub message: String,
    pub cache_hit: bool,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceTargetConfig {
    RvcModel {
        model_id: String,
        index_rate: f32,
        protect: f32,
    },
    SeedVcReference {
        reference_blob: String,
        diffusion_steps: u32,
        cfg_rate: f32,
    },
    AcousticMorph {
        reference_blob: Option<String>,
        formant_shift: f32,
    },
}

impl Default for VoiceTargetConfig {
    fn default() -> Self {
        Self::AcousticMorph {
            reference_blob: None,
            formant_shift: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub dereverb_strength: f32,
    pub gate_enabled: bool,
    pub pitch_method: String, // "rmvpe" | "fcpe" | "yin_fft"
    pub semitones: f32,
    #[serde(default)]
    pub auto_transpose: bool,
    pub index_rate: f32,
    pub protect: f32,
    pub formant_shift: f32,
    pub voice_target: VoiceTargetConfig,
    pub mix_params: MixRackParams,
    #[serde(default)]
    pub force_dsp: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            dereverb_strength: 0.55,
            gate_enabled: true,
            pitch_method: "rmvpe".to_string(),
            semitones: 0.0,
            auto_transpose: false,
            index_rate: 0.65,
            protect: 0.33,
            formant_shift: 1.0,
            voice_target: VoiceTargetConfig::default(),
            mix_params: MixRackParams::default(),
            force_dsp: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformPeaks {
    pub num_bins: usize,
    pub duration_seconds: f64,
    /// Interleaved `(min, max)` normalized `[-1.0, 1.0]` values flattened to length `num_bins * 2`.
    pub min_max: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceVocalInfo {
    pub blob_hash: String,
    pub source_name: String,
    pub duration_seconds: f64,
    pub snr_db: f32,
    pub median_midi: Option<f32>,
    pub best_start_sec: f64,
    pub best_end_sec: f64,
    pub peaks: WaveformPeaks,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchContourData {
    pub sample_rate: u32,
    pub hop_samples: usize,
    pub original_f0_hz: Vec<f32>,
    pub confidence: Vec<f32>,
    /// User-editable target F0 curve (already transposed by `semitones` or brushed directly).
    pub edited_f0_hz: Vec<f32>,
    pub source_median_midi: Option<f32>,
    pub recommended_semitones: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchEditPoint {
    pub frame_idx: usize,
    pub f0_hz: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageArtifacts {
    pub ingest_blob: Option<String>,
    pub raw_vocal_blob: Option<String>,
    pub backing_blob: Option<String>,
    pub lead_dry_blob: Option<String>,
    pub harmony_blob: Option<String>,
    pub converted_vocal_blob: Option<String>,
    pub master_blob: Option<String>,
    pub hygiene: Option<HygieneReport>,
    pub alignment: Option<AlignmentResult>,
    pub master_loudness: Option<LoudnessReport>,
    pub master_true_peak_dbtp: Option<f32>,
    pub auto_vocal_match_gain_db: Option<f32>,
    pub master_trim_db: Option<f32>,
    pub vocal_peaks: Option<WaveformPeaks>,
    pub master_peaks: Option<WaveformPeaks>,
    pub backing_peaks: Option<WaveformPeaks>,
    pub original_peaks: Option<WaveformPeaks>,
    pub pitch: Option<PitchContourData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageCheckpointRow {
    pub project_id: String,
    pub stage_id: String,
    pub input_fingerprint: String,
    pub output_manifest_json: String,
    pub elapsed_ms: u64,
    pub backend_used: String,
    pub committed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectSummary {
    pub project_id: String,
    pub title: String,
    pub source_name: String,
    pub source_path: String,
    pub config: PipelineConfig,
    pub reference_vocal: Option<ReferenceVocalInfo>,
    pub artifacts: StageArtifacts,
    pub checkpoints: Vec<StageCheckpointRow>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub model_id: String,
    pub name: String,
    pub kind: String, // "rvc_v2" | "separator" | "dereverb" | "f0" | "contentvec" | "seed_vc"
    pub weight_path: String,
    pub index_path: Option<String>,
    pub sha256: String,
    pub sample_rate: Option<u32>,
    pub version: Option<String>,
    pub valid: bool,
    pub note: String,
    pub imported_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrashRecoveryInfo {
    pub job_id: String,
    pub project_id: String,
    pub project_title: String,
    pub last_stage: String,
    pub completed_stages: Vec<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRequest {
    pub output_path: String,
    pub format: ExportBitDepth,
    pub target_sample_rate: u32,
    pub export_stems: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportResult {
    pub master_path: String,
    pub stem_paths: Vec<String>,
    pub sample_rate: u32,
    pub format: ExportBitDepth,
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStats {
    pub blob_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareStatus {
    pub backend: String,
    pub device_name: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub vram_budget_mb: u64,
    pub audio_backend: String,
    pub worker_connected: bool,
    pub has_torch: bool,
    pub has_onnxruntime: bool,
    pub has_faiss: bool,
}
