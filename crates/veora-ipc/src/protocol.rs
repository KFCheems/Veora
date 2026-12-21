use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShmRef {
    pub path: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub num_frames: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub backend: String,
    pub device_name: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub vram_budget_mb: u64,
    pub has_torch: bool,
    pub has_onnxruntime: bool,
    pub has_faiss: bool,
    pub python_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInspection {
    pub format: String,
    pub sample_rate: Option<u32>,
    pub has_f0: Option<bool>,
    pub version: Option<String>,
    pub vector_count: Option<u64>,
    pub dimension: Option<u64>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub valid: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub job_id: String,
    pub stage: String,
    pub fraction: f32,
    pub message: String,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedCharacter {
    pub name: String,
    pub kind: String,
    pub repo_id: String,
    pub weight_path: String,
    pub index_path: Option<String>,
    pub contentvec_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeparateResult {
    pub vocal: ShmRef,
    pub backing: ShmRef,
    pub backend: String,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeReverbResultIpc {
    pub lead_dry: ShmRef,
    pub harmony_bed: ShmRef,
    pub backend: String,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchExtractResultIpc {
    pub f0: ShmRef,
    pub confidence: ShmRef,
    pub hop_samples: usize,
    pub sample_rate: u32,
    pub backend: String,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceConvertRequest {
    pub job_id: String,
    pub engine: String, // "rvc_v2" | "seed_vc" | "acoustic_morph"
    pub vocal_shm_path: String,
    pub source_f0_shm_path: String,
    pub target_f0_shm_path: String,
    pub hop_samples: usize,
    pub semitones: f32,
    #[serde(default)]
    pub auto_transpose: bool,
    pub index_rate: f32,
    pub protect: f32,
    pub formant_shift: f32,
    pub diffusion_steps: u32,
    pub cfg_rate: f32,
    pub model_path: Option<String>,
    pub index_path: Option<String>,
    pub contentvec_path: Option<String>,
    pub reference_shm_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceConvertResultIpc {
    pub converted_vocal: ShmRef,
    pub backend: String,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceStarBlendSpec {
    pub id: String,
    pub kind: String, // "rvc_model" | "reference" | "archetype"
    pub weight: f32,
    pub formant_shift: f32,
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub index_path: Option<String>,
    #[serde(default)]
    pub contentvec_path: Option<String>,
    #[serde(default)]
    pub cepstral_env: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhraseTileRequest {
    pub job_id: String,
    pub vocal_shm_path: String,
    pub source_f0_shm_path: String,
    pub target_f0_shm_path: String,
    pub hop_samples: usize,
    pub stars: Vec<VoiceStarBlendSpec>,
    pub expression: serde_json::Value,
    pub index_rate: f32,
    pub protect: f32,
    pub formant_shift: f32,
    pub force_dsp: bool,
    pub keep_warm: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhraseTileResultIpc {
    pub tile_audio: ShmRef,
    pub backend: String,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceStarAnalysis {
    pub brightness_x: f32,
    pub register_y: f32,
    pub median_midi: Option<f32>,
    pub centroid_hz: f32,
    pub breathiness: f32,
    pub cepstral_env: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RpcMethod {
    Ping,
    GetHardwareInfo,
    InspectModel,
    RunSeparate,
    RunDereverb,
    RunExtractPitch,
    RunVoiceConvert,
    SetVramBudget,
    PurgeVram,
    CancelJob,
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: u64,
    pub method: String,
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcFrame {
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub params: Option<serde_json::Value>,
    #[serde(default)]
    pub result: Option<serde_json::Value>,
    #[serde(default)]
    pub error: Option<RpcError>,
}
