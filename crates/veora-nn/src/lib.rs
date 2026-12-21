//! Veora Pure-Native Neural Vocal Engine (`veora-nn`).
//!
//! Zero Python, zero PyTorch, zero external ML runtimes:
//! - On-device AdamW neural Voice DNA distillation (`5–30 s vocal -> ~62 KB .vvoice in < 1 s`)
//! - Portable CRC32-verified `.vvoice` capsule format
//! - Neural Harmonic-Plus-Noise (HNM) vocal synthesizer with crisp consonant residuals
//! - Sing From Void zero-input neural singing synthesis
//! - Pure-Rust `.safetensors` header inspector

pub mod distill;
pub mod hnm_synth;
pub mod safetensors;
pub mod tensor;
pub mod voice_net;

pub use distill::{distill_voice_capsule, DistillationReport};
pub use hnm_synth::{synthesize_from_void_phrase, synthesize_hnm_phrase, HnmSynthParams};
pub use safetensors::{inspect_safetensors_file, SafetensorsSummary};
pub use voice_net::{
    builtin_neural_archetypes, TrainingFrame, VoiceDnaCapsule, VoiceDnaMetadata, VoiceDnaNet,
    VOICE_BARK_BINS, VOICE_GLOTTAL_DIM, VOICE_IN_DIM, VVOICE_MAGIC, VVOICE_VERSION,
};

#[derive(Debug, thiserror::Error)]
pub enum NnError {
    #[error("empty audio provided to neural engine")]
    EmptyAudio,
    #[error("format error: {0}")]
    Format(String),
    #[error("integrity error: {0}")]
    Integrity(String),
    #[error("dsp error: {0}")]
    Dsp(#[from] veora_dsp::DspError),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
