//! Cross-process zero-copy POSIX `/dev/shm` slab transport and length-prefixed
//! Unix Domain Socket JSON-RPC 2.0 client supervising the isolated Python `veora-infer` daemon.

pub mod client;
pub mod protocol;
pub mod shm;

pub use client::InferenceClient;
pub use protocol::{
    HardwareInfo, ModelInspection, PhraseTileRequest, PhraseTileResultIpc, ProgressEvent,
    ResolvedCharacter, RpcError, RpcMethod, ShmRef, VoiceConvertRequest, VoiceStarAnalysis,
    VoiceStarBlendSpec,
};
pub use shm::{ShmHeader, ShmLayout, ShmSlab, SHM_HEADER_SIZE, SHM_MAGIC};

#[derive(Debug, thiserror::Error)]
pub enum IpcError {
    #[error("shared memory error: {0}")]
    Shm(String),
    #[error("rpc transport error: {0}")]
    Transport(String),
    #[error("rpc remote error ({code}): {message}")]
    Remote { code: i32, message: String },
    #[error("worker process exited unexpectedly: {0}")]
    WorkerExited(String),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("dsp error: {0}")]
    Dsp(#[from] veora_dsp::DspError),
}
