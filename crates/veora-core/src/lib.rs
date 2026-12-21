//! Veora core orchestration plane:
//! - Content-addressed immutable `.vblob` mmap audio cache (atomic write + CRC32)
//! - SQLite WAL crash-recoverable state machine & checkpoint resumption
//! - Deterministic SHA-256 6-stage DAG orchestrator with partial invalidation
//! - Model registry & inspector + studio acoustic demo fixture generator

pub mod blob_store;
pub mod dag;
pub mod db;
pub mod fixtures;
pub mod models;
pub mod types;
pub mod video;
pub mod waveform;

pub use blob_store::{BlobMeta, BlobStore};
pub use dag::PipelineOrchestrator;
pub use db::StateDb;
pub use fixtures::{generate_studio_demo_fixtures, DemoFixtures};
pub use models::ModelManager;
pub use types::*;
pub use video::{render_music_video, VideoExportRequest, VideoExportResult};
pub use waveform::build_waveform_peaks;

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("project not found: {0}")]
    ProjectNotFound(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("pipeline cancelled")]
    Cancelled,
    #[error("blob integrity error: {0}")]
    Blob(String),
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("dsp error: {0}")]
    Dsp(#[from] veora_dsp::DspError),
    #[error("ipc error: {0}")]
    Ipc(#[from] veora_ipc::IpcError),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}
