//! Hard real-time, lock-free, wait-free audio playback engine for Veora.
//!
//! Uses `ArcSwap` for zero-latency stem and `MixRackParams` hot-swapping,
//! `rtrb` SPSC rings for lock-free garbage disposal (old `Arc<LoadedStems>` are dropped
//! off the audio thread) and 60 Hz meter telemetry, and runtime `libloading` bindings
//! for `libportaudio.so.2` -> `libpulse-simple.so.0` -> deterministic null backend.

pub mod backend;
pub mod engine;
pub mod meters;
pub mod scene_engine;

pub use backend::AudioBackendKind;
pub use engine::{LoadedStems, RealtimeAudioEngine};
pub use meters::MeterSnapshot;
pub use scene_engine::{LivingSceneAudioEngine, SceneMeterSnapshot};

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("audio backend error: {0}")]
    Backend(String),
    #[error("audio engine already stopped")]
    Stopped,
}
