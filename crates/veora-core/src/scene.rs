//! Living Acoustic Scene domain model (serializable state persisted in SQLite WAL).

use serde::{Deserialize, Serialize};
use veora_dsp::{
    AcousticVenueParams, ChoreographyMode, DetectedScale, ExpressionParams, HarmonyRole,
    HygieneReport, LoudnessReport, PhraseSegment, SceneMonitorMode, StagePosition,
};

use crate::types::WaveformPeaks;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceStarKind {
    Archetype,
    DistilledNeural,
    ImportedCapsule,
}

/// A Star inside the Voice Constellation continuous timbre field backed by a `.vvoice` Neural DNA Capsule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceStarNode {
    pub star_id: String,
    pub name: String,
    pub kind: VoiceStarKind,
    pub color: String,
    /// Normalized acoustic brightness coordinate (`0.0..=1.0`).
    pub x: f32,
    /// Normalized pitch register coordinate (`0.0..=1.0`).
    pub y: f32,
    pub formant_shift: f32,
    pub capsule_path: Option<String>,
    pub capsule_bytes: usize,
    pub training_loss: Option<f32>,
    pub natural_vibrato_hz: f32,
    pub mean_hnr: f32,
    pub reference_blob: Option<String>,
    pub cepstral_env: Vec<f32>,
    pub median_midi: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StarWeightDisplay {
    pub star_id: String,
    pub name: String,
    pub color: String,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TileStatus {
    #[default]
    PhysicalLive,
    Crystallizing,
    NeuralCrystallized,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TileRealityState {
    pub phrase_idx: usize,
    pub status: TileStatus,
    pub blob_hash: Option<String>,
    pub fingerprint: String,
    pub backend_used: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneActor {
    pub actor_id: String,
    pub name: String,
    pub color: String,
    pub position: StagePosition,
    #[serde(default)]
    pub choreography: ChoreographyMode,
    /// Continuous Identity Orb coordinates inside the Voice Constellation (`0.0..=1.0`).
    pub timbre_x: f32,
    pub timbre_y: f32,
    pub star_weights: Vec<StarWeightDisplay>,
    pub harmony: HarmonyRole,
    pub expression: ExpressionParams,
    pub gain_db: f32,
    pub muted: bool,
    pub solo: bool,
    pub vibrato_depth: f32,
    pub protect: f32,
    pub formant_shift: f32,
    pub tiles: Vec<TileRealityState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GestureKeyframe {
    pub time_sec: f64,
    pub actor_id: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub tension: f32,
    pub breath: f32,
    pub body: f32,
    pub timbre_x: f32,
    pub timbre_y: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SceneArtifacts {
    pub ingest_blob: Option<String>,
    pub raw_vocal_blob: Option<String>,
    pub backing_blob: Option<String>,
    pub lead_dry_blob: Option<String>,
    pub harmony_bed_blob: Option<String>,
    pub hygiene: Option<HygieneReport>,
    pub original_peaks: Option<WaveformPeaks>,
    pub backing_peaks: Option<WaveformPeaks>,
    pub vocal_peaks: Option<WaveformPeaks>,
    pub master_loudness: Option<LoudnessReport>,
    pub master_true_peak_dbtp: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivingScene {
    pub scene_id: String,
    pub title: String,
    pub source_name: String,
    pub source_path: String,
    #[serde(default)]
    pub is_void_scene: bool,
    pub sample_rate: u32,
    pub duration_seconds: f64,
    pub f0_hop_samples: usize,
    pub scale: DetectedScale,
    pub venue: AcousticVenueParams,
    pub monitor_mode: SceneMonitorMode,
    pub master_target_lufs: f32,
    pub true_peak_ceiling_dbtp: f32,
    pub backing_gain_db: f32,
    pub harmony_bed_gain_db: f32,
    pub source_f0_hz: Vec<f32>,
    pub target_f0_hz: Vec<f32>,
    pub f0_confidence: Vec<f32>,
    pub tension_curve: Vec<f32>,
    pub breath_curve: Vec<f32>,
    #[serde(default)]
    pub vowel_curve: Vec<f32>,
    pub phrases: Vec<PhraseSegment>,
    pub stars: Vec<VoiceStarNode>,
    pub actors: Vec<SceneActor>,
    pub gestures: Vec<GestureKeyframe>,
    pub artifacts: SceneArtifacts,
    pub last_direction: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectionOutcome {
    pub summary: String,
    pub actions: Vec<String>,
    pub needs_recrystallize: bool,
    pub scene: LivingScene,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileUpdateEvent {
    pub scene_id: String,
    pub actor_id: String,
    pub phrase_idx: usize,
    pub status: TileStatus,
    pub blob_hash: Option<String>,
    pub backend_used: String,
    pub elapsed_ms: u64,
    pub crystallized_count: usize,
    pub total_tiles: usize,
}
