//! Pure-Rust, deterministic, studio-grade audio DSP engine for Veora.
//!
//! All internal processing runs at 48,000 Hz planar `f32` with `f64` filter accumulators.
//! Zero async, zero IPC, zero SQLite, and zero UI dependencies.

pub mod alignment;
pub mod buffer;
pub mod codec;
pub mod constellation;
pub mod dynamics;
pub mod eq;
pub mod expression;
pub mod fft_meter;
pub mod gate;
pub mod limiter;
pub mod live_pitch;
pub mod loudness;
pub mod mixer;
pub mod morph;
pub mod phrase;
pub mod pitch;
pub mod purity;
pub mod qc;
pub mod resampler;
pub mod reverb;
pub mod scene_mixer;
pub mod spatial;
pub mod stem_dsp;

pub use alignment::{
    align_sub_sample_gcc_phat, apply_fractional_shift, micro_align_vocal_phrases_in_place,
    AlignmentResult, DelayLine, PhraseAlignmentReport, PhraseTimingShift,
    PHRASE_MICRO_ALIGN_DEFAULT_MAX_SHIFT_MS, PHRASE_MICRO_ALIGN_HARD_CAP_MS,
};
pub use buffer::{AudioBuffer, HygieneReport};
pub use codec::{
    decode_audio_file, decode_audio_file_streaming_chunks, export_flac_24bit, export_wav,
    ExportBitDepth, StreamingAudioChunk, StreamingChunkConfig, StreamingChunkReport, WavBitDepth,
};
pub use constellation::{
    builtin_voice_archetypes, compute_constellation_weights, extract_voice_fingerprint,
    morph_vocal_constellation, ArchetypeStarSpec, VoiceFingerprint, CEPSTRAL_BINS,
};
pub use dynamics::{
    DeEsserParams, PocketDuckerParams, SidechainPocketDucker, SplitBandDeEsser, VocalCompressor,
    VocalCompressorParams,
};
pub use eq::{EqBandParams, EqBandType, ParametricEq4Band};
pub use expression::{ExpressionParams, GlottalExpressionProcessor};
pub use fft_meter::{SpectrumAnalyzer, StereoCorrelationMeter};
pub use gate::{GateParams, VocalHysteresisGate};
pub use limiter::{measure_true_peak_dbtp, TruePeakLimiter};
pub use live_pitch::LivePitchShifter;
pub use loudness::{measure_loudness, LoudnessReport, RealtimeLoudnessTracker};
pub use mixer::{
    apply_auto_vocal_rider_in_place, apply_vocal_deharsh_in_place, apply_vocal_expression_in_place,
    apply_vocal_formant_shift_in_place, apply_vocal_intonation_tuner_in_place,
    apply_vocal_intonation_tuner_with_guide_in_place,
    apply_vocal_intonation_tuner_with_mask_in_place,
    apply_vocal_space_fx_in_place, apply_vocal_warmth_exciter_in_place,
    compute_auto_vocal_match_gain_db, configure_mix_rack_expression, export_master_audio_file,
    generate_studio_harmony_stem, generate_studio_harmony_stem_with_scale,
    match_patch_loudness_and_true_peak,
    match_spectral_balance_in_place, normalize_master_lufs_true_peak,
    recommend_formant_shift_semitones, remix_vocal_with_backing_file, render_master_offline,
    DelaySyncMode, LoudnessPreset, MasterExportRequest, MasterExportResult, MasteringMixer,
    MasteringQcReport, MixRackParams, MonitorMode, SpectralBandDelta, SpectralMatchReport,
    StudioHarmonyMode, StudioHarmonyReport, StudioMixProfile, StudioMixProfileSpec,
    VocalBackingRemixRequest, VocalBackingRemixResult, VocalDeharshReport, VocalExpressionParams,
    VocalExpressionReport, VocalFormantReport, VocalIntonationReport, VocalRiderReport,
    VocalSpaceFxParams, VocalSpaceFxReport, VocalWarmthReport, SPECTRAL_MATCH_BANDS_HZ,
    SPECTRAL_MATCH_MAX_GAIN_DB,
};
pub use morph::{morph_vocal_acoustic, MorphParams};
pub use phrase::{
    detect_backing_key_and_tuning, detect_musical_scale, estimate_tempo_bpm,
    segment_vocal_phrases, BackingKeyAnalysis, DetectedScale, MusicalMode, PhraseSegment,
    TempoEstimate,
};
pub use pitch::{extract_f0_yin_fft, recommend_transpose_semitones, PitchTrack};
pub use purity::{
    curate_speaker_slices, estimate_effective_bandwidth_hz, summarize_spectral_ceiling_audit,
    CuratedSliceMeta, CurationConfig, CurationReport, RejectionBreakdown, SliceRejectReason,
    SpeakerClusterSummary, SpectralBandwidthGrade, SpectralCeilingAudit,
    MAX_DISCOVERED_SPEAKER_CLUSTERS, SPECTRAL_CEILING_LIMITED_HZ,
};
pub use qc::{
    apply_local_dsp_patch, apply_local_dsp_patch_in_place, inspect_vocal_quality,
    splice_patched_window, splice_patched_window_in_place, DefectCounts, DefectKind,
    SuggestedPatch, SurgicalPatchParams, VocalDefect, VocalQualityReport,
};
pub use resampler::{resample_buffer, PolyphaseSincResampler};
pub use reverb::{HadamardFdnReverb, ReverbParams};
pub use scene_mixer::{
    render_scene_offline, ActorLiveTelemetry, ActorRuntimeState, GesturePointRuntime, HarmonyRole,
    LivingSceneMixer, SceneMonitorMode, SceneRenderOutput, SceneRuntimeAudio, MAX_SCENE_ACTORS,
    TILE_CROSSFADE_FRAMES,
};
pub use spatial::{
    compute_image_source_rays, AcousticVenueParams, BinauralActorSpatializer, ChoreographyMode,
    EarlyReflectionRay, StagePosition, VenuePreset,
};
pub use stem_dsp::{dereverb_and_harmony_dsp, separate_stems_dsp, DeReverbResult, StemSeparationResult};

/// Canonical workstation sample rate (Hz).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;

/// Canonical F0 analysis hop size in samples at 48 kHz (10 ms / 100 Hz frame rate).
pub const F0_HOP_SAMPLES: usize = 480;

/// Small epsilon avoiding division by zero or `log10(0)`.
pub const EPSILON_F32: f32 = 1.0e-12;
pub const EPSILON_F64: f64 = 1.0e-20;

#[inline]
pub fn linear_to_db(lin: f32) -> f32 {
    if lin <= 1.0e-6 {
        -120.0
    } else {
        20.0 * lin.log10()
    }
}

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

#[inline]
pub fn linear_to_db_f64(lin: f64) -> f64 {
    if lin <= 1.0e-12 {
        -240.0
    } else {
        20.0 * lin.log10()
    }
}

#[inline]
pub fn db_to_linear_f64(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[derive(Debug, thiserror::Error)]
pub enum DspError {
    #[error("invalid audio dimensions: channels={channels}, frames={frames}")]
    InvalidDimensions { channels: usize, frames: usize },
    #[error("invalid sample rate: {0}")]
    InvalidSampleRate(u32),
    #[error("empty audio buffer")]
    EmptyBuffer,
    #[error("decode error: {0}")]
    Decode(String),
    #[error("encode error: {0}")]
    Encode(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
