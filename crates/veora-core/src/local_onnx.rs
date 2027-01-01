//! Pure-Rust Local ONNX Neural Inference Backend (`Mel-Band / BS-RoFormer` + `RMVPE` + `ContentVec` + `RVC v2`).
//!
//! Activated optionally via Cargo feature `local-onnx` (`ort 2.0` + `load-dynamic`), enabling
//! single-binary, zero-Python offline studio stem separation, RMVPE F0 extraction, and
//! ContentVec + RVC v2 ONNX vocal conversion using CUDA, CoreML, DirectML, or CPU Execution Providers.
//!
//! Never degrades silently:
//! - When compiled without `--features local-onnx`, `probe_local_onnx` reports `compiled_in: false`
//!   and all inference calls fail closed with an explicit actionable error.
//! - When compiled with `--features local-onnx`, missing `libonnxruntime` or missing `.onnx`
//!   checkpoints fail closed instead of pretending DSP output is neural inference.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use veora_dsp::AudioBuffer;

use crate::neural_bridge::{NeuralSeparateRequest, NeuralSeparateResponse};
use crate::CoreError;

const LOCAL_ONNX_CONFIG_FILENAME: &str = "local_onnx.json";

/// RMVPE canonical audio constants (16 kHz, 128 Slaney Mel bins, 10 ms hop, 360 pitch bins).
pub const RMVPE_SAMPLE_RATE: u32 = 16_000;
pub const RMVPE_N_FFT: usize = 1024;
pub const RMVPE_HOP_LENGTH: usize = 160;
pub const RMVPE_N_MELS: usize = 128;
pub const RMVPE_FMIN_HZ: f32 = 30.0;
pub const RMVPE_FMAX_HZ: f32 = 8000.0;
pub const RMVPE_N_CLASS: usize = 360;
pub const RMVPE_DEFAULT_THRESHOLD: f32 = 0.03;
pub const RMVPE_CENT_OFFSET: f32 = 1997.3794;
pub const RMVPE_CENT_STEP: f32 = 20.0;

/// ContentVec / RVC v2 ONNX canonical constants (16 kHz feature extraction, 10 ms / 100 Hz F0 grid, 256 Mel F0 bins).
pub const CONTENTVEC_SAMPLE_RATE: u32 = 16_000;
pub const RVC_MEL_F0_MIN_HZ: f32 = 50.0;
pub const RVC_MEL_F0_MAX_HZ: f32 = 1100.0;
pub const RVC_F0_COARSE_BINS: usize = 256;
pub const RVC_RND_CHANNELS: usize = 192;

fn default_rvc_sample_rate() -> u32 {
    48_000
}

fn default_rvc_chunk_secs() -> f32 {
    20.0
}

fn default_rvc_overlap_secs() -> f32 {
    2.0
}

fn default_rvc_index_rate() -> f32 {
    0.5
}

fn default_session_pool_max_mb() -> u64 {
    2048
}

fn default_prefer_fp16() -> bool {
    true
}

fn default_bwe_sample_rate() -> u32 {
    48_000
}

fn default_bwe_chunk_secs() -> f32 {
    10.0
}

fn default_bwe_overlap_secs() -> f32 {
    1.0
}

/// Canonical sample rate for Wav2Vec2 / HuBERT / MMS CTC forced alignment ONNX models (16 kHz mono).
pub const CTC_ALIGN_SAMPLE_RATE: u32 = 16_000;
/// Maximum CTC vocabulary file size accepted (4 MiB).
pub const MAX_CTC_VOCAB_BYTES: usize = 4 * 1024 * 1024;
/// Maximum packed 2-bit CTC Viterbi backpointer table size (64 MiB = 256M state-frame cells).
pub const MAX_CTC_BACKPTR_BYTES: usize = 64 * 1024 * 1024;

fn default_ctc_frame_stride_ms() -> f32 {
    20.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LocalOnnxExecutionProvider {
    /// Probe hardware EPs in platform priority order (CUDA / CoreML / DirectML -> CPU).
    #[default]
    Auto,
    Cpu,
    Cuda,
    CoreMl,
    DirectMl,
}

impl LocalOnnxExecutionProvider {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::CoreMl => "coreml",
            Self::DirectMl => "directml",
        }
    }
}

impl FromStr for LocalOnnxExecutionProvider {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "coreml" | "core_ml" => Ok(Self::CoreMl),
            "directml" | "direct_ml" | "dml" => Ok(Self::DirectMl),
            other => Err(CoreError::Other(format!(
                "unsupported execution provider '{other}' (expected auto|cpu|cuda|coreml|directml)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalOnnxConfig {
    /// Master switch for local ONNX Runtime inference in DAG / CLI.
    pub enabled: bool,
    /// Path to `libonnxruntime.so` / `onnxruntime.dll` / `libonnxruntime.dylib`
    /// (overridden by `ORT_DYLIB_PATH` environment variable when set).
    pub ort_dylib_path: Option<String>,
    /// Local Mel-Band RoFormer or BS-RoFormer `.onnx` vocal separation checkpoint.
    pub separator_model_path: Option<String>,
    /// Local RMVPE `.onnx` pitch estimation checkpoint.
    pub rmvpe_model_path: Option<String>,
    /// Local ContentVec / HuBERT 768-D `.onnx` speech feature extractor checkpoint.
    #[serde(default)]
    pub contentvec_model_path: Option<String>,
    /// Default local RVC v2 `.onnx` voice synthesizer checkpoint.
    #[serde(default)]
    pub rvc_model_path: Option<String>,
    /// Optional local RVC v2 feature index file (`.veora_index` or NumPy `.npy` 2D float32 matrix).
    #[serde(default)]
    pub rvc_index_path: Option<String>,
    /// Feature index retrieval blend weight (`0.0` = disabled, `0.5..=0.75` = typical RVC v2 timbre blend).
    #[serde(default = "default_rvc_index_rate")]
    pub rvc_index_rate: f32,
    /// Output sample rate of the local RVC v2 `.onnx` checkpoint (default: 48000 Hz).
    #[serde(default = "default_rvc_sample_rate")]
    pub rvc_sample_rate: u32,
    /// Default speaker ID (`ds` tensor) for multi-speaker RVC v2 ONNX checkpoints (default: 0).
    #[serde(default)]
    pub rvc_speaker_id: i64,
    /// Chunk window duration in seconds for sliding-window RVC v2 ONNX conversion (default: 20s).
    /// Prevents O(T^2) ContentVec attention & HiFi-GAN OOM on full 3–5 minute songs.
    #[serde(default = "default_rvc_chunk_secs")]
    pub rvc_chunk_secs: f32,
    /// Hann crossfade overlap duration in seconds between adjacent RVC v2 chunks (default: 2.0s).
    #[serde(default = "default_rvc_overlap_secs")]
    pub rvc_overlap_secs: f32,
    /// Preferred ONNX Runtime Execution Provider.
    pub execution_provider: LocalOnnxExecutionProvider,
    /// Target model sample rate for separator ONNX checkpoints (default: 44100 Hz).
    pub separator_sample_rate: u32,
    /// Fallback chunk length in samples when separator ONNX has dynamic time dim (default: 352800 = 8s @ 44.1 kHz).
    pub separator_chunk_samples: usize,
    /// Overlap-add factor for chunked separation (`>= 2`, default: 2 = 50% Hann overlap).
    pub separator_overlap: usize,
    /// Optional intra-op CPU threads (`0` = ONNX Runtime default).
    pub intra_threads: usize,
    /// Maximum resident memory budget (MiB) for the LRU `ort::Session` warm pool (`0` disables caching, default: 2048 MiB).
    #[serde(default = "default_session_pool_max_mb")]
    pub session_pool_max_mb: u64,
    /// Enable FP16/memory-pattern execution optimizations on GPU/NPU EPs when supported (default: true).
    #[serde(default = "default_prefer_fp16")]
    pub prefer_fp16: bool,
    /// Optional local Apollo / FlashSR `.onnx` neural bandwidth-extension checkpoint for restoring
    /// high-frequency air/harmonics (16–24 kHz) on lossy or narrowband vocal sources.
    #[serde(default)]
    pub bwe_model_path: Option<String>,
    /// Target working sample rate for the local BWE `.onnx` model (default: 48000 Hz).
    #[serde(default = "default_bwe_sample_rate")]
    pub bwe_sample_rate: u32,
    /// Sliding-window chunk duration in seconds for local ONNX BWE inference (default: 10.0s).
    #[serde(default = "default_bwe_chunk_secs")]
    pub bwe_chunk_secs: f32,
    /// Hann crossfade overlap duration in seconds between adjacent BWE chunks (default: 1.0s).
    #[serde(default = "default_bwe_overlap_secs")]
    pub bwe_overlap_secs: f32,
    /// Optional local Wav2Vec2 / HuBERT / MMS CTC `.onnx` checkpoint for millisecond lyric forced alignment.
    #[serde(default)]
    pub ctc_align_model_path: Option<String>,
    /// Vocabulary file (`vocab.json` or newline-delimited `vocab.txt`) paired with `ctc_align_model_path`.
    #[serde(default)]
    pub ctc_vocab_path: Option<String>,
    /// Nominal CTC frame stride in milliseconds (default: 20.0 ms for standard 320-sample @ 16 kHz Wav2Vec2/HuBERT).
    #[serde(default = "default_ctc_frame_stride_ms")]
    pub ctc_frame_stride_ms: f32,
}

impl Default for LocalOnnxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ort_dylib_path: None,
            separator_model_path: None,
            rmvpe_model_path: None,
            contentvec_model_path: None,
            rvc_model_path: None,
            rvc_index_path: None,
            rvc_index_rate: default_rvc_index_rate(),
            rvc_sample_rate: default_rvc_sample_rate(),
            rvc_speaker_id: 0,
            rvc_chunk_secs: default_rvc_chunk_secs(),
            rvc_overlap_secs: default_rvc_overlap_secs(),
            execution_provider: LocalOnnxExecutionProvider::Auto,
            separator_sample_rate: 44_100,
            separator_chunk_samples: 352_800,
            separator_overlap: 2,
            intra_threads: 0,
            session_pool_max_mb: default_session_pool_max_mb(),
            prefer_fp16: default_prefer_fp16(),
            bwe_model_path: None,
            bwe_sample_rate: default_bwe_sample_rate(),
            bwe_chunk_secs: default_bwe_chunk_secs(),
            bwe_overlap_secs: default_bwe_overlap_secs(),
            ctc_align_model_path: None,
            ctc_vocab_path: None,
            ctc_frame_stride_ms: default_ctc_frame_stride_ms(),
        }
    }
}

impl LocalOnnxConfig {
    pub fn config_path(data_dir: &Path) -> PathBuf {
        data_dir.join(LOCAL_ONNX_CONFIG_FILENAME)
    }

    pub fn load(data_dir: &Path) -> Result<Self, CoreError> {
        let path = Self::config_path(data_dir);
        let mut cfg = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            serde_json::from_str(&raw)?
        } else {
            Self::default()
        };
        if let Ok(env_dylib) = std::env::var("ORT_DYLIB_PATH") {
            let trimmed = env_dylib.trim();
            if !trimmed.is_empty() {
                cfg.ort_dylib_path = Some(trimmed.to_string());
            }
        }
        Ok(cfg)
    }

    pub fn save(&self, data_dir: &Path) -> Result<(), CoreError> {
        fs::create_dir_all(data_dir)?;
        let path = Self::config_path(data_dir);
        let tmp = data_dir.join(format!(".local_onnx.{}.tmp", Uuid::new_v4().simple()));
        let payload = serde_json::to_string_pretty(self)?;
        if let Err(err) = fs::write(&tmp, payload) {
            let _ = fs::remove_file(&tmp);
            return Err(CoreError::Io(err));
        }
        if let Err(err) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(CoreError::Io(err));
        }
        Ok(())
    }
}

/// Telemetry snapshot for the resident local ONNX LRU session pool.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OnnxSessionPoolStats {
    pub enabled: bool,
    pub resident_sessions: usize,
    pub resident_bytes: u64,
    pub max_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Cache key uniquely identifying an ONNX model file + modification state + runtime config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxSessionKey {
    pub canonical_path: PathBuf,
    pub mtime_nanos: u128,
    pub file_bytes: u64,
    pub execution_provider: LocalOnnxExecutionProvider,
    pub intra_threads: usize,
    pub prefer_fp16: bool,
}

impl OnnxSessionKey {
    pub fn from_file(model_path: &Path, cfg: &LocalOnnxConfig) -> Result<Self, CoreError> {
        let meta = fs::metadata(model_path).map_err(|e| {
            CoreError::ModelNotFound(format!(
                "ONNX checkpoint not readable ({}): {e}",
                model_path.display()
            ))
        })?;
        let canonical_path = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Ok(Self {
            canonical_path,
            mtime_nanos,
            file_bytes: meta.len(),
            execution_provider: cfg.execution_provider,
            intra_threads: cfg.intra_threads,
            prefer_fp16: cfg.prefer_fp16,
        })
    }
}

struct PoolEntry<T> {
    key: OnnxSessionKey,
    value: Arc<Mutex<T>>,
    estimated_bytes: u64,
    last_used_tick: u64,
}

/// Memory-bounded LRU pool for resident ONNX sessions (zero external dependencies).
pub struct OnnxSessionPool<T> {
    entries: Vec<PoolEntry<T>>,
    max_entries: usize,
    max_bytes: u64,
    resident_bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<T> OnnxSessionPool<T> {
    pub fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.clamp(1, 16),
            max_bytes,
            resident_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn set_max_bytes(&mut self, max_bytes: u64) {
        self.max_bytes = max_bytes;
        if max_bytes == 0 {
            self.clear();
        } else {
            self.evict_until_within(0, 0);
        }
    }

    pub fn lookup(&mut self, key: &OnnxSessionKey) -> Option<Arc<Mutex<T>>> {
        if self.max_bytes == 0 {
            return None;
        }
        if let Some(entry) = self.entries.iter_mut().find(|e| &e.key == key) {
            self.tick = self.tick.saturating_add(1);
            entry.last_used_tick = self.tick;
            self.hits = self.hits.saturating_add(1);
            return Some(Arc::clone(&entry.value));
        }
        None
    }

    pub fn insert(
        &mut self,
        key: OnnxSessionKey,
        value: Arc<Mutex<T>>,
        estimated_bytes: u64,
    ) {
        self.misses = self.misses.saturating_add(1);
        if self.max_bytes == 0 {
            return;
        }
        // Remove any existing entry for the same canonical path (e.g. replaced mtime/EP).
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key.canonical_path == key.canonical_path)
        {
            let old = self.entries.swap_remove(pos);
            self.resident_bytes = self.resident_bytes.saturating_sub(old.estimated_bytes);
        }
        if estimated_bytes > self.max_bytes {
            // Single model exceeds total pool budget: skip caching to honor strict memory cap.
            return;
        }
        self.evict_until_within(estimated_bytes, 1);
        self.tick = self.tick.saturating_add(1);
        self.resident_bytes = self.resident_bytes.saturating_add(estimated_bytes);
        self.entries.push(PoolEntry {
            key,
            value,
            estimated_bytes,
            last_used_tick: self.tick,
        });
    }

    fn evict_until_within(&mut self, incoming_bytes: u64, incoming_slots: usize) {
        while !self.entries.is_empty()
            && (self.resident_bytes.saturating_add(incoming_bytes) > self.max_bytes
                || self.entries.len().saturating_add(incoming_slots) > self.max_entries)
        {
            if let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_tick)
            {
                let evicted = self.entries.swap_remove(lru_idx);
                self.resident_bytes = self.resident_bytes.saturating_sub(evicted.estimated_bytes);
                self.evictions = self.evictions.saturating_add(1);
            } else {
                break;
            }
        }
    }

    pub fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        self.resident_bytes = 0;
        self.evictions = self.evictions.saturating_add(count as u64);
        count
    }

    pub fn stats(&self) -> OnnxSessionPoolStats {
        OnnxSessionPoolStats {
            enabled: self.max_bytes > 0,
            resident_sessions: self.entries.len(),
            resident_bytes: self.resident_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

/// Return live telemetry for the resident local ONNX LRU session pool.
pub fn local_onnx_session_pool_stats() -> OnnxSessionPoolStats {
    #[cfg(feature = "local-onnx")]
    {
        runtime::pool_stats()
    }
    #[cfg(not(feature = "local-onnx"))]
    {
        OnnxSessionPoolStats::default()
    }
}

/// Release all resident local ONNX sessions to immediately reclaim RAM/VRAM.
pub fn clear_local_onnx_session_pool() -> usize {
    #[cfg(feature = "local-onnx")]
    {
        runtime::clear_pool()
    }
    #[cfg(not(feature = "local-onnx"))]
    {
        0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalOnnxStatus {
    pub compiled_in: bool,
    pub enabled: bool,
    pub execution_provider: LocalOnnxExecutionProvider,
    pub ort_dylib_resolved: Option<String>,
    pub ort_dylib_exists: bool,
    pub separator_model_ready: bool,
    pub separator_model_path: Option<String>,
    pub rmvpe_model_ready: bool,
    pub rmvpe_model_path: Option<String>,
    #[serde(default)]
    pub contentvec_model_ready: bool,
    #[serde(default)]
    pub contentvec_model_path: Option<String>,
    #[serde(default)]
    pub rvc_model_ready: bool,
    #[serde(default)]
    pub rvc_model_path: Option<String>,
    #[serde(default)]
    pub rvc_index_ready: bool,
    #[serde(default)]
    pub rvc_index_path: Option<String>,
    #[serde(default = "default_rvc_index_rate")]
    pub rvc_index_rate: f32,
    #[serde(default = "default_session_pool_max_mb")]
    pub session_pool_max_mb: u64,
    #[serde(default = "default_prefer_fp16")]
    pub prefer_fp16: bool,
    #[serde(default)]
    pub bwe_model_ready: bool,
    #[serde(default)]
    pub bwe_model_path: Option<String>,
    #[serde(default = "default_bwe_sample_rate")]
    pub bwe_sample_rate: u32,
    #[serde(default)]
    pub ctc_align_model_ready: bool,
    #[serde(default)]
    pub ctc_align_model_path: Option<String>,
    #[serde(default)]
    pub ctc_vocab_ready: bool,
    #[serde(default)]
    pub ctc_vocab_path: Option<String>,
    #[serde(default)]
    pub session_pool: OnnxSessionPoolStats,
    pub warnings: Vec<String>,
}

impl LocalOnnxStatus {
    pub fn can_run_separator(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.separator_model_ready
    }

    pub fn can_run_rmvpe(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.rmvpe_model_ready
    }

    pub fn can_run_contentvec(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.contentvec_model_ready
    }

    pub fn can_run_rvc(&self) -> bool {
        self.can_run_contentvec() && self.rvc_model_ready
    }

    pub fn can_run_bwe(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.bwe_model_ready
    }

    pub fn can_run_ctc_align(&self) -> bool {
        self.compiled_in
            && self.enabled
            && self.ort_dylib_exists
            && self.ctc_align_model_ready
            && self.ctc_vocab_ready
    }

    pub fn can_run_rvc_with_override(&self, override_model_path: Option<&str>) -> bool {
        if !self.can_run_contentvec() {
            return false;
        }
        if let Some(p) = override_model_path {
            let trimmed = p.trim();
            if !trimmed.is_empty()
                && trimmed.to_ascii_lowercase().ends_with(".onnx")
                && non_empty_file_exists(Path::new(trimmed))
            {
                return true;
            }
        }
        self.rvc_model_ready
    }
}

#[derive(Debug, Clone)]
pub struct LocalOnnxRvcRequest<'a> {
    /// Optional per-request RVC v2 `.onnx` checkpoint overriding `LocalOnnxConfig::rvc_model_path`.
    pub rvc_model_path: Option<&'a Path>,
    /// Optional per-request RVC feature index (`.veora_index` or `.npy`) overriding `LocalOnnxConfig::rvc_index_path`.
    pub rvc_index_path: Option<&'a Path>,
    /// Optional per-request feature index blend rate (`0.0..=1.0`) overriding `LocalOnnxConfig::rvc_index_rate`.
    pub index_rate: Option<f32>,
    /// Pitch transposition in semitones applied before RVC synthesis.
    pub semitone_shift: f32,
    /// Optional speaker ID overriding `LocalOnnxConfig::rvc_speaker_id`.
    pub speaker_id: Option<i64>,
    /// Optional pre-extracted 10 ms F0 contour (Hz) to reuse instead of re-running RMVPE.
    pub f0_override_10ms: Option<&'a [f32]>,
}

impl Default for LocalOnnxRvcRequest<'_> {
    fn default() -> Self {
        Self {
            rvc_model_path: None,
            rvc_index_path: None,
            index_rate: None,
            semitone_shift: 0.0,
            speaker_id: None,
            f0_override_10ms: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalOnnxRvcResult {
    pub audio: AudioBuffer,
    pub elapsed_ms: u64,
    pub backend: String,
    pub contentvec_frames: usize,
    pub rvc_frames: usize,
}

/// Output from local ONNX neural bandwidth extension (Apollo / FlashSR ONNX).
#[derive(Debug, Clone)]
pub struct LocalOnnxBweResult {
    pub audio: AudioBuffer,
    pub elapsed_ms: u64,
    pub backend: String,
    pub chunks_processed: usize,
    pub input_cutoff_hz: f32,
    pub output_cutoff_hz: f32,
}

// ============================================================================
// Pure-Rust CTC Forced Alignment & Unvoiced Consonant Protection Mask
// ============================================================================

/// Single aligned character/phoneme/word token emitted by monotonic CTC Viterbi decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedTokenSpan {
    pub line_index: usize,
    pub token: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub confidence: f32,
    pub is_unvoiced_consonant: bool,
}

/// Protected unvoiced consonant time span (sibilants/plosives/fricatives) derived from CTC
/// forced alignment for pitch-tuner & surgical-patch articulation preservation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsonantProtectionSpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub token: String,
    pub confidence: f32,
}

/// Complete output from Local ONNX CTC Forced Alignment (`Wav2Vec2` / `HuBERT` / `MMS`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalOnnxCtcAlignResult {
    pub parsed_lyrics: crate::lyrics::ParsedLyrics,
    pub lrc_text: String,
    pub srt_text: String,
    #[serde(default)]
    pub ass_text: String,
    pub aligned_tokens: Vec<AlignedTokenSpan>,
    pub consonant_mask: Vec<ConsonantProtectionSpan>,
    pub avg_confidence: f32,
    pub frames_processed: usize,
    pub elapsed_ms: u64,
    pub backend: String,
}

/// Pure-Rust CTC vocabulary table loaded from HuggingFace `vocab.json` or newline `vocab.txt`.
#[derive(Debug, Clone)]
pub struct CtcVocabulary {
    pub blank_id: usize,
    pub word_delim_id: Option<usize>,
    pub vocab_size: usize,
    token_to_id: HashMap<String, usize>,
    id_to_token: Vec<String>,
}

/// Returns `true` for voiceless plosives, fricatives, and affricates across English/Latin,
/// Pinyin/Romaji initials, and IPA symbols so pitch correction never smears crisp articulation.
pub fn is_unvoiced_consonant_token(token: &str) -> bool {
    let norm = token.trim().to_lowercase();
    matches!(
        norm.as_str(),
        "p" | "t"
            | "k"
            | "f"
            | "s"
            | "h"
            | "c"
            | "q"
            | "x"
            | "sh"
            | "ch"
            | "th"
            | "ph"
            | "ts"
            | "ʃ"
            | "θ"
            | "tʃ"
            | "ɸ"
            | "ɕ"
            | "ʂ"
            | "tɕ"
            | "tʂ"
            | "ʔ"
    )
}

impl CtcVocabulary {
    /// Parse a HuggingFace `vocab.json` (`{"<pad>": 0, "a": 7, "|": 4, ...}`) or plain
    /// newline-delimited `vocab.txt` (1 token per line, 0-indexed).
    pub fn parse_str(raw: &str) -> Result<Self, CoreError> {
        let trimmed = raw.strip_prefix('\u{FEFF}').unwrap_or(raw).trim();
        if trimmed.is_empty() {
            return Err(CoreError::Other("CTC vocabulary file is empty".to_string()));
        }
        let mut pairs: Vec<(String, usize)> = Vec::new();
        if trimmed.starts_with('{') {
            let map: HashMap<String, usize> = serde_json::from_str(trimmed)
                .map_err(|e| CoreError::Other(format!("invalid CTC vocab.json: {e}")))?;
            for (tok, id) in map {
                pairs.push((tok, id));
            }
        } else {
            for (id, line) in trimmed.lines().enumerate() {
                let tok = line.trim_end_matches('\r').to_string();
                pairs.push((tok, id));
            }
        }
        if pairs.is_empty() {
            return Err(CoreError::Other(
                "CTC vocabulary contains zero tokens".to_string(),
            ));
        }
        let max_id = pairs.iter().map(|(_, id)| *id).max().unwrap_or(0);
        if max_id >= 65_536 {
            return Err(CoreError::Other(format!(
                "CTC vocabulary max token id {max_id} exceeds 65535 safety cap"
            )));
        }
        let vocab_size = max_id + 1;
        let mut id_to_token = vec![String::new(); vocab_size];
        let mut token_to_id = HashMap::with_capacity(pairs.len() * 2);
        let mut blank_id: Option<usize> = None;
        let mut word_delim_id: Option<usize> = None;

        for (tok, id) in pairs {
            id_to_token[id] = tok.clone();
            let lower = tok.to_lowercase();
            if blank_id.is_none()
                && matches!(
                    lower.as_str(),
                    "<pad>" | "<blank>" | "[pad]" | "[blank]" | "<eps>" | "-"
                )
            {
                blank_id = Some(id);
            }
            if word_delim_id.is_none() && matches!(tok.as_str(), "|" | " " | "▁") {
                word_delim_id = Some(id);
            }
            token_to_id.entry(tok).or_insert(id);
            token_to_id.entry(lower).or_insert(id);
        }

        Ok(Self {
            blank_id: blank_id.unwrap_or(0),
            word_delim_id,
            vocab_size,
            token_to_id,
            id_to_token,
        })
    }

    /// Load a CTC vocabulary file from disk with a TOCTOU-free 4 MiB read cap.
    pub fn load_file(path: &Path) -> Result<Self, CoreError> {
        let file = fs::File::open(path)?;
        let mut buf = Vec::new();
        file.take((MAX_CTC_VOCAB_BYTES + 1) as u64)
            .read_to_end(&mut buf)?;
        if buf.len() > MAX_CTC_VOCAB_BYTES {
            return Err(CoreError::Other(format!(
                "CTC vocabulary '{}' exceeds {} byte cap",
                path.display(),
                MAX_CTC_VOCAB_BYTES
            )));
        }
        let raw = String::from_utf8(buf)
            .map_err(|e| CoreError::Other(format!("CTC vocabulary is not valid UTF-8: {e}")))?;
        Self::parse_str(&raw)
    }

    pub fn lookup(&self, tok: &str) -> Option<usize> {
        self.token_to_id
            .get(tok)
            .copied()
            .or_else(|| self.token_to_id.get(&tok.to_lowercase()).copied())
    }

    pub fn token_str(&self, id: usize) -> &str {
        self.id_to_token.get(id).map(String::as_str).unwrap_or("")
    }
}

/// Pure-Rust monotonic Viterbi CTC forced alignment over `[num_frames, vocab_size]` logits.
///
/// Aligns plain-text multi-line lyrics (preserving optional `[A]`/`[B]`/`[合]` speaker tags)
/// into millisecond-accurate `ParsedLyrics`, LRC/SRT exports, per-token spans, and a merged
/// unvoiced-consonant protection mask for Mode 1/3 pitch tuning and surgical repair.
pub fn ctc_viterbi_forced_align(
    logits: &[f32],
    num_frames: usize,
    vocab_size: usize,
    frame_stride_ms: f32,
    plain_lyrics: &str,
    vocab: &CtcVocabulary,
) -> Result<LocalOnnxCtcAlignResult, CoreError> {
    if num_frames == 0 || vocab_size == 0 {
        return Err(CoreError::Other(
            "CTC forced alignment requires non-empty logits (num_frames > 0, vocab_size > 0)"
                .to_string(),
        ));
    }
    let expected_len = num_frames.saturating_mul(vocab_size);
    if logits.len() < expected_len {
        return Err(CoreError::Other(format!(
            "CTC logits buffer too short: got {}, expected {} ({}x{})",
            logits.len(),
            expected_len,
            num_frames,
            vocab_size
        )));
    }
    if vocab.blank_id >= vocab_size {
        return Err(CoreError::Other(format!(
            "CTC blank_id {} out of range for model vocab_size {}",
            vocab.blank_id, vocab_size
        )));
    }
    let stride_sec = if frame_stride_ms.is_finite() {
        (frame_stride_ms.clamp(5.0, 100.0) as f64) / 1000.0
    } else {
        0.020
    };

    // 1. Parse non-empty lyric lines and tokenize against the CTC vocabulary.
    struct TargetToken {
        line_index: usize,
        token_id: usize,
        display: String,
        is_delim: bool,
    }
    let mut clean_lines: Vec<(Option<crate::lyrics::LyricSpeakerTag>, String)> = Vec::new();
    let mut targets: Vec<TargetToken> = Vec::new();

    for raw_line in plain_lyrics
        .strip_prefix('\u{FEFF}')
        .unwrap_or(plain_lyrics)
        .lines()
    {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (speaker_tag, body) = crate::lyrics::extract_speaker_tag(trimmed);
        if body.is_empty() {
            continue;
        }
        let line_idx = clean_lines.len();
        let start_tok_count = targets.len();
        let mut emitted_word_in_line = false;
        let words: Vec<&str> = body.split_whitespace().collect();
        for word in words {
            let word_start_idx = targets.len();
            let mut word_tokens: Vec<(usize, String)> = Vec::new();
            // Prefer exact multi-char / phoneme token match when present in vocab; otherwise
            // tokenize character-by-character (standard Wav2Vec2 / HuBERT / MMS CTC).
            if let Some(id) = vocab.lookup(word) {
                if id < vocab_size && id != vocab.blank_id {
                    word_tokens.push((id, word.to_string()));
                }
            }
            if word_tokens.is_empty() {
                let mut ch_buf = [0u8; 4];
                for ch in word.chars() {
                    if ch.is_control() || ch.is_ascii_punctuation() {
                        continue;
                    }
                    let s = ch.encode_utf8(&mut ch_buf);
                    if let Some(id) = vocab.lookup(s) {
                        if id < vocab_size && id != vocab.blank_id {
                            word_tokens.push((id, s.to_string()));
                        }
                    }
                }
            }
            if word_tokens.is_empty() {
                continue;
            }
            if emitted_word_in_line {
                if let Some(delim_id) = vocab.word_delim_id {
                    if delim_id < vocab_size && delim_id != vocab.blank_id {
                        targets.push(TargetToken {
                            line_index: line_idx,
                            token_id: delim_id,
                            display: "|".to_string(),
                            is_delim: true,
                        });
                    }
                }
            }
            for (id, disp) in word_tokens {
                targets.push(TargetToken {
                    line_index: line_idx,
                    token_id: id,
                    display: disp,
                    is_delim: false,
                });
            }
            if targets.len() > word_start_idx {
                emitted_word_in_line = true;
            }
        }
        if targets.len() > start_tok_count {
            clean_lines.push((speaker_tag, body));
        }
    }

    if targets.is_empty() {
        return Err(CoreError::Other(
            "No characters/tokens in plain_lyrics matched the configured CTC vocabulary"
                .to_string(),
        ));
    }

    // Minimum frames required for a valid CTC path = L + count(consecutive duplicate token_ids).
    let mut min_frames = targets.len();
    for w in targets.windows(2) {
        if w[0].token_id == w[1].token_id {
            min_frames += 1;
        }
    }
    if num_frames < min_frames {
        return Err(CoreError::Other(format!(
            "Audio too short for CTC forced alignment: {num_frames} frames < minimum {min_frames} required for {} lyric tokens",
            targets.len()
        )));
    }

    // 2. Build expanded CTC state lattice: [blank, t_0, blank, t_1, ..., t_{L-1}, blank].
    let num_states = 2 * targets.len() + 1;
    let mut states = vec![vocab.blank_id; num_states];
    for (k, tok) in targets.iter().enumerate() {
        states[2 * k + 1] = tok.token_id;
    }

    // 3. Monotonic Viterbi DP with O(V) streaming log-softmax and packed 2-bit backpointers
    // (4x smaller than u8/cell, bounded by MAX_CTC_BACKPTR_BYTES to prevent OOM on huge inputs).
    let total_cells = num_frames.checked_mul(num_states).ok_or_else(|| {
        CoreError::Other("CTC forced alignment lattice dimensions overflowed usize".to_string())
    })?;
    let packed_bytes = total_cells.div_ceil(4);
    if packed_bytes > MAX_CTC_BACKPTR_BYTES {
        return Err(CoreError::Other(format!(
            "CTC forced alignment lattice ({num_frames} frames x {num_states} states = {packed_bytes} bytes packed) exceeds {} byte safety cap",
            MAX_CTC_BACKPTR_BYTES
        )));
    }
    let neg_inf = f32::NEG_INFINITY;
    let mut dp_prev = vec![neg_inf; num_states];
    let mut dp_curr = vec![neg_inf; num_states];
    let mut log_probs = vec![0.0_f32; vocab_size];
    let mut backptr = vec![0u8; packed_bytes];

    let compute_log_softmax = |row: &[f32], out: &mut [f32]| {
        let mut max_v = f32::NEG_INFINITY;
        for &v in row {
            let clean = if v.is_finite() { v } else { 0.0 };
            if clean > max_v {
                max_v = clean;
            }
        }
        if !max_v.is_finite() {
            max_v = 0.0;
        }
        let mut sum_exp = 0.0_f64;
        for &v in row {
            let clean = if v.is_finite() { v } else { 0.0 };
            sum_exp += ((clean - max_v) as f64).exp();
        }
        let log_z = max_v + (sum_exp.max(1e-30).ln() as f32);
        for (dst, &v) in out.iter_mut().zip(row.iter()) {
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst = clean - log_z;
        }
    };

    compute_log_softmax(&logits[0..vocab_size], &mut log_probs);
    dp_prev[0] = log_probs[states[0]];
    if num_states > 1 {
        dp_prev[1] = log_probs[states[1]];
    }

    // Keep per-frame chosen log-prob after backtracking by storing only state path; we'll recompute
    // exact confidence from the aligned frames in a single pass.
    for t in 1..num_frames {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        compute_log_softmax(row, &mut log_probs);
        dp_curr.fill(neg_inf);
        let row_base = t * num_states;

        for s in 0..num_states {
            let mut best = dp_prev[s];
            let mut best_delta = 0u8;

            if s >= 1 && dp_prev[s - 1] > best {
                best = dp_prev[s - 1];
                best_delta = 1;
            }
            if s >= 2
                && states[s] != vocab.blank_id
                && states[s] != states[s - 2]
                && dp_prev[s - 2] > best
            {
                best = dp_prev[s - 2];
                best_delta = 2;
            }
            if best.is_finite() {
                dp_curr[s] = best + log_probs[states[s]];
                let cell = row_base + s;
                backptr[cell >> 2] |= (best_delta & 0x03) << ((cell & 0x03) << 1);
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    // 4. Backtrack optimal monotonic state path.
    let end_s = if num_states >= 2 && dp_prev[num_states - 2] > dp_prev[num_states - 1] {
        num_states - 2
    } else {
        num_states - 1
    };
    if !dp_prev[end_s].is_finite() {
        return Err(CoreError::Other(
            "CTC Viterbi forced alignment found no finite path".to_string(),
        ));
    }

    let mut path = vec![0usize; num_frames];
    let mut cur = end_s;
    for t in (0..num_frames).rev() {
        path[t] = cur;
        if t > 0 {
            let cell = t * num_states + cur;
            let delta = ((backptr[cell >> 2] >> ((cell & 0x03) << 1)) & 0x03) as usize;
            cur = cur.saturating_sub(delta);
        }
    }
    drop(backptr);

    // 5. Extract per-token millisecond spans & unvoiced consonant protection spans,
    // computing log-softmax only on non-blank aligned frames (skips ~50-70% blank frames).
    let mut tok_start: Vec<Option<usize>> = vec![None; targets.len()];
    let mut tok_end: Vec<usize> = vec![0; targets.len()];
    let mut tok_lp_sum: Vec<f64> = vec![0.0; targets.len()];
    let mut tok_lp_cnt: Vec<usize> = vec![0; targets.len()];

    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let k = s / 2;
            let row = &logits[t * vocab_size..(t + 1) * vocab_size];
            compute_log_softmax(row, &mut log_probs);
            if tok_start[k].is_none() {
                tok_start[k] = Some(t);
            }
            tok_end[k] = t + 1;
            tok_lp_sum[k] += log_probs[states[s]] as f64;
            tok_lp_cnt[k] += 1;
        }
    }

    let round_ms = |v: f64| -> f64 { (v.max(0.0) * 1000.0).round() / 1000.0 };
    let mut aligned_tokens: Vec<AlignedTokenSpan> = Vec::with_capacity(targets.len());
    let mut line_start: Vec<Option<f64>> = vec![None; clean_lines.len()];
    let mut line_end: Vec<f64> = vec![0.0; clean_lines.len()];
    let mut raw_consonants: Vec<ConsonantProtectionSpan> = Vec::new();
    let mut conf_sum = 0.0_f64;
    let mut conf_cnt = 0usize;

    for (k, tok) in targets.iter().enumerate() {
        if tok.is_delim {
            continue;
        }
        let Some(sf) = tok_start[k] else {
            continue;
        };
        let ef = tok_end[k].max(sf + 1);
        let start_sec = round_ms(sf as f64 * stride_sec);
        let end_sec = round_ms(ef as f64 * stride_sec);
        let mean_lp = if tok_lp_cnt[k] > 0 {
            tok_lp_sum[k] / tok_lp_cnt[k] as f64
        } else {
            -10.0
        };
        let confidence = (mean_lp.exp() as f32).clamp(0.0, 1.0);
        conf_sum += confidence as f64;
        conf_cnt += 1;

        let is_unvoiced = is_unvoiced_consonant_token(&tok.display);
        if is_unvoiced {
            raw_consonants.push(ConsonantProtectionSpan {
                start_sec: round_ms((start_sec - 0.010).max(0.0)),
                end_sec: round_ms(end_sec + 0.010),
                token: tok.display.clone(),
                confidence,
            });
        }

        let li = tok.line_index;
        if line_start[li].is_none() {
            line_start[li] = Some(start_sec);
        }
        if end_sec > line_end[li] {
            line_end[li] = end_sec;
        }

        aligned_tokens.push(AlignedTokenSpan {
            line_index: li,
            token: tok.display.clone(),
            start_sec,
            end_sec,
            confidence,
            is_unvoiced_consonant: is_unvoiced,
        });
    }

    // Merge overlapping padded consonant protection spans.
    let mut consonant_mask: Vec<ConsonantProtectionSpan> = Vec::with_capacity(raw_consonants.len());
    for span in raw_consonants {
        if let Some(last) = consonant_mask.last_mut() {
            if span.start_sec <= last.end_sec + 0.005 {
                last.end_sec = last.end_sec.max(span.end_sec);
                last.confidence = last.confidence.max(span.confidence);
                if !last.token.ends_with(&span.token) && last.token.len() < 12 {
                    last.token.push_str(&span.token);
                }
                continue;
            }
        }
        consonant_mask.push(span);
    }

    // Assemble ParsedLyrics + LRC + SRT.
    let total_dur = round_ms(num_frames as f64 * stride_sec);
    let mut lyric_lines: Vec<crate::lyrics::LyricLine> = Vec::with_capacity(clean_lines.len());
    let mut has_speaker_tags = false;
    for (li, (speaker_tag, text)) in clean_lines.into_iter().enumerate() {
        let Some(s_sec) = line_start[li] else {
            continue;
        };
        if speaker_tag.is_some() {
            has_speaker_tags = true;
        }
        let e_sec = line_end[li].max(round_ms(s_sec + stride_sec));
        lyric_lines.push(crate::lyrics::LyricLine {
            index: lyric_lines.len(),
            start_sec: s_sec,
            end_sec: e_sec,
            text,
            speaker_tag,
        });
    }

    let parsed_lyrics = crate::lyrics::ParsedLyrics {
        format: crate::lyrics::LyricFormat::Lrc,
        offset_ms: 0,
        duration_sec: total_dur,
        has_speaker_tags,
        lines: lyric_lines,
    };
    let lrc_text = crate::lyrics::format_parsed_lyrics_as_lrc(&parsed_lyrics);
    let srt_text = crate::lyrics::format_parsed_lyrics_as_srt(&parsed_lyrics);
    let karaoke_spans: Vec<crate::lyrics::KaraokeWordSpan> = {
        let mut spans: Vec<crate::lyrics::KaraokeWordSpan> = Vec::with_capacity(aligned_tokens.len());
        for tok in &aligned_tokens {
            if tok.token == "|" || tok.token == " " {
                if let Some(last) = spans.last_mut() {
                    if !last.text.ends_with(' ') {
                        last.text.push(' ');
                    }
                }
            } else {
                spans.push(crate::lyrics::KaraokeWordSpan {
                    text: tok.token.clone(),
                    start_sec: tok.start_sec,
                    end_sec: tok.end_sec,
                });
            }
        }
        spans
    };
    let ass_text = crate::lyrics::format_parsed_lyrics_as_ass(
        &parsed_lyrics,
        Some(&karaoke_spans),
        &crate::lyrics::AssKaraokeStyleOptions::default(),
    );
    let avg_confidence = if conf_cnt > 0 {
        (conf_sum / conf_cnt as f64) as f32
    } else {
        0.0
    };

    Ok(LocalOnnxCtcAlignResult {
        parsed_lyrics,
        lrc_text,
        srt_text,
        ass_text,
        aligned_tokens,
        consonant_mask,
        avg_confidence,
        frames_processed: num_frames,
        elapsed_ms: 0,
        backend: "pure-rust:ctc-viterbi".to_string(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalOnnxF0Result {
    pub f0_hz: Vec<f32>,
    pub confidence: Vec<f32>,
    pub sample_rate: u32,
    pub hop_samples: usize,
    pub elapsed_ms: u64,
    pub backend: String,
}

fn non_empty_file_exists(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn candidate_system_ort_dylibs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "linux")]
    {
        for p in [
            "/usr/lib64/libonnxruntime.so",
            "/usr/lib/libonnxruntime.so",
            "/usr/local/lib/libonnxruntime.so",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
            "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
        ] {
            out.push(PathBuf::from(p));
        }
    }
    #[cfg(target_os = "macos")]
    {
        for p in [
            "/opt/homebrew/lib/libonnxruntime.dylib",
            "/usr/local/lib/libonnxruntime.dylib",
        ] {
            out.push(PathBuf::from(p));
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                out.push(dir.join("onnxruntime.dll"));
            }
        }
        out.push(PathBuf::from("onnxruntime.dll"));
    }
    out
}

pub fn resolve_ort_dylib_path(cfg: &LocalOnnxConfig) -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Some(ref p) = cfg.ort_dylib_path {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    candidate_system_ort_dylibs()
        .into_iter()
        .find(|p| non_empty_file_exists(p))
}

/// Probe local ONNX Runtime & `.onnx` checkpoint readiness without silently faking availability.
pub fn probe_local_onnx(cfg: &LocalOnnxConfig) -> LocalOnnxStatus {
    let compiled_in = cfg!(feature = "local-onnx");
    let mut warnings = Vec::new();

    let resolved_dylib = resolve_ort_dylib_path(cfg);
    let ort_dylib_exists = resolved_dylib
        .as_deref()
        .map(non_empty_file_exists)
        .unwrap_or(false);

    let sep_ready = cfg
        .separator_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let rmvpe_ready = cfg
        .rmvpe_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let contentvec_ready = cfg
        .contentvec_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let rvc_ready = cfg
        .rvc_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let rvc_index_ready = cfg
        .rvc_index_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let bwe_ready = cfg
        .bwe_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let ctc_align_ready = cfg
        .ctc_align_model_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let ctc_vocab_ready = cfg
        .ctc_vocab_path
        .as_deref()
        .map(Path::new)
        .map(non_empty_file_exists)
        .unwrap_or(false);
    let rvc_index_rate = if cfg.rvc_index_rate.is_finite() {
        cfg.rvc_index_rate.clamp(0.0, 1.0)
    } else {
        default_rvc_index_rate()
    };

    if !compiled_in {
        warnings.push(
            "Local ONNX backend is not compiled into this binary (rebuild with `--features local-onnx`)."
                .to_string(),
        );
    }
    if !cfg.enabled {
        warnings.push(
            "Local ONNX backend is disabled in local_onnx.json (enable via `veora onnx configure --enable`)."
                .to_string(),
        );
    }
    if !ort_dylib_exists {
        warnings.push(
            "ONNX Runtime shared library not found; set `ORT_DYLIB_PATH` or `--dylib <path>`."
                .to_string(),
        );
    }
    if cfg.separator_model_path.is_some() && !sep_ready {
        warnings.push("Configured separator `.onnx` checkpoint does not exist or is empty.".to_string());
    }
    if cfg.rmvpe_model_path.is_some() && !rmvpe_ready {
        warnings.push("Configured RMVPE `.onnx` checkpoint does not exist or is empty.".to_string());
    }
    if cfg.contentvec_model_path.is_some() && !contentvec_ready {
        warnings.push(
            "Configured ContentVec/HuBERT `.onnx` checkpoint does not exist or is empty.".to_string(),
        );
    }
    if cfg.rvc_model_path.is_some() && !rvc_ready {
        warnings.push("Configured RVC v2 `.onnx` checkpoint does not exist or is empty.".to_string());
    }
    if cfg.rvc_index_path.is_some() && !rvc_index_ready {
        warnings.push(
            "Configured RVC v2 feature index (`.veora_index` / `.npy`) does not exist or is empty."
                .to_string(),
        );
    }
    if cfg.bwe_model_path.is_some() && !bwe_ready {
        warnings.push(
            "Configured bandwidth-extension (Apollo / FlashSR) `.onnx` checkpoint does not exist or is empty."
                .to_string(),
        );
    }
    if cfg.ctc_align_model_path.is_some() && !ctc_align_ready {
        warnings.push(
            "Configured CTC forced-alignment (Wav2Vec2 / HuBERT) `.onnx` checkpoint does not exist or is empty."
                .to_string(),
        );
    }
    if cfg.ctc_vocab_path.is_some() && !ctc_vocab_ready {
        warnings.push(
            "Configured CTC vocabulary (`vocab.json` / `vocab.txt`) does not exist or is empty."
                .to_string(),
        );
    }
    if ctc_align_ready && !ctc_vocab_ready {
        warnings.push(
            "CTC alignment `.onnx` model is set, but `ctc_vocab_path` is missing; configure `--ctc-vocab <vocab.json>`."
                .to_string(),
        );
    }

    let session_pool_max_mb = cfg.session_pool_max_mb.min(16_384);
    let mut session_pool = local_onnx_session_pool_stats();
    if session_pool.max_bytes == 0 && session_pool_max_mb > 0 {
        session_pool.max_bytes = session_pool_max_mb * 1024 * 1024;
        session_pool.enabled = compiled_in && cfg.enabled;
    }

    LocalOnnxStatus {
        compiled_in,
        enabled: cfg.enabled,
        execution_provider: cfg.execution_provider,
        ort_dylib_resolved: resolved_dylib.map(|p| p.to_string_lossy().to_string()),
        ort_dylib_exists,
        separator_model_ready: sep_ready,
        separator_model_path: cfg.separator_model_path.clone(),
        rmvpe_model_ready: rmvpe_ready,
        rmvpe_model_path: cfg.rmvpe_model_path.clone(),
        contentvec_model_ready: contentvec_ready,
        contentvec_model_path: cfg.contentvec_model_path.clone(),
        rvc_model_ready: rvc_ready,
        rvc_model_path: cfg.rvc_model_path.clone(),
        rvc_index_ready,
        rvc_index_path: cfg.rvc_index_path.clone(),
        rvc_index_rate,
        session_pool_max_mb,
        prefer_fp16: cfg.prefer_fp16,
        bwe_model_ready: bwe_ready,
        bwe_model_path: cfg.bwe_model_path.clone(),
        bwe_sample_rate: cfg.bwe_sample_rate.clamp(16_000, 96_000),
        ctc_align_model_ready: ctc_align_ready,
        ctc_align_model_path: cfg.ctc_align_model_path.clone(),
        ctc_vocab_ready,
        ctc_vocab_path: cfg.ctc_vocab_path.clone(),
        session_pool,
        warnings,
    }
}

// ============================================================================
// Pure-Rust RVC v2 Feature Index Retrieval & k-NN Blending (Zero FAISS/Python)
// ============================================================================

const VEORA_INDEX_MAGIC: &[u8; 4] = b"VRI1";
const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const MAX_RVC_INDEX_BYTES: u64 = 256 * 1024 * 1024;
const RVC_INDEX_DEFAULT_K: usize = 8;

/// Pure-Rust contiguous float32 feature bank for RVC v2 ContentVec k-NN timbre retrieval.
///
/// Supports:
/// - `.veora_index` (`VRI1` + `u32 num_vectors` + `u32 dim` + LE `f32` matrix)
/// - NumPy `.npy` v1.0 / v2.0 2-D C-contiguous `float32` (`<f4`) matrices exported from any
///   FAISS `.index` via `np.save("singer.npy", faiss.read_index("added.index").reconstruct_n(0, n))`.
#[derive(Debug, Clone)]
pub struct RvcFeatureIndex {
    dim: usize,
    num_vectors: usize,
    vectors: Vec<f32>,
    sq_norms: Vec<f32>,
}

impl RvcFeatureIndex {
    pub fn from_vectors(mut vectors: Vec<f32>, dim: usize) -> Result<Self, CoreError> {
        if dim == 0 || dim > 4096 {
            return Err(CoreError::Other(format!(
                "invalid RVC feature index dimension: {dim} (expected 1..=4096)"
            )));
        }
        if vectors.is_empty() || !vectors.len().is_multiple_of(dim) {
            return Err(CoreError::Other(format!(
                "RVC feature index length {} is not a positive multiple of dim {dim}",
                vectors.len()
            )));
        }
        let num_vectors = vectors.len() / dim;
        for v in &mut vectors {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        let mut sq_norms = Vec::with_capacity(num_vectors);
        for row in vectors.chunks_exact(dim) {
            let mut sum = 0.0_f32;
            for &x in row {
                sum += x * x;
            }
            sq_norms.push(sum);
        }
        Ok(Self {
            dim,
            num_vectors,
            vectors,
            sq_norms,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    /// Save in compact little-endian `.veora_index` (`VRI1`) format atomically.
    pub fn save_veora_index(&self, path: &Path) -> Result<(), CoreError> {
        let mut bytes = Vec::with_capacity(12 + self.vectors.len() * 4);
        bytes.extend_from_slice(VEORA_INDEX_MAGIC);
        bytes.extend_from_slice(&(self.num_vectors as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for &v in &self.vectors {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension(format!("vri.{}.tmp", Uuid::new_v4().simple()));
        if let Err(e) = fs::write(&tmp, bytes) {
            let _ = fs::remove_file(&tmp);
            return Err(CoreError::Io(e));
        }
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(CoreError::Io(e));
        }
        Ok(())
    }

    /// Load a `.veora_index` (`VRI1`) or NumPy `.npy` (2D C-order `<f4`) feature index
    /// by streaming directly from disk in 64 KiB chunks (avoiding a duplicate raw-byte allocation).
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let meta = fs::metadata(path).map_err(|e| {
            CoreError::ModelNotFound(format!(
                "RVC feature index not readable ({}): {e}",
                path.display()
            ))
        })?;
        let file_len = meta.len();
        if !meta.is_file() || file_len < 12 {
            return Err(CoreError::Other(format!(
                "RVC feature index is empty or truncated: {}",
                path.display()
            )));
        }
        if file_len > MAX_RVC_INDEX_BYTES {
            return Err(CoreError::Other(format!(
                "RVC feature index exceeds 256 MiB safety cap ({file_len} bytes): {}",
                path.display()
            )));
        }
        let file = fs::File::open(path)?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut head = [0u8; 12];
        reader.read_exact(&mut head)?;

        if head.starts_with(VEORA_INDEX_MAGIC) {
            return Self::parse_vri1_stream(&head, file_len as usize, &mut reader);
        }
        if head.starts_with(NPY_MAGIC) {
            return Self::parse_npy_stream(&head, file_len as usize, &mut reader);
        }
        if matches!(&head[..4], b"IxFI" | b"IxIV" | b"IxPQ" | b"IxF2") {
            return Err(CoreError::Other(
                "Raw FAISS `.index` binaries require C++ libfaiss; export to `.npy` via `python3 -c \"import faiss,numpy as np; ix=faiss.read_index('added.index'); np.save('singer.npy', ix.reconstruct_n(0, ix.ntotal).astype('float32'))\"` or use `.veora_index`."
                    .to_string(),
            ));
        }
        Err(CoreError::Other(format!(
            "Unsupported RVC feature index format (expected .veora_index VRI1 or NumPy .npy float32): {}",
            path.display()
        )))
    }

    fn read_le_f32_stream<R: Read>(
        reader: &mut R,
        expected_floats: usize,
    ) -> Result<Vec<f32>, CoreError> {
        let mut vectors = Vec::with_capacity(expected_floats);
        let mut buf = [0u8; 64 * 1024];
        let mut remaining_bytes = expected_floats
            .checked_mul(4)
            .ok_or_else(|| CoreError::Other("index float payload overflow".to_string()))?;
        while remaining_bytes > 0 {
            let to_read = remaining_bytes.min(buf.len());
            reader.read_exact(&mut buf[..to_read])?;
            for chunk in buf[..to_read].as_chunks::<4>().0 {
                vectors.push(f32::from_le_bytes(*chunk));
            }
            remaining_bytes -= to_read;
        }
        Ok(vectors)
    }

    fn parse_vri1_stream<R: Read>(
        head: &[u8; 12],
        file_len: usize,
        reader: &mut R,
    ) -> Result<Self, CoreError> {
        let num_vectors = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let dim = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let expected_floats = num_vectors
            .checked_mul(dim)
            .ok_or_else(|| CoreError::Other("VRI1 dimensions overflow".to_string()))?;
        let expected_bytes = expected_floats
            .checked_mul(4)
            .and_then(|b| b.checked_add(12))
            .ok_or_else(|| CoreError::Other("VRI1 byte size overflow".to_string()))?;
        if file_len != expected_bytes {
            return Err(CoreError::Other(format!(
                "VRI1 payload size mismatch: expected {expected_bytes} bytes, got {file_len}"
            )));
        }
        let vectors = Self::read_le_f32_stream(reader, expected_floats)?;
        Self::from_vectors(vectors, dim)
    }

    fn parse_npy_stream<R: Read>(
        head: &[u8; 12],
        file_len: usize,
        reader: &mut R,
    ) -> Result<Self, CoreError> {
        let major = head[6];
        let (header_len, header_start, prefetched) = match major {
            1 => (
                u16::from_le_bytes([head[8], head[9]]) as usize,
                10usize,
                &head[10..12],
            ),
            2 => (
                u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize,
                12usize,
                &head[12..12],
            ),
            other => {
                return Err(CoreError::Other(format!(
                    "unsupported .npy major version {other} (expected 1 or 2)"
                )));
            }
        };
        if header_len > 64 * 1024 {
            return Err(CoreError::Other(
                ".npy header exceeds 64 KiB safety limit".to_string(),
            ));
        }
        let data_start = header_start
            .checked_add(header_len)
            .ok_or_else(|| CoreError::Other(".npy header length overflow".to_string()))?;
        if data_start > file_len || header_len < prefetched.len() {
            return Err(CoreError::Other("truncated .npy header dict".to_string()));
        }
        let mut header_bytes = vec![0u8; header_len];
        header_bytes[..prefetched.len()].copy_from_slice(prefetched);
        if header_len > prefetched.len() {
            reader.read_exact(&mut header_bytes[prefetched.len()..])?;
        }
        let header = std::str::from_utf8(&header_bytes)
            .map_err(|_| CoreError::Other("non-UTF8 .npy header".to_string()))?;
        if !header.contains("'<f4'") && !header.contains("\"<f4\"") && !header.contains("'f4'") {
            return Err(CoreError::Other(
                ".npy index must use little-endian float32 ('<f4') dtype".to_string(),
            ));
        }
        if header.contains("fortran_order': True") || header.contains("fortran_order\": True") {
            return Err(CoreError::Other(
                ".npy index must be C-contiguous (fortran_order: False)".to_string(),
            ));
        }
        let shape_pos = header
            .find("shape")
            .ok_or_else(|| CoreError::Other("missing shape in .npy header".to_string()))?;
        let after_shape = &header[shape_pos..];
        let open_paren = after_shape
            .find('(')
            .ok_or_else(|| CoreError::Other("malformed shape tuple in .npy header".to_string()))?;
        let close_paren = after_shape[open_paren..]
            .find(')')
            .ok_or_else(|| CoreError::Other("unclosed shape tuple in .npy header".to_string()))?;
        let dims: Vec<usize> = after_shape[open_paren + 1..open_paren + close_paren]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|_| CoreError::Other(format!("invalid .npy shape dim '{s}'")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if dims.len() != 2 {
            return Err(CoreError::Other(format!(
                ".npy index must be 2-D [N, D], got {}D",
                dims.len()
            )));
        }
        let (num_vectors, dim) = (dims[0], dims[1]);
        let expected_floats = num_vectors
            .checked_mul(dim)
            .ok_or_else(|| CoreError::Other(".npy dimensions overflow".to_string()))?;
        let payload_len = file_len - data_start;
        let expected_payload_bytes = expected_floats
            .checked_mul(4)
            .ok_or_else(|| CoreError::Other(".npy byte size overflow".to_string()))?;
        if payload_len != expected_payload_bytes {
            return Err(CoreError::Other(format!(
                ".npy payload size mismatch: expected {expected_payload_bytes} bytes, got {payload_len}"
            )));
        }
        let vectors = Self::read_le_f32_stream(reader, expected_floats)?;
        Self::from_vectors(vectors, dim)
    }

    /// Blend `[num_frames, dim]` ContentVec features in-place with canonical RVC v2 k-NN
    /// inverse-squared-distance-weighted nearest neighbors (`k = 8`).
    pub fn blend_features_in_place(
        &self,
        features: &mut [f32],
        dim: usize,
        index_rate: f32,
        top_k: usize,
    ) -> Result<(), CoreError> {
        if dim != self.dim {
            return Err(CoreError::Other(format!(
                "RVC feature index dim mismatch: index has {}D, ContentVec produced {}D",
                self.dim, dim
            )));
        }
        if !features.len().is_multiple_of(dim) {
            return Err(CoreError::Other(format!(
                "ContentVec feature slice length {} is not a multiple of dim {dim}",
                features.len()
            )));
        }
        let alpha = if index_rate.is_finite() {
            index_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if alpha <= 1e-4 || features.is_empty() {
            return Ok(());
        }
        let k = top_k.clamp(1, RVC_INDEX_DEFAULT_K).min(self.num_vectors);
        let num_frames = features.len() / dim;
        let threads = if num_frames >= 16 && self.num_vectors >= 256 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(num_frames / 8)
                .max(1)
        } else {
            1
        };

        if threads <= 1 {
            self.blend_frame_slice(features, alpha, k);
        } else {
            let frames_per_chunk = num_frames.div_ceil(threads);
            let floats_per_chunk = frames_per_chunk * dim;
            std::thread::scope(|scope| {
                for chunk in features.chunks_mut(floats_per_chunk) {
                    scope.spawn(move || {
                        self.blend_frame_slice(chunk, alpha, k);
                    });
                }
            });
        }
        Ok(())
    }

    fn blend_frame_slice(&self, slice: &mut [f32], alpha: f32, k: usize) {
        let dim = self.dim;
        let inv_alpha = 1.0 - alpha;
        let mut best = [(f32::INFINITY, 0usize); RVC_INDEX_DEFAULT_K];
        let mut retrieved = vec![0.0_f32; dim];

        for frame in slice.chunks_exact_mut(dim) {
            let mut q_norm = 0.0_f32;
            for x in frame.iter_mut() {
                if !x.is_finite() {
                    *x = 0.0;
                }
                q_norm += *x * *x;
            }
            for slot in &mut best[..k] {
                *slot = (f32::INFINITY, 0);
            }
            let mut worst_dist = f32::INFINITY;
            let mut worst_pos = 0usize;

            for (vec_idx, (&v_norm, v_row)) in self
                .sq_norms
                .iter()
                .zip(self.vectors.chunks_exact(dim))
                .enumerate()
            {
                let dist = if q_norm.is_finite() && v_norm.is_finite() {
                    let (mut d0, mut d1, mut d2, mut d3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let f_chunks = frame.as_chunks::<4>();
                    let v_chunks = v_row.as_chunks::<4>();
                    for (fc, vc) in f_chunks.0.iter().zip(v_chunks.0.iter()) {
                        d0 += fc[0] * vc[0];
                        d1 += fc[1] * vc[1];
                        d2 += fc[2] * vc[2];
                        d3 += fc[3] * vc[3];
                    }
                    let mut dot = (d0 + d1) + (d2 + d3);
                    for (&fx, &vx) in f_chunks.1.iter().zip(v_chunks.1.iter()) {
                        dot += fx * vx;
                    }
                    let raw = q_norm + v_norm - 2.0 * dot;
                    if raw.is_finite() {
                        raw.max(0.0)
                    } else {
                        f32::MAX
                    }
                } else {
                    // Exact f64 fallback preventing Inf - Inf = NaN on extreme feature magnitudes.
                    let mut acc = 0.0_f64;
                    for (&fx, &vx) in frame.iter().zip(v_row.iter()) {
                        let diff = fx as f64 - vx as f64;
                        acc += diff * diff;
                    }
                    if acc.is_finite() {
                        (acc as f32).min(f32::MAX)
                    } else {
                        f32::MAX
                    }
                };
                if dist < worst_dist {
                    best[worst_pos] = (dist, vec_idx);
                    worst_dist = best[0].0;
                    worst_pos = 0;
                    for (j, &(d, _)) in best[..k].iter().enumerate().skip(1) {
                        if d > worst_dist {
                            worst_dist = d;
                            worst_pos = j;
                        }
                    }
                }
            }

            // Canonical RVC v2 inverse-squared-distance weighting in f64 to prevent overflow.
            let mut weights = [0.0_f64; RVC_INDEX_DEFAULT_K];
            let mut w_sum = 0.0_f64;
            for j in 0..k {
                let d = (best[j].0 as f64).max(1e-6);
                let inv = 1.0 / d;
                let w = inv * inv;
                if w.is_finite() {
                    weights[j] = w;
                    w_sum += w;
                }
            }
            if !w_sum.is_finite() || w_sum <= 0.0 {
                continue;
            }
            retrieved.fill(0.0);
            for j in 0..k {
                let w = (weights[j] / w_sum) as f32;
                let v_row = &self.vectors[best[j].1 * dim..(best[j].1 + 1) * dim];
                for i in 0..dim {
                    retrieved[i] += w * v_row[i];
                }
            }
            for i in 0..dim {
                let blended = inv_alpha * frame[i] + alpha * retrieved[i];
                frame[i] = if blended.is_finite() { blended } else { 0.0 };
            }
        }
    }
}

// ============================================================================
// Pure-Rust RMVPE 128-band Slaney Mel-Spectrogram & 360-bin Salience Decoder
// ============================================================================

fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4_f32).ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4_f32).ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Build Slaney-normalized 128-band Mel filterbank (`[RMVPE_N_MELS][RMVPE_N_FFT/2 + 1]`).
fn build_rmvpe_mel_filterbank() -> Vec<Vec<(usize, f32)>> {
    let n_bins = RMVPE_N_FFT / 2 + 1;
    let min_mel = hz_to_mel_slaney(RMVPE_FMIN_HZ);
    let max_mel = hz_to_mel_slaney(RMVPE_FMAX_HZ);
    let mut mel_points = Vec::with_capacity(RMVPE_N_MELS + 2);
    for i in 0..(RMVPE_N_MELS + 2) {
        let frac = i as f32 / (RMVPE_N_MELS + 1) as f32;
        mel_points.push(mel_to_hz_slaney(min_mel + frac * (max_mel - min_mel)));
    }

    let mut bank = Vec::with_capacity(RMVPE_N_MELS);
    for m in 0..RMVPE_N_MELS {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);
        let mut weights = Vec::new();
        for k in 0..n_bins {
            let freq = k as f32 * RMVPE_SAMPLE_RATE as f32 / RMVPE_N_FFT as f32;
            let w = if freq > f_left && freq <= f_center {
                (freq - f_left) / (f_center - f_left).max(1e-6)
            } else if freq > f_center && freq < f_right {
                (f_right - freq) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((k, w * enorm));
            }
        }
        bank.push(weights);
    }
    bank
}

/// Compute RMVPE log-Mel spectrogram `[1, 128, T_padded]` (row-major `[mel, frame]`) from 16 kHz mono audio.
///
/// Returns `(flat_data, orig_frames, padded_frames)` where `padded_frames` is a multiple of 32
/// as required by the 5-stage RMVPE U-Net encoder/decoder.
pub fn compute_rmvpe_log_mel(mono_16k: &[f32]) -> (Vec<f32>, usize, usize) {
    if mono_16k.is_empty() {
        return (vec![(1e-5_f32).ln(); RMVPE_N_MELS * 32], 0, 32);
    }

    let pad = RMVPE_N_FFT / 2;
    let orig_frames = mono_16k.len() / RMVPE_HOP_LENGTH + 1;
    let padded_frames = orig_frames.div_ceil(32) * 32;

    let hann: Vec<f32> = (0..RMVPE_N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / RMVPE_N_FFT as f32).cos()))
        .collect();
    let filterbank = build_rmvpe_mel_filterbank();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(RMVPE_N_FFT);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0); RMVPE_N_FFT];
    let mut mag = vec![0.0_f32; RMVPE_N_FFT / 2 + 1];

    let floor_log = (1e-5_f32).ln();
    let mut out = vec![floor_log; RMVPE_N_MELS * padded_frames];

    let reflect_idx = |idx: isize, len: usize| -> usize {
        if len <= 1 {
            return 0;
        }
        let max_i = (len - 1) as isize;
        let mut x = idx;
        while x < 0 || x > max_i {
            if x < 0 {
                x = -x;
            }
            if x > max_i {
                x = 2 * max_i - x;
            }
        }
        x as usize
    };

    for t in 0..orig_frames {
        let center = (t * RMVPE_HOP_LENGTH) as isize;
        for i in 0..RMVPE_N_FFT {
            let src_i = reflect_idx(center + i as isize - pad as isize, mono_16k.len());
            let s = mono_16k[src_i];
            let clean = if s.is_finite() { s } else { 0.0 };
            fft_buf[i] = Complex::new(clean * hann[i], 0.0);
        }
        fft.process(&mut fft_buf);
        for (k, m) in mag.iter_mut().enumerate() {
            *m = fft_buf[k].norm();
        }
        for (mel_idx, weights) in filterbank.iter().enumerate() {
            let mut acc = 0.0_f32;
            for &(k, w) in weights {
                acc += mag[k] * w;
            }
            out[mel_idx * padded_frames + t] = acc.max(1e-5).ln();
        }
    }

    (out, orig_frames, padded_frames)
}

/// Decode RMVPE 360-bin pitch salience `[num_frames, 360]` into `(f0_hz, confidence)`.
///
/// Matches the official RMVPE weighted 9-bin local-centroid formula:
/// `cents = sum(p_i * (20 * i + 1997.3794)) / sum(p_i)`, `f0 = 10 * 2^(cents / 1200)`.
pub fn decode_rmvpe_salience(
    salience_flat: &[f32],
    num_frames: usize,
    threshold: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut f0_hz = Vec::with_capacity(num_frames);
    let mut confidence = Vec::with_capacity(num_frames);

    for t in 0..num_frames {
        let base = t * RMVPE_N_CLASS;
        if base + RMVPE_N_CLASS > salience_flat.len() {
            f0_hz.push(0.0);
            confidence.push(0.0);
            continue;
        }
        let frame = &salience_flat[base..base + RMVPE_N_CLASS];
        let mut best_bin = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (b, &v) in frame.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_bin = b;
            }
        }
        if !best_val.is_finite() || best_val < threshold {
            f0_hz.push(0.0);
            confidence.push(best_val.clamp(0.0, 1.0));
            continue;
        }

        let lo = best_bin.saturating_sub(4);
        let hi = (best_bin + 4).min(RMVPE_N_CLASS - 1);
        let mut num = 0.0_f32;
        let mut den = 0.0_f32;
        for (b, &v) in frame.iter().enumerate().take(hi + 1).skip(lo) {
            let p = if v.is_finite() { v.max(0.0) } else { 0.0 };
            let cent = RMVPE_CENT_STEP * b as f32 + RMVPE_CENT_OFFSET;
            num += p * cent;
            den += p;
        }
        if den <= 1e-9 {
            f0_hz.push(0.0);
            confidence.push(0.0);
        } else {
            let cents = num / den;
            let hz = 10.0 * 2.0_f32.powf(cents / 1200.0);
            f0_hz.push(if hz.is_finite() { hz } else { 0.0 });
            confidence.push(best_val.clamp(0.0, 1.0));
        }
    }

    (f0_hz, confidence)
}

/// Resample an F0 contour from `src_hop_sec` to `target_hop_sec` without smearing across unvoiced gaps.
pub fn resample_f0_contour_to_grid(
    f0_src: &[f32],
    conf_src: &[f32],
    src_hop_sec: f32,
    target_frames: usize,
    target_hop_sec: f32,
) -> (Vec<f32>, Vec<f32>) {
    if f0_src.is_empty() || target_frames == 0 {
        return (vec![0.0; target_frames], vec![0.0; target_frames]);
    }
    let mut out_f0 = Vec::with_capacity(target_frames);
    let mut out_conf = Vec::with_capacity(target_frames);
    let max_idx = f0_src.len() - 1;

    for i in 0..target_frames {
        let t_sec = i as f32 * target_hop_sec;
        let pos = (t_sec / src_hop_sec.max(1e-6)).clamp(0.0, max_idx as f32);
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(max_idx);
        let frac = pos - i0 as f32;

        let f0 = f0_src[i0];
        let f1 = f0_src[i1];
        let c0 = conf_src.get(i0).copied().unwrap_or(0.0);
        let c1 = conf_src.get(i1).copied().unwrap_or(0.0);

        let hz = if f0 > 0.0 && f1 > 0.0 {
            f0 * (1.0 - frac) + f1 * frac
        } else if frac < 0.5 {
            f0
        } else {
            f1
        };
        out_f0.push(hz);
        out_conf.push(c0 * (1.0 - frac) + c1 * frac);
    }

    (out_f0, out_conf)
}

// ============================================================================
// Pure-Rust ContentVec 2x Upsampling & RVC v2 Mel-Scale F0 Quantization
// ============================================================================

/// Quantize continuous F0 (Hz) into RVC v2 coarse Mel-scale pitch bins `[1..=255]`.
///
/// Follows the canonical RVC v2 formula:
/// - `f0_mel = 1127 * ln(1 + f0 / 700)`
/// - Voiced (`f0 > 0`): mapped linearly from `[50 Hz, 1100 Hz]` onto `[1, 255]`.
/// - Unvoiced (`f0 <= 0` or non-finite): mapped to `1` (paired with `pitchf == 0.0`).
pub fn quantize_rvc_f0_coarse(f0_hz: &[f32]) -> Vec<i64> {
    let f0_mel_min = 1127.0_f32 * (1.0 + RVC_MEL_F0_MIN_HZ / 700.0).ln();
    let f0_mel_max = 1127.0_f32 * (1.0 + RVC_MEL_F0_MAX_HZ / 700.0).ln();
    let span = (f0_mel_max - f0_mel_min).max(1e-6);

    f0_hz
        .iter()
        .map(|&hz| {
            if !hz.is_finite() || hz <= 0.0 {
                return 1_i64;
            }
            let f0_mel = 1127.0_f32 * (1.0 + hz / 700.0).ln();
            if f0_mel <= f0_mel_min {
                1_i64
            } else {
                let scaled = (f0_mel - f0_mel_min) * (RVC_F0_COARSE_BINS as f32 - 2.0) / span + 1.0;
                scaled.round().clamp(1.0, (RVC_F0_COARSE_BINS - 1) as f32) as i64
            }
        })
        .collect()
}

/// Repeat-interleave ContentVec features `[frames, dim]` by 2x (50 Hz -> 100 Hz) to `target_frames`.
///
/// Sanitizes any non-finite feature values to `0.0` so downstream RVC ONNX never sees `NaN`/`Inf`.
pub fn upsample_contentvec_2x(
    features: &[f32],
    frames: usize,
    dim: usize,
    target_frames: usize,
) -> Vec<f32> {
    if frames == 0 || dim == 0 || target_frames == 0 {
        return vec![0.0_f32; target_frames.saturating_mul(dim)];
    }
    let total = target_frames.saturating_mul(dim);
    let mut out = vec![0.0_f32; total];
    for t in 0..target_frames {
        let src_t = (t / 2).min(frames - 1);
        let src_off = src_t * dim;
        let dst_off = t * dim;
        if src_off + dim <= features.len() {
            for d in 0..dim {
                let v = features[src_off + d];
                out[dst_off + d] = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
    out
}

/// Apply semitone transposition, align F0 contour to `target_frames`, and return `(pitch_coarse, pitchf)`.
pub fn prepare_rvc_pitch_tensors(
    f0_hz: &[f32],
    semitone_shift: f32,
    target_frames: usize,
) -> (Vec<i64>, Vec<f32>) {
    if target_frames == 0 {
        return (Vec::new(), Vec::new());
    }
    let shift = if semitone_shift.is_finite() {
        semitone_shift.clamp(-24.0, 24.0)
    } else {
        0.0
    };
    let ratio = 2.0_f32.powf(shift / 12.0);
    let sanitized: Vec<f32> = f0_hz
        .iter()
        .map(|&hz| {
            if hz.is_finite() && hz > 0.0 {
                (hz * ratio).clamp(30.0, 2000.0)
            } else {
                0.0
            }
        })
        .collect();
    let aligned_f0 = if sanitized.is_empty() {
        vec![0.0_f32; target_frames]
    } else if sanitized.len() == target_frames {
        sanitized
    } else {
        let dummy_conf = vec![1.0_f32; sanitized.len()];
        let src_hop = 1.0_f32 / sanitized.len().max(1) as f32;
        let dst_hop = 1.0_f32 / target_frames.max(1) as f32;
        resample_f0_contour_to_grid(&sanitized, &dummy_conf, src_hop, target_frames, dst_hop).0
    };
    let coarse = quantize_rvc_f0_coarse(&aligned_f0);
    (coarse, aligned_f0)
}

/// Planned sliding-window chunk on the 16 kHz ContentVec/RMVPE grid with symmetric Hann crossfades.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RvcChunkWindow {
    pub start_16k: usize,
    pub end_16k: usize,
    pub fade_in_16k: usize,
    pub fade_out_16k: usize,
}

/// Partition a 16 kHz mono vocal track into bounded overlapping chunks for memory-safe RVC v2 ONNX inference.
///
/// Tracks shorter than or equal to `chunk_samples_16k` execute in a single zero-fade pass.
pub fn plan_rvc_chunk_windows(
    total_samples_16k: usize,
    chunk_samples_16k: usize,
    overlap_samples_16k: usize,
) -> Vec<RvcChunkWindow> {
    if total_samples_16k == 0 {
        return Vec::new();
    }
    let chunk = chunk_samples_16k.max(CONTENTVEC_SAMPLE_RATE as usize);
    if total_samples_16k <= chunk {
        return vec![RvcChunkWindow {
            start_16k: 0,
            end_16k: total_samples_16k,
            fade_in_16k: 0,
            fade_out_16k: 0,
        }];
    }
    let overlap = overlap_samples_16k.min(chunk / 3).max(160);
    let hop = chunk - overlap;
    let mut windows: Vec<RvcChunkWindow> = Vec::new();
    let mut start = 0usize;
    while start < total_samples_16k {
        let end = (start + chunk).min(total_samples_16k);
        // Keep the final chunk full-sized when possible, but never pull back past `W_{k-2}.end`
        // so adjacent chunks remain strictly pairwise-overlapping (`fade_in + fade_out <= len`).
        let min_pairwise_start = windows
            .len()
            .checked_sub(2)
            .map(|idx| windows[idx].end_16k)
            .unwrap_or(0);
        let actual_start = if end == total_samples_16k && end > chunk {
            (end - chunk).max(min_pairwise_start)
        } else {
            start
        };
        windows.push(RvcChunkWindow {
            start_16k: actual_start,
            end_16k: end,
            fade_in_16k: 0,
            fade_out_16k: 0,
        });
        if end >= total_samples_16k {
            break;
        }
        start += hop;
    }
    for i in 0..windows.len() {
        if i > 0 {
            let ov = windows[i - 1].end_16k.saturating_sub(windows[i].start_16k);
            windows[i - 1].fade_out_16k = ov;
            windows[i].fade_in_16k = ov;
        }
    }
    windows
}

/// Accumulate a converted RVC v2 chunk into `(accum, weight)` using complementary half-Hann crossfade ramps.
pub fn overlap_add_rvc_chunk(
    accum: &mut [f32],
    weight: &mut [f32],
    chunk_out: &[f32],
    dst_start: usize,
    fade_in: usize,
    fade_out: usize,
) {
    if dst_start >= accum.len() || chunk_out.is_empty() {
        return;
    }
    let len = chunk_out.len().min(accum.len() - dst_start);
    let fi = fade_in.min(len);
    let fo = fade_out.min(len);
    for (i, &raw) in chunk_out.iter().take(len).enumerate() {
        let s = if raw.is_finite() { raw.clamp(-1.0, 1.0) } else { 0.0 };
        let w_in = if fi > 1 && i < fi {
            0.5 * (1.0 - (PI * i as f32 / (fi - 1) as f32).cos())
        } else {
            1.0
        };
        let tail_idx = len.saturating_sub(1 + i);
        let w_out = if fo > 1 && tail_idx < fo {
            0.5 * (1.0 - (PI * tail_idx as f32 / (fo - 1) as f32).cos())
        } else {
            1.0
        };
        let w = w_in * w_out;
        accum[dst_start + i] += s * w;
        weight[dst_start + i] += w;
    }
}

/// Normalize overlap-add accumulator in-place so overlapping Hann tails sum to exact unity gain.
pub fn normalize_overlap_add_in_place(accum: &mut [f32], weight: &[f32]) {
    for (a, &w) in accum.iter_mut().zip(weight.iter()) {
        if w > 1e-6 && a.is_finite() {
            *a = (*a / w).clamp(-1.0, 1.0);
        } else {
            *a = 0.0;
        }
    }
}

#[cfg(any(feature = "local-onnx", test))]
fn deterministic_rvc_rnd_tensor(channels: usize, frames: usize) -> Vec<f32> {
    // Deterministic Box-Muller standard-normal latent noise (`[1, 192, T]`) for reproducible RVC v2 ONNX runs.
    let total = channels.saturating_mul(frames);
    let mut out = Vec::with_capacity(total);
    let mut state: u64 = 0x5645_4F52_415F_5256; // "VEORA_RV"
    let mut next_u01 = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let v = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        (v as f32).clamp(1e-6, 1.0 - 1e-6)
    };
    let mut i = 0usize;
    while i < total {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push(r * theta.cos());
        if i + 1 < total {
            out.push(r * theta.sin());
        }
        i += 2;
    }
    out
}

/// Sanitize a waveform slice for BWE ONNX inference, replacing non-finite samples with `0.0`
/// and clamping extreme spikes to `[-1.5, 1.5]` so neural activations never diverge to NaN.
pub fn prepare_bwe_chunk_input(channel: &[f32], start: usize, end: usize) -> Vec<f32> {
    let clamped_start = start.min(channel.len());
    let clamped_end = end.min(channel.len()).max(clamped_start);
    let mut out = Vec::with_capacity(clamped_end - clamped_start);
    for &s in &channel[clamped_start..clamped_end] {
        out.push(if s.is_finite() { s.clamp(-1.5, 1.5) } else { 0.0 });
    }
    out
}

/// Reconcile a neural BWE model's raw output slice to `target_len`, sanitizing NaN/Inf and
/// safely trimming or zero-padding minor STFT frame-rounding discrepancies.
pub fn reconcile_bwe_chunk_output(raw_out: &[f32], target_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; target_len];
    let copy_len = raw_out.len().min(target_len);
    for i in 0..copy_len {
        let s = raw_out[i];
        out[i] = if s.is_finite() { s.clamp(-1.5, 1.5) } else { 0.0 };
    }
    out
}

// ============================================================================
// Real ONNX Runtime 2.0 Execution (`--features local-onnx`)
// ============================================================================

#[cfg(feature = "local-onnx")]
mod runtime {
    use std::sync::OnceLock;
    use std::time::Instant;

    use ort::ep;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::{Tensor, ValueType};
    use veora_dsp::{decode_audio_file, export_wav, resample_buffer, AudioBuffer, WavBitDepth};

    use super::*;

    static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    static SESSION_POOL: OnceLock<Mutex<OnnxSessionPool<Session>>> = OnceLock::new();

    fn session_pool() -> &'static Mutex<OnnxSessionPool<Session>> {
        SESSION_POOL.get_or_init(|| {
            Mutex::new(OnnxSessionPool::new(
                6,
                default_session_pool_max_mb() * 1024 * 1024,
            ))
        })
    }

    pub(super) fn pool_stats() -> OnnxSessionPoolStats {
        let guard = session_pool().lock().unwrap_or_else(|e| e.into_inner());
        guard.stats()
    }

    pub(super) fn clear_pool() -> usize {
        let mut guard = session_pool().lock().unwrap_or_else(|e| e.into_inner());
        guard.clear()
    }

    fn ep_label_for(ep: LocalOnnxExecutionProvider) -> &'static str {
        match ep {
            LocalOnnxExecutionProvider::Cpu => "cpu",
            LocalOnnxExecutionProvider::Cuda => "cuda",
            LocalOnnxExecutionProvider::CoreMl => "coreml",
            LocalOnnxExecutionProvider::DirectMl => "directml",
            LocalOnnxExecutionProvider::Auto => "auto",
        }
    }

    fn acquire_cached_session(
        env: &ort::environment::Environment,
        model_path: &Path,
        cfg: &LocalOnnxConfig,
    ) -> Result<(Arc<Mutex<Session>>, &'static str), CoreError> {
        let ep_label = ep_label_for(cfg.execution_provider);
        let max_bytes = cfg.session_pool_max_mb.min(16_384).saturating_mul(1024 * 1024);
        let key = OnnxSessionKey::from_file(model_path, cfg)?;

        {
            let mut pool = session_pool().lock().unwrap_or_else(|e| e.into_inner());
            pool.set_max_bytes(max_bytes);
            if let Some(hit) = pool.lookup(&key) {
                return Ok((hit, ep_label));
            }
        }

        // Build ONNX session outside the pool lock so concurrent cache hits never stall.
        let (session, _) = build_session(env, model_path, cfg)?;
        let estimated_bytes = key.file_bytes.saturating_mul(2).max(1024 * 1024);
        let arc = Arc::new(Mutex::new(session));

        {
            let mut pool = session_pool().lock().unwrap_or_else(|e| e.into_inner());
            pool.set_max_bytes(max_bytes);
            pool.insert(key, Arc::clone(&arc), estimated_bytes);
        }
        Ok((arc, ep_label))
    }

    fn get_or_init_ort_env(cfg: &LocalOnnxConfig) -> Result<ort::environment::Environment, CoreError> {
        if let Some(env) = ORT_ENV.get() {
            return Ok(env.clone());
        }
        let dylib = resolve_ort_dylib_path(cfg).ok_or_else(|| {
            CoreError::Other(
                "Local ONNX Runtime library not found; set `ORT_DYLIB_PATH` or configure `ort_dylib_path`."
                    .to_string(),
            )
        })?;
        if !non_empty_file_exists(&dylib) {
            return Err(CoreError::Other(format!(
                "Local ONNX Runtime library does not exist: {}",
                dylib.display()
            )));
        }
        let env = ort::init_from(&dylib)
            .map_err(|e| CoreError::Other(format!("ort::init_from({}) failed: {e}", dylib.display())))?
            .with_name("veora-local-onnx")
            .build()
            .map_err(|e| CoreError::Other(format!("ort environment build failed: {e}")))?;
        let _ = ORT_ENV.set(env.clone());
        Ok(env)
    }

    fn build_session(
        env: &ort::environment::Environment,
        model_path: &Path,
        cfg: &LocalOnnxConfig,
    ) -> Result<(Session, &'static str), CoreError> {
        if !non_empty_file_exists(model_path) {
            return Err(CoreError::ModelNotFound(format!(
                "ONNX checkpoint not found or empty: {}",
                model_path.display()
            )));
        }
        let mut builder = Session::builder(env)
            .map_err(|e| CoreError::Other(format!("ort Session::builder failed: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| CoreError::Other(format!("ort optimization level failed: {e}")))?
            .with_memory_pattern(true)
            .map_err(|e| CoreError::Other(format!("ort memory pattern failed: {e}")))?;

        if cfg.intra_threads > 0 {
            builder = builder
                .with_intra_threads(cfg.intra_threads)
                .map_err(|e| CoreError::Other(format!("ort intra_threads failed: {e}")))?;
        }

        let (eps, ep_label): (Vec<ep::ExecutionProviderDispatch>, &'static str) =
            match cfg.execution_provider {
                LocalOnnxExecutionProvider::Cpu => (vec![ep::CPU::default().build()], "cpu"),
                LocalOnnxExecutionProvider::Cuda => (
                    vec![ep::CUDA::default().build(), ep::CPU::default().build()],
                    "cuda",
                ),
                LocalOnnxExecutionProvider::CoreMl => (
                    vec![ep::CoreML::default().build(), ep::CPU::default().build()],
                    "coreml",
                ),
                LocalOnnxExecutionProvider::DirectMl => (
                    vec![ep::DirectML::default().build(), ep::CPU::default().build()],
                    "directml",
                ),
                LocalOnnxExecutionProvider::Auto => (
                    vec![
                        ep::CUDA::default().build(),
                        ep::CoreML::default().build(),
                        ep::DirectML::default().build(),
                        ep::CPU::default().build(),
                    ],
                    "auto",
                ),
            };

        builder = builder
            .with_execution_providers(eps)
            .map_err(|e| CoreError::Other(format!("ort execution provider registration failed: {e}")))?;

        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| CoreError::Other(format!("ort commit_from_file({}) failed: {e}", model_path.display())))?;
        Ok((session, ep_label))
    }

    pub fn separate_stems_local_onnx(
        input: &AudioBuffer,
        cfg: &LocalOnnxConfig,
    ) -> Result<(AudioBuffer, AudioBuffer, String), CoreError> {
        let model_path = cfg.separator_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound("local_onnx.separator_model_path is not configured".to_string())
        })?;
        let env = get_or_init_ort_env(cfg)?;
        let (session_arc, ep_label) = acquire_cached_session(&env, Path::new(model_path), cfg)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX separator session mutex poisoned".to_string()))?;

        // Inspect static chunk size if model expects fixed [1, 2, N] waveform input.
        let mut chunk_samples = cfg.separator_chunk_samples.max(4096);
        if let Some(first_input) = session.inputs().first() {
            if let ValueType::Tensor { shape, .. } = first_input.dtype() {
                if shape.len() == 3 && shape[2] > 0 {
                    chunk_samples = shape[2] as usize;
                }
            }
        }

        let target_sr = cfg.separator_sample_rate.max(16_000);
        let stereo = input.to_stereo();
        let work_buf = if stereo.sample_rate != target_sr {
            resample_buffer(&stereo, target_sr)?
        } else {
            stereo
        };

        let total_frames = work_buf.num_frames();
        if total_frames == 0 {
            return Err(CoreError::Other("cannot separate empty audio buffer".to_string()));
        }

        let overlap = cfg.separator_overlap.max(2);
        let hop = (chunk_samples / overlap).max(1);
        let hann: Vec<f32> = (0..chunk_samples)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / chunk_samples as f32).cos()))
            .collect();

        let mut vocal_l = vec![0.0_f32; total_frames];
        let mut vocal_r = vec![0.0_f32; total_frames];
        let mut backing_l = vec![0.0_f32; total_frames];
        let mut backing_r = vec![0.0_f32; total_frames];
        let mut weight_acc = vec![0.0_f32; total_frames];
        let mut has_explicit_backing = false;

        let in_l = &work_buf.channels[0];
        let in_r = &work_buf.channels[1];

        let mut start = 0usize;
        loop {
            let mut planar = vec![0.0_f32; 2 * chunk_samples];
            let copy_len = (total_frames.saturating_sub(start)).min(chunk_samples);
            planar[..copy_len].copy_from_slice(&in_l[start..start + copy_len]);
            planar[chunk_samples..chunk_samples + copy_len]
                .copy_from_slice(&in_r[start..start + copy_len]);

            let tensor = Tensor::from_array(([1usize, 2, chunk_samples], planar))
                .map_err(|e| CoreError::Other(format!("ort separator input tensor failed: {e}")))?;
            let outputs = session
                .run(ort::inputs![tensor])
                .map_err(|e| CoreError::Other(format!("ort separator inference failed: {e}")))?;
            if outputs.len() == 0 {
                return Err(CoreError::Other("separator ONNX model returned zero outputs".to_string()));
            }

            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| CoreError::Other(format!("ort separator output extract failed: {e}")))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();

            if outputs.len() >= 2 {
                let (_, back_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| CoreError::Other(format!("ort backing output extract failed: {e}")))?;
                if data.len() < 2 * chunk_samples || back_data.len() < 2 * chunk_samples {
                    return Err(CoreError::Other(format!(
                        "separator ONNX 2-output tensors too short: vocal={}, backing={}, expected>={}",
                        data.len(),
                        back_data.len(),
                        2 * chunk_samples
                    )));
                }
                has_explicit_backing = true;
                for i in 0..copy_len {
                    let w = hann[i];
                    let dst = start + i;
                    vocal_l[dst] += data[i] * w;
                    vocal_r[dst] += data[chunk_samples + i] * w;
                    backing_l[dst] += back_data[i] * w;
                    backing_r[dst] += back_data[chunk_samples + i] * w;
                    weight_acc[dst] += w;
                }
            } else if dims.len() == 4 && dims[1] >= 2 && dims[2] == 2 && dims[3] >= chunk_samples {
                // Multi-stem output [1, 2, 2, chunk]: stem 0 = vocal, stem 1 = backing.
                has_explicit_backing = true;
                let stem_stride = 2 * dims[3];
                for i in 0..copy_len {
                    let w = hann[i];
                    let dst = start + i;
                    vocal_l[dst] += data[i] * w;
                    vocal_r[dst] += data[dims[3] + i] * w;
                    backing_l[dst] += data[stem_stride + i] * w;
                    backing_r[dst] += data[stem_stride + dims[3] + i] * w;
                    weight_acc[dst] += w;
                }
            } else if data.len() >= 2 * chunk_samples {
                // Single vocal stem output [1, 2, chunk]: compute backing via residual subtraction.
                for i in 0..copy_len {
                    let w = hann[i];
                    let dst = start + i;
                    vocal_l[dst] += data[i] * w;
                    vocal_r[dst] += data[chunk_samples + i] * w;
                    weight_acc[dst] += w;
                }
            } else {
                return Err(CoreError::Other(format!(
                    "unexpected separator ONNX output shape {dims:?} (expected [1,2,N] or [1,2,2,N])"
                )));
            }

            if start + chunk_samples >= total_frames {
                break;
            }
            start += hop;
        }

        for i in 0..total_frames {
            let w = weight_acc[i].max(1e-6);
            vocal_l[i] /= w;
            vocal_r[i] /= w;
            if has_explicit_backing {
                backing_l[i] /= w;
                backing_r[i] /= w;
            } else {
                backing_l[i] = in_l[i] - vocal_l[i];
                backing_r[i] = in_r[i] - vocal_r[i];
            }
        }

        let vocal_work = AudioBuffer::from_planar(target_sr, vec![vocal_l, vocal_r])?;
        let backing_work = AudioBuffer::from_planar(target_sr, vec![backing_l, backing_r])?;
        let vocal_out = if target_sr != input.sample_rate {
            resample_buffer(&vocal_work, input.sample_rate)?
        } else {
            vocal_work
        };
        let backing_out = if target_sr != input.sample_rate {
            resample_buffer(&backing_work, input.sample_rate)?
        } else {
            backing_work
        };

        Ok((
            vocal_out,
            backing_out,
            format!("local-onnx:roformer:{ep_label}"),
        ))
    }

    pub fn separate_wav_file_local_onnx(
        req: &NeuralSeparateRequest,
        cfg: &LocalOnnxConfig,
    ) -> Result<NeuralSeparateResponse, CoreError> {
        let t0 = Instant::now();
        let input = decode_audio_file(Path::new(&req.input_wav_path))?;
        let (vocal, backing, backend) = separate_stems_local_onnx(&input, cfg)?;
        let out_dir = Path::new(&req.output_dir);
        fs::create_dir_all(out_dir)?;
        let vocal_path = out_dir.join("vocals.wav");
        let backing_path = out_dir.join("instrumental.wav");
        export_wav(&vocal, &vocal_path, WavBitDepth::Float32, vocal.sample_rate)?;
        export_wav(&backing, &backing_path, WavBitDepth::Float32, backing.sample_rate)?;
        Ok(NeuralSeparateResponse {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            model_used: backend,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            warnings: Vec::new(),
        })
    }

    fn run_rmvpe_session_16k(
        session: &mut Session,
        mono_16k: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), CoreError> {
        let (mel_flat, orig_frames, padded_frames) = compute_rmvpe_log_mel(mono_16k);
        let tensor = Tensor::from_array(([1usize, RMVPE_N_MELS, padded_frames], mel_flat))
            .map_err(|e| CoreError::Other(format!("ort RMVPE input tensor failed: {e}")))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| CoreError::Other(format!("ort RMVPE inference failed: {e}")))?;
        if outputs.len() == 0 {
            return Err(CoreError::Other("RMVPE ONNX model returned zero outputs".to_string()));
        }
        let (shape, salience) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| CoreError::Other(format!("ort RMVPE output extract failed: {e}")))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.last().copied() != Some(RMVPE_N_CLASS) {
            return Err(CoreError::Other(format!(
                "unexpected RMVPE ONNX output shape {dims:?} (expected [1, T, 360])"
            )));
        }
        Ok(decode_rmvpe_salience(
            salience,
            orig_frames,
            RMVPE_DEFAULT_THRESHOLD,
        ))
    }

    pub fn extract_f0_rmvpe_local_onnx(
        mono_audio: &[f32],
        sample_rate: u32,
        target_hop_samples: usize,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxF0Result, CoreError> {
        let t0 = Instant::now();
        let model_path = cfg.rmvpe_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound("local_onnx.rmvpe_model_path is not configured".to_string())
        })?;
        let env = get_or_init_ort_env(cfg)?;
        let (session_arc, ep_label) = acquire_cached_session(&env, Path::new(model_path), cfg)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX separator session mutex poisoned".to_string()))?;

        let mono_16k = if sample_rate != RMVPE_SAMPLE_RATE {
            let buf = AudioBuffer::from_planar(sample_rate, vec![mono_audio.to_vec()])?;
            let mut resampled = resample_buffer(&buf, RMVPE_SAMPLE_RATE)?;
            resampled.channels.swap_remove(0)
        } else {
            mono_audio.to_vec()
        };

        let (f0_10ms, conf_10ms) = run_rmvpe_session_16k(&mut session, &mono_16k)?;
        let target_frames = (mono_audio.len() / target_hop_samples.max(1)).max(1);
        let src_hop_sec = RMVPE_HOP_LENGTH as f32 / RMVPE_SAMPLE_RATE as f32;
        let target_hop_sec = target_hop_samples.max(1) as f32 / sample_rate.max(1) as f32;
        let (f0_hz, confidence) = resample_f0_contour_to_grid(
            &f0_10ms,
            &conf_10ms,
            src_hop_sec,
            target_frames,
            target_hop_sec,
        );

        Ok(LocalOnnxF0Result {
            f0_hz,
            confidence,
            sample_rate,
            hop_samples: target_hop_samples,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            backend: format!("local-onnx:rmvpe:{ep_label}"),
        })
    }

    fn run_contentvec_session(
        session: &mut Session,
        mono_16k: &[f32],
    ) -> Result<(Vec<f32>, usize, usize), CoreError> {
        let clean: Vec<f32> = mono_16k
            .iter()
            .map(|&s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })
            .collect();
        let n = clean.len();

        // Auto-detect `[1, 1, T]` (vec-768-layer-12) vs `[1, T]` (fairseq/hubert) input rank.
        let rank = session
            .inputs()
            .first()
            .and_then(|inp| match inp.dtype() {
                ValueType::Tensor { shape, .. } => Some(shape.len()),
                _ => None,
            })
            .unwrap_or(2);

        let outputs = if rank == 3 {
            let tensor = Tensor::from_array(([1usize, 1, n], clean))
                .map_err(|e| CoreError::Other(format!("ort ContentVec [1,1,T] tensor failed: {e}")))?;
            session
                .run(ort::inputs![tensor])
                .map_err(|e| CoreError::Other(format!("ort ContentVec inference failed: {e}")))?
        } else {
            let tensor = Tensor::from_array(([1usize, n], clean))
                .map_err(|e| CoreError::Other(format!("ort ContentVec [1,T] tensor failed: {e}")))?;
            session
                .run(ort::inputs![tensor])
                .map_err(|e| CoreError::Other(format!("ort ContentVec inference failed: {e}")))?
        };

        if outputs.len() == 0 {
            return Err(CoreError::Other(
                "ContentVec ONNX model returned zero outputs".to_string(),
            ));
        }
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| CoreError::Other(format!("ort ContentVec output extract failed: {e}")))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.len() != 3 || dims[1] == 0 || dims[2] == 0 {
            return Err(CoreError::Other(format!(
                "unexpected ContentVec ONNX output shape {dims:?} (expected [1, T, D])"
            )));
        }
        let frames = dims[1];
        let dim = dims[2];
        if data.len() < frames * dim {
            return Err(CoreError::Other(format!(
                "ContentVec ONNX output truncated: got {} floats for [{frames}, {dim}]",
                data.len()
            )));
        }
        Ok((data[..frames * dim].to_vec(), frames, dim))
    }

    /// Extract 768-D ContentVec / HuBERT speech features from 16 kHz mono audio via local ONNX.
    pub fn extract_contentvec_local_onnx(
        mono_16k: &[f32],
        cfg: &LocalOnnxConfig,
    ) -> Result<(Vec<f32>, usize, usize, String), CoreError> {
        if mono_16k.is_empty() {
            return Err(CoreError::Other(
                "cannot extract ContentVec features from empty audio".to_string(),
            ));
        }
        let model_path = cfg.contentvec_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound(
                "local_onnx.contentvec_model_path is not configured".to_string(),
            )
        })?;
        let env = get_or_init_ort_env(cfg)?;
        let (session_arc, ep_label) = acquire_cached_session(&env, Path::new(model_path), cfg)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX separator session mutex poisoned".to_string()))?;
        let (feats, frames, dim) = run_contentvec_session(&mut session, mono_16k)?;
        Ok((feats, frames, dim, format!("local-onnx:contentvec:{ep_label}")))
    }

    /// Execute pure-Rust offline RVC v2 ONNX vocal conversion (ContentVec + RMVPE/F0 + RVC v2 ONNX).
    ///
    /// Automatically splits long vocals (> `rvc_chunk_secs`, default 20 s) into Hann overlap-add
    /// windows while reusing loaded ONNX sessions across chunks so 4+ minute songs stay bounded in RAM/VRAM.
    pub fn convert_vocal_rvc_local_onnx(
        input: &AudioBuffer,
        req: &LocalOnnxRvcRequest<'_>,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxRvcResult, CoreError> {
        let t0 = Instant::now();
        if input.num_frames() == 0 {
            return Err(CoreError::Other(
                "cannot run local ONNX RVC conversion on empty audio".to_string(),
            ));
        }
        let contentvec_path = cfg.contentvec_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound(
                "local_onnx.contentvec_model_path is not configured".to_string(),
            )
        })?;
        let rvc_path: PathBuf = match req.rvc_model_path {
            Some(p) => p.to_path_buf(),
            None => cfg
                .rvc_model_path
                .as_deref()
                .map(PathBuf::from)
                .ok_or_else(|| {
                    CoreError::ModelNotFound(
                        "local_onnx.rvc_model_path is not configured and no per-request .onnx model was provided"
                            .to_string(),
                    )
                })?,
        };
        if !non_empty_file_exists(&rvc_path) {
            return Err(CoreError::ModelNotFound(format!(
                "RVC v2 ONNX checkpoint not found or empty: {}",
                rvc_path.display()
            )));
        }

        // 1. Prepare 16 kHz mono vocal for ContentVec (+ RMVPE if no F0 override supplied).
        let mono_src = input.to_mono_vec();
        let mono_16k = if input.sample_rate != CONTENTVEC_SAMPLE_RATE {
            let buf = AudioBuffer::from_planar(input.sample_rate, vec![mono_src])?;
            let mut resampled = resample_buffer(&buf, CONTENTVEC_SAMPLE_RATE)?;
            resampled.channels.swap_remove(0)
        } else {
            mono_src
        };

        // 2. Plan bounded sliding-window chunks and load ONNX sessions ONCE for all chunks.
        let chunk_secs = if cfg.rvc_chunk_secs.is_finite() {
            cfg.rvc_chunk_secs.clamp(4.0, 60.0)
        } else {
            default_rvc_chunk_secs()
        };
        let overlap_secs = if cfg.rvc_overlap_secs.is_finite() {
            cfg.rvc_overlap_secs.clamp(0.25, (chunk_secs * 0.25).max(0.25))
        } else {
            default_rvc_overlap_secs().min(chunk_secs * 0.25)
        };
        let chunk_16k = (chunk_secs * CONTENTVEC_SAMPLE_RATE as f32).round() as usize;
        let overlap_16k = (overlap_secs * CONTENTVEC_SAMPLE_RATE as f32).round() as usize;
        let windows = plan_rvc_chunk_windows(mono_16k.len(), chunk_16k, overlap_16k);

        let env = get_or_init_ort_env(cfg)?;
        let (cv_arc, _cv_ep) = acquire_cached_session(&env, Path::new(contentvec_path), cfg)?;
        let mut cv_session = cv_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX ContentVec session mutex poisoned".to_string()))?;
        let effective_index_rate = req
            .index_rate
            .unwrap_or(cfg.rvc_index_rate);
        let effective_index_rate = if effective_index_rate.is_finite() {
            effective_index_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let feature_index = if effective_index_rate > 1e-4 {
            let idx_path = req
                .rvc_index_path
                .map(Path::to_path_buf)
                .or_else(|| cfg.rvc_index_path.as_deref().map(PathBuf::from));
            if let Some(p) = idx_path {
                Some(RvcFeatureIndex::load(&p)?)
            } else {
                None
            }
        } else {
            None
        };
        let rmvpe_arc = if req.f0_override_10ms.is_none() {
            let rmvpe_path = cfg.rmvpe_model_path.as_deref().ok_or_else(|| {
                CoreError::ModelNotFound("local_onnx.rmvpe_model_path is not configured".to_string())
            })?;
            Some(acquire_cached_session(&env, Path::new(rmvpe_path), cfg)?.0)
        } else {
            None
        };
        let mut rmvpe_session = match rmvpe_arc.as_ref() {
            Some(arc) => Some(
                arc.lock()
                    .map_err(|_| CoreError::Other("local ONNX RMVPE session mutex poisoned".to_string()))?,
            ),
            None => None,
        };
        let (rvc_arc, ep_label) = acquire_cached_session(&env, &rvc_path, cfg)?;
        let mut rvc_session = rvc_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX RVC session mutex poisoned".to_string()))?;
        let num_inputs = rvc_session.inputs().len();
        let speaker_id = req.speaker_id.unwrap_or(cfg.rvc_speaker_id).max(0);
        let rvc_sr = cfg.rvc_sample_rate.max(16_000);
        let sr_scale = rvc_sr as f64 / CONTENTVEC_SAMPLE_RATE as f64;
        let expected_out_len = ((mono_16k.len() as f64 * sr_scale).round() as usize).max(1);

        let mut accum = vec![0.0_f32; expected_out_len];
        let mut weight = vec![0.0_f32; expected_out_len];
        let mut total_cv_frames = 0usize;
        let mut total_rvc_frames = 0usize;

        for win in &windows {
            let chunk_16k_slice = &mono_16k[win.start_16k..win.end_16k];
            let (mut cv_feats, cv_frames, hidden_dim) =
                run_contentvec_session(&mut cv_session, chunk_16k_slice)?;
            if let Some(ref idx) = feature_index {
                idx.blend_features_in_place(
                    &mut cv_feats,
                    hidden_dim,
                    effective_index_rate,
                    RVC_INDEX_DEFAULT_K,
                )?;
            }
            let rvc_frames = cv_frames.saturating_mul(2).max(1);
            let phone_flat = upsample_contentvec_2x(&cv_feats, cv_frames, hidden_dim, rvc_frames);
            drop(cv_feats);

            let owned_f0 = if let Some(ref mut rmvpe) = rmvpe_session {
                Some(run_rmvpe_session_16k(rmvpe, chunk_16k_slice)?.0)
            } else {
                None
            };
            let f0_slice: &[f32] = if let Some(override_f0) = req.f0_override_10ms {
                let f0_start = (win.start_16k / RMVPE_HOP_LENGTH).min(override_f0.len());
                let f0_end = win
                    .end_16k
                    .div_ceil(RMVPE_HOP_LENGTH)
                    .min(override_f0.len())
                    .max(f0_start);
                &override_f0[f0_start..f0_end]
            } else {
                owned_f0.as_deref().unwrap_or(&[])
            };
            let (pitch_coarse, pitchf) =
                prepare_rvc_pitch_tensors(f0_slice, req.semitone_shift, rvc_frames);
            drop(owned_f0);

            let phone_tensor = Tensor::from_array(([1usize, rvc_frames, hidden_dim], phone_flat))
                .map_err(|e| CoreError::Other(format!("ort RVC phone tensor failed: {e}")))?;
            let phone_len_tensor = Tensor::from_array(([1usize], vec![rvc_frames as i64]))
                .map_err(|e| CoreError::Other(format!("ort RVC phone_lengths tensor failed: {e}")))?;
            let pitch_tensor = Tensor::from_array(([1usize, rvc_frames], pitch_coarse))
                .map_err(|e| CoreError::Other(format!("ort RVC pitch tensor failed: {e}")))?;
            let pitchf_tensor = Tensor::from_array(([1usize, rvc_frames], pitchf))
                .map_err(|e| CoreError::Other(format!("ort RVC pitchf tensor failed: {e}")))?;
            let ds_tensor = Tensor::from_array(([1usize], vec![speaker_id]))
                .map_err(|e| CoreError::Other(format!("ort RVC ds tensor failed: {e}")))?;

            let outputs = if num_inputs >= 6 {
                let rnd_flat = deterministic_rvc_rnd_tensor(RVC_RND_CHANNELS, rvc_frames);
                let rnd_tensor =
                    Tensor::from_array(([1usize, RVC_RND_CHANNELS, rvc_frames], rnd_flat))
                        .map_err(|e| CoreError::Other(format!("ort RVC rnd tensor failed: {e}")))?;
                rvc_session
                    .run(ort::inputs![
                        phone_tensor,
                        phone_len_tensor,
                        pitch_tensor,
                        pitchf_tensor,
                        ds_tensor,
                        rnd_tensor
                    ])
                    .map_err(|e| CoreError::Other(format!("ort RVC v2 inference failed: {e}")))?
            } else {
                rvc_session
                    .run(ort::inputs![
                        phone_tensor,
                        phone_len_tensor,
                        pitch_tensor,
                        pitchf_tensor,
                        ds_tensor
                    ])
                    .map_err(|e| CoreError::Other(format!("ort RVC v2 inference failed: {e}")))?
            };

            if outputs.len() == 0 {
                return Err(CoreError::Other(
                    "RVC v2 ONNX model returned zero outputs".to_string(),
                ));
            }
            let (_out_shape, out_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| CoreError::Other(format!("ort RVC v2 output extract failed: {e}")))?;
            if out_data.is_empty() {
                return Err(CoreError::Other(
                    "RVC v2 ONNX model produced empty waveform".to_string(),
                ));
            }

            let dst_start = (win.start_16k as f64 * sr_scale).round() as usize;
            let fade_in = (win.fade_in_16k as f64 * sr_scale).round() as usize;
            let fade_out = (win.fade_out_16k as f64 * sr_scale).round() as usize;
            overlap_add_rvc_chunk(&mut accum, &mut weight, out_data, dst_start, fade_in, fade_out);

            total_cv_frames = total_cv_frames.saturating_add(cv_frames);
            total_rvc_frames = total_rvc_frames.saturating_add(rvc_frames);
        }

        drop(mono_16k);
        normalize_overlap_add_in_place(&mut accum, &weight);
        drop(weight);

        let mut out_buf = AudioBuffer::from_planar(rvc_sr, vec![accum.clone(), accum])?;
        out_buf.sanitize_and_remove_dc();
        let final_buf = if rvc_sr != input.sample_rate {
            resample_buffer(&out_buf, input.sample_rate)?
        } else {
            out_buf
        };

        Ok(LocalOnnxRvcResult {
            audio: final_buf,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            backend: format!("local-onnx:rvc_v2:{ep_label}"),
            contentvec_frames: total_cv_frames,
            rvc_frames: total_rvc_frames,
        })
    }

    /// Run pure-Rust chunked Hann overlap-add neural bandwidth extension (Apollo / FlashSR ONNX)
    /// to restore high-frequency air and harmonics (16–24 kHz) on lossy or narrowband vocal audio.
    ///
    /// Supports both 2D `[1, T]` (FlashSR-style mono) and 3D `[1, C, T]` (Apollo-style mono/stereo)
    /// waveform ONNX graphs while reusing the global LRU `SESSION_POOL`.
    pub fn enhance_bandwidth_local_onnx(
        input: &AudioBuffer,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxBweResult, CoreError> {
        let t0 = Instant::now();
        if !cfg.enabled {
            return Err(CoreError::Other(
                "local ONNX backend is disabled; enable via `veora onnx configure --enable`"
                    .to_string(),
            ));
        }
        let model_path = cfg.bwe_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound("local_onnx.bwe_model_path is not configured".to_string())
        })?;
        if input.num_frames() == 0 {
            return Err(CoreError::Other(
                "cannot run bandwidth extension on empty audio buffer".to_string(),
            ));
        }

        let input_cutoff_hz = veora_dsp::estimate_effective_bandwidth_hz(input);
        let env = get_or_init_ort_env(cfg)?;
        let (session_arc, ep_label) = acquire_cached_session(&env, Path::new(model_path), cfg)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX BWE session mutex poisoned".to_string()))?;

        // Inspect input rank and optional fixed channel / time dims.
        let mut input_rank = 3usize;
        let mut expected_model_channels: Option<usize> = None;
        let mut fixed_chunk_samples: Option<usize> = None;
        if let Some(first_input) = session.inputs().first() {
            if let ValueType::Tensor { shape, .. } = first_input.dtype() {
                input_rank = shape.len();
                if shape.len() == 3 {
                    if shape[1] > 0 {
                        expected_model_channels = Some(shape[1] as usize);
                    }
                    if shape[2] > 0 {
                        fixed_chunk_samples = Some(shape[2] as usize);
                    }
                } else if shape.len() == 2 && shape[1] > 0 {
                    fixed_chunk_samples = Some(shape[1] as usize);
                }
            }
        }

        let bwe_sr = cfg.bwe_sample_rate.clamp(16_000, 96_000);
        let resampled_owned = if input.sample_rate != bwe_sr {
            Some(resample_buffer(input, bwe_sr)?)
        } else {
            None
        };
        let work_buf: &AudioBuffer = resampled_owned.as_ref().unwrap_or(input);
        let total_frames = work_buf.num_frames();
        let num_channels = work_buf.channels.len().max(1);

        let chunk_secs = if cfg.bwe_chunk_secs.is_finite() {
            cfg.bwe_chunk_secs.clamp(2.0, 30.0)
        } else {
            default_bwe_chunk_secs()
        };
        let overlap_secs = if cfg.bwe_overlap_secs.is_finite() {
            cfg.bwe_overlap_secs.clamp(0.1, (chunk_secs * 0.25).max(0.1))
        } else {
            default_bwe_overlap_secs()
        };
        let chunk_samples = fixed_chunk_samples
            .unwrap_or_else(|| ((chunk_secs * bwe_sr as f32).round() as usize).max(4096));
        let overlap_samples = ((overlap_secs * bwe_sr as f32).round() as usize)
            .min(chunk_samples / 4)
            .max(256.min(chunk_samples / 4));

        let windows = plan_rvc_chunk_windows(total_frames, chunk_samples, overlap_samples);
        let is_stereo_model = input_rank == 3 && expected_model_channels == Some(2);
        let acc_channels = if is_stereo_model { 2 } else { num_channels };
        let mut out_channels: Vec<Vec<f32>> = vec![vec![0.0_f32; total_frames]; acc_channels];
        let mut weights: Vec<Vec<f32>> = vec![vec![0.0_f32; total_frames]; acc_channels];
        let mut chunks_processed = 0usize;

        if is_stereo_model {
            let stereo = work_buf.to_stereo();
            for win in &windows {
                let win_len = win.end_16k - win.start_16k;
                let run_len = fixed_chunk_samples.unwrap_or(win_len);
                let mut planar = vec![0.0_f32; 2 * run_len];
                let ch_l = prepare_bwe_chunk_input(&stereo.channels[0], win.start_16k, win.end_16k);
                let ch_r = prepare_bwe_chunk_input(&stereo.channels[1], win.start_16k, win.end_16k);
                planar[..win_len].copy_from_slice(&ch_l);
                planar[run_len..run_len + win_len].copy_from_slice(&ch_r);

                let tensor = Tensor::from_array(([1usize, 2, run_len], planar))
                    .map_err(|e| CoreError::Other(format!("ort BWE stereo input tensor failed: {e}")))?;
                let outputs = session
                    .run(ort::inputs![tensor])
                    .map_err(|e| CoreError::Other(format!("ort BWE stereo inference failed: {e}")))?;
                if outputs.len() == 0 {
                    return Err(CoreError::Other("BWE ONNX model returned zero outputs".to_string()));
                }
                let (_, data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| CoreError::Other(format!("ort BWE output extract failed: {e}")))?;
                if data.len() < 2 * win_len {
                    return Err(CoreError::Other(format!(
                        "BWE stereo ONNX output too short: got {}, expected >= {}",
                        data.len(),
                        2 * win_len
                    )));
                }
                let stride = (data.len() / 2).max(win_len);
                let out_l = reconcile_bwe_chunk_output(&data[..stride], win_len);
                let out_r = reconcile_bwe_chunk_output(&data[stride..], win_len);
                overlap_add_rvc_chunk(
                    &mut out_channels[0],
                    &mut weights[0],
                    &out_l,
                    win.start_16k,
                    win.fade_in_16k,
                    win.fade_out_16k,
                );
                overlap_add_rvc_chunk(
                    &mut out_channels[1],
                    &mut weights[1],
                    &out_r,
                    win.start_16k,
                    win.fade_in_16k,
                    win.fade_out_16k,
                );
                chunks_processed += 1;
            }
            normalize_overlap_add_in_place(&mut out_channels[0], &weights[0]);
            normalize_overlap_add_in_place(&mut out_channels[1], &weights[1]);
        } else {
            for ch in 0..num_channels {
                for win in &windows {
                    let win_len = win.end_16k - win.start_16k;
                    let run_len = fixed_chunk_samples.unwrap_or(win_len);
                    let mut chunk_in = vec![0.0_f32; run_len];
                    let clean =
                        prepare_bwe_chunk_input(&work_buf.channels[ch], win.start_16k, win.end_16k);
                    chunk_in[..win_len].copy_from_slice(&clean);

                    let outputs = if input_rank == 2 {
                        let tensor = Tensor::from_array(([1usize, run_len], chunk_in))
                            .map_err(|e| CoreError::Other(format!("ort BWE 2D input tensor failed: {e}")))?;
                        session
                            .run(ort::inputs![tensor])
                            .map_err(|e| CoreError::Other(format!("ort BWE 2D inference failed: {e}")))?
                    } else {
                        let tensor = Tensor::from_array(([1usize, 1, run_len], chunk_in))
                            .map_err(|e| CoreError::Other(format!("ort BWE 3D input tensor failed: {e}")))?;
                        session
                            .run(ort::inputs![tensor])
                            .map_err(|e| CoreError::Other(format!("ort BWE 3D inference failed: {e}")))?
                    };
                    if outputs.len() == 0 {
                        return Err(CoreError::Other("BWE ONNX model returned zero outputs".to_string()));
                    }
                    let (_, data) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| CoreError::Other(format!("ort BWE output extract failed: {e}")))?;
                    let chunk_out = reconcile_bwe_chunk_output(data, win_len);
                    overlap_add_rvc_chunk(
                        &mut out_channels[ch],
                        &mut weights[ch],
                        &chunk_out,
                        win.start_16k,
                        win.fade_in_16k,
                        win.fade_out_16k,
                    );
                    chunks_processed += 1;
                }
                normalize_overlap_add_in_place(&mut out_channels[ch], &weights[ch]);
            }
        }

        let mut enhanced = AudioBuffer {
            sample_rate: bwe_sr,
            channels: if is_stereo_model && input.channels.len() == 1 {
                // Preserve mono input channel layout when a stereo BWE graph was used on mono vocals.
                let mono: Vec<f32> = out_channels[0]
                    .iter()
                    .zip(out_channels[1].iter())
                    .map(|(&l, &r)| 0.5 * (l + r))
                    .collect();
                vec![mono]
            } else {
                out_channels
            },
        };
        if enhanced.sample_rate != veora_dsp::INTERNAL_SAMPLE_RATE {
            enhanced = resample_buffer(&enhanced, veora_dsp::INTERNAL_SAMPLE_RATE)?;
        }
        let output_cutoff_hz = veora_dsp::estimate_effective_bandwidth_hz(&enhanced);

        Ok(LocalOnnxBweResult {
            audio: enhanced,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            backend: format!("local-onnx:bwe:{ep_label}"),
            chunks_processed,
            input_cutoff_hz,
            output_cutoff_hz,
        })
    }

    /// Decode an audio file, apply local ONNX neural bandwidth extension, and export 24-bit 48 kHz WAV.
    pub fn enhance_wav_file_bandwidth_local_onnx(
        input_path: &Path,
        output_path: &Path,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxBweResult, CoreError> {
        let buf = decode_audio_file(input_path)?;
        let res = enhance_bandwidth_local_onnx(&buf, cfg)?;
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        export_wav(&res.audio, output_path, WavBitDepth::Int24, res.audio.sample_rate)?;
        Ok(res)
    }

    /// Run pure-Rust Local ONNX Wav2Vec2 / HuBERT / MMS CTC forced alignment on an in-memory
    /// vocal [`AudioBuffer`] and plain-text lyrics (with optional `[A]`/`[B]`/`[合]` tags).
    ///
    /// Returns millisecond-accurate `ParsedLyrics`, LRC/SRT text, per-token spans, and a merged
    /// unvoiced-consonant protection mask for Mode 1/3 pitch tuning & surgical repair.
    pub fn align_lyrics_local_onnx(
        vocal: &AudioBuffer,
        plain_lyrics: &str,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxCtcAlignResult, CoreError> {
        let t0 = Instant::now();
        if !cfg.enabled {
            return Err(CoreError::Other(
                "local ONNX backend is disabled; enable via `veora onnx configure --enable`"
                    .to_string(),
            ));
        }
        let model_path = cfg.ctc_align_model_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound(
                "local_onnx.ctc_align_model_path is not configured (configure a Wav2Vec2/HuBERT CTC `.onnx` checkpoint)"
                    .to_string(),
            )
        })?;
        let vocab_path = cfg.ctc_vocab_path.as_deref().ok_or_else(|| {
            CoreError::ModelNotFound(
                "local_onnx.ctc_vocab_path is not configured (configure matching `vocab.json` or `vocab.txt`)"
                    .to_string(),
            )
        })?;
        if vocal.num_frames() == 0 {
            return Err(CoreError::Other(
                "cannot run CTC forced alignment on empty vocal buffer".to_string(),
            ));
        }
        if plain_lyrics.trim().is_empty() {
            return Err(CoreError::Other(
                "cannot run CTC forced alignment on empty lyrics".to_string(),
            ));
        }

        let vocab = CtcVocabulary::load_file(Path::new(vocab_path))?;
        let resampled_16k = if vocal.sample_rate != CTC_ALIGN_SAMPLE_RATE {
            Some(resample_buffer(vocal, CTC_ALIGN_SAMPLE_RATE)?)
        } else {
            None
        };
        let work_buf = resampled_16k.as_ref().unwrap_or(vocal);
        let n_16k = work_buf.num_frames();
        let mut mono_16k = vec![0.0_f32; n_16k];
        if work_buf.channels.len() >= 2 {
            let l = &work_buf.channels[0];
            let r = &work_buf.channels[1];
            for i in 0..n_16k {
                let s = 0.5 * (l[i] + r[i]);
                mono_16k[i] = if s.is_finite() { s } else { 0.0 };
            }
        } else if let Some(ch0) = work_buf.channels.first() {
            for (dst, &s) in mono_16k.iter_mut().zip(ch0.iter()) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        }
        drop(resampled_16k);

        // Wav2Vec2 / HuBERT canonical zero-mean unit-variance waveform normalization.
        let mean = mono_16k.iter().map(|&x| x as f64).sum::<f64>() / (n_16k.max(1) as f64);
        let var = mono_16k
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (n_16k.max(1) as f64);
        let inv_std = (1.0 / (var + 1e-7).sqrt()) as f32;
        let mean_f = mean as f32;
        for s in &mut mono_16k {
            *s = (*s - mean_f) * inv_std;
        }

        let env = get_or_init_ort_env(cfg)?;
        let (session_arc, ep_label) = acquire_cached_session(&env, Path::new(model_path), cfg)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| CoreError::Other("local ONNX CTC session mutex poisoned".to_string()))?;

        // Process in bounded 30-second chunks to avoid O(T^2) self-attention memory blowup on long songs.
        let chunk_samples = 30 * CTC_ALIGN_SAMPLE_RATE as usize;
        let mut all_logits: Vec<f32> = Vec::new();
        let mut total_frames: usize = 0;
        let mut detected_vocab: usize = 0;

        let mut offset = 0usize;
        while offset < n_16k {
            let end = (offset + chunk_samples).min(n_16k);
            let chunk = mono_16k[offset..end].to_vec();
            let chunk_len = chunk.len();
            if chunk_len < 400 {
                break;
            }
            let tensor = Tensor::from_array(([1usize, chunk_len], chunk))
                .map_err(|e| CoreError::Other(format!("ort CTC input tensor failed: {e}")))?;
            let outputs = session
                .run(ort::inputs![tensor])
                .map_err(|e| CoreError::Other(format!("ort CTC inference failed: {e}")))?;
            if outputs.len() == 0 {
                return Err(CoreError::Other(
                    "CTC ONNX model returned zero outputs".to_string(),
                ));
            }
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| CoreError::Other(format!("ort CTC output extract failed: {e}")))?;
            let (t_chunk, v_chunk) = match shape.len() {
                3 => (shape[1].max(0) as usize, shape[2].max(0) as usize),
                2 => (shape[0].max(0) as usize, shape[1].max(0) as usize),
                other => {
                    return Err(CoreError::Other(format!(
                        "unexpected CTC ONNX output rank {other} (expected [1, T, V] or [T, V])"
                    )));
                }
            };
            if t_chunk == 0 || v_chunk == 0 || data.len() < t_chunk * v_chunk {
                return Err(CoreError::Other(format!(
                    "malformed CTC ONNX logits shape [{t_chunk}, {v_chunk}] (len={})",
                    data.len()
                )));
            }
            if detected_vocab == 0 {
                detected_vocab = v_chunk;
            } else if detected_vocab != v_chunk {
                return Err(CoreError::Other(format!(
                    "inconsistent CTC vocab dim across chunks: {detected_vocab} vs {v_chunk}"
                )));
            }
            all_logits.extend_from_slice(&data[..t_chunk * v_chunk]);
            total_frames += t_chunk;
            offset = end;
        }
        drop(session);
        drop(mono_16k);

        if total_frames == 0 || detected_vocab == 0 {
            return Err(CoreError::Other(
                "CTC ONNX model produced zero alignment frames".to_string(),
            ));
        }
        let actual_stride_ms = ((n_16k as f64 / CTC_ALIGN_SAMPLE_RATE as f64) * 1000.0
            / total_frames as f64) as f32;
        let stride_ms = if actual_stride_ms.is_finite() && (5.0..=100.0).contains(&actual_stride_ms) {
            actual_stride_ms
        } else {
            cfg.ctc_frame_stride_ms
        };

        let mut res = ctc_viterbi_forced_align(
            &all_logits,
            total_frames,
            detected_vocab,
            stride_ms,
            plain_lyrics,
            &vocab,
        )?;
        res.elapsed_ms = t0.elapsed().as_millis() as u64;
        res.backend = format!("local-onnx:ctc-align:{ep_label}");
        Ok(res)
    }

    /// Decode a vocal audio file and run local ONNX CTC forced alignment against plain-text lyrics.
    pub fn align_wav_file_lyrics_local_onnx(
        audio_path: &Path,
        plain_lyrics: &str,
        cfg: &LocalOnnxConfig,
    ) -> Result<LocalOnnxCtcAlignResult, CoreError> {
        let buf = decode_audio_file(audio_path)?;
        align_lyrics_local_onnx(&buf, plain_lyrics, cfg)
    }
}

#[cfg(feature = "local-onnx")]
pub use runtime::{
    align_lyrics_local_onnx, align_wav_file_lyrics_local_onnx, convert_vocal_rvc_local_onnx,
    enhance_bandwidth_local_onnx, enhance_wav_file_bandwidth_local_onnx,
    extract_contentvec_local_onnx, extract_f0_rmvpe_local_onnx, separate_stems_local_onnx,
    separate_wav_file_local_onnx,
};

#[cfg(not(feature = "local-onnx"))]
pub fn separate_stems_local_onnx(
    _input: &AudioBuffer,
    _cfg: &LocalOnnxConfig,
) -> Result<(AudioBuffer, AudioBuffer, String), CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` or use a remote studio neural node."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn separate_wav_file_local_onnx(
    _req: &NeuralSeparateRequest,
    _cfg: &LocalOnnxConfig,
) -> Result<NeuralSeparateResponse, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` or use a remote studio neural node."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn extract_f0_rmvpe_local_onnx(
    _mono_audio: &[f32],
    _sample_rate: u32,
    _target_hop_samples: usize,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxF0Result, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` or use a remote studio neural node."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn extract_contentvec_local_onnx(
    _mono_16k: &[f32],
    _cfg: &LocalOnnxConfig,
) -> Result<(Vec<f32>, usize, usize, String), CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` or use a remote studio neural node."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn convert_vocal_rvc_local_onnx(
    _input: &AudioBuffer,
    _req: &LocalOnnxRvcRequest<'_>,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxRvcResult, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` or use a remote studio neural node."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn enhance_bandwidth_local_onnx(
    _input: &AudioBuffer,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxBweResult, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` and configure an Apollo/FlashSR `.onnx` checkpoint for neural bandwidth extension."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn enhance_wav_file_bandwidth_local_onnx(
    _input_path: &Path,
    _output_path: &Path,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxBweResult, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` and configure an Apollo/FlashSR `.onnx` checkpoint for neural bandwidth extension."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn align_lyrics_local_onnx(
    _vocal: &AudioBuffer,
    _plain_lyrics: &str,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxCtcAlignResult, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` and configure a Wav2Vec2/HuBERT CTC `.onnx` checkpoint + `vocab.json` for forced lyric alignment."
            .to_string(),
    ))
}

#[cfg(not(feature = "local-onnx"))]
pub fn align_wav_file_lyrics_local_onnx(
    _audio_path: &Path,
    _plain_lyrics: &str,
    _cfg: &LocalOnnxConfig,
) -> Result<LocalOnnxCtcAlignResult, CoreError> {
    Err(CoreError::Other(
        "local-onnx feature is not compiled into this binary; rebuild with `--features local-onnx` and configure a Wav2Vec2/HuBERT CTC `.onnx` checkpoint + `vocab.json` for forced lyric alignment."
            .to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmvpe_salience_decoder_recovers_exact_a4_and_c4_and_unvoiced_silence() {
        // 3 frames x 360 bins: frame 0 = A4 (440 Hz), frame 1 = C4 (261.6256 Hz), frame 2 = silence
        let mut salience = vec![0.0_f32; 3 * RMVPE_N_CLASS];

        let hz_to_bin = |hz: f32| -> usize {
            let cents = 1200.0 * (hz / 10.0).log2();
            ((cents - RMVPE_CENT_OFFSET) / RMVPE_CENT_STEP)
                .round()
                .clamp(0.0, (RMVPE_N_CLASS - 1) as f32) as usize
        };

        let a4_bin = hz_to_bin(440.0);
        salience[a4_bin] = 0.95;

        let c4_bin = hz_to_bin(261.6256);
        salience[RMVPE_N_CLASS + c4_bin] = 0.90;

        // Frame 2 stays below RMVPE_DEFAULT_THRESHOLD (0.03)
        salience[2 * RMVPE_N_CLASS + a4_bin] = 0.015;

        let (f0, conf) = decode_rmvpe_salience(&salience, 3, RMVPE_DEFAULT_THRESHOLD);
        assert_eq!(f0.len(), 3);
        assert!(
            (f0[0] - 440.0).abs() < 3.0,
            "expected ~440 Hz for A4 bin {a4_bin}, got {}",
            f0[0]
        );
        assert!(
            (f0[1] - 261.63).abs() < 2.5,
            "expected ~261.63 Hz for C4 bin {c4_bin}, got {}",
            f0[1]
        );
        assert_eq!(f0[2], 0.0, "below-threshold frame must decode as unvoiced 0.0 Hz");
        assert!(conf[0] > 0.9);
        assert!(conf[2] < RMVPE_DEFAULT_THRESHOLD);
    }

    #[test]
    fn rmvpe_log_mel_pads_to_multiple_of_32_and_is_finite() {
        let sr = RMVPE_SAMPLE_RATE as f32;
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.35 * (2.0 * PI * 440.0 * i as f32 / sr).sin())
            .collect();
        let (mel, orig_frames, padded_frames) = compute_rmvpe_log_mel(&samples);
        assert_eq!(orig_frames, 101);
        assert_eq!(padded_frames % 32, 0);
        assert!(padded_frames >= orig_frames);
        assert_eq!(mel.len(), RMVPE_N_MELS * padded_frames);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn local_onnx_config_roundtrip_and_honest_fail_closed_probe() {
        let tmp = std::env::temp_dir().join(format!("veora-local-onnx-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&tmp).unwrap();

        let cfg = LocalOnnxConfig {
            enabled: true,
            ort_dylib_path: Some(tmp.join("missing_ort.so").to_string_lossy().to_string()),
            separator_model_path: Some(tmp.join("missing_sep.onnx").to_string_lossy().to_string()),
            rmvpe_model_path: Some(tmp.join("missing_rmvpe.onnx").to_string_lossy().to_string()),
            contentvec_model_path: Some(
                tmp.join("missing_contentvec.onnx").to_string_lossy().to_string(),
            ),
            rvc_model_path: Some(tmp.join("missing_rvc.onnx").to_string_lossy().to_string()),
            execution_provider: LocalOnnxExecutionProvider::Cuda,
            ..LocalOnnxConfig::default()
        };
        cfg.save(&tmp).unwrap();
        let loaded = LocalOnnxConfig::load(&tmp).unwrap();
        assert!(loaded.enabled);
        assert_eq!(loaded.execution_provider, LocalOnnxExecutionProvider::Cuda);
        assert_eq!(loaded.rvc_sample_rate, 48_000);

        let status = probe_local_onnx(&loaded);
        assert!(!status.ort_dylib_exists);
        assert!(!status.separator_model_ready);
        assert!(!status.rmvpe_model_ready);
        assert!(!status.contentvec_model_ready);
        assert!(!status.rvc_model_ready);
        assert!(!status.can_run_separator());
        assert!(!status.can_run_rmvpe());
        assert!(!status.can_run_contentvec());
        assert!(!status.can_run_rvc());
        assert!(!status.can_run_rvc_with_override(None));
        assert!(!status.warnings.is_empty());

        let dummy_buf = AudioBuffer::zeros(48_000, 2, 480).unwrap();
        assert!(separate_stems_local_onnx(&dummy_buf, &loaded).is_err());
        assert!(extract_f0_rmvpe_local_onnx(&vec![0.0_f32; 480], 48_000, 480, &loaded).is_err());
        assert!(extract_contentvec_local_onnx(&vec![0.0_f32; 480], &loaded).is_err());
        assert!(
            convert_vocal_rvc_local_onnx(&dummy_buf, &LocalOnnxRvcRequest::default(), &loaded)
                .is_err()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rvc_f0_coarse_quantizer_matches_mel_bins_and_unvoiced_contract() {
        let f0 = vec![0.0_f32, -10.0, f32::NAN, 50.0, 440.0, 1100.0, 2500.0];
        let coarse = quantize_rvc_f0_coarse(&f0);
        assert_eq!(coarse.len(), f0.len());
        // Unvoiced / non-finite / min boundary map to 1
        assert_eq!(coarse[0], 1);
        assert_eq!(coarse[1], 1);
        assert_eq!(coarse[2], 1);
        assert_eq!(coarse[3], 1);
        // A4 (440 Hz) lands strictly in the interior (expected ~136 on RVC Mel scale)
        assert!(coarse[4] > 110 && coarse[4] < 165, "unexpected A4 bin {}", coarse[4]);
        // Max and above-max saturate cleanly at 255
        assert_eq!(coarse[5], 255);
        assert_eq!(coarse[6], 255);
    }

    #[test]
    fn contentvec_2x_upsampler_and_pitch_tensor_alignment_sanitize_nan() {
        let feats = vec![1.0_f32, f32::NAN, 3.0, f32::INFINITY];
        let up = upsample_contentvec_2x(&feats, 2, 2, 4);
        assert_eq!(up, vec![1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 3.0, 0.0]);

        let (coarse, pitchf) =
            prepare_rvc_pitch_tensors(&[220.0, 0.0, f32::NAN, 220.0], 12.0, 8);
        assert_eq!(coarse.len(), 8);
        assert_eq!(pitchf.len(), 8);
        assert!(pitchf.iter().all(|v| v.is_finite() && *v >= 0.0));
        // +12 semitones doubles 220 Hz -> 440 Hz
        assert!((pitchf[0] - 440.0).abs() < 1.0, "got {}", pitchf[0]);
        assert!(coarse[0] > 110 && coarse[0] < 165);

        let rnd = deterministic_rvc_rnd_tensor(RVC_RND_CHANNELS, 4);
        assert_eq!(rnd.len(), RVC_RND_CHANNELS * 4);
        assert!(rnd.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn red_team_rmvpe_decoder_and_log_mel_survive_nan_inf_and_truncated_salience() {
        let poisoned_audio = vec![0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25];
        let (mel, orig, padded) = compute_rmvpe_log_mel(&poisoned_audio);
        assert_eq!(padded % 32, 0);
        assert!(padded >= orig);
        assert!(mel.iter().all(|v| v.is_finite()));

        // Truncated & NaN-poisoned salience must never panic or emit NaN F0/confidence.
        let mut bad_salience = vec![f32::NAN; RMVPE_N_CLASS + 10];
        bad_salience[10] = f32::INFINITY;
        let (f0, conf) = decode_rmvpe_salience(&bad_salience, 3, RMVPE_DEFAULT_THRESHOLD);
        assert_eq!(f0.len(), 3);
        assert!(f0.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(conf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rvc_chunk_planner_covers_short_and_long_tracks_with_exact_overlap() {
        assert!(plan_rvc_chunk_windows(0, 320_000, 32_000).is_empty());

        // Short 12s vocal executes in a single zero-fade pass
        let short = plan_rvc_chunk_windows(12 * 16_000, 20 * 16_000, 2 * 16_000);
        assert_eq!(short.len(), 1);
        assert_eq!(short[0].start_16k, 0);
        assert_eq!(short[0].end_16k, 12 * 16_000);
        assert_eq!(short[0].fade_in_16k, 0);
        assert_eq!(short[0].fade_out_16k, 0);

        // 4-minute (240s) vocal splits into bounded 20s chunks with exact matching overlap ramps
        let total = 240 * 16_000;
        let chunk = 20 * 16_000;
        let overlap = 2 * 16_000;
        let long = plan_rvc_chunk_windows(total, chunk, overlap);
        assert!(long.len() >= 13);
        assert_eq!(long.first().unwrap().start_16k, 0);
        assert_eq!(long.last().unwrap().end_16k, total);
        for w in &long {
            assert!(w.end_16k - w.start_16k <= chunk);
        }
        for pair in long.windows(2) {
            assert_eq!(pair[0].fade_out_16k, pair[1].fade_in_16k);
            assert!(pair[0].fade_out_16k >= overlap);
            assert_eq!(pair[0].end_16k - pair[1].start_16k, pair[0].fade_out_16k);
        }
    }

    #[test]
    fn rvc_chunk_hann_overlap_add_reconstructs_sine_with_zero_seam_error() {
        let sr = 48_000usize;
        let total_16k = 45 * 16_000;
        let windows = plan_rvc_chunk_windows(total_16k, 20 * 16_000, 2 * 16_000);
        assert_eq!(windows.len(), 3);

        let scale = 3usize; // 48 kHz / 16 kHz
        let total_48k = total_16k * scale;
        let ref_sig: Vec<f32> = (0..total_48k)
            .map(|i| 0.42 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();

        let mut accum = vec![0.0_f32; total_48k];
        let mut weight = vec![0.0_f32; total_48k];
        for w in &windows {
            let s48 = w.start_16k * scale;
            let e48 = w.end_16k * scale;
            overlap_add_rvc_chunk(
                &mut accum,
                &mut weight,
                &ref_sig[s48..e48],
                s48,
                w.fade_in_16k * scale,
                w.fade_out_16k * scale,
            );
        }
        normalize_overlap_add_in_place(&mut accum, &weight);

        let max_err = accum
            .iter()
            .zip(ref_sig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "expected seamless Hann overlap-add reconstruction (<1e-5), got max_err={max_err}"
        );
    }

    #[test]
    fn rvc_chunk_planner_avoids_triple_overlap_and_preserves_unity_gain_on_short_tail() {
        // 620,000 samples (38.75s) with 20s chunk and 2s overlap would previously pull W2 back to
        // 300,000, overlapping W0 [0..320,000] and breaking W1's disjoint fade ramps.
        let total_16k = 620_000usize;
        let chunk = 20 * 16_000;
        let overlap = 2 * 16_000;
        let windows = plan_rvc_chunk_windows(total_16k, chunk, overlap);
        assert_eq!(windows.len(), 3);
        assert!(
            windows[2].start_16k >= windows[0].end_16k,
            "triple overlap detected: W0.end={} > W2.start={}",
            windows[0].end_16k,
            windows[2].start_16k
        );
        for w in &windows {
            assert!(
                w.fade_in_16k + w.fade_out_16k <= w.end_16k - w.start_16k,
                "fade ramps must remain disjoint inside chunk: {w:?}"
            );
        }

        // Verify unity-gain sine reconstruction with zero seam error across all 3 windows.
        let sr = 16_000usize;
        let ref_sig: Vec<f32> = (0..total_16k)
            .map(|i| 0.38 * (2.0 * PI * 330.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut accum = vec![0.0_f32; total_16k];
        let mut weight = vec![0.0_f32; total_16k];
        for w in &windows {
            overlap_add_rvc_chunk(
                &mut accum,
                &mut weight,
                &ref_sig[w.start_16k..w.end_16k],
                w.start_16k,
                w.fade_in_16k,
                w.fade_out_16k,
            );
        }
        normalize_overlap_add_in_place(&mut accum, &weight);
        let max_err = accum
            .iter()
            .zip(ref_sig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "expected <1e-5 reconstruction on short-tail track, got max_err={max_err}"
        );
    }

    #[test]
    fn rvc_feature_index_vri1_and_npy_roundtrip_and_knn_blending() {
        let tmp = std::env::temp_dir().join(format!("veora_vri1_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        // Build a 3-vector 4-D feature bank where vector 0 = [1,0,0,0], vector 1 = [0,1,0,0], vector 2 = [0,0,1,0].
        let bank = vec![
            1.0_f32, 0.0, 0.0, 0.0, // v0
            0.0, 1.0, 0.0, 0.0,     // v1
            0.0, 0.0, 1.0, 0.0,     // v2
        ];
        let idx = RvcFeatureIndex::from_vectors(bank.clone(), 4).unwrap();
        assert_eq!(idx.num_vectors(), 3);
        assert_eq!(idx.dim(), 4);

        // 1) Roundtrip .veora_index (VRI1)
        let vri_path = tmp.join("singer.veora_index");
        idx.save_veora_index(&vri_path).unwrap();
        let loaded_vri = RvcFeatureIndex::load(&vri_path).unwrap();
        assert_eq!(loaded_vri.num_vectors(), 3);
        assert_eq!(loaded_vri.dim(), 4);

        // 2) Load NumPy .npy v1.0 2D float32 C-order matrix
        let header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }\n";
        let mut npy_bytes = Vec::new();
        npy_bytes.extend_from_slice(NPY_MAGIC);
        npy_bytes.push(1);
        npy_bytes.push(0);
        npy_bytes.extend_from_slice(&(header_dict.len() as u16).to_le_bytes());
        npy_bytes.extend_from_slice(header_dict.as_bytes());
        for &v in &bank {
            npy_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let npy_path = tmp.join("singer.npy");
        fs::write(&npy_path, &npy_bytes).unwrap();
        let loaded_npy = RvcFeatureIndex::load(&npy_path).unwrap();
        assert_eq!(loaded_npy.num_vectors(), 3);
        assert_eq!(loaded_npy.dim(), 4);

        // 3) Query close to v0 with index_rate=0.5 & top_k=1 blends halfway toward [1,0,0,0].
        let mut feats = vec![0.8_f32, 0.2, 0.0, 0.0, f32::NAN, 0.9, 0.0, 0.0];
        loaded_npy
            .blend_features_in_place(&mut feats, 4, 0.5, 1)
            .unwrap();
        assert!((feats[0] - 0.9).abs() < 1e-5);
        assert!((feats[1] - 0.1).abs() < 1e-5);
        // Frame 1 had NaN at dim 0 (sanitized to 0.0), nearest neighbor is v1 = [0,1,0,0].
        assert!(feats.iter().all(|v| v.is_finite()));
        assert!((feats[5] - 0.95).abs() < 1e-5);

        // 4) index_rate=0.0 is an exact no-op.
        let before = feats.clone();
        loaded_vri
            .blend_features_in_place(&mut feats, 4, 0.0, 8)
            .unwrap();
        assert_eq!(feats, before);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rvc_feature_index_rejects_raw_faiss_and_corrupt_headers_honestly() {
        let tmp = std::env::temp_dir().join(format!("veora_vri_err_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let faiss_path = tmp.join("added.index");
        fs::write(&faiss_path, b"IxFI0000000000000000").unwrap();
        let err = RvcFeatureIndex::load(&faiss_path).expect_err("raw FAISS must fail honestly");
        assert!(err.to_string().contains("reconstruct_n"));

        let bad_vri = tmp.join("corrupt.veora_index");
        fs::write(&bad_vri, b"VRI1\x05\x00\x00\x00\x04\x00\x00\x00short").unwrap();
        assert!(RvcFeatureIndex::load(&bad_vri).is_err());

        let idx = RvcFeatureIndex::from_vectors(vec![1.0, 2.0, 3.0, 4.0], 4).unwrap();
        let mut wrong_dim = vec![0.0_f32; 6];
        assert!(idx.blend_features_in_place(&mut wrong_dim, 3, 0.5, 4).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_rvc_feature_index_survives_extreme_magnitude_and_streaming_load() {
        // Extreme 1e20 feature magnitudes would overflow f32 q_norm (Inf - Inf = NaN) without f64 fallback.
        let bank = vec![
            1.0e20_f32, 0.0, 0.0, 0.0,
            0.0, 1.0e20_f32, 0.0, 0.0,
        ];
        let idx = RvcFeatureIndex::from_vectors(bank, 4).unwrap();
        let mut query = vec![0.9e20_f32, 0.1e20_f32, 0.0, 0.0];
        idx.blend_features_in_place(&mut query, 4, 0.5, 2).unwrap();
        assert!(query.iter().all(|v| v.is_finite()));
        assert!(query[0] > query[1], "nearest extreme-magnitude neighbor must dominate");
    }

    #[test]
    fn onnx_session_pool_hits_evicts_lru_by_byte_budget_and_invalidates_on_mtime() {
        let mut pool: OnnxSessionPool<u32> = OnnxSessionPool::new(4, 1000);
        let k1 = OnnxSessionKey {
            canonical_path: PathBuf::from("/models/roformer.onnx"),
            mtime_nanos: 100,
            file_bytes: 200,
            execution_provider: LocalOnnxExecutionProvider::Auto,
            intra_threads: 0,
            prefer_fp16: true,
        };
        let k2 = OnnxSessionKey {
            canonical_path: PathBuf::from("/models/rmvpe.onnx"),
            mtime_nanos: 100,
            file_bytes: 200,
            execution_provider: LocalOnnxExecutionProvider::Auto,
            intra_threads: 0,
            prefer_fp16: true,
        };
        let k3 = OnnxSessionKey {
            canonical_path: PathBuf::from("/models/rvc.onnx"),
            mtime_nanos: 100,
            file_bytes: 300,
            execution_provider: LocalOnnxExecutionProvider::Auto,
            intra_threads: 0,
            prefer_fp16: true,
        };

        pool.insert(k1.clone(), Arc::new(Mutex::new(1)), 400);
        pool.insert(k2.clone(), Arc::new(Mutex::new(2)), 400);
        // Touch k1 so k2 becomes the LRU entry.
        assert_eq!(*pool.lookup(&k1).unwrap().lock().unwrap(), 1);
        assert_eq!(pool.stats().hits, 1);

        // Inserting k3 (500 bytes) exceeds 1000-byte budget (800 + 500 = 1300) -> evicts LRU k2.
        pool.insert(k3.clone(), Arc::new(Mutex::new(3)), 500);
        assert!(pool.lookup(&k2).is_none(), "LRU entry k2 must be evicted");
        assert!(pool.lookup(&k1).is_some(), "MRU entry k1 must remain resident");
        assert!(pool.lookup(&k3).is_some());
        assert_eq!(pool.stats().evictions, 1);
        assert_eq!(pool.stats().resident_bytes, 900);

        // Changing mtime invalidates stale cache entry automatically.
        let mut k1_updated = k1.clone();
        k1_updated.mtime_nanos = 200;
        assert!(pool.lookup(&k1_updated).is_none());
        pool.insert(k1_updated.clone(), Arc::new(Mutex::new(11)), 400);
        assert_eq!(*pool.lookup(&k1_updated).unwrap().lock().unwrap(), 11);
        assert_eq!(pool.stats().resident_sessions, 2);
    }

    #[test]
    fn onnx_session_pool_zero_budget_bypasses_cache_and_clear_releases_all() {
        let mut pool: OnnxSessionPool<u32> = OnnxSessionPool::new(4, 0);
        let k = OnnxSessionKey {
            canonical_path: PathBuf::from("/models/rvc.onnx"),
            mtime_nanos: 1,
            file_bytes: 100,
            execution_provider: LocalOnnxExecutionProvider::Cpu,
            intra_threads: 4,
            prefer_fp16: false,
        };
        pool.insert(k.clone(), Arc::new(Mutex::new(9)), 200);
        assert!(pool.lookup(&k).is_none());
        assert_eq!(pool.stats().resident_sessions, 0);

        pool.set_max_bytes(1024);
        pool.insert(k.clone(), Arc::new(Mutex::new(9)), 200);
        assert_eq!(pool.stats().resident_sessions, 1);
        assert_eq!(pool.clear(), 1);
        assert_eq!(pool.stats().resident_sessions, 0);
        assert_eq!(pool.stats().resident_bytes, 0);
    }

    #[test]
    fn red_team_onnx_session_pool_set_max_bytes_at_capacity_and_oversize_entry() {
        let mut pool: OnnxSessionPool<u32> = OnnxSessionPool::new(2, 1000);
        let make_key = |name: &str| OnnxSessionKey {
            canonical_path: PathBuf::from(format!("/models/{name}.onnx")),
            mtime_nanos: 1,
            file_bytes: 100,
            execution_provider: LocalOnnxExecutionProvider::Cpu,
            intra_threads: 4,
            prefer_fp16: true,
        };
        let k1 = make_key("a");
        let k2 = make_key("b");
        let k_huge = make_key("huge");
        pool.insert(k1.clone(), Arc::new(Mutex::new(1)), 300);
        pool.insert(k2.clone(), Arc::new(Mutex::new(2)), 400);
        assert_eq!(pool.stats().resident_sessions, 2);

        // Calling set_max_bytes when at max_entries capacity must NOT spuriously evict entries.
        pool.set_max_bytes(1000);
        assert_eq!(pool.stats().resident_sessions, 2);
        assert_eq!(pool.stats().evictions, 0);

        // Inserting a single model larger than max_bytes must skip caching without evicting existing ones.
        pool.insert(k_huge.clone(), Arc::new(Mutex::new(99)), 2000);
        assert!(pool.lookup(&k_huge).is_none());
        assert_eq!(pool.stats().resident_sessions, 2);
        assert_eq!(pool.stats().resident_bytes, 700);

        // Shrinking max_bytes below resident_bytes evicts strictly LRU (k1).
        let _ = pool.lookup(&k2); // touch k2 so k1 is LRU
        pool.set_max_bytes(500);
        assert_eq!(pool.stats().resident_sessions, 1);
        assert!(pool.lookup(&k1).is_none());
        assert!(pool.lookup(&k2).is_some());
    }

    #[test]
    fn bwe_config_and_probe_fail_closed_honestly_and_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("veora_bwe_cfg_{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&tmp).unwrap();
        let fake_bwe = tmp.join("apollo_48k.onnx");
        fs::write(&fake_bwe, b"onnx-placeholder").unwrap();

        let cfg = LocalOnnxConfig {
            enabled: true,
            bwe_model_path: Some(fake_bwe.to_string_lossy().into_owned()),
            bwe_sample_rate: 48_000,
            bwe_chunk_secs: 8.0,
            bwe_overlap_secs: 1.0,
            ..Default::default()
        };
        cfg.save(&tmp).unwrap();
        let loaded = LocalOnnxConfig::load(&tmp).unwrap();
        assert_eq!(loaded.bwe_model_path, cfg.bwe_model_path);
        assert_eq!(loaded.bwe_sample_rate, 48_000);
        assert!((loaded.bwe_chunk_secs - 8.0).abs() < 1e-4);

        let status = probe_local_onnx(&loaded);
        assert!(status.bwe_model_ready);
        assert_eq!(status.bwe_sample_rate, 48_000);

        // Missing file must report bwe_model_ready = false with an explicit warning.
        let mut broken = loaded.clone();
        broken.bwe_model_path = Some(tmp.join("missing_apollo.onnx").to_string_lossy().into_owned());
        let broken_status = probe_local_onnx(&broken);
        assert!(!broken_status.bwe_model_ready);
        assert!(!broken_status.can_run_bwe());
        assert!(broken_status
            .warnings
            .iter()
            .any(|w| w.contains("Apollo / FlashSR")));

        // Calling enhance_bandwidth_local_onnx with an invalid/uncompiled backend must fail closed.
        let dummy = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.1_f32; 1024]],
        };
        assert!(enhance_bandwidth_local_onnx(&dummy, &broken).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_bwe_chunk_prep_and_reconcile_sanitize_nan_and_mismatch_lengths() {
        let poisoned = vec![0.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 9.0, -7.5];
        let clean = prepare_bwe_chunk_input(&poisoned, 0, 100);
        assert_eq!(clean.len(), poisoned.len());
        assert!(clean.iter().all(|v| v.is_finite() && v.abs() <= 1.5));
        assert_eq!(clean[1], 0.0);
        assert_eq!(clean[2], 0.0);
        assert_eq!(clean[4], 1.5);
        assert_eq!(clean[5], -1.5);

        // Short model output must be safely zero-padded; oversized output truncated & clamped.
        let short_reconciled = reconcile_bwe_chunk_output(&[0.5, f32::NAN, 4.0], 5);
        assert_eq!(short_reconciled, vec![0.5, 0.0, 1.5, 0.0, 0.0]);
        let long_reconciled = reconcile_bwe_chunk_output(&[0.1, -0.2, 0.3, 0.4], 2);
        assert_eq!(long_reconciled, vec![0.1, -0.2]);
    }

    #[test]
    fn ctc_viterbi_forced_alignment_recovers_exact_spans_speaker_tags_and_consonant_mask() {
        let vocab_json = r#"{"<pad>":0,"|":1,"s":2,"t":3,"a":4,"r":5,"o":6,"p":7}"#;
        let vocab = CtcVocabulary::parse_str(vocab_json).unwrap();
        assert_eq!(vocab.blank_id, 0);
        assert_eq!(vocab.word_delim_id, Some(1));

        // 20 frames @ 20 ms = 0.400 s
        // Line 1: "[A] star" -> s(2), t(3), a(4), r(5) at frames [2..4], [4..6], [6..8], [8..10]
        // Line 2: "[B] pop"  -> p(7), o(6), p(7)       at frames [12..14], [14..16], [16..18]
        let num_frames = 20usize;
        let vocab_size = 8usize;
        let mut logits = vec![-6.0_f32; num_frames * vocab_size];
        let mut set_peak = |frame: usize, tok: usize| {
            logits[frame * vocab_size + tok] = 6.0;
        };
        for f in [0, 1, 10, 11, 18, 19] {
            set_peak(f, 0);
        }
        for f in 2..4 {
            set_peak(f, 2); // s
        }
        for f in 4..6 {
            set_peak(f, 3); // t
        }
        for f in 6..8 {
            set_peak(f, 4); // a
        }
        for f in 8..10 {
            set_peak(f, 5); // r
        }
        for f in 12..14 {
            set_peak(f, 7); // p
        }
        for f in 14..16 {
            set_peak(f, 6); // o
        }
        for f in 16..18 {
            set_peak(f, 7); // p
        }

        let res = ctc_viterbi_forced_align(
            &logits,
            num_frames,
            vocab_size,
            20.0,
            "[A] star\n[B] pop",
            &vocab,
        )
        .unwrap();

        assert_eq!(res.parsed_lyrics.lines.len(), 2);
        assert!(res.parsed_lyrics.has_speaker_tags);
        assert_eq!(
            res.parsed_lyrics.lines[0].speaker_tag,
            Some(crate::lyrics::LyricSpeakerTag::LeadA)
        );
        assert!((res.parsed_lyrics.lines[0].start_sec - 0.04).abs() <= 0.021);
        assert!((res.parsed_lyrics.lines[0].end_sec - 0.20).abs() <= 0.021);
        assert_eq!(
            res.parsed_lyrics.lines[1].speaker_tag,
            Some(crate::lyrics::LyricSpeakerTag::LeadB)
        );
        assert!((res.parsed_lyrics.lines[1].start_sec - 0.24).abs() <= 0.021);
        assert!(res.avg_confidence > 0.90);
        // Unvoiced consonants s+t (merged), p, p must produce consonant protection spans.
        assert!(
            res.consonant_mask.len() >= 3,
            "expected >= 3 consonant protection spans (st, p, p), got {:?}",
            res.consonant_mask
        );
        // LRC and SRT roundtrip cleanly through lyrics::parse_lyrics_text.
        let reparsed_lrc = crate::lyrics::parse_lyrics_text(&res.lrc_text, None).unwrap();
        assert_eq!(reparsed_lrc.lines.len(), 2);
        let reparsed_srt = crate::lyrics::parse_lyrics_text(&res.srt_text, None).unwrap();
        assert_eq!(reparsed_srt.lines.len(), 2);
    }

    #[test]
    fn ctc_alignment_handles_nan_logits_and_fails_closed_when_unconfigured() {
        let vocab = CtcVocabulary::parse_str("<pad>\na\ns\n").unwrap();
        let mut logits = vec![0.0_f32; 6 * 3];
        logits[1] = f32::NAN;
        logits[5] = f32::INFINITY;
        let res = ctc_viterbi_forced_align(&logits, 6, 3, 20.0, "as", &vocab).unwrap();
        assert_eq!(res.parsed_lyrics.lines.len(), 1);
        assert!(res.avg_confidence.is_finite());

        let broken = LocalOnnxConfig::default();
        let dummy = AudioBuffer {
            sample_rate: 16_000,
            channels: vec![vec![0.1_f32; 1600]],
        };
        assert!(align_lyrics_local_onnx(&dummy, "hello", &broken).is_err());
    }

    #[test]
    fn red_team_ctc_alignment_drops_oov_only_lines_without_stray_delims() {
        let vocab = CtcVocabulary::parse_str(r#"{"<pad>":0,"|":1,"a":2,"s":3}"#).unwrap();
        let num_frames = 10usize;
        let vocab_size = 4usize;
        let mut logits = vec![-4.0_f32; num_frames * vocab_size];
        for f in 0..num_frames {
            logits[f * vocab_size] = 2.0; // blank default
        }
        logits[2 * vocab_size + 2] = 5.0; // a
        logits[5 * vocab_size + 3] = 5.0; // s
        // First line has two OOV-only words ("123 456"): must NOT emit a stray '|' delimiter token.
        let res = ctc_viterbi_forced_align(
            &logits,
            num_frames,
            vocab_size,
            20.0,
            "123 456\nas",
            &vocab,
        )
        .unwrap();
        assert_eq!(res.parsed_lyrics.lines.len(), 1);
        assert_eq!(res.parsed_lyrics.lines[0].text, "as");
        assert_eq!(res.aligned_tokens.len(), 2);
    }
}
