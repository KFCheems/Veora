//! Pure-Rust Local ONNX Neural Inference Backend (`Mel-Band / BS-RoFormer` + `RMVPE`).
//!
//! Activated optionally via Cargo feature `local-onnx` (`ort 2.0` + `load-dynamic`), enabling
//! single-binary, zero-Python offline studio stem separation and RMVPE F0 extraction using
//! CUDA, CoreML, DirectML, or CPU Execution Providers.
//!
//! Never degrades silently:
//! - When compiled without `--features local-onnx`, `probe_local_onnx` reports `compiled_in: false`
//!   and all inference calls fail closed with an explicit actionable error.
//! - When compiled with `--features local-onnx`, missing `libonnxruntime` or missing `.onnx`
//!   checkpoints fail closed instead of pretending DSP output is neural inference.

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
#[cfg(any(not(feature = "local-onnx"), test))]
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
}

impl Default for LocalOnnxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ort_dylib_path: None,
            separator_model_path: None,
            rmvpe_model_path: None,
            execution_provider: LocalOnnxExecutionProvider::Auto,
            separator_sample_rate: 44_100,
            separator_chunk_samples: 352_800,
            separator_overlap: 2,
            intra_threads: 0,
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
    pub warnings: Vec<String>,
}

impl LocalOnnxStatus {
    pub fn can_run_separator(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.separator_model_ready
    }

    pub fn can_run_rmvpe(&self) -> bool {
        self.compiled_in && self.enabled && self.ort_dylib_exists && self.rmvpe_model_ready
    }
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
        warnings,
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
            .map_err(|e| CoreError::Other(format!("ort optimization level failed: {e}")))?;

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
        let (mut session, ep_label) = build_session(&env, Path::new(model_path), cfg)?;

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
        let (mut session, ep_label) = build_session(&env, Path::new(model_path), cfg)?;

        let mono_16k = if sample_rate != RMVPE_SAMPLE_RATE {
            let buf = AudioBuffer::from_planar(sample_rate, vec![mono_audio.to_vec()])?;
            resample_buffer(&buf, RMVPE_SAMPLE_RATE)?.channels[0].clone()
        } else {
            mono_audio.to_vec()
        };

        let (mel_flat, orig_frames, padded_frames) = compute_rmvpe_log_mel(&mono_16k);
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

        let (f0_10ms, conf_10ms) =
            decode_rmvpe_salience(salience, orig_frames, RMVPE_DEFAULT_THRESHOLD);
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
}

#[cfg(feature = "local-onnx")]
pub use runtime::{
    extract_f0_rmvpe_local_onnx, separate_stems_local_onnx, separate_wav_file_local_onnx,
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
            execution_provider: LocalOnnxExecutionProvider::Cuda,
            ..LocalOnnxConfig::default()
        };
        cfg.save(&tmp).unwrap();
        let loaded = LocalOnnxConfig::load(&tmp).unwrap();
        assert!(loaded.enabled);
        assert_eq!(loaded.execution_provider, LocalOnnxExecutionProvider::Cuda);

        let status = probe_local_onnx(&loaded);
        assert!(!status.ort_dylib_exists);
        assert!(!status.separator_model_ready);
        assert!(!status.rmvpe_model_ready);
        assert!(!status.can_run_separator());
        assert!(!status.can_run_rmvpe());
        assert!(!status.warnings.is_empty());

        let dummy_buf = AudioBuffer::zeros(48_000, 2, 480).unwrap();
        assert!(separate_stems_local_onnx(&dummy_buf, &loaded).is_err());
        assert!(extract_f0_rmvpe_local_onnx(&vec![0.0_f32; 480], 48_000, 480, &loaded).is_err());

        let _ = fs::remove_dir_all(&tmp);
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
}
