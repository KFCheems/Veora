//! Pluggable Studio Neural Inference Node Bridge (`BS-RoFormer` + `RMVPE` + `RVC v2 48k` / `Seed-VC`).
//!
//! Keeps the Veora Rust desktop/CLI workstation ultra-lightweight (zero Python/PyTorch bundled)
//! while providing a real, cross-platform HTTP/1.1 JSON protocol to dispatch studio-grade neural
//! stem separation and vocal conversion to any local or LAN GPU inference node.
//!
//! Never degrades silently:
//! - `FallbackPolicy::StrictStudio` fails closed if the GPU node is unreachable or lacks the
//!   requested studio engine (`BS-RoFormer`, `RVC v2`, `Seed-VC`).
//! - `FallbackPolicy::AllowPreviewWithWarning` surfaces explicit degradation warnings whenever
//!   the workstation falls back to the local pure-Rust DSP/HNM preview engine.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use veora_dsp::{export_wav, AudioBuffer, WavBitDepth};

use crate::hunter::{CharacterAssetCard, CharacterAssetVault, ModelTier, RegisterAssetInput};
use crate::CoreError;

const CONFIG_FILENAME: &str = "neural_bridge.json";
const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// Refuse to silently degrade to local DSP/HNM preview if the studio neural node is offline.
    StrictStudio,
    /// Allow local pure-Rust DSP/HNM preview fallback while always emitting explicit warnings.
    #[default]
    AllowPreviewWithWarning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NeuralEngineKind {
    RvcV2,
    SeedVc,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNodeConfig {
    /// Base HTTP URL of the studio neural node (e.g. `http://127.0.0.1:18480`).
    pub endpoint_url: String,
    /// Optional Bearer token for LAN / Tailscale GPU nodes.
    pub api_token: Option<String>,
    /// Read/write timeout in seconds for inference requests (default: 300 s).
    pub timeout_secs: u64,
    pub fallback_policy: FallbackPolicy,
}

impl Default for NeuralNodeConfig {
    fn default() -> Self {
        Self {
            endpoint_url: "http://127.0.0.1:18480".to_string(),
            api_token: None,
            timeout_secs: 300,
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
        }
    }
}

impl NeuralNodeConfig {
    pub fn config_path(data_dir: &Path) -> PathBuf {
        data_dir.join(CONFIG_FILENAME)
    }

    pub fn load(data_dir: &Path) -> Result<Self, CoreError> {
        let path = Self::config_path(data_dir);
        let mut cfg = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            serde_json::from_str(&raw)?
        } else {
            Self::default()
        };
        if let Ok(env_url) = std::env::var("VEORA_NEURAL_NODE_URL") {
            if !env_url.trim().is_empty() {
                cfg.endpoint_url = env_url.trim().to_string();
            }
        }
        Ok(cfg)
    }

    pub fn save(&self, data_dir: &Path) -> Result<(), CoreError> {
        fs::create_dir_all(data_dir)?;
        let path = Self::config_path(data_dir);
        fs::write(&path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NeuralCapabilities {
    pub bs_roformer: bool,
    pub rmvpe: bool,
    pub rvc_v2_48k: bool,
    pub seed_vc: bool,
    pub uvr_dereverb: bool,
    #[serde(default)]
    pub rvc_v2_train: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNodeHealth {
    pub status: String,
    pub device: String,
    pub vram_gb: f32,
    pub version: String,
    pub capabilities: NeuralCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNodeStatus {
    pub configured_url: String,
    pub fallback_policy: FallbackPolicy,
    pub reachable: bool,
    pub health: Option<NeuralNodeHealth>,
    pub error: Option<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticState {
    Pass,
    Warn,
    Fail,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralDiagnosticCheck {
    pub name: String,
    pub state: DiagnosticState,
    pub latency_ms: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralDiagnosticsReport {
    pub configured_url: String,
    pub fallback_policy: FallbackPolicy,
    pub reachable: bool,
    pub health_latency_ms: u64,
    pub overall_studio_ready: bool,
    pub checks: Vec<NeuralDiagnosticCheck>,
    pub health: Option<NeuralNodeHealth>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralSeparateRequest {
    pub input_wav_path: String,
    pub output_dir: String,
    /// Studio separation checkpoint identifier (default: `"bs-roformer"`).
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralSeparateResponse {
    pub vocal_path: String,
    pub backing_path: String,
    pub model_used: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralConvertRequest {
    pub vocal_wav_path: String,
    pub output_wav_path: String,
    pub engine: NeuralEngineKind,
    /// Studio `.pth` model path (for `RvcV2`).
    pub model_path: Option<String>,
    /// Optional `.index` FAISS retrieval file (for `RvcV2`).
    pub index_path: Option<String>,
    /// Clean 15–30 s reference vocal clip (for `SeedVc` zero-shot).
    pub reference_clip_path: Option<String>,
    /// Pitch tracker method (default: `"rmvpe"`).
    pub f0_method: String,
    pub transpose: i32,
    pub index_rate: f32,
    pub protect: f32,
    pub formant_shift: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralConvertResponse {
    pub output_wav_path: String,
    pub engine_used: String,
    pub f0_method_used: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainJobState {
    Queued,
    Preprocessing,
    ExtractingF0,
    Training,
    Indexing,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralTrainRequest {
    pub voice_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Curated clean vocal slices directory (produced by `veora curate`).
    pub dataset_dir: String,
    pub manifest_path: Option<String>,
    /// Studio training sample rate (default: 48000).
    pub sample_rate: u32,
    /// F0 extraction method (default: `"rmvpe"`).
    pub f0_method: String,
    pub total_epochs: u32,
    pub batch_size: u32,
    pub save_every_epoch: u32,
    pub build_faiss_index: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainLossPoint {
    pub epoch: u32,
    pub loss_g: Option<f32>,
    pub loss_d: Option<f32>,
    #[serde(default)]
    pub mel_loss: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralTrainJobStatus {
    pub job_id: String,
    pub voice_name: String,
    pub state: TrainJobState,
    pub current_epoch: u32,
    pub total_epochs: u32,
    pub progress: f32,
    pub loss_g: Option<f32>,
    pub loss_d: Option<f32>,
    #[serde(default)]
    pub mel_loss: Option<f32>,
    pub eta_secs: Option<u64>,
    pub model_path: Option<String>,
    pub index_path: Option<String>,
    pub sample_preview_path: Option<String>,
    pub message: String,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub loss_history: Vec<TrainLossPoint>,
}

struct ParsedHttpUrl {
    host: String,
    port: u16,
    base_path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, CoreError> {
    if raw.contains('\r') || raw.contains('\n') {
        return Err(CoreError::Other(
            "neural node URL must not contain CR/LF characters".to_string(),
        ));
    }
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| CoreError::Other(format!("neural bridge expects http:// URL, got '{raw}'")))?;
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        return Err(CoreError::Other(format!("missing host in neural node URL '{raw}'")));
    }

    let (host, port) = if authority.starts_with('[') {
        let close = authority
            .find(']')
            .ok_or_else(|| CoreError::Other(format!("invalid IPv6 host in URL '{raw}'")))?;
        let h = &authority[1..close];
        let after = &authority[close + 1..];
        let p = if let Some(port_s) = after.strip_prefix(':') {
            port_s
                .parse::<u16>()
                .map_err(|_| CoreError::Other(format!("invalid port in URL '{raw}'")))?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, port_s)) = authority.rsplit_once(':') {
        let p = port_s
            .parse::<u16>()
            .map_err(|_| CoreError::Other(format!("invalid port in URL '{raw}'")))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };

    Ok(ParsedHttpUrl {
        host,
        port,
        base_path,
    })
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, CoreError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut saw_terminator = false;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err(CoreError::Other("truncated chunked HTTP header".to_string()));
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .map_err(|e| CoreError::Other(format!("invalid chunk header: {e}")))?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|e| CoreError::Other(format!("invalid chunk size '{hex}': {e}")))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            saw_terminator = true;
            break;
        }
        let chunk_end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| CoreError::Other("chunked HTTP size overflow".to_string()))?;
        let next_pos = chunk_end
            .checked_add(2)
            .ok_or_else(|| CoreError::Other("chunked HTTP framing overflow".to_string()))?;
        if chunk_end > raw.len() {
            return Err(CoreError::Other("truncated chunked HTTP response".to_string()));
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_RESPONSE_BYTES {
            return Err(CoreError::Other(format!(
                "chunked HTTP response exceeds {} byte safety cap",
                MAX_HTTP_RESPONSE_BYTES
            )));
        }
        out.extend_from_slice(&raw[pos..chunk_end]);
        if next_pos <= raw.len() && &raw[chunk_end..next_pos] != b"\r\n" {
            return Err(CoreError::Other("malformed chunked HTTP terminator".to_string()));
        }
        pos = next_pos;
    }
    if !saw_terminator {
        return Err(CoreError::Other(
            "chunked HTTP response missing zero-length terminator".to_string(),
        ));
    }
    Ok(out)
}

fn http_json_request(
    cfg: &NeuralNodeConfig,
    method: &str,
    path: &str,
    body_json: Option<&str>,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<(u16, String), CoreError> {
    let parsed = parse_http_url(&cfg.endpoint_url)?;
    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| {
            CoreError::Other(format!(
                "could not resolve neural node host '{}:{}'",
                parsed.host, parsed.port
            ))
        })?;

    let mut stream = TcpStream::connect_timeout(&addr, connect_timeout)?;
    stream.set_read_timeout(Some(io_timeout))?;
    stream.set_write_timeout(Some(io_timeout))?;

    let full_path = format!("{}{}", parsed.base_path, path);
    let body_bytes = body_json.unwrap_or("").as_bytes();
    let host_header = if parsed.host.contains(':') {
        format!("[{}]:{}", parsed.host, parsed.port)
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };

    let mut req = format!(
        "{method} {full_path} HTTP/1.1\r\nHost: {host_header}\r\nAccept: application/json\r\nConnection: close\r\n"
    );
    if let Some(ref tok) = cfg.api_token {
        if tok.contains('\r') || tok.contains('\n') {
            return Err(CoreError::Other(
                "neural node API token must not contain CR/LF characters".to_string(),
            ));
        }
        if !tok.trim().is_empty() {
            req.push_str(&format!("Authorization: Bearer {}\r\n", tok.trim()));
        }
    }
    if body_json.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");

    let mut wire = Vec::with_capacity(req.len() + body_bytes.len());
    wire.extend_from_slice(req.as_bytes());
    wire.extend_from_slice(body_bytes);
    stream.write_all(&wire)?;
    stream.flush()?;

    let mut raw_resp = Vec::new();
    let mut limited = stream.take((MAX_HTTP_RESPONSE_BYTES as u64) + 1);
    limited.read_to_end(&mut raw_resp)?;
    if raw_resp.len() > MAX_HTTP_RESPONSE_BYTES {
        return Err(CoreError::Other(format!(
            "neural node HTTP response exceeded {} byte safety cap",
            MAX_HTTP_RESPONSE_BYTES
        )));
    }

    let header_end = raw_resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| CoreError::Other("malformed HTTP response from neural node".to_string()))?;
    let header_text = std::str::from_utf8(&raw_resp[..header_end])
        .map_err(|e| CoreError::Other(format!("non-UTF8 HTTP headers: {e}")))?;
    let status_line = header_text.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| CoreError::Other(format!("invalid HTTP status line: '{status_line}'")))?;

    let is_chunked = header_text
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_raw = &raw_resp[header_end + 4..];
    let decoded = if is_chunked {
        decode_chunked_body(body_raw)?
    } else {
        body_raw.to_vec()
    };
    let body_str = String::from_utf8(decoded)
        .map_err(|e| CoreError::Other(format!("non-UTF8 JSON body from neural node: {e}")))?;
    Ok((status_code, body_str))
}

/// Probe a configured studio neural inference node (`GET /health`) and return explicit capability
/// and fallback-transparency status.
pub fn probe_neural_node(cfg: &NeuralNodeConfig) -> NeuralNodeStatus {
    let connect_t = Duration::from_secs(2);
    let io_t = Duration::from_secs(3);
    match http_json_request(cfg, "GET", "/health", None, connect_t, io_t) {
        Ok((200..=299, body)) => match serde_json::from_str::<NeuralNodeHealth>(&body) {
            Ok(health) => {
                let mut warnings = Vec::new();
                if !health.capabilities.bs_roformer {
                    warnings.push(
                        "Connected neural node lacks BS-RoFormer; stem separation will not reach studio grade."
                            .to_string(),
                    );
                }
                if !health.capabilities.rvc_v2_48k && !health.capabilities.seed_vc {
                    warnings.push(
                        "Connected neural node reports neither RVC v2 48k nor Seed-VC vocal engines."
                            .to_string(),
                    );
                }
                NeuralNodeStatus {
                    configured_url: cfg.endpoint_url.clone(),
                    fallback_policy: cfg.fallback_policy,
                    reachable: true,
                    health: Some(health),
                    error: None,
                    warnings,
                }
            }
            Err(e) => NeuralNodeStatus {
                configured_url: cfg.endpoint_url.clone(),
                fallback_policy: cfg.fallback_policy,
                reachable: false,
                health: None,
                error: Some(format!("invalid /health payload: {e}")),
                warnings: offline_warnings(cfg),
            },
        },
        Ok((code, body)) => NeuralNodeStatus {
            configured_url: cfg.endpoint_url.clone(),
            fallback_policy: cfg.fallback_policy,
            reachable: false,
            health: None,
            error: Some(format!("HTTP {code}: {}", body.trim())),
            warnings: offline_warnings(cfg),
        },
        Err(e) => NeuralNodeStatus {
            configured_url: cfg.endpoint_url.clone(),
            fallback_policy: cfg.fallback_policy,
            reachable: false,
            health: None,
            error: Some(e.to_string()),
            warnings: offline_warnings(cfg),
        },
    }
}

fn offline_warnings(cfg: &NeuralNodeConfig) -> Vec<String> {
    match cfg.fallback_policy {
        FallbackPolicy::StrictStudio => vec![format!(
            "Studio neural node at {} is unreachable and FallbackPolicy is StrictStudio; preview DSP/HNM fallback is blocked.",
            cfg.endpoint_url
        )],
        FallbackPolicy::AllowPreviewWithWarning => vec![format!(
            "Studio neural node at {} is unreachable; local runs will fall back to pure-Rust DSP/HNM preview engine (not BS-RoFormer + RMVPE + RVC v2 48k).",
            cfg.endpoint_url
        )],
    }
}

/// Dispatch studio-grade vocal/accompaniment separation (`BS-RoFormer`) to the neural node.
pub fn request_neural_separate(
    cfg: &NeuralNodeConfig,
    req: &NeuralSeparateRequest,
) -> Result<NeuralSeparateResponse, CoreError> {
    let payload = serde_json::to_string(req)?;
    let (status, body) = http_json_request(
        cfg,
        "POST",
        "/v1/separate",
        Some(&payload),
        Duration::from_secs(3),
        Duration::from_secs(cfg.timeout_secs.max(10)),
    )?;
    if !(200..=299).contains(&status) {
        return Err(CoreError::Other(format!(
            "neural separate failed (HTTP {status}): {}",
            body.trim()
        )));
    }
    Ok(serde_json::from_str(&body)?)
}

/// Dispatch studio-grade neural vocal conversion (`RMVPE` + `RVC v2 48k` or `Seed-VC`) to the node.
pub fn request_neural_convert(
    cfg: &NeuralNodeConfig,
    req: &NeuralConvertRequest,
) -> Result<NeuralConvertResponse, CoreError> {
    let payload = serde_json::to_string(req)?;
    let (status, body) = http_json_request(
        cfg,
        "POST",
        "/v1/convert",
        Some(&payload),
        Duration::from_secs(3),
        Duration::from_secs(cfg.timeout_secs.max(10)),
    )?;
    if !(200..=299).contains(&status) {
        return Err(CoreError::Other(format!(
            "neural convert failed (HTTP {status}): {}",
            body.trim()
        )));
    }
    Ok(serde_json::from_str(&body)?)
}

/// Submit an RVC v2 48k studio voice training job (`POST /v1/train`) to the configured GPU node.
pub fn submit_neural_train(
    cfg: &NeuralNodeConfig,
    req: &NeuralTrainRequest,
) -> Result<NeuralTrainJobStatus, CoreError> {
    if req.voice_name.trim().is_empty() {
        return Err(CoreError::Other("voice_name must not be empty".to_string()));
    }
    if req.dataset_dir.trim().is_empty() {
        return Err(CoreError::Other("dataset_dir must not be empty".to_string()));
    }
    let payload = serde_json::to_string(req)?;
    let (status, body) = http_json_request(
        cfg,
        "POST",
        "/v1/train",
        Some(&payload),
        Duration::from_secs(3),
        Duration::from_secs(cfg.timeout_secs.max(15)),
    )?;
    if !(200..=299).contains(&status) {
        return Err(CoreError::Other(format!(
            "neural train submission failed (HTTP {status}): {}",
            body.trim()
        )));
    }
    Ok(serde_json::from_str(&body)?)
}

fn validate_train_job_id(job_id: &str) -> Result<&str, CoreError> {
    let trimmed = job_id.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || trimmed.contains("..")
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(CoreError::Other(format!("invalid training job_id '{job_id}'")));
    }
    Ok(trimmed)
}

/// Poll live progress (`GET /v1/train/{job_id}`) for an active or completed GPU training job.
pub fn poll_neural_train(
    cfg: &NeuralNodeConfig,
    job_id: &str,
) -> Result<NeuralTrainJobStatus, CoreError> {
    let trimmed = validate_train_job_id(job_id)?;
    let path = format!("/v1/train/{trimmed}");
    let (status, body) = http_json_request(
        cfg,
        "GET",
        &path,
        None,
        Duration::from_secs(3),
        Duration::from_secs(10),
    )?;
    if !(200..=299).contains(&status) {
        return Err(CoreError::Other(format!(
            "neural train poll failed (HTTP {status}): {}",
            body.trim()
        )));
    }
    Ok(serde_json::from_str(&body)?)
}

/// Safely request cancellation (`POST /v1/train/{job_id}/cancel`) of an active remote GPU
/// training job and return its updated status.
pub fn cancel_neural_train(
    cfg: &NeuralNodeConfig,
    job_id: &str,
) -> Result<NeuralTrainJobStatus, CoreError> {
    let trimmed = validate_train_job_id(job_id)?;
    let path = format!("/v1/train/{trimmed}/cancel");
    let (status, body) = http_json_request(
        cfg,
        "POST",
        &path,
        Some("{}"),
        Duration::from_secs(3),
        Duration::from_secs(10),
    )?;
    if !(200..=299).contains(&status) {
        return Err(CoreError::Other(format!(
            "neural train cancel failed (HTTP {status}): {}",
            body.trim()
        )));
    }
    Ok(serde_json::from_str(&body)?)
}

/// Automatically register a completed RVC v2 48k training job's `.pth` / `.index` artifacts into
/// the local `CharacterAssetVault` so future Mode 1 / Mode 3 L1 voice hunts hit immediately.
pub fn register_trained_voice_to_vault(
    data_dir: &Path,
    status: &NeuralTrainJobStatus,
    aliases: Vec<String>,
) -> Result<CharacterAssetCard, CoreError> {
    if status.voice_name.trim().is_empty() {
        return Err(CoreError::Other(
            "cannot register training job with empty voice_name".to_string(),
        ));
    }
    if status.state != TrainJobState::Completed {
        return Err(CoreError::Other(format!(
            "cannot register training job '{}' in state {:?}",
            status.job_id, status.state
        )));
    }
    let model_path = status
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CoreError::Other(format!(
                "completed training job '{}' did not return a model_path",
                status.job_id
            ))
        })?
        .to_string();

    let mut vault = CharacterAssetVault::load(data_dir)?;
    let card = vault.register_asset(RegisterAssetInput {
        character_name: status.voice_name.clone(),
        aliases,
        model_tier: ModelTier::StudioRvcV2,
        model_path,
        index_path: status.index_path.clone(),
        sample_preview_path: status.sample_preview_path.clone(),
        source_origin: format!("neural-train:{}", status.job_id),
    });
    vault.save(data_dir)?;
    Ok(card)
}

struct DiagTempDirGuard(PathBuf);

impl Drop for DiagTempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn is_loopback_endpoint(url: &str) -> bool {
    parse_http_url(url)
        .map(|p| {
            let h = p.host.to_ascii_lowercase();
            h == "127.0.0.1" || h == "localhost" || h == "::1"
        })
        .unwrap_or(false)
}

/// Run an end-to-end self-diagnostic probe against the configured Studio Neural Node:
/// checks `/health` RTT latency, studio capability flags (`BS-RoFormer`, `RMVPE` + `RVC v2 48k`,
/// `Seed-VC`, `/v1/train`), and optionally executes a tiny 0.25 s synthetic `/v1/separate`
/// audio round-trip smoke check.
pub fn diagnose_neural_node(
    cfg: &NeuralNodeConfig,
    run_synthetic_separate_probe: bool,
) -> NeuralDiagnosticsReport {
    let t_health = Instant::now();
    let status = probe_neural_node(cfg);
    let health_latency_ms = t_health.elapsed().as_millis() as u64;
    let mut warnings = status.warnings.clone();
    let mut checks = Vec::with_capacity(6);

    if !status.reachable {
        let err_detail = status
            .error
            .clone()
            .unwrap_or_else(|| "neural node unreachable".to_string());
        checks.push(NeuralDiagnosticCheck {
            name: "health_probe".to_string(),
            state: DiagnosticState::Fail,
            latency_ms: health_latency_ms,
            detail: format!("GET /health failed: {err_detail}"),
        });
        for name in [
            "bs_roformer",
            "rmvpe_rvc_v2",
            "seed_vc_zero_shot",
            "rvc_v2_train",
            "synthetic_separate_roundtrip",
        ] {
            checks.push(NeuralDiagnosticCheck {
                name: name.to_string(),
                state: DiagnosticState::Skipped,
                latency_ms: 0,
                detail: "skipped because neural node is offline".to_string(),
            });
        }
        return NeuralDiagnosticsReport {
            configured_url: status.configured_url,
            fallback_policy: status.fallback_policy,
            reachable: false,
            health_latency_ms,
            overall_studio_ready: false,
            checks,
            health: None,
            warnings,
        };
    }

    let health = status.health.clone().expect("reachable status has health");
    let caps = &health.capabilities;
    checks.push(NeuralDiagnosticCheck {
        name: "health_probe".to_string(),
        state: DiagnosticState::Pass,
        latency_ms: health_latency_ms,
        detail: format!(
            "{} ({:.1} GB VRAM) · v{} · {} ms",
            health.device, health.vram_gb, health.version, health_latency_ms
        ),
    });

    checks.push(NeuralDiagnosticCheck {
        name: "bs_roformer".to_string(),
        state: if caps.bs_roformer {
            DiagnosticState::Pass
        } else if cfg.fallback_policy == FallbackPolicy::StrictStudio {
            DiagnosticState::Fail
        } else {
            DiagnosticState::Warn
        },
        latency_ms: 0,
        detail: if caps.bs_roformer {
            "BS-RoFormer studio stem separation enabled".to_string()
        } else {
            "BS-RoFormer not enabled on node".to_string()
        },
    });

    let rvc_ready = caps.rmvpe && caps.rvc_v2_48k;
    checks.push(NeuralDiagnosticCheck {
        name: "rmvpe_rvc_v2".to_string(),
        state: if rvc_ready {
            DiagnosticState::Pass
        } else if cfg.fallback_policy == FallbackPolicy::StrictStudio && !caps.seed_vc {
            DiagnosticState::Fail
        } else {
            DiagnosticState::Warn
        },
        latency_ms: 0,
        detail: format!("rmvpe={}, rvc_v2_48k={}", caps.rmvpe, caps.rvc_v2_48k),
    });

    checks.push(NeuralDiagnosticCheck {
        name: "seed_vc_zero_shot".to_string(),
        state: if caps.seed_vc {
            DiagnosticState::Pass
        } else {
            DiagnosticState::Warn
        },
        latency_ms: 0,
        detail: if caps.seed_vc {
            "Seed-VC L2 zero-shot audition available".to_string()
        } else {
            "Seed-VC not enabled (L2 zero-shot unavailable)".to_string()
        },
    });

    checks.push(NeuralDiagnosticCheck {
        name: "rvc_v2_train".to_string(),
        state: if caps.rvc_v2_train {
            DiagnosticState::Pass
        } else {
            DiagnosticState::Warn
        },
        latency_ms: 0,
        detail: if caps.rvc_v2_train {
            "Remote GPU /v1/train enabled for Mode 2/3".to_string()
        } else {
            "/v1/train not enabled (Mode 2/3 remote training unavailable)".to_string()
        },
    });

    let mut synth_ok = true;
    if run_synthetic_separate_probe && caps.bs_roformer {
        let t_sep = Instant::now();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_node_diag_{}_{}",
            std::process::id(),
            nonce
        ));
        let _guard = DiagTempDirGuard(tmp_dir.clone());
        let probe_res = (|| -> Result<NeuralSeparateResponse, CoreError> {
            fs::create_dir_all(&tmp_dir)?;
            let sr = 48_000u32;
            let frames = (sr / 4) as usize; // 0.25 s synthetic vocal-band tone
            let mut buf = AudioBuffer::zeros(sr, 2, frames)?;
            for i in 0..frames {
                let s = (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin() * 0.25;
                buf.channels[0][i] = s;
                buf.channels[1][i] = s;
            }
            let in_wav = tmp_dir.join("diag_probe.wav");
            let out_dir = tmp_dir.join("out");
            fs::create_dir_all(&out_dir)?;
            export_wav(&buf, &in_wav, WavBitDepth::Int24, sr)?;
            request_neural_separate(
                cfg,
                &NeuralSeparateRequest {
                    input_wav_path: in_wav.to_string_lossy().into_owned(),
                    output_dir: out_dir.to_string_lossy().into_owned(),
                    model: "bs-roformer".to_string(),
                },
            )
        })();
        let sep_ms = t_sep.elapsed().as_millis() as u64;
        match probe_res {
            Ok(resp) => {
                let paths_non_empty =
                    !resp.vocal_path.trim().is_empty() && !resp.backing_path.trim().is_empty();
                let local_exists = !is_loopback_endpoint(&cfg.endpoint_url)
                    || (Path::new(&resp.vocal_path).is_file()
                        && Path::new(&resp.backing_path).is_file());
                if paths_non_empty && local_exists {
                    checks.push(NeuralDiagnosticCheck {
                        name: "synthetic_separate_roundtrip".to_string(),
                        state: DiagnosticState::Pass,
                        latency_ms: sep_ms,
                        detail: format!(
                            "0.25s /v1/separate ok via {} ({sep_ms} ms)",
                            resp.model_used
                        ),
                    });
                } else {
                    synth_ok = false;
                    let msg = format!(
                        "/v1/separate returned HTTP 200 but output files missing on loopback (vocal='{}', backing='{}')",
                        resp.vocal_path, resp.backing_path
                    );
                    warnings.push(msg.clone());
                    checks.push(NeuralDiagnosticCheck {
                        name: "synthetic_separate_roundtrip".to_string(),
                        state: DiagnosticState::Fail,
                        latency_ms: sep_ms,
                        detail: msg,
                    });
                }
            }
            Err(e) => {
                synth_ok = false;
                let msg = format!("0.25s /v1/separate smoke check failed: {e}");
                warnings.push(msg.clone());
                checks.push(NeuralDiagnosticCheck {
                    name: "synthetic_separate_roundtrip".to_string(),
                    state: DiagnosticState::Fail,
                    latency_ms: sep_ms,
                    detail: msg,
                });
            }
        }
    } else {
        checks.push(NeuralDiagnosticCheck {
            name: "synthetic_separate_roundtrip".to_string(),
            state: DiagnosticState::Skipped,
            latency_ms: 0,
            detail: if !run_synthetic_separate_probe {
                "skipped by caller (--no-synth)".to_string()
            } else {
                "skipped because bs_roformer is disabled".to_string()
            },
        });
    }

    let overall_studio_ready =
        caps.bs_roformer && caps.rmvpe && (caps.rvc_v2_48k || caps.seed_vc) && synth_ok;

    NeuralDiagnosticsReport {
        configured_url: status.configured_url,
        fallback_policy: status.fallback_policy,
        reachable: true,
        health_latency_ms,
        overall_studio_ready,
        checks,
        health: Some(health),
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn spawn_loopback_studio_node() -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let content_len = hdr
                                .lines()
                                .find_map(|l| {
                                    let lower = l.to_ascii_lowercase();
                                    lower
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + content_len);
                        }
                    }
                    if let Some(total) = expected_total {
                        if raw.len() >= total {
                            break;
                        }
                    }
                }
                let req_text = String::from_utf8_lossy(&raw);
                let first_line = req_text.lines().next().unwrap_or("");

                let resp_json = if first_line.starts_with("GET /health ") {
                    serde_json::to_string(&NeuralNodeHealth {
                        status: "ok".into(),
                        device: "NVIDIA GeForce RTX 4090".into(),
                        vram_gb: 24.0,
                        version: "studio-node-0.2".into(),
                        capabilities: NeuralCapabilities {
                            bs_roformer: true,
                            rmvpe: true,
                            rvc_v2_48k: true,
                            seed_vc: true,
                            uvr_dereverb: true,
                            rvc_v2_train: true,
                        },
                    })
                    .unwrap()
                } else if first_line.starts_with("POST /v1/separate ") {
                    serde_json::to_string(&NeuralSeparateResponse {
                        vocal_path: "/tmp/vocal_bsroformer.wav".into(),
                        backing_path: "/tmp/backing_bsroformer.wav".into(),
                        model_used: "bs-roformer-viperx-1297".into(),
                        elapsed_ms: 1420,
                        warnings: vec![],
                    })
                    .unwrap()
                } else {
                    serde_json::to_string(&NeuralConvertResponse {
                        output_wav_path: "/tmp/converted_rvc48k.wav".into(),
                        engine_used: "rvc-v2-titan-48k".into(),
                        f0_method_used: "rmvpe".into(),
                        elapsed_ms: 980,
                        warnings: vec![],
                    })
                    .unwrap()
                };

                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                let _ = stream.write_all(http.as_bytes());
                let _ = stream.flush();
            }
        });
        (format!("http://{}", addr), handle)
    }

    #[test]
    fn neural_bridge_roundtrips_health_separate_and_convert_over_http() {
        let (url, handle) = spawn_loopback_studio_node();
        let cfg = NeuralNodeConfig {
            endpoint_url: url,
            api_token: Some("secret-token".into()),
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        };

        let status = probe_neural_node(&cfg);
        assert!(status.reachable);
        assert!(status.warnings.is_empty());
        let health = status.health.unwrap();
        assert!(health.capabilities.bs_roformer);
        assert!(health.capabilities.rmvpe);
        assert!(health.capabilities.rvc_v2_48k);
        assert!(health.capabilities.seed_vc);

        let sep = request_neural_separate(
            &cfg,
            &NeuralSeparateRequest {
                input_wav_path: "/tmp/song.wav".into(),
                output_dir: "/tmp/stems".into(),
                model: "bs-roformer".into(),
            },
        )
        .unwrap();
        assert_eq!(sep.model_used, "bs-roformer-viperx-1297");

        let conv = request_neural_convert(
            &cfg,
            &NeuralConvertRequest {
                vocal_wav_path: sep.vocal_path,
                output_wav_path: "/tmp/converted_rvc48k.wav".into(),
                engine: NeuralEngineKind::RvcV2,
                model_path: Some("/models/kokoro.pth".into()),
                index_path: Some("/models/kokoro.index".into()),
                reference_clip_path: None,
                f0_method: "rmvpe".into(),
                transpose: 2,
                index_rate: 0.75,
                protect: 0.35,
                formant_shift: 1.0,
            },
        )
        .unwrap();
        assert_eq!(conv.engine_used, "rvc-v2-titan-48k");
        assert_eq!(conv.f0_method_used, "rmvpe");

        handle.join().unwrap();
    }

    #[test]
    fn offline_neural_node_emits_explicit_policy_warnings_and_never_silent() {
        let strict_cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".into(),
            fallback_policy: FallbackPolicy::StrictStudio,
            ..Default::default()
        };
        let strict_status = probe_neural_node(&strict_cfg);
        assert!(!strict_status.reachable);
        assert!(strict_status.error.is_some());
        assert!(strict_status
            .warnings
            .iter()
            .any(|w| w.contains("StrictStudio")));

        let preview_cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".into(),
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
            ..Default::default()
        };
        let preview_status = probe_neural_node(&preview_cfg);
        assert!(!preview_status.reachable);
        assert!(preview_status
            .warnings
            .iter()
            .any(|w| w.contains("BS-RoFormer")));
    }

    #[test]
    fn neural_node_config_persists_cleanly() {
        let tmp = std::env::temp_dir().join(format!("veora_nb_cfg_{}", uuid::Uuid::new_v4()));
        let cfg = NeuralNodeConfig {
            endpoint_url: "http://100.64.0.12:18480".into(),
            api_token: Some("lan-key".into()),
            timeout_secs: 180,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();
        let loaded = NeuralNodeConfig::load(&tmp).unwrap();
        assert_eq!(loaded.endpoint_url, "http://100.64.0.12:18480");
        assert_eq!(loaded.fallback_policy, FallbackPolicy::StrictStudio);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_chunked_decoding_overflow_and_crlf_injection_hardening() {
        let valid = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(valid).unwrap(), b"hello world");

        // Overflowing 64-bit chunk length must error cleanly, never panic
        assert!(decode_chunked_body(b"ffffffffffffffff\r\nabc\r\n0\r\n\r\n").is_err());
        // Truncated chunk without zero terminator must error
        assert!(decode_chunked_body(b"5\r\nhello\r\n").is_err());
        // CRLF injection in URL or Bearer token must be rejected
        assert!(parse_http_url("http://127.0.0.1:18480\r\nX-Injected: 1").is_err());
        let bad_tok_cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:18480".into(),
            api_token: Some("tok\r\nX-Evil: 1".into()),
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        assert!(request_neural_separate(
            &bad_tok_cfg,
            &NeuralSeparateRequest {
                input_wav_path: "/tmp/a.wav".into(),
                output_dir: "/tmp".into(),
                model: "bs-roformer".into(),
            }
        )
        .is_err());
    }

    #[test]
    fn neural_train_submit_poll_and_auto_register_to_vault() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for step in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let cl = hdr
                                .lines()
                                .find_map(|l| {
                                    l.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            expected = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(tot) = expected {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let body = match step {
                    0 => serde_json::to_string(&NeuralTrainJobStatus {
                        job_id: "train-kokoro-01".into(),
                        voice_name: "弦卷心".into(),
                        state: TrainJobState::Queued,
                        current_epoch: 0,
                        total_epochs: 200,
                        progress: 0.0,
                        loss_g: None,
                        loss_d: None,
                        mel_loss: None,
                        eta_secs: Some(900),
                        model_path: None,
                        index_path: None,
                        sample_preview_path: None,
                        message: "Queued on RTX 4090".into(),
                        warnings: vec![],
                        loss_history: vec![],
                    })
                    .unwrap(),
                    1 => serde_json::to_string(&NeuralTrainJobStatus {
                        job_id: "train-kokoro-01".into(),
                        voice_name: "弦卷心".into(),
                        state: TrainJobState::Training,
                        current_epoch: 100,
                        total_epochs: 200,
                        progress: 0.5,
                        loss_g: Some(14.2),
                        loss_d: Some(1.8),
                        mel_loss: Some(18.6),
                        eta_secs: Some(420),
                        model_path: None,
                        index_path: None,
                        sample_preview_path: None,
                        message: "Epoch 100/200".into(),
                        warnings: vec![],
                        loss_history: vec![TrainLossPoint {
                            epoch: 100,
                            loss_g: Some(14.2),
                            loss_d: Some(1.8),
                            mel_loss: Some(18.6),
                        }],
                    })
                    .unwrap(),
                    _ => serde_json::to_string(&NeuralTrainJobStatus {
                        job_id: "train-kokoro-01".into(),
                        voice_name: "弦卷心".into(),
                        state: TrainJobState::Completed,
                        current_epoch: 200,
                        total_epochs: 200,
                        progress: 1.0,
                        loss_g: Some(8.4),
                        loss_d: Some(1.4),
                        mel_loss: Some(10.2),
                        eta_secs: Some(0),
                        model_path: Some("/models/kokoro_48k.pth".into()),
                        index_path: Some("/models/kokoro_48k.index".into()),
                        sample_preview_path: Some("/models/kokoro_preview.wav".into()),
                        message: "Training & FAISS index completed".into(),
                        warnings: vec![],
                        loss_history: vec![
                            TrainLossPoint {
                                epoch: 100,
                                loss_g: Some(14.2),
                                loss_d: Some(1.8),
                                mel_loss: Some(18.6),
                            },
                            TrainLossPoint {
                                epoch: 200,
                                loss_g: Some(8.4),
                                loss_d: Some(1.4),
                                mel_loss: Some(10.2),
                            },
                        ],
                    })
                    .unwrap(),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let cfg = NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: Some("train-key".into()),
            timeout_secs: 30,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let submitted = submit_neural_train(
            &cfg,
            &NeuralTrainRequest {
                voice_name: "弦卷心".into(),
                aliases: vec!["Kokoro".into()],
                dataset_dir: "/tmp/curated/slices".into(),
                manifest_path: Some("/tmp/curated/curation_manifest.json".into()),
                sample_rate: 48_000,
                f0_method: "rmvpe".into(),
                total_epochs: 200,
                batch_size: 8,
                save_every_epoch: 50,
                build_faiss_index: true,
            },
        )
        .unwrap();
        assert_eq!(submitted.state, TrainJobState::Queued);

        let mid = poll_neural_train(&cfg, &submitted.job_id).unwrap();
        assert_eq!(mid.state, TrainJobState::Training);
        assert_eq!(mid.current_epoch, 100);

        let done = poll_neural_train(&cfg, &submitted.job_id).unwrap();
        assert_eq!(done.state, TrainJobState::Completed);

        let tmp = std::env::temp_dir().join(format!("veora_train_vault_{}", uuid::Uuid::new_v4()));
        let card = register_trained_voice_to_vault(&tmp, &done, vec!["Kokoro".into()]).unwrap();
        assert_eq!(card.character_name, "弦卷心");
        assert_eq!(card.model_tier, ModelTier::StudioRvcV2);
        assert_eq!(card.model_path, "/models/kokoro_48k.pth");
        assert_eq!(card.index_path.as_deref(), Some("/models/kokoro_48k.index"));

        let vault = CharacterAssetVault::load(&tmp).unwrap();
        assert_eq!(vault.assets.len(), 1);
        assert!(poll_neural_train(&cfg, "../bad").is_err());

        handle.join().unwrap();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_train_job_id_smuggling_and_empty_voice_rejected() {
        let cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 2,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        for bad_id in [
            "",
            "   ",
            "../etc/passwd",
            "job1/../../x",
            "job1 HTTP/1.1",
            "job1?admin=1",
            "job1#frag",
            "job1%2e%2e",
            "job1\r\nX-Injected: 1",
            &"a".repeat(129),
        ] {
            assert!(
                poll_neural_train(&cfg, bad_id).is_err(),
                "expected invalid job_id '{bad_id}' to be rejected"
            );
        }

        let tmp = std::env::temp_dir().join(format!("veora_nb_rt_{}", uuid::Uuid::new_v4()));
        let empty_voice_status = NeuralTrainJobStatus {
            job_id: "job_ok_1".to_string(),
            voice_name: "   ".to_string(),
            state: TrainJobState::Completed,
            current_epoch: 200,
            total_epochs: 200,
            progress: 1.0,
            loss_g: None,
            loss_d: None,
            mel_loss: None,
            eta_secs: Some(0),
            model_path: Some("/models/a.pth".to_string()),
            index_path: None,
            sample_preview_path: None,
            message: "done".to_string(),
            warnings: vec![],
            loss_history: vec![],
        };
        assert!(register_trained_voice_to_vault(&tmp, &empty_voice_status, vec![]).is_err());
        assert!(cancel_neural_train(&cfg, "../bad").is_err());
    }

    #[test]
    fn neural_bridge_cross_process_contract_with_reference_server() {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};

        let server_py = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../services/neural-node/server.py");
        if !server_py.is_file() {
            return;
        }
        let Ok(mut child) = Command::new("python3")
            .arg(&server_py)
            .args(["--host", "127.0.0.1", "--port", "0", "--token", "contract-tok"])
            .env("VEORA_NODE_QUIET", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        else {
            return;
        };

        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut ready_line = String::new();
        let _ = reader.read_line(&mut ready_line);
        let endpoint_url = ready_line
            .trim()
            .strip_prefix("VEORA_NEURAL_NODE_READY ")
            .expect("reference neural node should emit READY line")
            .to_string();

        // 1. Wrong token must fail auth (unreachable / HTTP 401)
        let bad_cfg = NeuralNodeConfig {
            endpoint_url: endpoint_url.clone(),
            api_token: Some("wrong-tok".to_string()),
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let bad_status = probe_neural_node(&bad_cfg);
        assert!(!bad_status.reachable);

        // 2. Matching Bearer token must succeed & decode NeuralNodeHealth cleanly
        let ok_cfg = NeuralNodeConfig {
            endpoint_url,
            api_token: Some("contract-tok".to_string()),
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let ok_status = probe_neural_node(&ok_cfg);
        let _ = child.kill();
        let _ = child.wait();

        assert!(ok_status.reachable, "expected reachable, err={:?}", ok_status.error);
        let health = ok_status.health.expect("health payload");
        assert_eq!(health.status, "ok");
        assert!(!health.version.is_empty());
    }

    #[test]
    fn diagnose_neural_node_reports_full_studio_matrix_and_synthetic_separate_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let content_len = hdr
                                .lines()
                                .find_map(|l| {
                                    let lower = l.to_ascii_lowercase();
                                    lower
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + content_len);
                        }
                    }
                    if let Some(tot) = expected_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let text = String::from_utf8_lossy(&raw);
                let first_line = text.lines().next().unwrap_or("");
                let body_start = raw
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|p| p + 4)
                    .unwrap_or(raw.len());
                let body_str = String::from_utf8_lossy(&raw[body_start..]);
                let resp_json = if first_line.starts_with("GET /health ") {
                    r#"{"status":"ok","device":"RTX 4090","vram_gb":24.0,"version":"diag-1.0","capabilities":{"bs_roformer":true,"rmvpe":true,"rvc_v2_48k":true,"seed_vc":true,"uvr_dereverb":true,"rvc_v2_train":true}}"#.to_string()
                } else if first_line.starts_with("POST /v1/separate ") {
                    let req: NeuralSeparateRequest = serde_json::from_str(&body_str).unwrap();
                    let out_dir = Path::new(&req.output_dir);
                    let v = out_dir.join("vocal.wav");
                    let b = out_dir.join("backing.wav");
                    fs::copy(&req.input_wav_path, &v).unwrap();
                    fs::copy(&req.input_wav_path, &b).unwrap();
                    serde_json::to_string(&NeuralSeparateResponse {
                        vocal_path: v.to_string_lossy().into_owned(),
                        backing_path: b.to_string_lossy().into_owned(),
                        model_used: "bs-roformer-1297".to_string(),
                        elapsed_ms: 4,
                        warnings: vec![],
                    })
                    .unwrap()
                } else {
                    "{}".to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let cfg = NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: None,
            timeout_secs: 10,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let report = diagnose_neural_node(&cfg, true);
        server.join().unwrap();

        assert!(report.reachable);
        assert!(report.overall_studio_ready);
        assert_eq!(report.checks.len(), 6);
        assert!(
            report
                .checks
                .iter()
                .all(|c| c.state == DiagnosticState::Pass),
            "expected all checks Pass, got {:?}",
            report.checks
        );
    }

    #[test]
    fn diagnose_neural_node_reports_honest_failure_when_offline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let cfg = NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: None,
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let report = diagnose_neural_node(&cfg, true);
        assert!(!report.reachable);
        assert!(!report.overall_studio_ready);
        assert_eq!(report.checks[0].name, "health_probe");
        assert_eq!(report.checks[0].state, DiagnosticState::Fail);
        assert!(!report.warnings.is_empty());
    }

    #[test]
    fn cancel_neural_train_roundtrip_and_loss_history_parse() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(&buf[..n]);
            assert!(
                req_text.starts_with("POST /v1/train/train_abc123/cancel "),
                "unexpected request line: {req_text}"
            );
            let body = serde_json::to_string(&NeuralTrainJobStatus {
                job_id: "train_abc123".into(),
                voice_name: "Kokoro".into(),
                state: TrainJobState::Cancelled,
                current_epoch: 40,
                total_epochs: 200,
                progress: 0.2,
                loss_g: Some(15.4),
                loss_d: Some(2.0),
                mel_loss: Some(21.5),
                eta_secs: None,
                model_path: None,
                index_path: None,
                sample_preview_path: None,
                message: "cancelled by user".into(),
                warnings: vec![],
                loss_history: vec![
                    TrainLossPoint {
                        epoch: 20,
                        loss_g: Some(19.1),
                        loss_d: Some(2.3),
                        mel_loss: Some(25.0),
                    },
                    TrainLossPoint {
                        epoch: 40,
                        loss_g: Some(15.4),
                        loss_d: Some(2.0),
                        mel_loss: Some(21.5),
                    },
                ],
            })
            .unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        });

        let cfg = NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: Some("tok".into()),
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        let status = cancel_neural_train(&cfg, "train_abc123").unwrap();
        server.join().unwrap();

        assert_eq!(status.state, TrainJobState::Cancelled);
        assert_eq!(status.mel_loss, Some(21.5));
        assert_eq!(status.loss_history.len(), 2);
        assert_eq!(status.loss_history[1].epoch, 40);
        assert_eq!(status.eta_secs, None);
    }
}
