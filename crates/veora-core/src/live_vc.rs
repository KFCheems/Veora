//! Low-latency Realtime Live VC Preview engine (pure-Rust ring buffer + VAD gate +
//! Local ONNX RVC v2 warm-pool / Remote Neural Node dispatch + Hann overlap stitching).
//!
//! Designed for real-time microphone voice-model auditioning before committing to a full-song cover:
//! - Bounded preallocated `LiveVcRingBuffer` with NaN/Inf sanitization (zero hot-path reallocation).
//! - Energy + hysteresis `LiveVcVadGate` that bypasses silence blocks with a smooth cosine release
//!   ramp to prevent RVC silence hallucination / breath babble artifacts.
//! - Backend priority:
//!   1. Local ONNX RVC v2 (reuses the warm `SESSION_POOL` from `local_onnx.rs` for low latency).
//!   2. Remote Studio Neural Node (`/v1/convert` RVC v2 / Seed-VC).
//!   3. `StrictStudio` fails closed cleanly; `AllowPreviewWithWarning` emits an explicit
//!      `[PREVIEW DEGRADATION]` warning and never masquerades DSP shifting as studio neural VC.

use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uuid::Uuid;
use veora_dsp::{decode_audio_file, export_wav, AudioBuffer, LivePitchShifter, WavBitDepth};

use crate::local_onnx::{
    convert_vocal_rvc_local_onnx, probe_local_onnx, LocalOnnxConfig, LocalOnnxRvcRequest,
};
use crate::neural_bridge::{
    probe_neural_node, request_neural_convert, FallbackPolicy, NeuralConvertRequest,
    NeuralEngineKind, NeuralNodeConfig,
};
use crate::CoreError;

/// Hard upper bound on a single streaming Live VC chunk (4 seconds @ 48 kHz) to prevent OOM.
pub const MAX_LIVE_VC_CHUNK_SAMPLES: usize = 192_000;

/// Fixed-capacity pure-Rust ring buffer for real-time microphone capture & lookback context.
#[derive(Debug, Clone)]
pub struct LiveVcRingBuffer {
    storage: Vec<f32>,
    write_pos: usize,
    filled: usize,
    total_written: u64,
    overruns: u64,
}

impl LiveVcRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            storage: vec![0.0; cap],
            write_pos: 0,
            filled: 0,
            total_written: 0,
            overruns: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    pub fn available(&self) -> usize {
        self.filled
    }

    pub fn total_written(&self) -> u64 {
        self.total_written
    }

    pub fn overruns(&self) -> u64 {
        self.overruns
    }

    pub fn clear(&mut self) {
        self.storage.fill(0.0);
        self.write_pos = 0;
        self.filled = 0;
        self.total_written = 0;
        self.overruns = 0;
    }

    /// Push incoming mono audio samples into the ring buffer, sanitizing non-finite values.
    pub fn push_slice(&mut self, samples: &[f32]) {
        let cap = self.storage.len();
        if cap == 0 || samples.is_empty() {
            return;
        }
        if samples.len() > cap {
            self.overruns = self.overruns.saturating_add((samples.len() - cap) as u64);
        }
        let start_idx = samples.len().saturating_sub(cap);
        for &raw in &samples[start_idx..] {
            let clean = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.storage[self.write_pos] = clean;
            self.write_pos += 1;
            if self.write_pos == cap {
                self.write_pos = 0;
            }
            if self.filled < cap {
                self.filled += 1;
            }
        }
        self.total_written = self.total_written.saturating_add(samples.len() as u64);
    }

    /// Copy the latest `dst.len().min(self.available())` samples chronologically into `dst`.
    /// Returns the number of samples written (if `dst` is larger than `available()`, leading
    /// elements are zero-padded so the newest sample always aligns with `dst[dst.len() - 1]`).
    pub fn read_latest_into(&self, dst: &mut [f32]) -> usize {
        let want = dst.len();
        if want == 0 {
            return 0;
        }
        let avail = self.filled.min(want);
        let pad = want - avail;
        for s in &mut dst[..pad] {
            *s = 0.0;
        }
        if avail == 0 {
            return 0;
        }
        let cap = self.storage.len();
        let start = (self.write_pos + cap - avail) % cap;
        let first_part = (cap - start).min(avail);
        dst[pad..pad + first_part].copy_from_slice(&self.storage[start..start + first_part]);
        if first_part < avail {
            let rem = avail - first_part;
            dst[pad + first_part..pad + avail].copy_from_slice(&self.storage[..rem]);
        }
        avail
    }
}

/// RMS + hysteresis Voice Activity Detector gate preventing RVC silence artifacts.
#[derive(Debug, Clone)]
pub struct LiveVcVadGate {
    threshold_db: f32,
    hangover_samples: usize,
    hangover_remaining: usize,
    was_active: bool,
}

impl LiveVcVadGate {
    pub fn new(sample_rate: u32, threshold_db: f32, hangover_ms: u32) -> Self {
        let thr = if threshold_db.is_finite() {
            threshold_db.clamp(-80.0, -6.0)
        } else {
            -42.0
        };
        let sr = sample_rate.clamp(8_000, 96_000) as usize;
        let hang = (sr * hangover_ms.clamp(20, 1500) as usize) / 1000;
        Self {
            threshold_db: thr,
            hangover_samples: hang,
            hangover_remaining: 0,
            was_active: false,
        }
    }

    pub fn reset(&mut self) {
        self.hangover_remaining = 0;
        self.was_active = false;
    }

    /// Evaluate a block and return `(is_active, rms_db)`.
    pub fn evaluate(&mut self, block: &[f32]) -> (bool, f32) {
        let rms_db = compute_rms_db(block);
        // Hysteresis: open at threshold_db, close 3 dB lower after hangover expires.
        let open_thr = self.threshold_db;
        let hold_thr = (self.threshold_db - 3.0).max(-85.0);
        let active = if rms_db >= open_thr || (self.was_active && rms_db >= hold_thr) {
            self.hangover_remaining = self.hangover_samples;
            true
        } else if self.hangover_remaining > 0 {
            self.hangover_remaining = self.hangover_remaining.saturating_sub(block.len());
            true
        } else {
            false
        };
        self.was_active = active;
        (active, rms_db)
    }
}

fn default_sample_rate() -> u32 {
    48_000
}
fn default_block_ms() -> u32 {
    320
}
fn default_context_ms() -> u32 {
    960
}
fn default_crossfade_ms() -> u32 {
    24
}
fn default_vad_threshold_db() -> f32 {
    -42.0
}
fn default_vad_hangover_ms() -> u32 {
    180
}
fn default_index_rate() -> f32 {
    0.5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveVcPreviewConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_block_ms")]
    pub block_ms: u32,
    #[serde(default = "default_context_ms")]
    pub context_ms: u32,
    #[serde(default = "default_crossfade_ms")]
    pub crossfade_ms: u32,
    #[serde(default = "default_vad_threshold_db")]
    pub vad_threshold_db: f32,
    #[serde(default = "default_vad_hangover_ms")]
    pub vad_hangover_ms: u32,
    #[serde(default)]
    pub semitone_shift: f32,
    #[serde(default)]
    pub formant_shift: f32,
    #[serde(default = "default_index_rate")]
    pub index_rate: f32,
    #[serde(default)]
    pub rvc_model_path: Option<String>,
    #[serde(default)]
    pub rvc_index_path: Option<String>,
    #[serde(default)]
    pub reference_clip_path: Option<String>,
    #[serde(default)]
    pub fallback_policy: FallbackPolicy,
}

impl Default for LiveVcPreviewConfig {
    fn default() -> Self {
        Self {
            sample_rate: default_sample_rate(),
            block_ms: default_block_ms(),
            context_ms: default_context_ms(),
            crossfade_ms: default_crossfade_ms(),
            vad_threshold_db: default_vad_threshold_db(),
            vad_hangover_ms: default_vad_hangover_ms(),
            semitone_shift: 0.0,
            formant_shift: 0.0,
            index_rate: default_index_rate(),
            rvc_model_path: None,
            rvc_index_path: None,
            reference_clip_path: None,
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
        }
    }
}

impl LiveVcPreviewConfig {
    pub fn sanitized(&self) -> Self {
        let sr = self.sample_rate.clamp(16_000, 96_000);
        let block_ms = self.block_ms.clamp(80, 2000);
        let context_ms = self.context_ms.clamp(block_ms, 4000);
        let crossfade_ms = self.crossfade_ms.clamp(4, (block_ms / 2).clamp(4, 120));
        let vad_threshold_db = if self.vad_threshold_db.is_finite() {
            self.vad_threshold_db.clamp(-80.0, -6.0)
        } else {
            default_vad_threshold_db()
        };
        let semitone_shift = if self.semitone_shift.is_finite() {
            self.semitone_shift.clamp(-24.0, 24.0)
        } else {
            0.0
        };
        let formant_shift = if self.formant_shift.is_finite() {
            self.formant_shift.clamp(-12.0, 12.0)
        } else {
            0.0
        };
        let index_rate = if self.index_rate.is_finite() {
            self.index_rate.clamp(0.0, 1.0)
        } else {
            default_index_rate()
        };
        Self {
            sample_rate: sr,
            block_ms,
            context_ms,
            crossfade_ms,
            vad_threshold_db,
            vad_hangover_ms: self.vad_hangover_ms.clamp(20, 1500),
            semitone_shift,
            formant_shift,
            index_rate,
            rvc_model_path: normalize_opt_str(self.rvc_model_path.as_deref()),
            rvc_index_path: normalize_opt_str(self.rvc_index_path.as_deref()),
            reference_clip_path: normalize_opt_str(self.reference_clip_path.as_deref()),
            fallback_policy: self.fallback_policy,
        }
    }

    pub fn window_samples(&self) -> usize {
        ((self.sample_rate as usize) * (self.context_ms as usize)) / 1000
    }

    pub fn crossfade_samples(&self) -> usize {
        (((self.sample_rate as usize) * (self.crossfade_ms as usize)) / 1000).max(16)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveVcChunkResult {
    pub sample_rate: u32,
    pub num_samples: usize,
    pub audio_pcm16_b64: String,
    pub vad_active: bool,
    pub skipped_silence: bool,
    pub input_rms_db: f32,
    pub output_rms_db: f32,
    pub latency_ms: u64,
    pub rtf: f32,
    pub backend_used: String,
    pub is_studio_neural: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveVcStreamSummary {
    pub input_path: String,
    pub output_path: String,
    pub sample_rate: u32,
    pub total_duration_secs: f32,
    pub blocks_total: usize,
    pub blocks_voiced: usize,
    pub blocks_gated_silence: usize,
    pub avg_latency_ms: f32,
    pub avg_rtf: f32,
    pub backend_used: String,
    pub is_studio_neural: bool,
    pub warnings: Vec<String>,
}

/// Stateful streaming Live VC Preview session holding the ring buffer, VAD hysteresis,
/// overlap-add stitching tail, and fallback pitch shifter state.
pub struct LiveVcSession {
    config: LiveVcPreviewConfig,
    ring: LiveVcRingBuffer,
    vad: LiveVcVadGate,
    prev_tail: Vec<f32>,
    window_scratch: Vec<f32>,
    pitch_shifter: LivePitchShifter,
}

impl LiveVcSession {
    pub fn new(config: LiveVcPreviewConfig) -> Self {
        let cfg = config.sanitized();
        let win_samples = cfg.window_samples().max(1024);
        let xfade_samples = cfg.crossfade_samples();
        Self {
            ring: LiveVcRingBuffer::new(win_samples.max(MAX_LIVE_VC_CHUNK_SAMPLES)),
            vad: LiveVcVadGate::new(cfg.sample_rate, cfg.vad_threshold_db, cfg.vad_hangover_ms),
            prev_tail: vec![0.0; xfade_samples],
            window_scratch: vec![0.0; win_samples],
            pitch_shifter: LivePitchShifter::new(cfg.sample_rate),
            config: cfg,
        }
    }

    pub fn config(&self) -> &LiveVcPreviewConfig {
        &self.config
    }

    pub fn reset(&mut self) {
        self.ring.clear();
        self.vad.reset();
        self.prev_tail.fill(0.0);
        self.window_scratch.fill(0.0);
        self.pitch_shifter = LivePitchShifter::new(self.config.sample_rate);
    }

    pub fn reconfigure(&mut self, next: LiveVcPreviewConfig) {
        let clean = next.sanitized();
        let structural_change = clean.sample_rate != self.config.sample_rate
            || clean.context_ms != self.config.context_ms
            || clean.crossfade_ms != self.config.crossfade_ms;
        self.config = clean;
        if structural_change {
            let win_samples = self.config.window_samples().max(1024);
            let xfade_samples = self.config.crossfade_samples();
            self.ring = LiveVcRingBuffer::new(win_samples.max(MAX_LIVE_VC_CHUNK_SAMPLES));
            self.prev_tail = vec![0.0; xfade_samples];
            self.window_scratch = vec![0.0; win_samples];
            self.pitch_shifter = LivePitchShifter::new(self.config.sample_rate);
        }
        self.vad = LiveVcVadGate::new(
            self.config.sample_rate,
            self.config.vad_threshold_db,
            self.config.vad_hangover_ms,
        );
    }

    /// Process one mono audio block (`f32`, `-1.0..=1.0`) and return converted mono samples
    /// of exact length `input_block.len()`, plus telemetry & transparent degradation warnings.
    pub fn process_block(
        &mut self,
        input_block: &[f32],
        local_onnx_cfg: Option<&LocalOnnxConfig>,
        neural_node_cfg: Option<&NeuralNodeConfig>,
    ) -> Result<(Vec<f32>, LiveVcChunkResult), CoreError> {
        let t0 = Instant::now();
        let n = input_block.len();
        if n == 0 {
            return Ok((
                Vec::new(),
                LiveVcChunkResult {
                    sample_rate: self.config.sample_rate,
                    num_samples: 0,
                    audio_pcm16_b64: String::new(),
                    vad_active: false,
                    skipped_silence: true,
                    input_rms_db: -120.0,
                    output_rms_db: -120.0,
                    latency_ms: 0,
                    rtf: 0.0,
                    backend_used: "vad-gate:idle".to_string(),
                    is_studio_neural: false,
                    warnings: Vec::new(),
                },
            ));
        }
        if n > MAX_LIVE_VC_CHUNK_SAMPLES {
            return Err(CoreError::Other(format!(
                "Live VC chunk too large ({n} samples > max {MAX_LIVE_VC_CHUNK_SAMPLES})"
            )));
        }

        // 1. Ingest into ring buffer (sanitizes NaN/Inf) & evaluate VAD gate.
        self.ring.push_slice(input_block);
        let (vad_active, input_rms_db) = self.vad.evaluate(input_block);

        if !vad_active {
            // Output smooth cosine fade-out of previous tail into clean silence so RVC never
            // hallucinates breath/babble on background room noise.
            let mut out = vec![0.0_f32; n];
            let fade_len = self.prev_tail.len().min(n);
            for (i, sample) in out.iter_mut().take(fade_len).enumerate() {
                let t = (i as f32 + 0.5) / fade_len as f32;
                let fade_out = 0.5 * (1.0 + (PI * t).cos());
                *sample = self.prev_tail[i] * fade_out;
            }
            self.prev_tail.fill(0.0);
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            let dur_secs = n as f32 / self.config.sample_rate as f32;
            let rtf = if dur_secs > 0.0 {
                (elapsed_ms as f32 / 1000.0) / dur_secs
            } else {
                0.0
            };
            let output_rms_db = compute_rms_db(&out);
            let audio_pcm16_b64 = encode_pcm16_mono_b64(&out);
            let meta = LiveVcChunkResult {
                sample_rate: self.config.sample_rate,
                num_samples: n,
                audio_pcm16_b64,
                vad_active: false,
                skipped_silence: true,
                input_rms_db,
                output_rms_db,
                latency_ms: elapsed_ms,
                rtf,
                backend_used: "vad-gate:silence-bypass".to_string(),
                is_studio_neural: true,
                warnings: Vec::new(),
            };
            return Ok((out, meta));
        }

        // 2. Pull lookback context + current block from ring buffer into scratch buffer.
        let win_len = self.config.window_samples().max(n);
        if self.window_scratch.len() != win_len {
            self.window_scratch.resize(win_len, 0.0);
        }
        self.ring.read_latest_into(&mut self.window_scratch);

        // 3. Dispatch to studio neural backend (Local ONNX warm pool -> Remote Neural Node -> policy).
        let (mut converted_block, backend_used, is_studio_neural, warnings) =
            self.infer_window_tail(n, local_onnx_cfg, neural_node_cfg)?;

        // 4. Sanitize & stitch block boundary with complementary Hann crossfade against `prev_tail`.
        for s in &mut converted_block {
            if !s.is_finite() {
                *s = 0.0;
            } else {
                *s = s.clamp(-1.0, 1.0);
            }
        }
        let fade_len = self.prev_tail.len().min(converted_block.len());
        for (i, sample) in converted_block.iter_mut().take(fade_len).enumerate() {
            let t = (i as f32 + 0.5) / fade_len as f32;
            let fade_in = 0.5 * (1.0 - (PI * t).cos());
            let fade_out = 1.0 - fade_in;
            *sample = *sample * fade_in + self.prev_tail[i] * fade_out;
        }
        // Save trailing samples for next block's overlap stitch.
        let tail_cap = self.prev_tail.len();
        self.prev_tail.fill(0.0);
        let copy_len = tail_cap.min(converted_block.len());
        let src_start = converted_block.len() - copy_len;
        self.prev_tail[..copy_len].copy_from_slice(&converted_block[src_start..]);

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let dur_secs = n as f32 / self.config.sample_rate as f32;
        let rtf = if dur_secs > 0.0 {
            (elapsed_ms as f32 / 1000.0) / dur_secs
        } else {
            0.0
        };
        let output_rms_db = compute_rms_db(&converted_block);
        let audio_pcm16_b64 = encode_pcm16_mono_b64(&converted_block);
        let meta = LiveVcChunkResult {
            sample_rate: self.config.sample_rate,
            num_samples: n,
            audio_pcm16_b64,
            vad_active: true,
            skipped_silence: false,
            input_rms_db,
            output_rms_db,
            latency_ms: elapsed_ms,
            rtf,
            backend_used,
            is_studio_neural,
            warnings,
        };
        Ok((converted_block, meta))
    }

    /// Decode base64 mono PCM16 chunk, run `process_block`, and return `LiveVcChunkResult`.
    pub fn process_pcm16_b64_chunk(
        &mut self,
        pcm16_b64: &str,
        local_onnx_cfg: Option<&LocalOnnxConfig>,
        neural_node_cfg: Option<&NeuralNodeConfig>,
    ) -> Result<LiveVcChunkResult, CoreError> {
        let samples = decode_pcm16_mono_b64(pcm16_b64)?;
        let (_, result) = self.process_block(&samples, local_onnx_cfg, neural_node_cfg)?;
        Ok(result)
    }

    fn infer_window_tail(
        &mut self,
        block_len: usize,
        local_onnx_cfg: Option<&LocalOnnxConfig>,
        neural_node_cfg: Option<&NeuralNodeConfig>,
    ) -> Result<(Vec<f32>, String, bool, Vec<String>), CoreError> {
        let mut warnings = Vec::new();
        let sr = self.config.sample_rate;

        // Tier A: Local ONNX RVC v2 (reuses Round 49 warm SESSION_POOL).
        if let Some(onnx_cfg) = local_onnx_cfg {
            let status = probe_local_onnx(onnx_cfg);
            let override_model = self
                .config
                .rvc_model_path
                .as_deref()
                .filter(|p| p.to_ascii_lowercase().ends_with(".onnx"));
            if status.can_run_rvc_with_override(override_model) {
                let win_buf = AudioBuffer::from_planar(sr, vec![self.window_scratch.clone()])?;
                let req = LocalOnnxRvcRequest {
                    rvc_model_path: override_model.map(Path::new),
                    rvc_index_path: self.config.rvc_index_path.as_deref().map(Path::new),
                    index_rate: Some(self.config.index_rate),
                    semitone_shift: self.config.semitone_shift,
                    speaker_id: None,
                    f0_override_10ms: None,
                };
                match convert_vocal_rvc_local_onnx(&win_buf, &req, onnx_cfg) {
                    Ok(res) => {
                        let mono = res.audio.to_mono_vec();
                        let tail = extract_aligned_tail(&mono, block_len);
                        return Ok((tail, res.backend, true, warnings));
                    }
                    Err(e) => {
                        warnings.push(format!("Local ONNX RVC live chunk failed: {e}"));
                    }
                }
            }
        }

        // Tier B: Remote Studio GPU Neural Node (/v1/convert).
        if let Some(node_cfg) = neural_node_cfg {
            let status = probe_neural_node(node_cfg);
            let caps = status.health.as_ref().map(|h| &h.capabilities);
            let has_rvc = status.reachable && caps.map(|c| c.rvc_v2_48k).unwrap_or(false);
            let has_seed = status.reachable && caps.map(|c| c.seed_vc).unwrap_or(false);
            if has_rvc || has_seed {
                let use_rvc = has_rvc && self.config.rvc_model_path.is_some();
                let engine = if use_rvc {
                    NeuralEngineKind::RvcV2
                } else if has_seed && self.config.reference_clip_path.is_some() {
                    NeuralEngineKind::SeedVc
                } else if has_rvc {
                    NeuralEngineKind::RvcV2
                } else {
                    NeuralEngineKind::SeedVc
                };
                let tmp_dir =
                    std::env::temp_dir().join(format!("veora_live_vc_{}", Uuid::new_v4()));
                let _ = std::fs::create_dir_all(&tmp_dir);
                let in_wav = tmp_dir.join("in.wav");
                let out_wav = tmp_dir.join("out.wav");
                let win_buf = AudioBuffer::from_planar(sr, vec![self.window_scratch.clone()])?;
                let res = export_wav(&win_buf, &in_wav, WavBitDepth::Int24, sr)
                    .map_err(CoreError::from)
                    .and_then(|_| {
                        request_neural_convert(
                            node_cfg,
                            &NeuralConvertRequest {
                                vocal_wav_path: in_wav.to_string_lossy().to_string(),
                                output_wav_path: out_wav.to_string_lossy().to_string(),
                                engine,
                                model_path: self.config.rvc_model_path.clone(),
                                index_path: self.config.rvc_index_path.clone(),
                                reference_clip_path: self.config.reference_clip_path.clone(),
                                f0_method: "rmvpe".to_string(),
                                transpose: self.config.semitone_shift.round() as i32,
                                index_rate: self.config.index_rate,
                                protect: 0.33,
                                formant_shift: self.config.formant_shift,
                            },
                        )
                    })
                    .and_then(|resp| {
                        let out_buf = decode_audio_file(&out_wav)?;
                        let mono = out_buf.to_mono_vec();
                        Ok((extract_aligned_tail(&mono, block_len), resp))
                    });
                let _ = std::fs::remove_dir_all(&tmp_dir);
                match res {
                    Ok((tail, resp)) => {
                        warnings.extend(resp.warnings);
                        return Ok((
                            tail,
                            format!("neural-node:{}", resp.engine_used),
                            true,
                            warnings,
                        ));
                    }
                    Err(e) => {
                        warnings.push(format!("Remote Neural Node live chunk failed: {e}"));
                    }
                }
            }
        }

        // Tier C: StrictStudio hard fail-closed vs AllowPreviewWithWarning transparent DSP preview.
        if self.config.fallback_policy == FallbackPolicy::StrictStudio {
            return Err(CoreError::Other(
                "StrictStudio policy blocked Live VC Preview: neither Local ONNX RVC v2 nor a remote Studio GPU Neural Node (/v1/convert) is ready."
                    .to_string(),
            ));
        }

        warnings.push(
            "[PREVIEW DEGRADATION] Studio neural backend (Local ONNX RVC v2 / Remote GPU Node) is unavailable; using pure-Rust LivePitchShifter preview only (NOT studio voice timbre conversion)."
                .to_string(),
        );
        let ratio = 2.0_f32.powf(self.config.semitone_shift / 12.0).clamp(0.5, 2.0);
        let start = self.window_scratch.len().saturating_sub(block_len);
        let mut out = Vec::with_capacity(block_len);
        for &s in &self.window_scratch[start..] {
            out.push(self.pitch_shifter.process_sample(s, ratio));
        }
        Ok((out, "preview-dsp:live-pitch-shifter".to_string(), false, warnings))
    }
}

/// Stream an entire audio file block-by-block through `LiveVcSession`, export the stitched
/// preview WAV, and return full streaming telemetry (for CLI `veora live-preview` & benchmarks).
pub fn run_live_vc_preview_file(
    input_path: &Path,
    output_path: &Path,
    config: &LiveVcPreviewConfig,
    local_onnx_cfg: Option<&LocalOnnxConfig>,
    neural_node_cfg: Option<&NeuralNodeConfig>,
) -> Result<LiveVcStreamSummary, CoreError> {
    let decoded = decode_audio_file(input_path)?;
    let mut cfg = config.sanitized();
    cfg.sample_rate = decoded.sample_rate.clamp(16_000, 96_000);
    let mono = decoded.to_mono_vec();
    let block_samples = (((cfg.sample_rate as usize) * (cfg.block_ms as usize)) / 1000)
        .clamp(256, MAX_LIVE_VC_CHUNK_SAMPLES);

    let mut session = LiveVcSession::new(cfg.clone());
    let mut stitched = Vec::with_capacity(mono.len());
    let mut blocks_total = 0usize;
    let mut blocks_voiced = 0usize;
    let mut blocks_gated_silence = 0usize;
    let mut latency_sum_ms = 0u64;
    let mut rtf_sum = 0.0_f64;
    let mut backend_used = "vad-gate:silence-bypass".to_string();
    let mut is_studio_neural = true;
    let mut warnings: Vec<String> = Vec::new();

    for chunk in mono.chunks(block_samples) {
        let (out_block, meta) = session.process_block(chunk, local_onnx_cfg, neural_node_cfg)?;
        stitched.extend_from_slice(&out_block);
        blocks_total += 1;
        if meta.vad_active {
            blocks_voiced += 1;
            backend_used = meta.backend_used;
            is_studio_neural = is_studio_neural && meta.is_studio_neural;
        } else {
            blocks_gated_silence += 1;
        }
        latency_sum_ms = latency_sum_ms.saturating_add(meta.latency_ms);
        rtf_sum += meta.rtf as f64;
        for w in meta.warnings {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let out_buf = AudioBuffer::from_planar(cfg.sample_rate, vec![stitched])?;
    export_wav(&out_buf, output_path, WavBitDepth::Int24, cfg.sample_rate)?;

    let denom = blocks_total.max(1) as f32;
    Ok(LiveVcStreamSummary {
        input_path: input_path.to_string_lossy().to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        sample_rate: cfg.sample_rate,
        total_duration_secs: mono.len() as f32 / cfg.sample_rate as f32,
        blocks_total,
        blocks_voiced,
        blocks_gated_silence,
        avg_latency_ms: latency_sum_ms as f32 / denom,
        avg_rtf: (rtf_sum / denom as f64) as f32,
        backend_used,
        is_studio_neural,
        warnings,
    })
}

fn extract_aligned_tail(mono: &[f32], block_len: usize) -> Vec<f32> {
    if mono.len() >= block_len {
        mono[mono.len() - block_len..].to_vec()
    } else {
        let mut out = vec![0.0_f32; block_len];
        let offset = block_len - mono.len();
        out[offset..].copy_from_slice(mono);
        out
    }
}

fn compute_rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for &s in samples {
        if s.is_finite() {
            let v = s as f64;
            sum_sq += v * v;
            count += 1;
        }
    }
    if count == 0 {
        return -120.0;
    }
    let rms = (sum_sq / count as f64).sqrt();
    if rms <= 1e-6 {
        -120.0
    } else {
        (20.0 * rms.log10()) as f32
    }
}

fn normalize_opt_str(s: Option<&str>) -> Option<String> {
    s.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode mono `f32` samples (`-1.0..=1.0`) as little-endian PCM16 standard Base64.
pub fn encode_pcm16_mono_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Decode standard Base64 little-endian mono PCM16 into normalized `f32` samples.
pub fn decode_pcm16_mono_b64(input: &str) -> Result<Vec<f32>, CoreError> {
    let max_raw_bytes = MAX_LIVE_VC_CHUNK_SAMPLES * 2;
    let est_bytes = (input.len() / 4).saturating_mul(3);
    // Reject absurdly oversized payloads before allocating a large intermediate buffer.
    if est_bytes > max_raw_bytes.saturating_add(4096) {
        return Err(CoreError::Other(format!(
            "Live VC PCM16 payload too large (estimated {est_bytes} bytes > max {max_raw_bytes} bytes)"
        )));
    }
    let mut raw = Vec::with_capacity(est_bytes.min(max_raw_bytes));
    let mut buf = [0u8; 4];
    let mut buf_len = 0usize;
    let mut pad = 0usize;

    for byte in input.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => {
                return Err(CoreError::Other(
                    "Invalid base64 character in Live VC PCM16 payload".to_string(),
                ));
            }
        };
        buf[buf_len] = val;
        buf_len += 1;
        if buf_len == 4 {
            let n = ((buf[0] as u32) << 18)
                | ((buf[1] as u32) << 12)
                | ((buf[2] as u32) << 6)
                | (buf[3] as u32);
            raw.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                raw.push(((n >> 8) & 0xFF) as u8);
            }
            if pad == 0 {
                raw.push((n & 0xFF) as u8);
            }
            if raw.len() / 2 > MAX_LIVE_VC_CHUNK_SAMPLES {
                return Err(CoreError::Other(format!(
                    "Live VC PCM16 chunk exceeds max {} samples",
                    MAX_LIVE_VC_CHUNK_SAMPLES
                )));
            }
            buf_len = 0;
            pad = 0;
        }
    }
    if buf_len != 0 {
        return Err(CoreError::Other(
            "Truncated base64 block in Live VC PCM16 payload".to_string(),
        ));
    }
    if raw.len() % 2 != 0 {
        return Err(CoreError::Other(
            "Odd byte count in Live VC PCM16 payload".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    let mut i = 0;
    while i + 1 < raw.len() {
        let q = i16::from_le_bytes([raw[i], raw[i + 1]]);
        out.push((q as f32 / 32768.0).clamp(-1.0, 1.0));
        i += 2;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraparound_sanitizes_nan_and_reads_latest_window() {
        let mut rb = LiveVcRingBuffer::new(8);
        rb.push_slice(&[0.1, f32::NAN, f32::INFINITY, -2.5, 0.5]);
        assert_eq!(rb.available(), 5);
        assert_eq!(rb.overruns(), 0);

        let mut dst = [0.0_f32; 6];
        let got = rb.read_latest_into(&mut dst);
        assert_eq!(got, 5);
        assert_eq!(dst, [0.0, 0.1, 0.0, 0.0, -1.0, 0.5]);

        // Wrap around past capacity 8.
        rb.push_slice(&[0.6, 0.7, 0.8, 0.9, 1.0]);
        assert_eq!(rb.available(), 8);
        let mut dst8 = [0.0_f32; 8];
        let got8 = rb.read_latest_into(&mut dst8);
        assert_eq!(got8, 8);
        assert_eq!(dst8, [0.0, -1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);

        // Roundtrip PCM16 base64 encode/decode.
        let b64 = encode_pcm16_mono_b64(&dst8);
        let decoded = decode_pcm16_mono_b64(&b64).unwrap();
        assert_eq!(decoded.len(), 8);
        for (a, b) in dst8.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn vad_gate_suppresses_silence_and_prevents_rvc_hallucination_with_hangover() {
        let sr = 48_000;
        let block = 4_800; // 100 ms
        let mut vad = LiveVcVadGate::new(sr, -36.0, 150);

        let silence = vec![1e-5_f32; block];
        let (act0, db0) = vad.evaluate(&silence);
        assert!(!act0);
        assert!(db0 < -60.0);

        let voice: Vec<f32> = (0..block)
            .map(|i| 0.25 * (2.0 * PI * 220.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let (act1, db1) = vad.evaluate(&voice);
        assert!(act1);
        assert!(db1 > -20.0);

        // Immediately after voice stops, 150 ms hangover keeps 1st silent block active,
        // then closes cleanly once hangover expires.
        let (act_hang1, _) = vad.evaluate(&silence);
        assert!(act_hang1);
        let (act_hang2, _) = vad.evaluate(&silence);
        assert!(act_hang2);
        let (act_closed, _) = vad.evaluate(&silence);
        assert!(!act_closed);
    }

    #[test]
    fn live_vc_session_enforces_strict_studio_and_emits_transparent_preview_warning_with_hann_stitching()
    {
        let sr = 48_000;
        let block_len = 15_360; // 320 ms
        let voice: Vec<f32> = (0..block_len)
            .map(|i| 0.3 * (2.0 * PI * 330.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let silence = vec![0.0_f32; block_len];

        // 1. StrictStudio fails closed when no studio neural backend is ready.
        let mut strict_session = LiveVcSession::new(LiveVcPreviewConfig {
            sample_rate: sr,
            fallback_policy: FallbackPolicy::StrictStudio,
            ..Default::default()
        });
        let err = strict_session.process_block(&voice, None, None).unwrap_err();
        assert!(err.to_string().contains("StrictStudio"));

        // 2. AllowPreviewWithWarning emits explicit degradation warning & gates silence cleanly.
        let mut preview_session = LiveVcSession::new(LiveVcPreviewConfig {
            sample_rate: sr,
            semitone_shift: 2.0,
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
            ..Default::default()
        });
        let (out1, meta1) = preview_session.process_block(&voice, None, None).unwrap();
        assert_eq!(out1.len(), block_len);
        assert!(meta1.vad_active);
        assert!(!meta1.skipped_silence);
        assert!(!meta1.is_studio_neural);
        assert!(meta1
            .warnings
            .iter()
            .any(|w| w.contains("PREVIEW DEGRADATION")));
        assert!(out1.iter().all(|s| s.is_finite()));

        // Base64 chunk roundtrip + silence bypass after hangover.
        let b64_in = encode_pcm16_mono_b64(&silence);
        let _ = preview_session
            .process_pcm16_b64_chunk(&b64_in, None, None)
            .unwrap();
        let meta_sil = preview_session
            .process_pcm16_b64_chunk(&b64_in, None, None)
            .unwrap();
        assert!(!meta_sil.vad_active);
        assert!(meta_sil.skipped_silence);
        assert_eq!(meta_sil.backend_used, "vad-gate:silence-bypass");
    }

    #[test]
    fn red_team_live_vc_b64_rejects_oversized_and_truncated_payloads_without_oom() {
        // Oversized base64 payload (> MAX_LIVE_VC_CHUNK_SAMPLES * 2 bytes) fails immediately.
        let huge = "A".repeat((MAX_LIVE_VC_CHUNK_SAMPLES * 2 * 4 / 3) + 8192);
        let err = decode_pcm16_mono_b64(&huge).unwrap_err();
        assert!(err.to_string().contains("too large"));

        // Truncated base64 block fails cleanly.
        assert!(decode_pcm16_mono_b64("AAA").is_err());

        // Non-finite config fields sanitize cleanly & empty block never panics.
        let mut session = LiveVcSession::new(LiveVcPreviewConfig {
            sample_rate: 0,
            block_ms: 0,
            context_ms: 999_999,
            vad_threshold_db: f32::NAN,
            semitone_shift: f32::INFINITY,
            formant_shift: f32::NEG_INFINITY,
            index_rate: f32::NAN,
            ..Default::default()
        });
        assert_eq!(session.config().sample_rate, 16_000);
        assert!(session.config().vad_threshold_db.is_finite());
        assert_eq!(session.config().semitone_shift, 0.0);
        let (out, meta) = session.process_block(&[], None, None).unwrap();
        assert!(out.is_empty());
        assert!(meta.skipped_silence);
    }
}
