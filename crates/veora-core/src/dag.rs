//! Pure-native SHA-256 6-stage DAG orchestrator (zero Python, zero IPC).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{broadcast, Mutex};
use uuid::Uuid;
use veora_dsp::{
    align_sub_sample_gcc_phat, apply_fractional_shift, compute_auto_vocal_match_gain_db,
    decode_audio_file, dereverb_and_harmony_dsp, export_flac_24bit, export_wav, extract_f0_yin_fft,
    measure_loudness, measure_true_peak_dbtp, recommend_transpose_semitones, render_master_offline,
    resample_buffer, separate_stems_dsp, AudioBuffer, ExportBitDepth, ExpressionParams,
    GateParams, HygieneReport, VocalHysteresisGate, WavBitDepth, F0_HOP_SAMPLES,
    INTERNAL_SAMPLE_RATE,
};
use veora_nn::{
    builtin_neural_archetypes, distill_voice_capsule, synthesize_hnm_phrase, HnmSynthParams,
    VoiceDnaCapsule,
};

use crate::blob_store::BlobStore;
use crate::db::StateDb;
use crate::local_onnx::{
    convert_vocal_rvc_local_onnx, extract_f0_rmvpe_local_onnx, probe_local_onnx,
    separate_stems_local_onnx, LocalOnnxConfig, LocalOnnxRvcRequest, LocalOnnxStatus,
};
use crate::models::ModelManager;
use crate::native_simd_profile;
use crate::neural_bridge::{
    probe_neural_node, request_neural_convert, request_neural_separate, FallbackPolicy,
    NeuralConvertRequest, NeuralEngineKind, NeuralNodeConfig, NeuralNodeStatus,
    NeuralSeparateRequest,
};
use crate::types::{
    CacheStats, CrashRecoveryInfo, ExportRequest, ExportResult, HardwareStatus, PipelineConfig,
    PitchContourData, PitchEditPoint, ProjectSummary, ReferenceVocalInfo, StageId,
    StageProgressEvent, StageStatus, VoiceTargetConfig,
};
use crate::waveform::build_waveform_peaks;
use crate::CoreError;

#[derive(Debug, Serialize, Deserialize)]
struct IngestManifest {
    ingest_blob: String,
    hygiene: HygieneReport,
}

#[derive(Debug, Serialize, Deserialize)]
struct SeparateManifest {
    raw_vocal_blob: String,
    backing_blob: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct DeReverbManifest {
    lead_dry_blob: String,
    harmony_blob: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct PitchManifest {
    original_f0_hz: Vec<f32>,
    confidence: Vec<f32>,
    sample_rate: u32,
    hop_samples: usize,
    source_median_midi: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct VoiceConvertManifest {
    converted_vocal_blob: String,
    alignment: veora_dsp::AlignmentResult,
    auto_vocal_match_gain_db: f32,
}

#[derive(Debug, Serialize, Deserialize)]
struct MixMasterManifest {
    master_blob: String,
    master_loudness: veora_dsp::LoudnessReport,
    master_true_peak_dbtp: f32,
    master_trim_db: f32,
}

type PitchComputeResult = (Vec<f32>, Vec<f32>, Option<f32>, bool, String);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn stage_degradation_warnings(stage: StageId, backend: &str) -> Vec<String> {
    match stage {
        StageId::Separate if backend.contains("hpss") || backend.contains("dsp") => vec![
            "Pure-Rust STFT/HPSS stem separation used (preview DSP; not BS-RoFormer neural separation)."
                .to_string(),
        ],
        StageId::DeReverb if backend.contains("dsp") || backend.contains("native") => vec![
            "Pure-Rust spectral dereverb DSP used (not UVR-DeReverb neural checkpoint).".to_string(),
        ],
        StageId::PitchExtract if backend.contains("yin") => vec![
            "Pure-Rust YIN-FFT pitch tracker used (not RMVPE neural F0 model).".to_string(),
        ],
        StageId::VoiceConvert if backend.contains("hnm") => vec![
            "Pure-Rust HNM VoiceDnaNet preview engine used (not RVC v2 48k / Seed-VC studio neural vocoder)."
                .to_string(),
        ],
        _ => Vec::new(),
    }
}

/// Pure-native SHA-256 DAG orchestrator backed by `.vblob`, SQLite WAL, `veora-dsp`, and `veora-nn`.
pub struct PipelineOrchestrator {
    pub data_dir: PathBuf,
    pub db: Arc<StateDb>,
    pub blobs: Arc<BlobStore>,
    pub models: Arc<ModelManager>,
    progress_tx: broadcast::Sender<StageProgressEvent>,
    cancel_flag: Arc<AtomicBool>,
    active_job_id: Mutex<Option<String>>,
}

impl PipelineOrchestrator {
    pub fn open(data_dir: impl AsRef<Path>) -> Result<Self, CoreError> {
        let root = data_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        let db = Arc::new(StateDb::open(root.join("veora_state.db"))?);
        let blobs = Arc::new(BlobStore::open(root.join("blobs"))?);
        let models = Arc::new(ModelManager::open(root.join("voices"))?);
        let (progress_tx, _) = broadcast::channel(256);

        Ok(Self {
            data_dir: root,
            db,
            blobs,
            models,
            progress_tx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            active_job_id: Mutex::new(None),
        })
    }

    pub fn subscribe_progress(&self) -> broadcast::Receiver<StageProgressEvent> {
        self.progress_tx.subscribe()
    }

    pub fn detect_crash_recovery(&self) -> Result<Vec<CrashRecoveryInfo>, CoreError> {
        self.db.detect_and_mark_interrupted_jobs()
    }

    pub fn hardware_status(&self, audio_backend: String) -> HardwareStatus {
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (capsule_count, capsule_total_bytes) = self.models.capsule_stats();
        let simd_profile = native_simd_profile();
        HardwareStatus {
            backend: "veora-native-nn".to_string(),
            device_name: format!(
                "{} / {} · {} threads ({})",
                std::env::consts::OS,
                std::env::consts::ARCH,
                cpu_threads,
                simd_profile
            ),
            cpu_threads,
            simd_profile,
            capsule_count,
            capsule_total_bytes,
            audio_backend,
        }
    }

    pub async fn cancel_active_job(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    pub fn cache_stats(&self) -> Result<CacheStats, CoreError> {
        self.blobs.stats()
    }

    pub fn gc_cache(&self) -> Result<CacheStats, CoreError> {
        let keep = self.db.list_referenced_blob_hashes()?;
        self.blobs.gc_unreferenced(&keep)
    }

    fn emit(&self, evt: StageProgressEvent) {
        let _ = self.progress_tx.send(evt);
    }

    fn sha256_str(parts: &[&str]) -> String {
        let mut h = Sha256::new();
        for p in parts {
            h.update(p.as_bytes());
            h.update(b"\x1f");
        }
        format!("{:x}", h.finalize())
    }

    fn check_cancelled(&self) -> Result<(), CoreError> {
        if self.cancel_flag.load(Ordering::Acquire) {
            Err(CoreError::Cancelled)
        } else {
            Ok(())
        }
    }

    pub fn ingest_source_song(
        &self,
        path: &Path,
        existing_project_id: Option<&str>,
    ) -> Result<ProjectSummary, CoreError> {
        let t0 = Instant::now();
        let raw = decode_audio_file(path)?;
        let orig_sr = raw.sample_rate;
        let orig_channels = raw.num_channels();

        let mut cleaned = raw.to_stereo();
        let (sanitized, clipped, dc_before, dc_after) = cleaned.sanitize_and_remove_dc();
        let resampled = resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?;
        let loud = measure_loudness(&resampled)?;
        let tp = measure_true_peak_dbtp(&resampled);
        let meta = self.blobs.put_buffer(&resampled)?;
        let peaks = build_waveform_peaks(&resampled, 1024);

        let hygiene = HygieneReport {
            original_sample_rate: orig_sr,
            internal_sample_rate: INTERNAL_SAMPLE_RATE,
            channels: orig_channels,
            duration_seconds: resampled.duration_seconds(),
            peak_dbfs: resampled.peak_dbfs(),
            dc_offset_before: dc_before,
            dc_offset_after: dc_after,
            sanitized_non_finite_count: sanitized,
            clipped_sample_count: clipped,
            integrated_lufs: loud.integrated_lufs,
            true_peak_dbtp: tp,
        };

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("song.wav")
            .to_string();
        let title = path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("Untitled")
            .to_string();
        let project_id = existing_project_id
            .map(str::to_string)
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        let mut project = ProjectSummary {
            project_id: project_id.clone(),
            title,
            source_name: file_name,
            source_path: path.to_string_lossy().into_owned(),
            config: PipelineConfig::default(),
            reference_vocal: None,
            artifacts: Default::default(),
            checkpoints: Vec::new(),
            updated_at: Utc::now().to_rfc3339(),
        };
        project.artifacts.ingest_blob = Some(meta.hash.clone());
        project.artifacts.hygiene = Some(hygiene.clone());
        project.artifacts.original_peaks = Some(peaks);
        self.db.upsert_project(&project)?;

        let fp = Self::sha256_str(&["ingest", &meta.hash, "48000"]);
        let manifest = serde_json::to_string(&IngestManifest {
            ingest_blob: meta.hash,
            hygiene,
        })?;
        self.db.commit_checkpoint(
            &project_id,
            StageId::Ingest.as_str(),
            &fp,
            &manifest,
            t0.elapsed().as_millis() as u64,
            "native-symphonia-sinc128",
        )?;
        Ok(self.db.get_project(&project_id)?.expect("just saved"))
    }

    pub fn load_reference_vocal(
        &self,
        project_id: &str,
        path: &Path,
    ) -> Result<ProjectSummary, CoreError> {
        let mut project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        let raw = decode_audio_file(path)?;
        let mut cleaned = raw.to_stereo();
        cleaned.sanitize_and_remove_dc();
        let resampled = resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?;
        let meta = self.blobs.put_buffer(&resampled)?;

        let mono = resampled.to_mono_vec();
        let win = 960usize;
        let mut frame_rms: Vec<f32> = mono
            .chunks(win)
            .filter(|c| c.len() == win)
            .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / win as f32).sqrt())
            .collect();
        frame_rms.sort_by(|a, b| a.total_cmp(b));
        let snr_db = if frame_rms.len() >= 10 {
            let p15 = frame_rms[frame_rms.len() * 15 / 100].max(1.0e-5);
            let p90 = frame_rms[frame_rms.len() * 90 / 100].max(p15);
            (20.0 * (p90 / p15).log10()).clamp(0.0, 72.0)
        } else {
            24.0
        };
        let dur = resampled.duration_seconds();
        let ref_pitch = extract_f0_yin_fft(&mono, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 70.0, 950.0);
        let median_midi = ref_pitch.median_voiced_midi();
        let peaks = build_waveform_peaks(&resampled, 512);

        project.reference_vocal = Some(ReferenceVocalInfo {
            blob_hash: meta.hash.clone(),
            source_name: path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("reference.wav")
                .to_string(),
            duration_seconds: dur,
            snr_db,
            median_midi,
            best_start_sec: 0.0,
            best_end_sec: dur.min(10.0),
            peaks,
        });
        project.config.voice_target = VoiceTargetConfig::AcousticMorph {
            reference_blob: Some(meta.hash),
            formant_shift: project.config.formant_shift,
        };
        if let (Some(src_m), Some(ref_m)) = (
            project.artifacts.pitch.as_ref().and_then(|p| p.source_median_midi),
            median_midi,
        ) {
            let rec = recommend_transpose_semitones(src_m, ref_m);
            if let Some(pitch) = project.artifacts.pitch.as_mut() {
                pitch.recommended_semitones = rec;
            }
        }
        self.db.upsert_project(&project)?;
        Ok(self.db.get_project(project_id)?.expect("updated project"))
    }

    pub fn apply_pitch_edits(
        &self,
        project_id: &str,
        edits: &[PitchEditPoint],
    ) -> Result<ProjectSummary, CoreError> {
        let mut project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        let pitch = project
            .artifacts
            .pitch
            .as_mut()
            .ok_or_else(|| CoreError::Other("no pitch track extracted yet".to_string()))?;
        for edit in edits {
            if edit.frame_idx < pitch.edited_f0_hz.len() {
                pitch.edited_f0_hz[edit.frame_idx] = if edit.f0_hz <= 0.0 {
                    0.0
                } else {
                    edit.f0_hz.clamp(55.0, 1200.0)
                };
            }
        }
        self.db.upsert_project(&project)?;
        Ok(self.db.get_project(project_id)?.expect("saved"))
    }

    pub fn reset_pitch_edits(
        &self,
        project_id: &str,
        semitones: f32,
    ) -> Result<ProjectSummary, CoreError> {
        let mut project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        project.config.semitones = semitones;
        if let Some(pitch) = project.artifacts.pitch.as_mut() {
            let ratio = 2.0_f32.powf(semitones / 12.0);
            pitch.edited_f0_hz = pitch
                .original_f0_hz
                .iter()
                .map(|&f| if f > 0.0 { f * ratio } else { 0.0 })
                .collect();
        }
        self.db.upsert_project(&project)?;
        Ok(self.db.get_project(project_id)?.expect("saved"))
    }

    /// Execute the pure-native 6-stage SHA-256 DAG with incremental cache hits.
    pub async fn run_pipeline(
        &self,
        project_id: &str,
        config_override: Option<PipelineConfig>,
    ) -> Result<ProjectSummary, CoreError> {
        let mut project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        if let Some(cfg) = config_override {
            project.config = cfg;
            self.db.upsert_project(&project)?;
        }

        self.cancel_flag.store(false, Ordering::Release);
        let job_id = Uuid::new_v4().to_string();
        *self.active_job_id.lock().await = Some(job_id.clone());
        self.db
            .record_job_state(&job_id, project_id, "running", StageId::Ingest.as_str())?;

        let result = self.execute_native_dag(&job_id, &mut project);
        *self.active_job_id.lock().await = None;

        match result {
            Ok(()) => {
                self.db.record_job_state(
                    &job_id,
                    project_id,
                    "completed",
                    StageId::MixMaster.as_str(),
                )?;
                self.db.upsert_project(&project)?;
                Ok(self.db.get_project(project_id)?.expect("saved"))
            }
            Err(CoreError::Cancelled) => {
                self.db
                    .record_job_state(&job_id, project_id, "cancelled", "cancelled")?;
                Err(CoreError::Cancelled)
            }
            Err(err) => {
                self.db
                    .record_job_state(&job_id, project_id, "failed", &err.to_string())?;
                Err(err)
            }
        }
    }

    fn execute_native_dag(
        &self,
        job_id: &str,
        project: &mut ProjectSummary,
    ) -> Result<(), CoreError> {
        let pid = project.project_id.clone();
        let emit_done = |stage: StageId, cache_hit: bool, elapsed_ms: u64, backend: &str, msg: &str| {
            self.emit(StageProgressEvent {
                job_id: job_id.into(),
                project_id: pid.clone(),
                stage,
                status: if cache_hit { StageStatus::Cached } else { StageStatus::Completed },
                fraction: 1.0,
                elapsed_ms,
                backend: backend.into(),
                message: msg.into(),
                cache_hit,
                warnings: stage_degradation_warnings(stage, backend),
            });
        };

        // Stage 0: Ingest
        let ingest_hash = project
            .artifacts
            .ingest_blob
            .clone()
            .ok_or_else(|| CoreError::Other("source song not ingested".into()))?;
        let ingest_buf = self.blobs.get_buffer(&ingest_hash)?;
        emit_done(StageId::Ingest, true, 0, "vblob-cache", "48 kHz cleaned source ready");

        // Probe configured studio neural node & optional local ONNX backend ONCE per DAG run so
        // Stage 1, Stage 3 & Stage 4 share the exact same live capability snapshot and cache
        // fingerprints reflect the active tier.
        let node_cfg = NeuralNodeConfig::load(&self.data_dir).unwrap_or_default();
        let node_status = probe_neural_node(&node_cfg);
        let local_onnx_cfg = LocalOnnxConfig::load(&self.data_dir).unwrap_or_default();
        let local_onnx_status = probe_local_onnx(&local_onnx_cfg);
        let sep_tier_key = if node_status.reachable
            && node_status
                .health
                .as_ref()
                .is_some_and(|h| h.capabilities.bs_roformer)
        {
            "neural:bs-roformer"
        } else if local_onnx_status.can_run_separator() {
            "local-onnx:roformer"
        } else {
            if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                return Err(CoreError::Other(format!(
                    "StrictStudio blocked preview DSP separation: studio neural node {} is unavailable or lacks BS-RoFormer (and local-onnx separator is not ready).",
                    node_cfg.endpoint_url
                )));
            }
            "preview:native-dualres-hpss-wiener"
        };

        // Stage 1: Studio BS-RoFormer, Local ONNX RoFormer, or Native Dual-Res Stem Separation
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::Separate.as_str())?;
        let sep_fp = Self::sha256_str(&["separate", &ingest_hash, sep_tier_key]);
        let (raw_vocal, backing, raw_vocal_hash, backing_hash, sep_hit, sep_backend) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::Separate.as_str())? {
                if cp.input_fingerprint == sep_fp {
                    if let Ok(m) = serde_json::from_str::<SeparateManifest>(&cp.output_manifest_json) {
                        if let (Ok(vb), Ok(bb)) = (
                            self.blobs.get_buffer(&m.raw_vocal_blob),
                            self.blobs.get_buffer(&m.backing_blob),
                        ) {
                            emit_done(StageId::Separate, true, 0, &cp.backend_used, "命中分离缓存");
                            (vb, bb, m.raw_vocal_blob, m.backing_blob, true, cp.backend_used)
                        } else {
                            let (v, b, vh, bh, be) = self.compute_separate_with_node(&pid, &ingest_buf, &sep_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                            (v, b, vh, bh, false, be)
                        }
                    } else {
                        let (v, b, vh, bh, be) = self.compute_separate_with_node(&pid, &ingest_buf, &sep_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                        (v, b, vh, bh, false, be)
                    }
                } else {
                    let (v, b, vh, bh, be) = self.compute_separate_with_node(&pid, &ingest_buf, &sep_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                    (v, b, vh, bh, false, be)
                }
            } else {
                let (v, b, vh, bh, be) = self.compute_separate_with_node(&pid, &ingest_buf, &sep_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                (v, b, vh, bh, false, be)
            };
        if !sep_hit {
            emit_done(StageId::Separate, false, 1, &sep_backend, "人声/伴奏分离完成");
        }
        project.artifacts.raw_vocal_blob = Some(raw_vocal_hash.clone());
        project.artifacts.backing_blob = Some(backing_hash);
        project.artifacts.backing_peaks = Some(build_waveform_peaks(&backing, 1024));
        self.db.upsert_project(project)?;

        // Stage 2: Native De-Reverb & Hysteresis Gate
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::DeReverb.as_str())?;
        let dr_fp = Self::sha256_str(&[
            "de_reverb",
            &raw_vocal_hash,
            &format!("{:.3}", project.config.dereverb_strength),
            if project.config.gate_enabled { "gate1" } else { "gate0" },
        ]);
        let (lead_dry, harmony_bed, lead_hash, _hrm_hash, dr_hit) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::DeReverb.as_str())? {
                if cp.input_fingerprint == dr_fp {
                    if let Ok(m) = serde_json::from_str::<DeReverbManifest>(&cp.output_manifest_json) {
                        if let (Ok(dbuf), Ok(hbuf)) = (
                            self.blobs.get_buffer(&m.lead_dry_blob),
                            self.blobs.get_buffer(&m.harmony_blob),
                        ) {
                            emit_done(StageId::DeReverb, true, 0, &cp.backend_used, "命中去混响缓存");
                            (dbuf, hbuf, m.lead_dry_blob, m.harmony_blob, true)
                        } else {
                            let (d, h, dh, hh) = self.compute_dereverb(&pid, &raw_vocal, project.config.dereverb_strength, project.config.gate_enabled, &dr_fp)?;
                            (d, h, dh, hh, false)
                        }
                    } else {
                        let (d, h, dh, hh) = self.compute_dereverb(&pid, &raw_vocal, project.config.dereverb_strength, project.config.gate_enabled, &dr_fp)?;
                        (d, h, dh, hh, false)
                    }
                } else {
                    let (d, h, dh, hh) = self.compute_dereverb(&pid, &raw_vocal, project.config.dereverb_strength, project.config.gate_enabled, &dr_fp)?;
                    (d, h, dh, hh, false)
                }
            } else {
                let (d, h, dh, hh) = self.compute_dereverb(&pid, &raw_vocal, project.config.dereverb_strength, project.config.gate_enabled, &dr_fp)?;
                (d, h, dh, hh, false)
            };
        if !dr_hit {
            emit_done(StageId::DeReverb, false, 1, "native-spectral-dsp", "去混响与门限处理完成");
        }
        project.artifacts.lead_dry_blob = Some(lead_hash.clone());
        project.artifacts.harmony_blob = Some(_hrm_hash);
        self.db.upsert_project(project)?;

        // Stage 3: Local ONNX RMVPE or Native YIN-FFT Pitch Contour Extraction
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::PitchExtract.as_str())?;
        let pitch_tier_key = if local_onnx_status.can_run_rmvpe() {
            "local-onnx:rmvpe-v1"
        } else {
            "yin-fft-v1"
        };
        let pitch_fp = Self::sha256_str(&["pitch_extract", &lead_hash, pitch_tier_key]);
        let prev_edits = project.artifacts.pitch.as_ref().map(|p| p.edited_f0_hz.clone());
        let (orig_f0, conf, src_med_midi, pitch_hit, pitch_backend) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::PitchExtract.as_str())? {
                if cp.input_fingerprint == pitch_fp {
                    if let Ok(m) = serde_json::from_str::<PitchManifest>(&cp.output_manifest_json) {
                        emit_done(StageId::PitchExtract, true, 0, &cp.backend_used, "命中音高曲线缓存");
                        (m.original_f0_hz, m.confidence, m.source_median_midi, true, cp.backend_used)
                    } else {
                        self.compute_pitch(&pid, &lead_dry, &pitch_fp, node_cfg.fallback_policy, &local_onnx_cfg, &local_onnx_status)?
                    }
                } else {
                    self.compute_pitch(&pid, &lead_dry, &pitch_fp, node_cfg.fallback_policy, &local_onnx_cfg, &local_onnx_status)?
                }
            } else {
                self.compute_pitch(&pid, &lead_dry, &pitch_fp, node_cfg.fallback_policy, &local_onnx_cfg, &local_onnx_status)?
            };
        if !pitch_hit {
            emit_done(StageId::PitchExtract, false, 1, &pitch_backend, "音高曲线提取完成");
        }
        let ratio = 2.0_f32.powf(project.config.semitones / 12.0);
        let edited_f0 = if pitch_hit {
            prev_edits
                .filter(|e| e.len() == orig_f0.len())
                .unwrap_or_else(|| orig_f0.iter().map(|&f| if f > 0.0 { f * ratio } else { 0.0 }).collect())
        } else {
            orig_f0.iter().map(|&f| if f > 0.0 { f * ratio } else { 0.0 }).collect()
        };
        let rec_st = match (
            src_med_midi,
            project.reference_vocal.as_ref().and_then(|r| r.median_midi),
        ) {
            (Some(s), Some(t)) => recommend_transpose_semitones(s, t),
            _ => 0,
        };
        project.artifacts.pitch = Some(PitchContourData {
            sample_rate: INTERNAL_SAMPLE_RATE,
            hop_samples: F0_HOP_SAMPLES,
            original_f0_hz: orig_f0.clone(),
            confidence: conf,
            edited_f0_hz: edited_f0.clone(),
            source_median_midi: src_med_midi,
            recommended_semitones: rec_st,
        });
        self.db.upsert_project(project)?;

        // Stage 4: Pure-Native Neural HNM Voice Conversion
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::VoiceConvert.as_str())?;
        let mut h = Sha256::new();
        for &v in &edited_f0 {
            h.update(v.to_le_bytes());
        }
        let f0_edit_hash = format!("{:x}", h.finalize());
        let vt_json = serde_json::to_string(&project.config.voice_target)?;
        let onnx_vc_override: Option<&str> = match &project.config.voice_target {
            VoiceTargetConfig::NativeCapsule { capsule_path }
                if capsule_path.to_ascii_lowercase().ends_with(".onnx") =>
            {
                Some(capsule_path.as_str())
            }
            _ => None,
        };
        let vc_tier_key = if node_status.reachable
            && node_status.health.as_ref().is_some_and(|h| h.capabilities.rvc_v2_48k)
        {
            "neural:rvc_v2"
        } else if node_status.reachable
            && node_status.health.as_ref().is_some_and(|h| h.capabilities.seed_vc)
        {
            "neural:seed_vc"
        } else if local_onnx_status.can_run_rvc_with_override(onnx_vc_override) {
            "local-onnx:rvc_v2"
        } else {
            if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                return Err(CoreError::Other(format!(
                    "StrictStudio blocked pure-Rust HNM preview synthesis: studio neural node {} is unavailable/lacks RVC v2/Seed-VC and local ONNX ContentVec+RVC v2 is not ready.",
                    node_cfg.endpoint_url
                )));
            }
            "preview:veora-nn-hnm"
        };
        let vc_fp = Self::sha256_str(&[
            "voice_convert_nn",
            vc_tier_key,
            &lead_hash,
            &f0_edit_hash,
            &vt_json,
            &format!("{:.2}:{:.3}:{:.3}", project.config.semitones, project.config.protect, project.config.formant_shift),
        ]);

        let (converted, conv_hash, alignment, auto_match) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::VoiceConvert.as_str())? {
                if cp.input_fingerprint == vc_fp {
                    if let Ok(m) = serde_json::from_str::<VoiceConvertManifest>(&cp.output_manifest_json) {
                        if let Ok(cb) = self.blobs.get_buffer(&m.converted_vocal_blob) {
                            emit_done(StageId::VoiceConvert, true, 0, &cp.backend_used, "命中神经合成缓存");
                            (cb, m.converted_vocal_blob, m.alignment, m.auto_vocal_match_gain_db)
                        } else {
                            let (cb, ch, al, am, be) = self.compute_vc_with_node(&pid, &lead_dry, &orig_f0, &edited_f0, &project.config, &vc_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                            emit_done(StageId::VoiceConvert, false, 1, &be, "人声转换合成完成");
                            (cb, ch, al, am)
                        }
                    } else {
                        let (cb, ch, al, am, be) = self.compute_vc_with_node(&pid, &lead_dry, &orig_f0, &edited_f0, &project.config, &vc_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                        emit_done(StageId::VoiceConvert, false, 1, &be, "人声转换合成完成");
                        (cb, ch, al, am)
                    }
                } else {
                    let (cb, ch, al, am, be) = self.compute_vc_with_node(&pid, &lead_dry, &orig_f0, &edited_f0, &project.config, &vc_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                    emit_done(StageId::VoiceConvert, false, 1, &be, "人声转换合成完成");
                    (cb, ch, al, am)
                }
            } else {
                let (cb, ch, al, am, be) = self.compute_vc_with_node(&pid, &lead_dry, &orig_f0, &edited_f0, &project.config, &vc_fp, &node_cfg, &node_status, &local_onnx_cfg, &local_onnx_status)?;
                emit_done(StageId::VoiceConvert, false, 1, &be, "人声转换合成完成");
                (cb, ch, al, am)
            };

        project.artifacts.converted_vocal_blob = Some(conv_hash);
        project.artifacts.alignment = Some(alignment);
        project.artifacts.auto_vocal_match_gain_db = Some(auto_match);
        project.artifacts.vocal_peaks = Some(build_waveform_peaks(&converted, 1024));
        project.config.mix_params.auto_vocal_match_gain_db = auto_match;

        // Stage 5: Mix & Master EBU R128 + 4x True Peak Limiter
        self.check_cancelled()?;
        let t_mix = Instant::now();
        let (master, trim_db) = render_master_offline(
            &ingest_buf,
            &converted,
            &lead_dry,
            &backing,
            &harmony_bed,
            &project.config.mix_params,
        )?;
        let loud = measure_loudness(&master)?;
        let tp = measure_true_peak_dbtp(&master);
        let mm = self.blobs.put_buffer(&master)?;
        project.artifacts.master_blob = Some(mm.hash.clone());
        project.artifacts.master_loudness = Some(loud.clone());
        project.artifacts.master_true_peak_dbtp = Some(tp);
        project.artifacts.master_trim_db = Some(trim_db);
        project.artifacts.master_peaks = Some(build_waveform_peaks(&master, 1024));

        let mix_manifest = serde_json::to_string(&MixMasterManifest {
            master_blob: mm.hash,
            master_loudness: loud,
            master_true_peak_dbtp: tp,
            master_trim_db: trim_db,
        })?;
        self.db.commit_checkpoint(
            &pid,
            StageId::MixMaster.as_str(),
            &Self::sha256_str(&["mix", &vc_fp]),
            &mix_manifest,
            t_mix.elapsed().as_millis() as u64,
            "native-r128-master",
        )?;
        emit_done(StageId::MixMaster, false, t_mix.elapsed().as_millis() as u64, "native-r128-master", "母带渲染完成");
        Ok(())
    }

    #[cfg(test)]
    fn compute_separate(
        &self,
        pid: &str,
        ingest: &AudioBuffer,
        fp: &str,
    ) -> Result<(AudioBuffer, AudioBuffer, String, String, String), CoreError> {
        let node_cfg = NeuralNodeConfig::load(&self.data_dir).unwrap_or_default();
        let node_status = probe_neural_node(&node_cfg);
        let local_onnx_cfg = LocalOnnxConfig::load(&self.data_dir).unwrap_or_default();
        let local_onnx_status = probe_local_onnx(&local_onnx_cfg);
        self.compute_separate_with_node(
            pid,
            ingest,
            fp,
            &node_cfg,
            &node_status,
            &local_onnx_cfg,
            &local_onnx_status,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_separate_with_node(
        &self,
        pid: &str,
        ingest: &AudioBuffer,
        fp: &str,
        node_cfg: &NeuralNodeConfig,
        node_status: &NeuralNodeStatus,
        local_onnx_cfg: &LocalOnnxConfig,
        local_onnx_status: &LocalOnnxStatus,
    ) -> Result<(AudioBuffer, AudioBuffer, String, String, String), CoreError> {
        let t0 = Instant::now();
        let has_roformer = node_status
            .health
            .as_ref()
            .is_some_and(|h| h.capabilities.bs_roformer);

        let (vocal, backing, backend_used) = if node_status.reachable && has_roformer {
            let tmp_dir = self.data_dir.join("tmp_neural").join(Uuid::new_v4().to_string());
            std::fs::create_dir_all(&tmp_dir)?;
            let _guard = TempDirGuard(tmp_dir.clone());
            let in_wav = tmp_dir.join("ingest.wav");
            export_wav(ingest, &in_wav, WavBitDepth::Float32, ingest.sample_rate)?;
            let res = request_neural_separate(
                node_cfg,
                &NeuralSeparateRequest {
                    input_wav_path: in_wav.to_string_lossy().into_owned(),
                    output_dir: tmp_dir.to_string_lossy().into_owned(),
                    model: "bs-roformer".to_string(),
                },
            );
            match res {
                Ok(resp) => {
                    let mut v = decode_audio_file(Path::new(&resp.vocal_path))?.to_stereo();
                    v.sanitize_and_remove_dc();
                    let v = resample_buffer(&v, INTERNAL_SAMPLE_RATE)?;
                    let mut b = decode_audio_file(Path::new(&resp.backing_path))?.to_stereo();
                    b.sanitize_and_remove_dc();
                    let b = resample_buffer(&b, INTERNAL_SAMPLE_RATE)?;
                    (v, b, resp.model_used)
                }
                Err(e) => {
                    if local_onnx_status.can_run_separator() {
                        separate_stems_local_onnx(ingest, local_onnx_cfg)?
                    } else {
                        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                            return Err(CoreError::Other(format!(
                                "StrictStudio blocked preview fallback after BS-RoFormer dispatch failed: {e}"
                            )));
                        }
                        let sep = separate_stems_dsp(ingest)?;
                        (sep.vocal, sep.backing, sep.backend)
                    }
                }
            }
        } else if local_onnx_status.can_run_separator() {
            match separate_stems_local_onnx(ingest, local_onnx_cfg) {
                Ok(res) => res,
                Err(e) => {
                    if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                        return Err(CoreError::Other(format!(
                            "StrictStudio blocked preview fallback after local-onnx separator failed: {e}"
                        )));
                    }
                    let sep = separate_stems_dsp(ingest)?;
                    (sep.vocal, sep.backing, sep.backend)
                }
            }
        } else {
            if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                return Err(CoreError::Other(format!(
                    "StrictStudio blocked preview DSP separation: studio neural node {} is unavailable or lacks BS-RoFormer (and local-onnx separator is not ready).",
                    node_cfg.endpoint_url
                )));
            }
            let sep = separate_stems_dsp(ingest)?;
            (sep.vocal, sep.backing, sep.backend)
        };

        let vm = self.blobs.put_buffer(&vocal)?;
        let bm = self.blobs.put_buffer(&backing)?;
        let manifest = serde_json::to_string(&SeparateManifest {
            raw_vocal_blob: vm.hash.clone(),
            backing_blob: bm.hash.clone(),
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::Separate.as_str(),
            fp,
            &manifest,
            t0.elapsed().as_millis() as u64,
            &backend_used,
        )?;
        Ok((vocal, backing, vm.hash, bm.hash, backend_used))
    }

    fn compute_dereverb(
        &self,
        pid: &str,
        raw_vocal: &AudioBuffer,
        strength: f32,
        gate_enabled: bool,
        fp: &str,
    ) -> Result<(AudioBuffer, AudioBuffer, String, String), CoreError> {
        let t0 = Instant::now();
        let res = dereverb_and_harmony_dsp(raw_vocal, strength)?;
        let lead = if gate_enabled {
            VocalHysteresisGate::new(GateParams::default()).process_buffer(&res.lead_dry)
        } else {
            res.lead_dry
        };
        let lm = self.blobs.put_buffer(&lead)?;
        let hm = self.blobs.put_buffer(&res.harmony_bed)?;
        let manifest = serde_json::to_string(&DeReverbManifest {
            lead_dry_blob: lm.hash.clone(),
            harmony_blob: hm.hash.clone(),
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::DeReverb.as_str(),
            fp,
            &manifest,
            t0.elapsed().as_millis() as u64,
            &res.backend,
        )?;
        Ok((lead, res.harmony_bed, lm.hash, hm.hash))
    }

    fn compute_pitch(
        &self,
        pid: &str,
        lead_dry: &AudioBuffer,
        fp: &str,
        fallback_policy: FallbackPolicy,
        local_onnx_cfg: &LocalOnnxConfig,
        local_onnx_status: &LocalOnnxStatus,
    ) -> Result<PitchComputeResult, CoreError> {
        let t0 = Instant::now();
        let mono = lead_dry.to_mono_vec();
        let (f0_hz, confidence, backend_used) = if local_onnx_status.can_run_rmvpe() {
            match extract_f0_rmvpe_local_onnx(&mono, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, local_onnx_cfg) {
                Ok(res) => (res.f0_hz, res.confidence, res.backend),
                Err(e) => {
                    if fallback_policy == FallbackPolicy::StrictStudio {
                        return Err(CoreError::Other(format!(
                            "StrictStudio blocked YIN-FFT fallback after local-onnx RMVPE failed: {e}"
                        )));
                    }
                    let track = extract_f0_yin_fft(&mono, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 70.0, 950.0);
                    (track.f0_hz, track.confidence, "native-yin-fft".to_string())
                }
            }
        } else {
            let track = extract_f0_yin_fft(&mono, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 70.0, 950.0);
            (track.f0_hz, track.confidence, "native-yin-fft".to_string())
        };
        let voiced_midi: Vec<f32> = f0_hz
            .iter()
            .filter(|&&f| f > 20.0 && f.is_finite())
            .map(|&f| 69.0 + 12.0 * (f / 440.0).log2())
            .collect();
        let med = if voiced_midi.is_empty() {
            None
        } else {
            let mut sorted = voiced_midi;
            sorted.sort_by(|a, b| a.total_cmp(b));
            Some(sorted[sorted.len() / 2])
        };
        let manifest = serde_json::to_string(&PitchManifest {
            original_f0_hz: f0_hz.clone(),
            confidence: confidence.clone(),
            sample_rate: INTERNAL_SAMPLE_RATE,
            hop_samples: F0_HOP_SAMPLES,
            source_median_midi: med,
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::PitchExtract.as_str(),
            fp,
            &manifest,
            t0.elapsed().as_millis() as u64,
            &backend_used,
        )?;
        Ok((f0_hz, confidence, med, false, backend_used))
    }

    #[cfg(test)]
    fn compute_vc(
        &self,
        pid: &str,
        lead_dry: &AudioBuffer,
        orig_f0: &[f32],
        edited_f0: &[f32],
        cfg: &PipelineConfig,
        fp: &str,
    ) -> Result<(AudioBuffer, String, veora_dsp::AlignmentResult, f32, String), CoreError> {
        let node_cfg = NeuralNodeConfig::load(&self.data_dir).unwrap_or_default();
        let node_status = probe_neural_node(&node_cfg);
        let local_onnx_cfg = LocalOnnxConfig::load(&self.data_dir).unwrap_or_default();
        let local_onnx_status = probe_local_onnx(&local_onnx_cfg);
        self.compute_vc_with_node(
            pid,
            lead_dry,
            orig_f0,
            edited_f0,
            cfg,
            fp,
            &node_cfg,
            &node_status,
            &local_onnx_cfg,
            &local_onnx_status,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_vc_with_node(
        &self,
        pid: &str,
        lead_dry: &AudioBuffer,
        orig_f0: &[f32],
        edited_f0: &[f32],
        cfg: &PipelineConfig,
        fp: &str,
        node_cfg: &NeuralNodeConfig,
        node_status: &NeuralNodeStatus,
        local_onnx_cfg: &LocalOnnxConfig,
        local_onnx_status: &LocalOnnxStatus,
    ) -> Result<(AudioBuffer, String, veora_dsp::AlignmentResult, f32, String), CoreError> {
        let t0 = Instant::now();
        let engine_opt = node_status.health.as_ref().and_then(|h| {
            if h.capabilities.rvc_v2_48k {
                Some(NeuralEngineKind::RvcV2)
            } else if h.capabilities.seed_vc {
                Some(NeuralEngineKind::SeedVc)
            } else {
                None
            }
        });

        let neural_attempt: Option<(AudioBuffer, String)> = if node_status.reachable {
            if let Some(engine) = engine_opt {
                let tmp_dir = self.data_dir.join("tmp_neural").join(Uuid::new_v4().to_string());
                std::fs::create_dir_all(&tmp_dir)?;
                let _guard = TempDirGuard(tmp_dir.clone());
                let in_wav = tmp_dir.join("lead_dry.wav");
                let out_wav = tmp_dir.join("converted.wav");
                export_wav(lead_dry, &in_wav, WavBitDepth::Float32, lead_dry.sample_rate)?;
                let (model_path, reference_clip_path) = match &cfg.voice_target {
                    VoiceTargetConfig::NativeCapsule { capsule_path } => {
                        (Some(capsule_path.clone()), None)
                    }
                    VoiceTargetConfig::AcousticMorph {
                        reference_blob: Some(ref_hash),
                        ..
                    } => {
                        let ref_buf = self.blobs.get_buffer(ref_hash)?;
                        let ref_wav = tmp_dir.join("ref.wav");
                        export_wav(&ref_buf, &ref_wav, WavBitDepth::Float32, ref_buf.sample_rate)?;
                        (None, Some(ref_wav.to_string_lossy().into_owned()))
                    }
                    VoiceTargetConfig::AcousticMorph {
                        reference_blob: None,
                        ..
                    } => (None, None),
                };
                let res = request_neural_convert(
                    node_cfg,
                    &NeuralConvertRequest {
                        vocal_wav_path: in_wav.to_string_lossy().into_owned(),
                        output_wav_path: out_wav.to_string_lossy().into_owned(),
                        engine,
                        model_path,
                        index_path: None,
                        reference_clip_path,
                        f0_method: "rmvpe".to_string(),
                        transpose: cfg.semitones.round() as i32,
                        index_rate: 0.75,
                        protect: cfg.protect,
                        formant_shift: cfg.formant_shift,
                    },
                );
                match res {
                    Ok(resp) => {
                        let mut conv =
                            decode_audio_file(Path::new(&resp.output_wav_path))?.to_stereo();
                        conv.sanitize_and_remove_dc();
                        let conv = resample_buffer(&conv, INTERNAL_SAMPLE_RATE)?;
                        Some((conv, resp.engine_used))
                    }
                    Err(e) => {
                        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                            return Err(CoreError::Other(format!(
                                "StrictStudio blocked HNM fallback after neural convert failed: {e}"
                            )));
                        }
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let onnx_override: Option<&Path> = match &cfg.voice_target {
            VoiceTargetConfig::NativeCapsule { capsule_path }
                if capsule_path.to_ascii_lowercase().ends_with(".onnx") =>
            {
                Some(Path::new(capsule_path.as_str()))
            }
            _ => None,
        };
        let onnx_override_str = onnx_override.and_then(|p| p.to_str());

        let neural_attempt = match neural_attempt {
            Some(hit) => Some(hit),
            None if local_onnx_status.can_run_rvc_with_override(onnx_override_str) => {
                let rvc_req = LocalOnnxRvcRequest {
                    rvc_model_path: onnx_override,
                    semitone_shift: 0.0,
                    speaker_id: None,
                    f0_override_10ms: Some(edited_f0),
                };
                match convert_vocal_rvc_local_onnx(lead_dry, &rvc_req, local_onnx_cfg) {
                    Ok(res) => Some((res.audio, res.backend)),
                    Err(e) => {
                        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                            return Err(CoreError::Other(format!(
                                "StrictStudio blocked HNM fallback after local ONNX RVC v2 failed: {e}"
                            )));
                        }
                        None
                    }
                }
            }
            None => None,
        };

        let (mut converted, backend_used) = if let Some((buf, be)) = neural_attempt {
            (buf, be)
        } else {
            if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                return Err(CoreError::Other(format!(
                    "StrictStudio blocked pure-Rust HNM preview synthesis: studio neural node {} is unavailable/lacks RVC v2/Seed-VC and local ONNX ContentVec+RVC v2 is not ready.",
                    node_cfg.endpoint_url
                )));
            }
            let capsule: VoiceDnaCapsule = match &cfg.voice_target {
                VoiceTargetConfig::NativeCapsule { capsule_path } => {
                    VoiceDnaCapsule::load_from_file(Path::new(capsule_path))?
                }
                VoiceTargetConfig::AcousticMorph {
                    reference_blob: Some(ref_hash),
                    ..
                } => {
                    let ref_buf = self.blobs.get_buffer(ref_hash)?;
                    let (cap, _) = distill_voice_capsule(&ref_buf, "ReferenceDNA", false)?;
                    cap
                }
                VoiceTargetConfig::AcousticMorph {
                    reference_blob: None,
                    ..
                } => builtin_neural_archetypes()
                    .into_iter()
                    .next()
                    .expect("builtin archetype"),
            };
            let buf = synthesize_hnm_phrase(
                lead_dry,
                &[(&capsule, 1.0)],
                orig_f0,
                edited_f0,
                None,
                None,
                &HnmSynthParams {
                    protect: cfg.protect,
                    formant_shift: cfg.formant_shift,
                    vibrato_depth: 0.16,
                    expression: ExpressionParams::default(),
                    f0_hop_samples: F0_HOP_SAMPLES,
                },
            )?;
            (buf, "veora-nn-hnm".to_string())
        };
        converted.resize_frames(lead_dry.num_frames());

        let alignment = align_sub_sample_gcc_phat(lead_dry, &converted, 2400);
        if alignment.confidence > 0.35
            && alignment.lag_samples.abs() > 0.05
            && alignment.lag_samples.abs() < 1500.0
        {
            converted = apply_fractional_shift(&converted, -alignment.lag_samples);
        }
        let auto_match = compute_auto_vocal_match_gain_db(lead_dry, &converted);
        let cm = self.blobs.put_buffer(&converted)?;

        let manifest = serde_json::to_string(&VoiceConvertManifest {
            converted_vocal_blob: cm.hash.clone(),
            alignment: alignment.clone(),
            auto_vocal_match_gain_db: auto_match,
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::VoiceConvert.as_str(),
            fp,
            &manifest,
            t0.elapsed().as_millis() as u64,
            &backend_used,
        )?;
        Ok((converted, cm.hash, alignment, auto_match, backend_used))
    }

    pub fn export_master(
        &self,
        project_id: &str,
        req: &ExportRequest,
    ) -> Result<ExportResult, CoreError> {
        let project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        let art = &project.artifacts;
        let orig = self.blobs.get_buffer(
            art.ingest_blob
                .as_deref()
                .ok_or_else(|| CoreError::Other("missing ingest".into()))?,
        )?;
        let conv = self.blobs.get_buffer(
            art.converted_vocal_blob
                .as_deref()
                .ok_or_else(|| CoreError::Other("missing converted vocal".into()))?,
        )?;
        let dry = self.blobs.get_buffer(
            art.lead_dry_blob
                .as_deref()
                .ok_or_else(|| CoreError::Other("missing dry vocal".into()))?,
        )?;
        let bak = self.blobs.get_buffer(
            art.backing_blob
                .as_deref()
                .ok_or_else(|| CoreError::Other("missing backing".into()))?,
        )?;
        let hrm = self.blobs.get_buffer(
            art.harmony_blob
                .as_deref()
                .ok_or_else(|| CoreError::Other("missing harmony".into()))?,
        )?;

        let (master, _) =
            render_master_offline(&orig, &conv, &dry, &bak, &hrm, &project.config.mix_params)?;
        let out_path = PathBuf::from(&req.output_path);
        let sr = if req.target_sample_rate == 44_100 {
            44_100
        } else {
            INTERNAL_SAMPLE_RATE
        };
        let write_one = |buf: &AudioBuffer, path: &Path| -> Result<(), CoreError> {
            match req.format {
                ExportBitDepth::Wav24 => export_wav(buf, path, WavBitDepth::Int24, sr)?,
                ExportBitDepth::Wav32f => export_wav(buf, path, WavBitDepth::Float32, sr)?,
                ExportBitDepth::Flac24 => export_flac_24bit(buf, path, sr)?,
            }
            Ok(())
        };
        write_one(&master, &out_path)?;

        let mut stem_paths = Vec::new();
        if req.export_stems {
            let ext = out_path.extension().and_then(|e| e.to_str()).unwrap_or("wav");
            let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("cover");
            let parent = out_path.parent().unwrap_or_else(|| Path::new("."));
            for (suffix, buf) in [("vocal_converted", &conv), ("backing", &bak), ("harmony", &hrm)] {
                let sp = parent.join(format!("{stem}_{suffix}.{ext}"));
                write_one(buf, &sp)?;
                stem_paths.push(sp.to_string_lossy().into_owned());
            }
        }
        let loud = measure_loudness(&master)?;
        let tp = measure_true_peak_dbtp(&master);
        let size = std::fs::metadata(&out_path)?.len();

        Ok(ExportResult {
            master_path: out_path.to_string_lossy().into_owned(),
            stem_paths,
            sample_rate: sr,
            format: req.format,
            integrated_lufs: loud.integrated_lufs,
            true_peak_dbtp: tp,
            file_size_bytes: size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_dsp_and_hnm_stages_emit_explicit_transparency_warnings() {
        assert!(!stage_degradation_warnings(StageId::Separate, "native-dualres-hpss-wiener").is_empty());
        assert!(!stage_degradation_warnings(StageId::DeReverb, "native-spectral-dsp").is_empty());
        assert!(!stage_degradation_warnings(StageId::PitchExtract, "yin-fft-v1").is_empty());
        assert!(!stage_degradation_warnings(StageId::VoiceConvert, "veora-nn-hnm").is_empty());
        assert!(stage_degradation_warnings(StageId::VoiceConvert, "rvc-v2-titan-48k").is_empty());
        assert!(stage_degradation_warnings(StageId::MixMaster, "native-r128-master").is_empty());
    }

    #[test]
    fn strict_studio_blocks_separate_and_vc_when_neural_node_offline() {
        let dir = std::env::temp_dir().join(format!("veora_dag_strict_{}", Uuid::new_v4()));
        let orch = PipelineOrchestrator::open(&dir).unwrap();
        let cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&dir).unwrap();

        let dummy = AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, 4800).unwrap();
        let sep_err = orch.compute_separate("p1", &dummy, "fp_sep").unwrap_err();
        assert!(sep_err.to_string().contains("StrictStudio"));

        let vc_err = orch
            .compute_vc("p1", &dummy, &[], &[], &PipelineConfig::default(), "fp_vc")
            .unwrap_err();
        assert!(vc_err.to_string().contains("StrictStudio"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dag_separate_dispatches_to_online_neural_node_with_zero_warnings() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let dir = std::env::temp_dir().join(format!("veora_dag_node_{}", Uuid::new_v4()));
        let orch = PipelineOrchestrator::open(&dir).unwrap();
        let stem_dir = dir.join("node_out");
        std::fs::create_dir_all(&stem_dir).unwrap();
        let vocal_wav = stem_dir.join("vocal.wav");
        let backing_wav = stem_dir.join("backing.wav");
        let sample_buf = AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, 4800).unwrap();
        export_wav(&sample_buf, &vocal_wav, WavBitDepth::Float32, INTERNAL_SAMPLE_RATE).unwrap();
        export_wav(&sample_buf, &backing_wav, WavBitDepth::Float32, INTERNAL_SAMPLE_RATE).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let v_str = vocal_wav.to_string_lossy().into_owned();
        let b_str = backing_wav.to_string_lossy().into_owned();
        let handle = thread::spawn(move || {
            for _ in 0..2 {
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
                let req = String::from_utf8_lossy(&raw);
                let body = if req.starts_with("GET /health ") {
                    serde_json::json!({
                        "status": "ok",
                        "device": "Test GPU",
                        "vram_gb": 16.0,
                        "version": "test-0.1",
                        "capabilities": {
                            "bs_roformer": true,
                            "rmvpe": true,
                            "rvc_v2_48k": true,
                            "seed_vc": false,
                            "uvr_dereverb": false
                        }
                    })
                    .to_string()
                } else {
                    serde_json::json!({
                        "vocal_path": v_str,
                        "backing_path": b_str,
                        "model_used": "bs-roformer-viperx-1297",
                        "elapsed_ms": 120,
                        "warnings": []
                    })
                    .to_string()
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

        NeuralNodeConfig {
            endpoint_url: format!("http://{}", addr),
            api_token: None,
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&dir)
        .unwrap();

        orch.ingest_source_song(&vocal_wav, Some("p1")).unwrap();
        let (_, _, _, _, backend) = orch.compute_separate("p1", &sample_buf, "fp_live").unwrap();
        assert_eq!(backend, "bs-roformer-viperx-1297");
        assert!(stage_degradation_warnings(StageId::Separate, &backend).is_empty());

        handle.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn strict_studio_never_serves_stale_preview_checkpoint_cache() {
        let dir = std::env::temp_dir().join(format!("veora_dag_nocache_{}", Uuid::new_v4()));
        let orch = PipelineOrchestrator::open(&dir).unwrap();
        let song_wav = dir.join("song.wav");
        let sample_buf = AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, 4800).unwrap();
        export_wav(&sample_buf, &song_wav, WavBitDepth::Float32, INTERNAL_SAMPLE_RATE).unwrap();

        // First run with AllowPreviewWithWarning populates preview checkpoints in SQLite.
        NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
        }
        .save(&dir)
        .unwrap();
        let proj = orch.ingest_source_song(&song_wav, None).unwrap();
        let mut rx = orch.subscribe_progress();
        orch.run_pipeline(&proj.project_id, None).await.unwrap();

        // Verify cold preview run emitted explicit warnings for Separate, DeReverb, PitchExtract, VoiceConvert
        let mut warned_stages = Vec::new();
        while let Ok(evt) = rx.try_recv() {
            if !evt.warnings.is_empty() {
                warned_stages.push(evt.stage);
            }
        }
        assert!(warned_stages.contains(&StageId::Separate));
        assert!(warned_stages.contains(&StageId::DeReverb));
        assert!(warned_stages.contains(&StageId::PitchExtract));
        assert!(warned_stages.contains(&StageId::VoiceConvert));

        // Now switch to StrictStudio: MUST fail closed instead of returning cached preview stems!
        NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&dir)
        .unwrap();
        let err = orch.run_pipeline(&proj.project_id, None).await.unwrap_err();
        assert!(err.to_string().contains("StrictStudio"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
