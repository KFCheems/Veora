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
    measure_loudness, measure_true_peak_dbtp, morph_vocal_acoustic, recommend_transpose_semitones,
    render_master_offline, resample_buffer, separate_stems_dsp, AudioBuffer, ExportBitDepth,
    GateParams, HygieneReport, MorphParams, PitchTrack, VocalHysteresisGate, WavBitDepth,
    F0_HOP_SAMPLES, INTERNAL_SAMPLE_RATE,
};
use veora_ipc::{InferenceClient, ShmSlab, VoiceConvertRequest};

use crate::blob_store::BlobStore;
use crate::db::StateDb;
use crate::models::ModelManager;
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

/// Central SHA-256 DAG pipeline orchestrator coordinating Rust DSP,
/// immutable `.vblob` mmap storage, SQLite WAL checkpoints, and the isolated `veora-infer` daemon.
pub struct PipelineOrchestrator {
    pub data_dir: PathBuf,
    pub db: Arc<StateDb>,
    pub blobs: Arc<BlobStore>,
    pub models: Arc<ModelManager>,
    pub worker: Arc<InferenceClient>,
    progress_tx: broadcast::Sender<StageProgressEvent>,
    cancel_flag: Arc<AtomicBool>,
    active_job_id: Mutex<Option<String>>,
}

impl PipelineOrchestrator {
    pub fn open(
        data_dir: impl AsRef<Path>,
        worker_dir: impl AsRef<Path>,
    ) -> Result<Self, CoreError> {
        let root = data_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        let db = Arc::new(StateDb::open(root.join("veora_state.db"))?);
        let blobs = Arc::new(BlobStore::open(root.join("blobs"))?);
        let models = Arc::new(ModelManager::open(root.join("models"))?);
        let worker = Arc::new(InferenceClient::new(worker_dir.as_ref().to_path_buf()));
        let (progress_tx, _) = broadcast::channel(256);

        Ok(Self {
            data_dir: root,
            db,
            blobs,
            models,
            worker,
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

    pub async fn hardware_status(&self, audio_backend: String) -> HardwareStatus {
        match self.worker.hardware_info().await {
            Ok(hw) => HardwareStatus {
                backend: hw.backend,
                device_name: hw.device_name,
                vram_total_mb: hw.vram_total_mb,
                vram_used_mb: hw.vram_used_mb,
                vram_budget_mb: hw.vram_budget_mb,
                audio_backend,
                worker_connected: true,
                has_torch: hw.has_torch,
                has_onnxruntime: hw.has_onnxruntime,
                has_faiss: hw.has_faiss,
            },
            Err(_) => HardwareStatus {
                backend: "cpu-rust-dsp".to_string(),
                device_name: "Native Rust DSP Engine (Worker offline)".to_string(),
                vram_total_mb: 0,
                vram_used_mb: 0,
                vram_budget_mb: 0,
                audio_backend,
                worker_connected: false,
                has_torch: false,
                has_onnxruntime: false,
                has_faiss: false,
            },
        }
    }

    pub async fn cancel_active_job(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Some(job_id) = self.active_job_id.lock().await.clone() {
            let _ = self.worker.cancel_job(&job_id).await;
        }
    }

    pub fn cache_stats(&self) -> Result<CacheStats, CoreError> {
        self.blobs.stats()
    }

    pub fn gc_cache(&self) -> Result<CacheStats, CoreError> {
        let keep = self.db.list_referenced_blob_hashes()?;
        self.blobs.gc_unreferenced(&keep)
    }

    /// Resolve a character name/alias (e.g. "弦卷心", "KKR", "kasumi"), `hf://repo/subdir`,
    /// or local `.pth` file via the worker catalog and register it in SQLite WAL `models`.
    pub async fn resolve_and_import_character(
        &self,
        character_query: &str,
    ) -> Result<crate::types::ModelRecord, CoreError> {
        let resolved = self.worker.resolve_character_model(character_query).await?;
        let weight_p = PathBuf::from(&resolved.weight_path);
        let idx_p = resolved.index_path.as_deref().map(PathBuf::from);
        let rec = self
            .models
            .import_model(
                &self.db,
                &self.worker,
                resolved.name,
                resolved.kind,
                &weight_p,
                idx_p.as_deref(),
            )
            .await?;
        // Also ensure ContentVec embedder path is recorded when available.
        let cv_path = PathBuf::from(&resolved.contentvec_path);
        if cv_path.is_dir() {
            let cv_rec = crate::types::ModelRecord {
                model_id: "contentvec-base".to_string(),
                name: "ContentVec 768D".to_string(),
                kind: "contentvec".to_string(),
                weight_path: resolved.contentvec_path,
                index_path: None,
                sha256: "contentvec-transformers".to_string(),
                sample_rate: Some(16_000),
                version: Some("v2".to_string()),
                valid: true,
                note: "HuggingFace Transformers HubertModel ContentVec".to_string(),
                imported_at: Utc::now().to_rfc3339(),
            };
            let _ = self.db.upsert_model(&cv_rec);
        }
        Ok(rec)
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

    /// Create or replace the current project from a source audio file, running Stage 0 Ingest Hygiene immediately.
    pub fn ingest_source_song(&self, path: &Path, existing_project_id: Option<&str>) -> Result<ProjectSummary, CoreError> {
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
            .unwrap_or("Untitled Cover")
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
            "rust-symphonia-sinc128",
        )?;

        Ok(self.db.get_project(&project_id)?.expect("just saved"))
    }

    /// Ingest a 5–30 s reference dry vocal for Seed-VC / Acoustic Morph voice cloning.
    pub fn load_reference_vocal(&self, project_id: &str, path: &Path) -> Result<ProjectSummary, CoreError> {
        let mut project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;

        let raw = decode_audio_file(path)?;
        let mut cleaned = raw.to_stereo();
        cleaned.sanitize_and_remove_dc();
        let resampled = resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?;
        let meta = self.blobs.put_buffer(&resampled)?;

        // Compute SNR estimate (90th percentile frame RMS vs 15th percentile floor RMS).
        let mono = resampled.to_mono_vec();
        let win = 960usize; // 20 ms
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

        // Pick best contiguous active 10-second slice (or full clip if <= 10 s).
        let dur = resampled.duration_seconds();
        let (best_start, best_end) = if dur <= 10.0 {
            (0.0, dur)
        } else {
            let seg_samples = (INTERNAL_SAMPLE_RATE * 10) as usize;
            let hop = INTERNAL_SAMPLE_RATE as usize; // 1 s stride
            let mut best_e = -1.0_f64;
            let mut best_pos = 0usize;
            let mut pos = 0usize;
            while pos + seg_samples <= mono.len() {
                let e: f64 = mono[pos..pos + seg_samples]
                    .iter()
                    .step_by(8)
                    .map(|&s| (s as f64) * (s as f64))
                    .sum();
                if e > best_e {
                    best_e = e;
                    best_pos = pos;
                }
                pos += hop;
            }
            let s = best_pos as f64 / INTERNAL_SAMPLE_RATE as f64;
            (s, (s + 10.0).min(dur))
        };

        let ref_pitch = extract_f0_yin_fft(&mono, INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 70.0, 950.0);
        let median_midi = ref_pitch.median_voiced_midi();
        let peaks = build_waveform_peaks(&resampled, 512);

        let info = ReferenceVocalInfo {
            blob_hash: meta.hash.clone(),
            source_name: path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("reference.wav")
                .to_string(),
            duration_seconds: dur,
            snr_db,
            median_midi,
            best_start_sec: best_start,
            best_end_sec: best_end,
            peaks,
        };

        project.reference_vocal = Some(info);
        project.config.voice_target = match &project.config.voice_target {
            VoiceTargetConfig::SeedVcReference {
                diffusion_steps,
                cfg_rate,
                ..
            } => VoiceTargetConfig::SeedVcReference {
                reference_blob: meta.hash.clone(),
                diffusion_steps: *diffusion_steps,
                cfg_rate: *cfg_rate,
            },
            _ => VoiceTargetConfig::SeedVcReference {
                reference_blob: meta.hash.clone(),
                diffusion_steps: 24,
                cfg_rate: 0.7,
            },
        };

        // Recommend auto semitone shift based on source vs target pitch center.
        if let (Some(src_m), Some(ref_m)) = (
            project
                .artifacts
                .pitch
                .as_ref()
                .and_then(|p| p.source_median_midi),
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

    /// Apply brush/smooth pitch edits to the stored editable F0 contour without running full separation again.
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

    pub fn reset_pitch_edits(&self, project_id: &str, semitones: f32) -> Result<ProjectSummary, CoreError> {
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

    /// Execute the full 6-stage AI cover DAG (or resume from cached SHA-256 checkpoints).
    /// Setting `use_worker = false` runs deterministic native Rust DSP engines directly.
    pub async fn run_pipeline(
        &self,
        project_id: &str,
        config_override: Option<PipelineConfig>,
        use_worker: bool,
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

        let result = self
            .execute_dag_stages(&job_id, &mut project, use_worker)
            .await;

        *self.active_job_id.lock().await = None;
        match result {
            Ok(()) => {
                self.db
                    .record_job_state(&job_id, project_id, "completed", StageId::MixMaster.as_str())?;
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

    async fn execute_dag_stages(
        &self,
        job_id: &str,
        project: &mut ProjectSummary,
        use_worker: bool,
    ) -> Result<(), CoreError> {
        let pid = project.project_id.clone();

        // --- Stage 0: Ingest Verification ---
        let ingest_hash = project
            .artifacts
            .ingest_blob
            .clone()
            .ok_or_else(|| CoreError::Other("source song not ingested".to_string()))?;
        let ingest_buf = self.blobs.get_buffer(&ingest_hash)?;
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.clone(),
            stage: StageId::Ingest,
            status: StageStatus::Cached,
            fraction: 1.0,
            elapsed_ms: 0,
            backend: "vblob-cache".into(),
            message: "48 kHz cleaned source ready".into(),
            cache_hit: true,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        // Resolve optional specialized neural model paths.
        let model_list = self.db.list_models().unwrap_or_default();
        let find_model_path = |kind: &str| -> Option<PathBuf> {
            model_list
                .iter()
                .find(|m| m.kind == kind && m.valid && Path::new(&m.weight_path).is_file())
                .map(|m| PathBuf::from(&m.weight_path))
        };

        // --- Stage 1: Stem Separation ---
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::Separate.as_str())?;
        let sep_model = find_model_path("separator");
        let sep_fp = Self::sha256_str(&[
            "separate",
            &ingest_hash,
            sep_model
                .as_deref()
                .and_then(|p| p.to_str())
                .unwrap_or("dsp-wiener-v1"),
        ]);

        let (raw_vocal_buf, backing_buf, raw_vocal_hash, backing_hash) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::Separate.as_str())? {
                let m: Result<SeparateManifest, _> = serde_json::from_str(&cp.output_manifest_json);
                if cp.input_fingerprint == sep_fp {
                    if let Ok(manifest) = m {
                        if let (Ok(vb), Ok(bb)) = (
                            self.blobs.get_buffer(&manifest.raw_vocal_blob),
                            self.blobs.get_buffer(&manifest.backing_blob),
                        ) {
                            self.emit(StageProgressEvent {
                                job_id: job_id.into(),
                                project_id: pid.clone(),
                                stage: StageId::Separate,
                                status: StageStatus::Cached,
                                fraction: 1.0,
                                elapsed_ms: 0,
                                backend: cp.backend_used,
                                message: "命中分离缓存".into(),
                                cache_hit: true,
                                vram_used_mb: 0,
                                vram_total_mb: 0,
                                warnings: vec![],
                            });
                            (vb, bb, manifest.raw_vocal_blob, manifest.backing_blob)
                        } else {
                            self.run_separate_compute(job_id, &pid, &ingest_buf, sep_model.as_deref(), &sep_fp, use_worker, project.config.force_dsp).await?
                        }
                    } else {
                        self.run_separate_compute(job_id, &pid, &ingest_buf, sep_model.as_deref(), &sep_fp, use_worker, project.config.force_dsp).await?
                    }
                } else {
                    self.run_separate_compute(job_id, &pid, &ingest_buf, sep_model.as_deref(), &sep_fp, use_worker, project.config.force_dsp).await?
                }
            } else {
                self.run_separate_compute(job_id, &pid, &ingest_buf, sep_model.as_deref(), &sep_fp, use_worker, project.config.force_dsp).await?
            };

        project.artifacts.raw_vocal_blob = Some(raw_vocal_hash.clone());
        project.artifacts.backing_blob = Some(backing_hash.clone());
        project.artifacts.backing_peaks = Some(build_waveform_peaks(&backing_buf, 1024));
        self.db.upsert_project(project)?;

        // --- Stage 2: De-Reverb / Harmony Split + Pre-VC Hysteresis Vocal Gate ---
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::DeReverb.as_str())?;
        let dr_model = find_model_path("dereverb");
        let dr_fp = Self::sha256_str(&[
            "de_reverb",
            "karaoke-rescue-v1",
            &raw_vocal_hash,
            &format!("{:.3}", project.config.dereverb_strength),
            if project.config.gate_enabled { "gate1" } else { "gate0" },
            dr_model
                .as_deref()
                .and_then(|p| p.to_str())
                .unwrap_or("dsp-dereverb-v1"),
        ]);

        let (lead_dry_buf, harmony_buf, lead_dry_hash, harmony_hash) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::DeReverb.as_str())? {
                if cp.input_fingerprint == dr_fp {
                    if let Ok(manifest) = serde_json::from_str::<DeReverbManifest>(&cp.output_manifest_json) {
                        if let (Ok(dbuf), Ok(hbuf)) = (
                            self.blobs.get_buffer(&manifest.lead_dry_blob),
                            self.blobs.get_buffer(&manifest.harmony_blob),
                        ) {
                            self.emit(StageProgressEvent {
                                job_id: job_id.into(),
                                project_id: pid.clone(),
                                stage: StageId::DeReverb,
                                status: StageStatus::Cached,
                                fraction: 1.0,
                                elapsed_ms: 0,
                                backend: cp.backend_used,
                                message: "命中去混响与净化缓存".into(),
                                cache_hit: true,
                                vram_used_mb: 0,
                                vram_total_mb: 0,
                                warnings: vec![],
                            });
                            (dbuf, hbuf, manifest.lead_dry_blob, manifest.harmony_blob)
                        } else {
                            self.run_dereverb_compute(job_id, &pid, &raw_vocal_buf, project.config.dereverb_strength, project.config.gate_enabled, dr_model.as_deref(), &dr_fp, use_worker, project.config.force_dsp).await?
                        }
                    } else {
                        self.run_dereverb_compute(job_id, &pid, &raw_vocal_buf, project.config.dereverb_strength, project.config.gate_enabled, dr_model.as_deref(), &dr_fp, use_worker, project.config.force_dsp).await?
                    }
                } else {
                    self.run_dereverb_compute(job_id, &pid, &raw_vocal_buf, project.config.dereverb_strength, project.config.gate_enabled, dr_model.as_deref(), &dr_fp, use_worker, project.config.force_dsp).await?
                }
            } else {
                self.run_dereverb_compute(job_id, &pid, &raw_vocal_buf, project.config.dereverb_strength, project.config.gate_enabled, dr_model.as_deref(), &dr_fp, use_worker, project.config.force_dsp).await?
            };

        project.artifacts.lead_dry_blob = Some(lead_dry_hash.clone());
        project.artifacts.harmony_blob = Some(harmony_hash);
        self.db.upsert_project(project)?;

        // --- Stage 3: Pitch Contour Extraction ---
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::PitchExtract.as_str())?;
        let f0_model = find_model_path("f0");
        let pitch_fp = Self::sha256_str(&[
            "pitch_extract",
            &lead_dry_hash,
            &project.config.pitch_method,
            f0_model
                .as_deref()
                .and_then(|p| p.to_str())
                .unwrap_or("yin-fft-v1"),
        ]);

        let prev_edits = project.artifacts.pitch.as_ref().map(|p| p.edited_f0_hz.clone());
        let (orig_f0, conf, src_med_midi, pitch_cache_hit) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::PitchExtract.as_str())? {
                if cp.input_fingerprint == pitch_fp {
                    if let Ok(m) = serde_json::from_str::<PitchManifest>(&cp.output_manifest_json) {
                        self.emit(StageProgressEvent {
                            job_id: job_id.into(),
                            project_id: pid.clone(),
                            stage: StageId::PitchExtract,
                            status: StageStatus::Cached,
                            fraction: 1.0,
                            elapsed_ms: 0,
                            backend: cp.backend_used,
                            message: "命中音高曲线缓存".into(),
                            cache_hit: true,
                            vram_used_mb: 0,
                            vram_total_mb: 0,
                            warnings: vec![],
                        });
                        (m.original_f0_hz, m.confidence, m.source_median_midi, true)
                    } else {
                        self.run_pitch_compute(job_id, &pid, &lead_dry_buf, &project.config.pitch_method, f0_model.as_deref(), &pitch_fp, use_worker).await?
                    }
                } else {
                    self.run_pitch_compute(job_id, &pid, &lead_dry_buf, &project.config.pitch_method, f0_model.as_deref(), &pitch_fp, use_worker).await?
                }
            } else {
                self.run_pitch_compute(job_id, &pid, &lead_dry_buf, &project.config.pitch_method, f0_model.as_deref(), &pitch_fp, use_worker).await?
            };

        let target_ratio = 2.0_f32.powf(project.config.semitones / 12.0);
        let edited_f0 = if pitch_cache_hit {
            if let Some(existing) = prev_edits {
                if existing.len() == orig_f0.len() {
                    existing
                } else {
                    orig_f0
                        .iter()
                        .map(|&f| if f > 0.0 { f * target_ratio } else { 0.0 })
                        .collect()
                }
            } else {
                orig_f0
                    .iter()
                    .map(|&f| if f > 0.0 { f * target_ratio } else { 0.0 })
                    .collect()
            }
        } else {
            orig_f0
                .iter()
                .map(|&f| if f > 0.0 { f * target_ratio } else { 0.0 })
                .collect()
        };

        let recommended_semitones = match (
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
            recommended_semitones,
        });
        self.db.upsert_project(project)?;

        // --- Stage 4: Voice Conversion + GCC-PHAT Sub-Sample Phase Alignment ---
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::VoiceConvert.as_str())?;

        let f0_edit_hash = {
            let mut h = Sha256::new();
            for &v in &edited_f0 {
                h.update(v.to_le_bytes());
            }
            format!("{:x}", h.finalize())
        };
        let voice_target_json = serde_json::to_string(&project.config.voice_target)?;
        let vc_fp = Self::sha256_str(&[
            "voice_convert",
            &lead_dry_hash,
            &f0_edit_hash,
            &voice_target_json,
            if project.config.auto_transpose { "auto_oct1" } else { "auto_oct0" },
            &format!(
                "{:.2}:{:.3}:{:.3}:{:.3}",
                project.config.semitones,
                project.config.index_rate,
                project.config.protect,
                project.config.formant_shift
            ),
        ]);

        let (conv_buf, conv_hash, alignment, auto_match_gain_db) =
            if let Some(cp) = self.db.get_checkpoint(&pid, StageId::VoiceConvert.as_str())? {
                if cp.input_fingerprint == vc_fp {
                    if let Ok(m) = serde_json::from_str::<VoiceConvertManifest>(&cp.output_manifest_json) {
                        if let Ok(cb) = self.blobs.get_buffer(&m.converted_vocal_blob) {
                            self.emit(StageProgressEvent {
                                job_id: job_id.into(),
                                project_id: pid.clone(),
                                stage: StageId::VoiceConvert,
                                status: StageStatus::Cached,
                                fraction: 1.0,
                                elapsed_ms: 0,
                                backend: cp.backend_used,
                                message: "命中歌声转换缓存".into(),
                                cache_hit: true,
                                vram_used_mb: 0,
                                vram_total_mb: 0,
                                warnings: vec![],
                            });
                            (cb, m.converted_vocal_blob, m.alignment, m.auto_vocal_match_gain_db)
                        } else {
                            self.run_vc_compute(job_id, &pid, &lead_dry_buf, &orig_f0, &edited_f0, &project.config, project.reference_vocal.as_ref(), &model_list, &vc_fp, use_worker).await?
                        }
                    } else {
                        self.run_vc_compute(job_id, &pid, &lead_dry_buf, &orig_f0, &edited_f0, &project.config, project.reference_vocal.as_ref(), &model_list, &vc_fp, use_worker).await?
                    }
                } else {
                    self.run_vc_compute(job_id, &pid, &lead_dry_buf, &orig_f0, &edited_f0, &project.config, project.reference_vocal.as_ref(), &model_list, &vc_fp, use_worker).await?
                }
            } else {
                self.run_vc_compute(job_id, &pid, &lead_dry_buf, &orig_f0, &edited_f0, &project.config, project.reference_vocal.as_ref(), &model_list, &vc_fp, use_worker).await?
            };

        project.artifacts.converted_vocal_blob = Some(conv_hash.clone());
        project.artifacts.alignment = Some(alignment);
        project.artifacts.auto_vocal_match_gain_db = Some(auto_match_gain_db);
        project.artifacts.vocal_peaks = Some(build_waveform_peaks(&conv_buf, 1024));
        project.config.mix_params.auto_vocal_match_gain_db = auto_match_gain_db;
        self.db.upsert_project(project)?;

        // --- Stage 5: Mix / Master Bounce (Real-time identical DSP + Two-Pass LUFS + True Peak Limit) ---
        self.check_cancelled()?;
        self.db
            .record_job_state(job_id, &pid, "running", StageId::MixMaster.as_str())?;
        let t0 = Instant::now();
        let mix_json = serde_json::to_string(&project.config.mix_params)?;
        let mix_fp = Self::sha256_str(&["mix_master", &conv_hash, &backing_hash, &mix_json]);
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.clone(),
            stage: StageId::MixMaster,
            status: StageStatus::Running,
            fraction: 0.4,
            elapsed_ms: 0,
            backend: "rust-mastering-4x-tp".into(),
            message: "正在执行自动 LUFS 匹配与 4x 真峰值限幅".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        let (master_buf, trim_db) = render_master_offline(
            &ingest_buf,
            &conv_buf,
            &lead_dry_buf,
            &backing_buf,
            &harmony_buf,
            &project.config.mix_params,
        )?;
        let master_meta = self.blobs.put_buffer(&master_buf)?;
        let master_loud = measure_loudness(&master_buf)?;
        let master_tp = measure_true_peak_dbtp(&master_buf);
        let elapsed_ms = t0.elapsed().as_millis() as u64;

        let manifest = serde_json::to_string(&MixMasterManifest {
            master_blob: master_meta.hash.clone(),
            master_loudness: master_loud.clone(),
            master_true_peak_dbtp: master_tp,
            master_trim_db: trim_db,
        })?;
        self.db.commit_checkpoint(
            &pid,
            StageId::MixMaster.as_str(),
            &mix_fp,
            &manifest,
            elapsed_ms,
            "rust-mastering-4x-tp",
        )?;

        project.config.mix_params.master_trim_db = trim_db;
        project.artifacts.master_blob = Some(master_meta.hash);
        project.artifacts.master_loudness = Some(master_loud);
        project.artifacts.master_true_peak_dbtp = Some(master_tp);
        project.artifacts.master_trim_db = Some(trim_db);
        project.artifacts.master_peaks = Some(build_waveform_peaks(&master_buf, 1024));

        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid,
            stage: StageId::MixMaster,
            status: StageStatus::Completed,
            fraction: 1.0,
            elapsed_ms,
            backend: "rust-mastering-4x-tp".into(),
            message: format!("母带完成 · {:.1} LUFS · {:.2} dBTP", project.artifacts.master_loudness.as_ref().unwrap().integrated_lufs, master_tp),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_separate_compute(
        &self,
        job_id: &str,
        pid: &str,
        ingest_buf: &AudioBuffer,
        model_path: Option<&Path>,
        fingerprint: &str,
        use_worker: bool,
        force_dsp: bool,
    ) -> Result<(AudioBuffer, AudioBuffer, String, String), CoreError> {
        let t0 = Instant::now();
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::Separate,
            status: StageStatus::Running,
            fraction: 0.1,
            elapsed_ms: 0,
            backend: if use_worker { "veora-infer" } else { "rust-dsp" }.into(),
            message: "正在分离人声与立体声伴奏".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        let mut warnings = Vec::new();
        let (vocal, backing, backend) = if use_worker {
            let slab = ShmSlab::from_audio(ingest_buf, false)?;
            match self
                .worker
                .run_separate(job_id, slab.path(), model_path, force_dsp)
                .await {
                Ok(res) => {
                    warnings.extend(res.warnings);
                    let v = ShmSlab::open_readonly(Path::new(&res.vocal.path), true)?.read_audio()?;
                    let b = ShmSlab::open_readonly(Path::new(&res.backing.path), true)?.read_audio()?;
                    (v, b, res.backend)
                }
                Err(e) => {
                    warnings.push(format!("Worker offline ({e}); ran native Rust DSP separator."));
                    let s = separate_stems_dsp(ingest_buf)?;
                    (s.vocal, s.backing, s.backend)
                }
            }
        } else {
            let s = separate_stems_dsp(ingest_buf)?;
            (s.vocal, s.backing, s.backend)
        };

        let vm = self.blobs.put_buffer(&vocal)?;
        let bm = self.blobs.put_buffer(&backing)?;
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let manifest = serde_json::to_string(&SeparateManifest {
            raw_vocal_blob: vm.hash.clone(),
            backing_blob: bm.hash.clone(),
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::Separate.as_str(),
            fingerprint,
            &manifest,
            elapsed_ms,
            &backend,
        )?;
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::Separate,
            status: StageStatus::Completed,
            fraction: 1.0,
            elapsed_ms,
            backend,
            message: "分离完成".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings,
        });
        Ok((vocal, backing, vm.hash, bm.hash))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_dereverb_compute(
        &self,
        job_id: &str,
        pid: &str,
        raw_vocal: &AudioBuffer,
        strength: f32,
        gate_enabled: bool,
        model_path: Option<&Path>,
        fingerprint: &str,
        use_worker: bool,
        force_dsp: bool,
    ) -> Result<(AudioBuffer, AudioBuffer, String, String), CoreError> {
        let t0 = Instant::now();
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::DeReverb,
            status: StageStatus::Running,
            fraction: 0.15,
            elapsed_ms: 0,
            backend: if use_worker { "veora-infer" } else { "rust-dsp" }.into(),
            message: "正在去混响并执行静音门限换气保护".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        let mut warnings = Vec::new();
        let (mut lead, harmony, backend) = if use_worker {
            let slab = ShmSlab::from_audio(raw_vocal, false)?;
            match self
                .worker
                .run_dereverb(job_id, slab.path(), strength, model_path, force_dsp)
                .await
            {
                Ok(res) => {
                    warnings.extend(res.warnings);
                    let l = ShmSlab::open_readonly(Path::new(&res.lead_dry.path), true)?.read_audio()?;
                    let h = ShmSlab::open_readonly(Path::new(&res.harmony_bed.path), true)?.read_audio()?;
                    (l, h, res.backend)
                }
                Err(e) => {
                    warnings.push(format!("Worker offline ({e}); ran native Rust DSP de-reverb."));
                    let r = dereverb_and_harmony_dsp(raw_vocal, strength)?;
                    (r.lead_dry, r.harmony_bed, r.backend)
                }
            }
        } else {
            let r = dereverb_and_harmony_dsp(raw_vocal, strength)?;
            (r.lead_dry, r.harmony_bed, r.backend)
        };

        // Always enforce pre-VC sub-sonic HPF + dual-threshold hysteresis gate in Rust.
        if gate_enabled {
            let gate = VocalHysteresisGate::new(GateParams::default());
            lead = gate.process_buffer(&lead);
        }

        let lm = self.blobs.put_buffer(&lead)?;
        let hm = self.blobs.put_buffer(&harmony)?;
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let manifest = serde_json::to_string(&DeReverbManifest {
            lead_dry_blob: lm.hash.clone(),
            harmony_blob: hm.hash.clone(),
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::DeReverb.as_str(),
            fingerprint,
            &manifest,
            elapsed_ms,
            &backend,
        )?;
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::DeReverb,
            status: StageStatus::Completed,
            fraction: 1.0,
            elapsed_ms,
            backend,
            message: "干声净化完成".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings,
        });
        Ok((lead, harmony, lm.hash, hm.hash))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_pitch_compute(
        &self,
        job_id: &str,
        pid: &str,
        lead_dry: &AudioBuffer,
        method: &str,
        model_path: Option<&Path>,
        fingerprint: &str,
        use_worker: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Option<f32>, bool), CoreError> {
        let t0 = Instant::now();
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::PitchExtract,
            status: StageStatus::Running,
            fraction: 0.2,
            elapsed_ms: 0,
            backend: method.into(),
            message: "正在提取 100 Hz 高精度音高曲线".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        let mut warnings = Vec::new();
        let (f0, conf, backend) = if use_worker {
            let slab = ShmSlab::from_audio(lead_dry, false)?;
            match self
                .worker
                .run_extract_pitch(job_id, slab.path(), method, F0_HOP_SAMPLES, model_path)
                .await
            {
                Ok(res) => {
                    warnings.extend(res.warnings);
                    let f = ShmSlab::open_readonly(Path::new(&res.f0.path), true)?.read_f0_curve()?;
                    let c = ShmSlab::open_readonly(Path::new(&res.confidence.path), true)?.read_f0_curve()?;
                    (f, c, res.backend)
                }
                Err(e) => {
                    warnings.push(format!("Worker offline ({e}); ran native Rust YIN-FFT."));
                    let pt = extract_f0_yin_fft(&lead_dry.to_mono_vec(), INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 65.0, 1050.0);
                    (pt.f0_hz, pt.confidence, "rust-yin-fft-v1".into())
                }
            }
        } else {
            let pt = extract_f0_yin_fft(&lead_dry.to_mono_vec(), INTERNAL_SAMPLE_RATE, F0_HOP_SAMPLES, 65.0, 1050.0);
            (pt.f0_hz, pt.confidence, "rust-yin-fft-v1".into())
        };

        let track = PitchTrack {
            sample_rate: INTERNAL_SAMPLE_RATE,
            hop_samples: F0_HOP_SAMPLES,
            f0_hz: f0.clone(),
            confidence: conf.clone(),
        };
        let median_midi = track.median_voiced_midi();
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let manifest = serde_json::to_string(&PitchManifest {
            original_f0_hz: f0.clone(),
            confidence: conf.clone(),
            sample_rate: INTERNAL_SAMPLE_RATE,
            hop_samples: F0_HOP_SAMPLES,
            source_median_midi: median_midi,
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::PitchExtract.as_str(),
            fingerprint,
            &manifest,
            elapsed_ms,
            &backend,
        )?;
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::PitchExtract,
            status: StageStatus::Completed,
            fraction: 1.0,
            elapsed_ms,
            backend,
            message: "音高提取完成".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings,
        });
        Ok((f0, conf, median_midi, false))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_vc_compute(
        &self,
        job_id: &str,
        pid: &str,
        lead_dry: &AudioBuffer,
        orig_f0: &[f32],
        edited_f0: &[f32],
        cfg: &PipelineConfig,
        ref_info: Option<&ReferenceVocalInfo>,
        model_list: &[crate::types::ModelRecord],
        fingerprint: &str,
        use_worker: bool,
    ) -> Result<(AudioBuffer, String, veora_dsp::AlignmentResult, f32), CoreError> {
        let t0 = Instant::now();
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::VoiceConvert,
            status: StageStatus::Running,
            fraction: 0.12,
            elapsed_ms: 0,
            backend: "voice-convert".into(),
            message: "正在执行歌声转换与 GCC-PHAT 相位对齐".into(),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings: vec![],
        });

        let (engine_str, model_path, index_path, ref_blob_opt, index_rate, protect, formant_shift, diff_steps, cfg_rate) =
            match &cfg.voice_target {
                VoiceTargetConfig::RvcModel {
                    model_id,
                    index_rate,
                    protect,
                } => {
                    let rec = model_list.iter().find(|m| m.model_id == *model_id);
                    (
                        "rvc_v2",
                        rec.map(|m| m.weight_path.clone()),
                        rec.and_then(|m| m.index_path.clone()),
                        ref_info.map(|r| r.blob_hash.clone()),
                        *index_rate,
                        *protect,
                        cfg.formant_shift,
                        0u32,
                        0.0_f32,
                    )
                }
                VoiceTargetConfig::SeedVcReference {
                    reference_blob,
                    diffusion_steps,
                    cfg_rate,
                } => (
                    "seed_vc",
                    model_list
                        .iter()
                        .find(|m| m.kind == "seed_vc" && m.valid)
                        .map(|m| m.weight_path.clone()),
                    None,
                    Some(reference_blob.clone()),
                    cfg.index_rate,
                    cfg.protect,
                    cfg.formant_shift,
                    *diffusion_steps,
                    *cfg_rate,
                ),
                VoiceTargetConfig::AcousticMorph {
                    reference_blob,
                    formant_shift,
                } => (
                    "acoustic_morph",
                    None,
                    None,
                    reference_blob
                        .clone()
                        .or_else(|| ref_info.map(|r| r.blob_hash.clone())),
                    cfg.index_rate,
                    cfg.protect,
                    *formant_shift,
                    0u32,
                    0.0_f32,
                ),
            };

        let ref_buf = if let Some(rb) = &ref_blob_opt {
            self.blobs.get_buffer(rb).ok()
        } else {
            None
        };
        let contentvec_path = model_list
            .iter()
            .find(|m| m.kind == "contentvec" && m.valid)
            .map(|m| m.weight_path.clone());

        let mut warnings = Vec::new();
        let (mut converted, backend) = if use_worker {
            let voc_slab = ShmSlab::from_audio(lead_dry, false)?;
            let sf0_slab = ShmSlab::from_f0_curve(orig_f0, INTERNAL_SAMPLE_RATE)?;
            let tf0_slab = ShmSlab::from_f0_curve(edited_f0, INTERNAL_SAMPLE_RATE)?;
            let ref_slab = if let Some(rb) = &ref_buf {
                Some(ShmSlab::from_audio(rb, false)?)
            } else {
                None
            };

            let req = VoiceConvertRequest {
                job_id: job_id.into(),
                engine: engine_str.into(),
                vocal_shm_path: voc_slab.path().to_string_lossy().into_owned(),
                source_f0_shm_path: sf0_slab.path().to_string_lossy().into_owned(),
                target_f0_shm_path: tf0_slab.path().to_string_lossy().into_owned(),
                hop_samples: F0_HOP_SAMPLES,
                semitones: cfg.semitones,
                auto_transpose: cfg.auto_transpose,
                index_rate,
                protect,
                formant_shift,
                diffusion_steps: diff_steps,
                cfg_rate,
                model_path,
                index_path,
                contentvec_path,
                reference_shm_path: ref_slab.as_ref().map(|s| s.path().to_string_lossy().into_owned()),
            };

            match self.worker.run_voice_convert(&req).await {
                Ok(res) => {
                    warnings.extend(res.warnings);
                    let cb = ShmSlab::open_readonly(Path::new(&res.converted_vocal.path), true)?
                        .read_audio()?;
                    (cb, res.backend)
                }
                Err(e) => {
                    warnings.push(format!("Worker offline ({e}); ran native Rust Acoustic Morph."));
                    let cb = morph_vocal_acoustic(
                        lead_dry,
                        ref_buf.as_ref(),
                        orig_f0,
                        edited_f0,
                        &MorphParams {
                            semitones: cfg.semitones,
                            protect,
                            formant_shift,
                            timbre_blend: if ref_buf.is_some() { 0.78 } else { 0.0 },
                            f0_hop_samples: F0_HOP_SAMPLES,
                        },
                    )?;
                    (cb, "rust-acoustic-morph-v1".into())
                }
            }
        } else {
            let cb = morph_vocal_acoustic(
                lead_dry,
                ref_buf.as_ref(),
                orig_f0,
                edited_f0,
                &MorphParams {
                    semitones: cfg.semitones,
                    protect,
                    formant_shift,
                    timbre_blend: if ref_buf.is_some() { 0.78 } else { 0.0 },
                    f0_hop_samples: F0_HOP_SAMPLES,
                },
            )?;
            (cb, "rust-acoustic-morph-v1".into())
        };

        // Ensure exact frame length match with original stems.
        converted.resize_frames(lead_dry.num_frames());

        // GCC-PHAT sub-sample phase alignment against original dry vocal (prevents comb filtering on Dry/Wet).
        let alignment = align_sub_sample_gcc_phat(lead_dry, &converted, 2400);
        if alignment.confidence > 0.35 && alignment.lag_samples.abs() > 0.05 && alignment.lag_samples.abs() < 1500.0 {
            converted = apply_fractional_shift(&converted, -alignment.lag_samples);
        }

        // Auto vocal-to-original LUFS matching baseline.
        let auto_match_gain_db = compute_auto_vocal_match_gain_db(lead_dry, &converted);
        let cm = self.blobs.put_buffer(&converted)?;
        let elapsed_ms = t0.elapsed().as_millis() as u64;

        let manifest = serde_json::to_string(&VoiceConvertManifest {
            converted_vocal_blob: cm.hash.clone(),
            alignment: alignment.clone(),
            auto_vocal_match_gain_db: auto_match_gain_db,
        })?;
        self.db.commit_checkpoint(
            pid,
            StageId::VoiceConvert.as_str(),
            fingerprint,
            &manifest,
            elapsed_ms,
            &backend,
        )?;
        self.emit(StageProgressEvent {
            job_id: job_id.into(),
            project_id: pid.into(),
            stage: StageId::VoiceConvert,
            status: StageStatus::Completed,
            fraction: 1.0,
            elapsed_ms,
            backend,
            message: format!("转换完成 · 相位校准 {:.2} ms", alignment.lag_ms),
            cache_hit: false,
            vram_used_mb: 0,
            vram_total_mb: 0,
            warnings,
        });

        Ok((converted, cm.hash, alignment, auto_match_gain_db))
    }

    /// Re-render the final master and export lossless WAV 24-bit, WAV 32-bit float, or 24-bit FLAC (+ optional stems).
    pub fn export_master(&self, project_id: &str, req: &ExportRequest) -> Result<ExportResult, CoreError> {
        let project = self
            .db
            .get_project(project_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(project_id.to_string()))?;
        let art = &project.artifacts;
        let orig = self
            .blobs
            .get_buffer(art.ingest_blob.as_deref().ok_or_else(|| CoreError::Other("missing ingest".into()))?)?;
        let conv = self
            .blobs
            .get_buffer(art.converted_vocal_blob.as_deref().ok_or_else(|| CoreError::Other("missing converted vocal".into()))?)?;
        let dry = self
            .blobs
            .get_buffer(art.lead_dry_blob.as_deref().ok_or_else(|| CoreError::Other("missing dry vocal".into()))?)?;
        let bak = self
            .blobs
            .get_buffer(art.backing_blob.as_deref().ok_or_else(|| CoreError::Other("missing backing".into()))?)?;
        let hrm = self
            .blobs
            .get_buffer(art.harmony_blob.as_deref().ok_or_else(|| CoreError::Other("missing harmony".into()))?)?;

        let (master, _) = render_master_offline(&orig, &conv, &dry, &bak, &hrm, &project.config.mix_params)?;
        let out_path = PathBuf::from(&req.output_path);
        let sr = if req.target_sample_rate == 44_100 { 44_100 } else { INTERNAL_SAMPLE_RATE };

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
