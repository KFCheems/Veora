//! Living Scene Director: breath-bounded atomization, Voice Constellation management,
//! playhead-prioritized streaming neural tile crystallization, and lossless spatial export.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use sha2::{Digest, Sha256};
use tokio::sync::broadcast;
use uuid::Uuid;
use veora_dsp::{
    builtin_voice_archetypes, compute_constellation_weights, decode_audio_file,
    dereverb_and_harmony_dsp, detect_musical_scale, export_flac_24bit, export_wav,
    extract_f0_yin_fft, extract_voice_fingerprint, measure_loudness, measure_true_peak_dbtp,
    morph_vocal_constellation, render_scene_offline, resample_buffer, segment_vocal_phrases,
    separate_stems_dsp, AcousticVenueParams, ActorRuntimeState, AudioBuffer, ExportBitDepth,
    ExpressionParams, GateParams, HarmonyRole, HygieneReport, MorphParams, SceneMonitorMode,
    SceneRuntimeAudio, StagePosition, VenuePreset, VocalHysteresisGate, WavBitDepth,
    F0_HOP_SAMPLES, INTERNAL_SAMPLE_RATE, MAX_SCENE_ACTORS,
};
use veora_ipc::{PhraseTileRequest, ShmSlab, VoiceStarBlendSpec};

use crate::conductor::apply_direction;
use crate::dag::PipelineOrchestrator;
use crate::fixtures::generate_studio_demo_fixtures;
use crate::scene::{
    DirectionOutcome, GestureKeyframe, LivingScene, SceneActor, SceneArtifacts, StarWeightDisplay,
    TileRealityState, TileStatus, TileUpdateEvent, VoiceStarKind, VoiceStarNode,
};
use crate::types::{ExportRequest, ExportResult, ModelRecord};
use crate::waveform::build_waveform_peaks;
use crate::CoreError;

const ACTOR_COLORS: [&str; 8] = [
    "#46d6c9", "#9b7bf7", "#f0a34b", "#e8647c", "#70a5fa", "#5fd496", "#f48fb1", "#ffd166",
];

/// Orchestrates the Living Acoustic Observatory lifecycle and preemptible streaming crystallization.
pub struct SceneDirector {
    pub orch: Arc<PipelineOrchestrator>,
    tile_tx: broadcast::Sender<TileUpdateEvent>,
    generation: Arc<AtomicU64>,
}

impl SceneDirector {
    pub fn new(orch: Arc<PipelineOrchestrator>) -> Self {
        let (tile_tx, _) = broadcast::channel(512);
        Self {
            orch,
            tile_tx,
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn subscribe_tiles(&self) -> broadcast::Receiver<TileUpdateEvent> {
        self.tile_tx.subscribe()
    }

    pub fn cancel_crystallization(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    fn emit_tile(&self, evt: TileUpdateEvent) {
        let _ = self.tile_tx.send(evt);
    }

    fn build_default_stars(&self) -> Vec<VoiceStarNode> {
        let mut stars: Vec<VoiceStarNode> = builtin_voice_archetypes()
            .into_iter()
            .map(|a| VoiceStarNode {
                star_id: a.id.to_string(),
                name: a.name.to_string(),
                kind: VoiceStarKind::Archetype,
                color: a.color.to_string(),
                x: a.x,
                y: a.y,
                formant_shift: a.formant_shift,
                model_id: None,
                model_path: None,
                index_path: None,
                contentvec_path: None,
                reference_blob: None,
                cepstral_env: a.cepstral_env,
                median_midi: None,
            })
            .collect();

        // Populate any already-registered valid RVC v2 models as live Stars.
        if let Ok(models) = self.orch.db.list_models() {
            let cv_path = models
                .iter()
                .find(|m| m.kind == "contentvec" && Path::new(&m.weight_path).is_dir())
                .map(|m| m.weight_path.clone());
            for (idx, m) in models
                .into_iter()
                .filter(|m| m.kind == "rvc_v2" && m.valid && Path::new(&m.weight_path).is_file())
                .enumerate()
            {
                let angle = idx as f32 * 1.1;
                let sx = (0.50 + 0.28 * angle.cos()).clamp(0.14, 0.86);
                let sy = (0.58 + 0.24 * angle.sin()).clamp(0.20, 0.88);
                stars.push(VoiceStarNode {
                    star_id: format!("rvc-{}", m.model_id),
                    name: m.name,
                    kind: VoiceStarKind::RvcModel,
                    color: "#46d6c9".to_string(),
                    x: sx,
                    y: sy,
                    formant_shift: 1.0,
                    model_id: Some(m.model_id),
                    model_path: Some(m.weight_path),
                    index_path: m.index_path,
                    contentvec_path: cv_path.clone(),
                    reference_blob: None,
                    cepstral_env: vec![0.0; veora_dsp::CEPSTRAL_BINS],
                    median_midi: None,
                });
            }
        }
        stars
    }

    pub fn recompute_weights(scene: &mut LivingScene, actor_id: &str) {
        let coords: Vec<(String, f32, f32)> = scene
            .stars
            .iter()
            .map(|s| (s.star_id.clone(), s.x, s.y))
            .collect();
        let stars_snap = scene.stars.clone();
        if let Some(actor) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            let weights = compute_constellation_weights(actor.timbre_x, actor.timbre_y, &coords);
            actor.star_weights = weights
                .into_iter()
                .filter(|(_, w)| *w >= 0.02)
                .filter_map(|(id, w)| {
                    stars_snap.iter().find(|s| s.star_id == id).map(|s| StarWeightDisplay {
                        star_id: id,
                        name: s.name.clone(),
                        color: s.color.clone(),
                        weight: w,
                    })
                })
                .collect();
        }
    }

    fn make_empty_tiles(num_phrases: usize) -> Vec<TileRealityState> {
        (0..num_phrases)
            .map(|idx| TileRealityState {
                phrase_idx: idx,
                status: TileStatus::PhysicalLive,
                blob_hash: None,
                fingerprint: String::new(),
                backend_used: "live-dsp".into(),
                elapsed_ms: 0,
            })
            .collect()
    }

    /// Ingest any song and atomize it into a live breath-bounded `LivingScene`.
    pub async fn create_scene_from_song(
        &self,
        path: &Path,
        use_worker: bool,
        force_dsp: bool,
    ) -> Result<LivingScene, CoreError> {
        let raw = decode_audio_file(path)?;
        let orig_sr = raw.sample_rate;
        let orig_ch = raw.num_channels();
        let mut cleaned = raw.to_stereo();
        let (sanitized, clipped, dc_before, dc_after) = cleaned.sanitize_and_remove_dc();
        let ingest_buf = resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?;
        let loud = measure_loudness(&ingest_buf)?;
        let tp = measure_true_peak_dbtp(&ingest_buf);
        let ingest_meta = self.orch.blobs.put_buffer(&ingest_buf)?;

        let hygiene = HygieneReport {
            original_sample_rate: orig_sr,
            internal_sample_rate: INTERNAL_SAMPLE_RATE,
            channels: orig_ch,
            duration_seconds: ingest_buf.duration_seconds(),
            peak_dbfs: ingest_buf.peak_dbfs(),
            dc_offset_before: dc_before,
            dc_offset_after: dc_after,
            sanitized_non_finite_count: sanitized,
            clipped_sample_count: clipped,
            integrated_lufs: loud.integrated_lufs,
            true_peak_dbtp: tp,
        };

        // Separate vocal / backing (GPU worker when requested, pure-Rust Wiener DSP otherwise).
        let (raw_vocal, backing) = if use_worker && !force_dsp {
            let in_slab = ShmSlab::from_audio(&ingest_buf, false)?;
            match self
                .orch
                .worker
                .run_separate("scene-sep", in_slab.path(), None, false)
                .await
            {
                Ok(res) => {
                    let v_slab = ShmSlab::open_readonly(Path::new(&res.vocal.path), true)?;
                    let b_slab = ShmSlab::open_readonly(Path::new(&res.backing.path), true)?;
                    (v_slab.read_audio()?, b_slab.read_audio()?)
                }
                Err(_) => {
                    let sep = separate_stems_dsp(&ingest_buf)?;
                    (sep.vocal, sep.backing)
                }
            }
        } else {
            let sep = separate_stems_dsp(&ingest_buf)?;
            (sep.vocal, sep.backing)
        };

        // De-reverb & isolate dry lead + harmony bed.
        let (mut lead_dry, harmony_bed) = if use_worker && !force_dsp {
            let v_slab = ShmSlab::from_audio(&raw_vocal, false)?;
            match self
                .orch
                .worker
                .run_dereverb("scene-dr", v_slab.path(), 0.55, None, false)
                .await
            {
                Ok(res) => {
                    let l_slab = ShmSlab::open_readonly(Path::new(&res.lead_dry.path), true)?;
                    let h_slab = ShmSlab::open_readonly(Path::new(&res.harmony_bed.path), true)?;
                    (l_slab.read_audio()?, h_slab.read_audio()?)
                }
                Err(_) => {
                    let dr = dereverb_and_harmony_dsp(&raw_vocal, 0.55)?;
                    (dr.lead_dry, dr.harmony_bed)
                }
            }
        } else {
            let dr = dereverb_and_harmony_dsp(&raw_vocal, 0.55)?;
            (dr.lead_dry, dr.harmony_bed)
        };

        // Gentle hysteresis gate removes inter-phrase bleed before atomization.
        let gate = VocalHysteresisGate::new(GateParams::default());
        lead_dry = gate.process_buffer(&lead_dry);

        let raw_voc_meta = self.orch.blobs.put_buffer(&raw_vocal)?;
        let backing_meta = self.orch.blobs.put_buffer(&backing)?;
        let lead_meta = self.orch.blobs.put_buffer(&lead_dry)?;
        let hrm_meta = self.orch.blobs.put_buffer(&harmony_bed)?;

        // Pitch extraction (RMVPE on worker when available, YIN-FFT otherwise).
        let (source_f0, confidence) = if use_worker && !force_dsp {
            let l_slab = ShmSlab::from_audio(&lead_dry, false)?;
            match self
                .orch
                .worker
                .run_extract_pitch("scene-f0", l_slab.path(), "rmvpe", F0_HOP_SAMPLES, None)
                .await
            {
                Ok(res) => {
                    let f0_s = ShmSlab::open_readonly(Path::new(&res.f0.path), true)?;
                    let c_s = ShmSlab::open_readonly(Path::new(&res.confidence.path), true)?;
                    (f0_s.read_f0_curve()?, c_s.read_f0_curve()?)
                }
                Err(_) => {
                    let pt = extract_f0_yin_fft(
                        &lead_dry.to_mono_vec(),
                        INTERNAL_SAMPLE_RATE,
                        F0_HOP_SAMPLES,
                        70.0,
                        950.0,
                    );
                    (pt.f0_hz, pt.confidence)
                }
            }
        } else {
            let pt = extract_f0_yin_fft(
                &lead_dry.to_mono_vec(),
                INTERNAL_SAMPLE_RATE,
                F0_HOP_SAMPLES,
                70.0,
                950.0,
            );
            (pt.f0_hz, pt.confidence)
        };

        let scale = detect_musical_scale(&source_f0);
        let phrases = segment_vocal_phrases(
            &lead_dry.to_mono_vec(),
            &source_f0,
            INTERNAL_SAMPLE_RATE,
            F0_HOP_SAMPLES,
        );
        let n_f0 = source_f0.len();

        let stars = self.build_default_stars();
        let initial_star = stars
            .iter()
            .find(|s| s.kind == VoiceStarKind::RvcModel)
            .or_else(|| stars.first());
        let (tx, ty) = initial_star.map(|s| (s.x, s.y)).unwrap_or((0.55, 0.60));

        let lead_actor = SceneActor {
            actor_id: "actor-lead".to_string(),
            name: "Lead Vocal".to_string(),
            color: ACTOR_COLORS[0].to_string(),
            position: StagePosition {
                x: 0.0,
                y: 1.05,
                z: 0.0,
            },
            timbre_x: tx,
            timbre_y: ty,
            star_weights: Vec::new(),
            harmony: HarmonyRole::Lead,
            expression: ExpressionParams::default(),
            gain_db: 0.0,
            muted: false,
            solo: false,
            index_rate: 0.60,
            protect: 0.33,
            formant_shift: 1.0,
            tiles: Self::make_empty_tiles(phrases.len()),
        };

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("song.wav")
            .to_string();
        let title = path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("Untitled Scene")
            .to_string();

        let mut scene = LivingScene {
            scene_id: Uuid::new_v4().to_string(),
            title,
            source_name: file_name,
            source_path: path.to_string_lossy().into_owned(),
            sample_rate: INTERNAL_SAMPLE_RATE,
            duration_seconds: ingest_buf.duration_seconds(),
            f0_hop_samples: F0_HOP_SAMPLES,
            scale,
            venue: AcousticVenueParams::from_preset(VenuePreset::MidnightStudio),
            monitor_mode: SceneMonitorMode::LivingStage,
            master_target_lufs: -12.0,
            true_peak_ceiling_dbtp: -1.0,
            backing_gain_db: 0.0,
            harmony_bed_gain_db: -6.0,
            source_f0_hz: source_f0.clone(),
            target_f0_hz: source_f0,
            f0_confidence: confidence,
            tension_curve: vec![0.0; n_f0],
            breath_curve: vec![0.08; n_f0],
            phrases,
            stars,
            actors: vec![lead_actor],
            gestures: Vec::new(),
            artifacts: SceneArtifacts {
                ingest_blob: Some(ingest_meta.hash),
                raw_vocal_blob: Some(raw_voc_meta.hash),
                backing_blob: Some(backing_meta.hash),
                lead_dry_blob: Some(lead_meta.hash),
                harmony_bed_blob: Some(hrm_meta.hash),
                hygiene: Some(hygiene),
                original_peaks: Some(build_waveform_peaks(&ingest_buf, 1024)),
                backing_peaks: Some(build_waveform_peaks(&backing, 1024)),
                vocal_peaks: Some(build_waveform_peaks(&lead_dry, 1024)),
                master_loudness: None,
                master_true_peak_dbtp: None,
            },
            last_direction: None,
            updated_at: Utc::now().to_rfc3339(),
        };

        Self::recompute_weights(&mut scene, "actor-lead");
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    /// Generate a studio acoustic demo scene complete with a reference vocal star and harmonic twin.
    pub async fn create_demo_scene(
        &self,
        use_worker: bool,
        force_dsp: bool,
    ) -> Result<LivingScene, CoreError> {
        let demo_dir = self.orch.data_dir.join("demo_fixtures");
        let fixtures = generate_studio_demo_fixtures(&demo_dir)?;
        let mut scene = self
            .create_scene_from_song(&fixtures.song_path, use_worker, force_dsp)
            .await?;
        scene.title = "Obsidian Demo Stage".to_string();
        self.orch.db.upsert_living_scene(&scene)?;
        let scene = self.add_reference_star(&scene.scene_id, &fixtures.reference_vocal_path)?;
        // Add a subtle diatonic +3rd Twin on the left side of the stage to showcase living acoustics immediately.
        let mut updated = scene;
        if updated.actors.len() < 2 {
            let tiles = Self::make_empty_tiles(updated.phrases.len());
            updated.actors.push(SceneActor {
                actor_id: "actor-twin-1".to_string(),
                name: "+3rd Twin".to_string(),
                color: ACTOR_COLORS[1].to_string(),
                position: StagePosition {
                    x: -1.45,
                    y: 1.75,
                    z: 0.20,
                },
                timbre_x: 0.72,
                timbre_y: 0.75,
                star_weights: Vec::new(),
                harmony: HarmonyRole::DiatonicThirdUp,
                expression: ExpressionParams {
                    tension: 0.12,
                    breath: 0.34,
                    body: -0.18,
                    warmth: 0.26,
                },
                gain_db: -4.5,
                muted: false,
                solo: false,
                index_rate: 0.55,
                protect: 0.35,
                formant_shift: 1.04,
                tiles,
            });
            Self::recompute_weights(&mut updated, "actor-twin-1");
            self.orch.db.upsert_living_scene(&updated)?;
        }
        Ok(updated)
    }

    pub fn load_scene_or_err(&self, scene_id: &str) -> Result<LivingScene, CoreError> {
        self.orch
            .db
            .get_living_scene(scene_id)?
            .ok_or_else(|| CoreError::ProjectNotFound(format!("living scene {scene_id}")))
    }

    pub fn build_runtime_audio(&self, scene: &LivingScene) -> Result<SceneRuntimeAudio, CoreError> {
        let get_buf = |opt: &Option<String>| -> Result<Option<Arc<AudioBuffer>>, CoreError> {
            match opt.as_deref() {
                Some(h) => Ok(Some(Arc::new(self.orch.blobs.get_buffer(h)?))),
                None => Ok(None),
            }
        };
        let orig = get_buf(&scene.artifacts.ingest_blob)?
            .ok_or_else(|| CoreError::Other("scene missing ingest_blob".into()))?;
        let frames = orig.num_frames();
        let empty = Arc::new(AudioBuffer::zeros(scene.sample_rate, 2, frames)?);
        let lead_dry = get_buf(&scene.artifacts.lead_dry_blob)?.unwrap_or_else(|| Arc::clone(&orig));
        let backing = get_buf(&scene.artifacts.backing_blob)?.unwrap_or_else(|| Arc::clone(&empty));
        let harmony_bed =
            get_buf(&scene.artifacts.harmony_bed_blob)?.unwrap_or_else(|| Arc::clone(&empty));

        let actors = scene
            .actors
            .iter()
            .take(MAX_SCENE_ACTORS)
            .map(|a| {
                let mut tiles = Vec::with_capacity(scene.phrases.len());
                for i in 0..scene.phrases.len() {
                    let loaded = a
                        .tiles
                        .get(i)
                        .and_then(|t| t.blob_hash.as_deref())
                        .and_then(|h| self.orch.blobs.get_buffer(h).ok())
                        .map(Arc::new);
                    tiles.push(loaded);
                }
                ActorRuntimeState {
                    actor_id: a.actor_id.clone(),
                    position: a.position,
                    gain_db: a.gain_db,
                    muted: a.muted,
                    solo: a.solo,
                    harmony: a.harmony,
                    expression: a.expression,
                    phrase_tiles: tiles,
                }
            })
            .collect();

        Ok(SceneRuntimeAudio {
            sample_rate: scene.sample_rate,
            duration_frames: frames,
            f0_hop_samples: scene.f0_hop_samples,
            scale: scene.scale.clone(),
            venue: scene.venue,
            monitor_mode: scene.monitor_mode,
            master_target_lufs: scene.master_target_lufs,
            master_trim_db: 0.0,
            true_peak_ceiling_dbtp: scene.true_peak_ceiling_dbtp,
            backing_gain_db: scene.backing_gain_db,
            harmony_bed_gain_db: scene.harmony_bed_gain_db,
            original: orig,
            lead_dry,
            backing,
            harmony_bed,
            source_f0_hz: Arc::new(scene.source_f0_hz.clone()),
            target_f0_hz: Arc::new(scene.target_f0_hz.clone()),
            phrases: Arc::new(scene.phrases.clone()),
            tension_curve: Arc::new(scene.tension_curve.clone()),
            breath_curve: Arc::new(scene.breath_curve.clone()),
            actors,
        })
    }

    /// Analyze a dry reference vocal and place it as a live Star inside the Voice Constellation.
    pub fn add_reference_star(
        &self,
        scene_id: &str,
        path: &Path,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let raw = decode_audio_file(path)?;
        let mut cleaned = raw.to_stereo();
        cleaned.sanitize_and_remove_dc();
        let resampled = resample_buffer(&cleaned, INTERNAL_SAMPLE_RATE)?;
        let meta = self.orch.blobs.put_buffer(&resampled)?;
        let fp = extract_voice_fingerprint(&resampled);

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Reference Voice")
            .to_string();
        let star_id = format!("ref-{}", &meta.hash[..10]);
        scene.stars.retain(|s| s.star_id != star_id);
        scene.stars.push(VoiceStarNode {
            star_id: star_id.clone(),
            name,
            kind: VoiceStarKind::Reference,
            color: "#f0a34b".to_string(),
            x: fp.brightness_x,
            y: fp.register_y,
            formant_shift: 1.0,
            model_id: None,
            model_path: None,
            index_path: None,
            contentvec_path: None,
            reference_blob: Some(meta.hash),
            cepstral_env: fp.cepstral_env,
            median_midi: fp.median_midi,
        });

        // Pull Lead Orb smoothly toward the newly added reference star.
        if let Some(lead) = scene.actors.first_mut() {
            let id = lead.actor_id.clone();
            lead.timbre_x = fp.brightness_x;
            lead.timbre_y = fp.register_y;
            Self::recompute_weights(&mut scene, &id);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    /// Add a registered neural `ModelRecord` (e.g. RVC v2 48 kHz `.pth`) as a live Star.
    pub fn add_model_star(
        &self,
        scene_id: &str,
        model: &ModelRecord,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let star_id = format!("rvc-{}", model.model_id);
        let cv_path = self
            .orch
            .db
            .list_models()
            .unwrap_or_default()
            .into_iter()
            .find(|m| m.kind == "contentvec" && Path::new(&m.weight_path).is_dir())
            .map(|m| m.weight_path);

        let rvc_count = scene
            .stars
            .iter()
            .filter(|s| s.kind == VoiceStarKind::RvcModel && s.star_id != star_id)
            .count();
        let angle = rvc_count as f32 * 1.15;
        let sx = (0.56 + 0.25 * angle.cos()).clamp(0.14, 0.88);
        let sy = (0.64 + 0.20 * angle.sin()).clamp(0.20, 0.88);

        scene.stars.retain(|s| s.star_id != star_id);
        scene.stars.push(VoiceStarNode {
            star_id,
            name: model.name.clone(),
            kind: VoiceStarKind::RvcModel,
            color: "#46d6c9".to_string(),
            x: sx,
            y: sy,
            formant_shift: 1.0,
            model_id: Some(model.model_id.clone()),
            model_path: Some(model.weight_path.clone()),
            index_path: model.index_path.clone(),
            contentvec_path: cv_path,
            reference_blob: None,
            cepstral_env: vec![0.0; veora_dsp::CEPSTRAL_BINS],
            median_midi: None,
        });

        if let Some(lead) = scene.actors.first_mut() {
            let id = lead.actor_id.clone();
            lead.timbre_x = sx;
            lead.timbre_y = sy;
            Self::recompute_weights(&mut scene, &id);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn move_actor_stage(
        &self,
        scene_id: &str,
        actor_id: &str,
        pos: StagePosition,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            a.position = pos.clamped();
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn move_actor_timbre(
        &self,
        scene_id: &str,
        actor_id: &str,
        timbre_x: f32,
        timbre_y: f32,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            a.timbre_x = timbre_x.clamp(0.02, 0.98);
            a.timbre_y = timbre_y.clamp(0.02, 0.98);
        }
        Self::recompute_weights(&mut scene, actor_id);
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn update_actor_expression(
        &self,
        scene_id: &str,
        actor_id: &str,
        expression: ExpressionParams,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            a.expression = ExpressionParams {
                tension: expression.tension.clamp(-1.0, 1.0),
                breath: expression.breath.clamp(0.0, 1.0),
                body: expression.body.clamp(-1.0, 1.0),
                warmth: expression.warmth.clamp(0.0, 1.0),
            };
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn update_actor_harmony(
        &self,
        scene_id: &str,
        actor_id: &str,
        harmony: HarmonyRole,
        gain_db: Option<f32>,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            a.harmony = harmony;
            if let Some(g) = gain_db {
                a.gain_db = g.clamp(-24.0, 12.0);
            }
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn toggle_actor_mute_solo(
        &self,
        scene_id: &str,
        actor_id: &str,
        muted: Option<bool>,
        solo: Option<bool>,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            if let Some(m) = muted {
                a.muted = m;
            }
            if let Some(s) = solo {
                a.solo = s;
            }
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn summon_actor(
        &self,
        scene_id: &str,
        name: Option<String>,
        harmony: HarmonyRole,
        position: Option<StagePosition>,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if scene.actors.len() >= MAX_SCENE_ACTORS {
            return Err(CoreError::Other(format!(
                "maximum {MAX_SCENE_ACTORS} vocal actors reached on stage"
            )));
        }
        let idx = scene.actors.len();
        let default_pos = match idx % 4 {
            1 => StagePosition { x: -1.6, y: 1.8, z: 0.2 },
            2 => StagePosition { x: 1.6, y: 1.8, z: 0.2 },
            3 => StagePosition { x: -0.9, y: 2.6, z: 0.6 },
            _ => StagePosition { x: 0.9, y: 2.6, z: -0.2 },
        };
        let actor_id = format!("actor-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let color = ACTOR_COLORS[idx % ACTOR_COLORS.len()].to_string();
        let label = name.unwrap_or_else(|| harmony.display_label().to_string());
        let is_whisper = matches!(harmony, HarmonyRole::WhisperDouble);
        let expr = if is_whisper {
            ExpressionParams { tension: -0.5, breath: 0.72, body: -0.1, warmth: 0.2 }
        } else {
            ExpressionParams { tension: 0.1, breath: 0.30, body: -0.1, warmth: 0.24 }
        };
        let (tx, ty) = scene
            .actors
            .first()
            .map(|lead| ((lead.timbre_x + 0.12 * idx as f32).min(0.9), (lead.timbre_y + 0.06).min(0.9)))
            .unwrap_or((0.65, 0.7));

        scene.actors.push(SceneActor {
            actor_id: actor_id.clone(),
            name: label,
            color,
            position: position.unwrap_or(default_pos).clamped(),
            timbre_x: tx,
            timbre_y: ty,
            star_weights: Vec::new(),
            harmony,
            expression: expr,
            gain_db: -4.0,
            muted: false,
            solo: false,
            index_rate: 0.58,
            protect: 0.34,
            formant_shift: 1.0,
            tiles: Self::make_empty_tiles(scene.phrases.len()),
        });
        Self::recompute_weights(&mut scene, &actor_id);
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn remove_actor(&self, scene_id: &str, actor_id: &str) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if scene.actors.len() <= 1 {
            return Err(CoreError::Other("at least one vocalist must remain on stage".into()));
        }
        scene.actors.retain(|a| a.actor_id != actor_id);
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn update_venue(
        &self,
        scene_id: &str,
        venue: AcousticVenueParams,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        scene.venue = venue;
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn set_monitor_mode(
        &self,
        scene_id: &str,
        mode: SceneMonitorMode,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        scene.monitor_mode = mode;
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn update_master_settings(
        &self,
        scene_id: &str,
        backing_gain_db: Option<f32>,
        harmony_bed_gain_db: Option<f32>,
        master_target_lufs: Option<f32>,
        true_peak_ceiling_dbtp: Option<f32>,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(v) = backing_gain_db {
            scene.backing_gain_db = v.clamp(-24.0, 12.0);
        }
        if let Some(v) = harmony_bed_gain_db {
            scene.harmony_bed_gain_db = v.clamp(-36.0, 6.0);
        }
        if let Some(v) = master_target_lufs {
            scene.master_target_lufs = v.clamp(-24.0, -6.0);
        }
        if let Some(v) = true_peak_ceiling_dbtp {
            scene.true_peak_ceiling_dbtp = v.clamp(-6.0, -0.3);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    /// Paint pitch, glottal tension, or breath curves directly onto the living phrase ribbon.
    pub fn sculpt_phrase_ribbon(
        &self,
        scene_id: &str,
        layer: &str,
        points: &[(usize, f32)],
    ) -> Result<(LivingScene, Vec<usize>), CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let mut touched_frames = Vec::with_capacity(points.len());
        for &(idx, val) in points {
            match layer {
                "pitch" if idx < scene.target_f0_hz.len() => {
                    scene.target_f0_hz[idx] = if val <= 0.0 { 0.0 } else { val.clamp(55.0, 1200.0) };
                    touched_frames.push(idx);
                }
                "tension" if idx < scene.tension_curve.len() => {
                    scene.tension_curve[idx] = val.clamp(-1.0, 1.0);
                    touched_frames.push(idx);
                }
                "breath" if idx < scene.breath_curve.len() => {
                    scene.breath_curve[idx] = val.clamp(0.0, 1.0);
                    touched_frames.push(idx);
                }
                _ => {}
            }
        }
        let mut affected_phrases: Vec<usize> = scene
            .phrases
            .iter()
            .filter(|p| touched_frames.iter().any(|&f| f >= p.f0_start_idx && f < p.f0_end_idx))
            .map(|p| p.id)
            .collect();
        affected_phrases.sort_unstable();
        affected_phrases.dedup();
        self.orch.db.upsert_living_scene(&scene)?;
        Ok((scene, affected_phrases))
    }

    pub fn apply_semantic_direction(
        &self,
        scene_id: &str,
        prompt: &str,
    ) -> Result<DirectionOutcome, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let outcome = apply_direction(&mut scene, prompt);
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(outcome)
    }

    pub fn record_gesture_keyframes(
        &self,
        scene_id: &str,
        keyframes: Vec<GestureKeyframe>,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        scene.gestures.extend(keyframes);
        scene
            .gestures
            .sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        if scene.gestures.len() > 4000 {
            let drain = scene.gestures.len() - 4000;
            scene.gestures.drain(0..drain);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn clear_gesture_automation(&self, scene_id: &str) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        scene.gestures.clear();
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    fn tile_fingerprint(
        lead_hash: &str,
        actor: &SceneActor,
        target_f0_slice: &[f32],
        tension_slice: &[f32],
        breath_slice: &[f32],
        force_dsp: bool,
    ) -> String {
        let mut h = Sha256::new();
        h.update(b"veora-tile-v2\x1f");
        h.update(lead_hash.as_bytes());
        h.update(format!(
            "\x1f{:.3}:{:.3}:{:.3}:{:.3}:{:.3}:{:?}:{}\x1f",
            actor.timbre_x,
            actor.timbre_y,
            actor.expression.tension,
            actor.expression.breath,
            actor.expression.body,
            actor.harmony,
            if force_dsp { "dsp" } else { "nn" }
        ).as_bytes());
        for w in &actor.star_weights {
            h.update(format!("{}:{:.3};", w.star_id, w.weight).as_bytes());
        }
        for &v in target_f0_slice {
            h.update(v.to_le_bytes());
        }
        for &v in tension_slice {
            h.update(((v * 100.0).round() as i16).to_le_bytes());
        }
        for &v in breath_slice {
            h.update(((v * 100.0).round() as i16).to_le_bytes());
        }
        format!("{:x}", h.finalize())
    }

    /// Playhead-prioritized, preemptible streaming phrase tile crystallizer.
    ///
    /// Synthesizes tiles starting from `priority_phrase` → playhead phrase → lookahead → wrap-around,
    /// calling `on_tile_ready` immediately after each tile finishes so `LivingSceneAudioEngine`
    /// hot-swaps neural reality mid-playback without pausing.
    pub async fn crystallize_scene_streaming<F>(
        &self,
        scene_id: &str,
        playhead_sec: f64,
        priority_phrase: Option<usize>,
        use_worker: bool,
        force_dsp: bool,
        on_tile_ready: F,
    ) -> Result<LivingScene, CoreError>
    where
        F: Fn(&str, usize, Arc<AudioBuffer>) + Send + Sync,
    {
        let my_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let scene_snap = self.load_scene_or_err(scene_id)?;
        let Some(lead_hash) = scene_snap.artifacts.lead_dry_blob.clone() else {
            return Err(CoreError::Other("scene missing lead_dry_blob".into()));
        };
        let lead_buf = self.orch.blobs.get_buffer(&lead_hash)?;
        let num_phrases = scene_snap.phrases.len();
        if num_phrases == 0 {
            return Ok(scene_snap);
        }

        // Compute playhead-prioritized phrase order.
        let playhead_idx = scene_snap
            .phrases
            .iter()
            .position(|p| playhead_sec >= p.start_sec && playhead_sec < p.end_sec)
            .unwrap_or(0);
        let start_idx = priority_phrase.unwrap_or(playhead_idx).min(num_phrases - 1);
        let mut order = Vec::with_capacity(num_phrases);
        for offset in 0..num_phrases {
            order.push((start_idx + offset) % num_phrases);
        }

        let total_tiles = scene_snap.actors.len() * num_phrases;

        for p_idx in order {
            if self.generation.load(Ordering::Acquire) != my_gen {
                break;
            }
            let phrase = scene_snap.phrases[p_idx].clone();
            let s_frame = phrase.start_frame.min(lead_buf.num_frames());
            let e_frame = phrase.end_frame.min(lead_buf.num_frames());
            if e_frame <= s_frame {
                continue;
            }

            let phrase_audio = AudioBuffer::from_planar(
                lead_buf.sample_rate,
                lead_buf
                    .channels
                    .iter()
                    .map(|ch| ch[s_frame..e_frame].to_vec())
                    .collect(),
            )?;

            let f0_s = phrase.f0_start_idx.min(scene_snap.source_f0_hz.len());
            let f0_e = phrase
                .f0_end_idx
                .min(scene_snap.source_f0_hz.len())
                .max(f0_s);
            let src_f0_slice = &scene_snap.source_f0_hz[f0_s..f0_e];
            let base_tgt_slice = &scene_snap.target_f0_hz[f0_s..f0_e.min(scene_snap.target_f0_hz.len())];
            let ten_slice = &scene_snap.tension_curve[f0_s..f0_e.min(scene_snap.tension_curve.len())];
            let br_slice = &scene_snap.breath_curve[f0_s..f0_e.min(scene_snap.breath_curve.len())];

            for actor in &scene_snap.actors {
                if self.generation.load(Ordering::Acquire) != my_gen {
                    break;
                }
                let actor_tgt_f0: Vec<f32> = base_tgt_slice
                    .iter()
                    .map(|&hz| {
                        if hz > 45.0 {
                            (hz * actor.harmony.compute_ratio(hz, &scene_snap.scale)).clamp(50.0, 1200.0)
                        } else {
                            0.0
                        }
                    })
                    .collect();

                let fp = Self::tile_fingerprint(
                    &lead_hash,
                    actor,
                    &actor_tgt_f0,
                    ten_slice,
                    br_slice,
                    force_dsp,
                );

                // Cache hit check.
                let existing = actor.tiles.get(p_idx);
                if let Some(t) = existing {
                    if t.fingerprint == fp && t.status == TileStatus::NeuralCrystallized {
                        if let Some(ref bh) = t.blob_hash {
                            if let Ok(cached_buf) = self.orch.blobs.get_buffer(bh) {
                                on_tile_ready(&actor.actor_id, p_idx, Arc::new(cached_buf));
                                continue;
                            }
                        }
                    }
                }

                // Mark tile Crystallizing.
                let count_now = self
                    .load_scene_or_err(scene_id)?
                    .actors
                    .iter()
                    .flat_map(|a| a.tiles.iter())
                    .filter(|t| t.status == TileStatus::NeuralCrystallized)
                    .count();
                self.emit_tile(TileUpdateEvent {
                    scene_id: scene_id.to_string(),
                    actor_id: actor.actor_id.clone(),
                    phrase_idx: p_idx,
                    status: TileStatus::Crystallizing,
                    blob_hash: None,
                    backend_used: "crystallizing".into(),
                    elapsed_ms: 0,
                    crystallized_count: count_now,
                    total_tiles,
                });

                let t0 = Instant::now();
                let (tile_buf, backend_label) = self
                    .synthesize_single_tile(
                        &scene_snap,
                        actor,
                        &phrase_audio,
                        src_f0_slice,
                        &actor_tgt_f0,
                        ten_slice,
                        br_slice,
                        use_worker,
                        force_dsp,
                    )
                    .await?;
                let elapsed = t0.elapsed().as_millis() as u64;

                let meta = self.orch.blobs.put_buffer(&tile_buf)?;
                on_tile_ready(&actor.actor_id, p_idx, Arc::new(tile_buf));

                // Persist tile update cleanly.
                let mut live = self.load_scene_or_err(scene_id)?;
                if let Some(la) = live.actors.iter_mut().find(|a| a.actor_id == actor.actor_id) {
                    if la.tiles.len() <= p_idx {
                        la.tiles.resize_with(p_idx + 1, TileRealityState::default);
                    }
                    la.tiles[p_idx] = TileRealityState {
                        phrase_idx: p_idx,
                        status: TileStatus::NeuralCrystallized,
                        blob_hash: Some(meta.hash.clone()),
                        fingerprint: fp,
                        backend_used: backend_label.clone(),
                        elapsed_ms: elapsed,
                    };
                }
                let done_count = live
                    .actors
                    .iter()
                    .flat_map(|a| a.tiles.iter())
                    .filter(|t| t.status == TileStatus::NeuralCrystallized)
                    .count();
                self.orch.db.upsert_living_scene(&live)?;

                self.emit_tile(TileUpdateEvent {
                    scene_id: scene_id.to_string(),
                    actor_id: actor.actor_id.clone(),
                    phrase_idx: p_idx,
                    status: TileStatus::NeuralCrystallized,
                    blob_hash: Some(meta.hash),
                    backend_used: backend_label,
                    elapsed_ms: elapsed,
                    crystallized_count: done_count,
                    total_tiles,
                });
            }
        }

        self.load_scene_or_err(scene_id)
    }

    #[allow(clippy::too_many_arguments)]
    async fn synthesize_single_tile(
        &self,
        scene: &LivingScene,
        actor: &SceneActor,
        phrase_audio: &AudioBuffer,
        src_f0: &[f32],
        tgt_f0: &[f32],
        tension_slice: &[f32],
        breath_slice: &[f32],
        use_worker: bool,
        force_dsp: bool,
    ) -> Result<(AudioBuffer, String), CoreError> {
        let mut star_specs = Vec::new();
        for sw in &actor.star_weights {
            if let Some(node) = scene.stars.iter().find(|s| s.star_id == sw.star_id) {
                let kind_str = match node.kind {
                    VoiceStarKind::Archetype => "archetype",
                    VoiceStarKind::Reference => "reference",
                    VoiceStarKind::RvcModel => "rvc_model",
                };
                star_specs.push(VoiceStarBlendSpec {
                    id: node.star_id.clone(),
                    kind: kind_str.to_string(),
                    weight: sw.weight,
                    formant_shift: node.formant_shift,
                    model_path: node.model_path.clone(),
                    index_path: node.index_path.clone(),
                    contentvec_path: node.contentvec_path.clone(),
                    cepstral_env: node.cepstral_env.clone(),
                });
            }
        }

        if use_worker && !force_dsp {
            let v_slab = ShmSlab::from_audio(phrase_audio, false)?;
            let sf0_slab = ShmSlab::from_f0_curve(src_f0, scene.sample_rate)?;
            let tf0_slab = ShmSlab::from_f0_curve(tgt_f0, scene.sample_rate)?;
            let req = PhraseTileRequest {
                job_id: format!("tile-{}", Uuid::new_v4().simple()),
                vocal_shm_path: v_slab.path().to_string_lossy().into_owned(),
                source_f0_shm_path: sf0_slab.path().to_string_lossy().into_owned(),
                target_f0_shm_path: tf0_slab.path().to_string_lossy().into_owned(),
                hop_samples: scene.f0_hop_samples,
                stars: star_specs.clone(),
                expression: serde_json::json!({
                    "tension": actor.expression.tension,
                    "breath": actor.expression.breath,
                    "body": actor.expression.body,
                    "warmth": actor.expression.warmth,
                }),
                index_rate: actor.index_rate,
                protect: actor.protect,
                formant_shift: actor.formant_shift,
                force_dsp: false,
                keep_warm: true,
            };
            if let Ok(res) = self.orch.worker.synthesize_phrase_tile(&req).await {
                if let Ok(out_slab) = ShmSlab::open_readonly(Path::new(&res.tile_audio.path), true)
                {
                    if let Ok(buf) = out_slab.read_audio() {
                        return Ok((buf, res.backend));
                    }
                }
            }
        }

        // Deterministic pure-Rust constellation fallback (also used for `--dsp-only` / tests).
        let env_refs: Vec<(&[f32], f32)> = actor
            .star_weights
            .iter()
            .filter_map(|sw| {
                scene
                    .stars
                    .iter()
                    .find(|s| s.star_id == sw.star_id)
                    .map(|n| (n.cepstral_env.as_slice(), sw.weight))
            })
            .collect();
        let avg_formant = if actor.star_weights.is_empty() {
            1.0
        } else {
            let mut sum = 0.0_f32;
            let mut w_sum = 0.0_f32;
            for sw in &actor.star_weights {
                if let Some(n) = scene.stars.iter().find(|s| s.star_id == sw.star_id) {
                    sum += n.formant_shift * sw.weight;
                    w_sum += sw.weight;
                }
            }
            if w_sum > 1.0e-5 { sum / w_sum } else { 1.0 }
        };
        let buf = morph_vocal_constellation(
            phrase_audio,
            &env_refs,
            src_f0,
            tgt_f0,
            Some(tension_slice),
            Some(breath_slice),
            None,
            &MorphParams {
                semitones: 0.0,
                protect: actor.protect,
                formant_shift: (actor.formant_shift * avg_formant).clamp(0.75, 1.35),
                timbre_blend: 0.80,
                f0_hop_samples: scene.f0_hop_samples,
            },
        )?;
        Ok((buf, "rust-constellation-dsp".to_string()))
    }

    /// Export the Living Scene master (and optional per-actor spatial stems) losslessly.
    pub fn export_scene_master(
        &self,
        scene_id: &str,
        req: &ExportRequest,
    ) -> Result<ExportResult, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let runtime = self.build_runtime_audio(&scene)?;
        let (master, _trim, actor_stems) = render_scene_offline(&runtime, req.export_stems)?;

        let out_path = Path::new(&req.output_path);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        match req.format {
            ExportBitDepth::Wav24 => {
                export_wav(&master, out_path, WavBitDepth::Int24, req.target_sample_rate)?;
            }
            ExportBitDepth::Wav32f => {
                export_wav(&master, out_path, WavBitDepth::Float32, req.target_sample_rate)?;
            }
            ExportBitDepth::Flac24 => {
                export_flac_24bit(&master, out_path, req.target_sample_rate)?;
            }
        }

        let mut stem_paths = Vec::new();
        if req.export_stems {
            let stems_dir = out_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("spatial_stems");
            std::fs::create_dir_all(&stems_dir)?;
            let bak_p = stems_dir.join("backing_world.wav");
            export_wav(&runtime.backing, &bak_p, WavBitDepth::Int24, req.target_sample_rate)?;
            stem_paths.push(bak_p.to_string_lossy().into_owned());
            for (aid, abuf) in actor_stems {
                let sp = stems_dir.join(format!("{aid}_spatial.wav"));
                export_wav(&abuf, &sp, WavBitDepth::Int24, req.target_sample_rate)?;
                stem_paths.push(sp.to_string_lossy().into_owned());
            }
        }

        let loud = measure_loudness(&master)?;
        let tp = measure_true_peak_dbtp(&master);
        let size = std::fs::metadata(out_path)?.len();

        scene.artifacts.master_loudness = Some(loud.clone());
        scene.artifacts.master_true_peak_dbtp = Some(tp);
        self.orch.db.upsert_living_scene(&scene)?;

        Ok(ExportResult {
            master_path: out_path.to_string_lossy().into_owned(),
            stem_paths,
            sample_rate: req.target_sample_rate,
            format: req.format,
            integrated_lufs: loud.integrated_lufs,
            true_peak_dbtp: tp,
            file_size_bytes: size,
        })
    }
}
