//! Pure-Native Living Scene Director:
//! - Breath-bounded atomization & key detection (`veora-dsp`)
//! - On-device instant `.vvoice` Neural Voice DNA forging (`veora-nn`)
//! - Playhead-first **multi-core parallel HNM neural crystallization** (`std::thread::scope`)
//! - **Create From Void** zero-input musical creation
//! - Autonomous Orbital Choreography & `.veora.json` portable scene capsules

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use chrono::Utc;
use sha2::{Digest, Sha256};
use tokio::sync::broadcast;
use uuid::Uuid;
use veora_dsp::{
    compute_constellation_weights, decode_audio_file, dereverb_and_harmony_dsp,
    detect_musical_scale, export_flac_24bit, export_wav, extract_f0_yin_fft, measure_loudness,
    measure_true_peak_dbtp, render_scene_offline, resample_buffer, segment_vocal_phrases,
    separate_stems_dsp, AcousticVenueParams, ActorRuntimeState, AudioBuffer, ChoreographyMode,
    ExportBitDepth, ExpressionParams, GateParams, GesturePointRuntime, HarmonyRole, HygieneReport,
    SceneMonitorMode, SceneRuntimeAudio, StagePosition, VenuePreset, VocalHysteresisGate,
    WavBitDepth, F0_HOP_SAMPLES, INTERNAL_SAMPLE_RATE, MAX_SCENE_ACTORS,
};
use veora_nn::{
    builtin_neural_archetypes, distill_voice_capsule, synthesize_from_void_phrase,
    synthesize_hnm_phrase, DistillationReport, HnmSynthParams, VoiceDnaCapsule,
};

use crate::conductor::apply_direction;
use crate::dag::PipelineOrchestrator;
use crate::fixtures::generate_studio_demo_fixtures;
use crate::scene::{
    DirectionOutcome, GestureKeyframe, LivingScene, SceneActor, SceneArtifacts, StarWeightDisplay,
    TileRealityState, TileStatus, TileUpdateEvent, VoiceStarKind, VoiceStarNode,
};
use crate::types::{ExportRequest, ExportResult};
use crate::waveform::build_waveform_peaks;
use crate::CoreError;

const ACTOR_COLORS: [&str; 8] = [
    "#46d6c9", "#9b7bf7", "#f0a34b", "#e8647c", "#70a5fa", "#5fd496", "#f48fb1", "#ffd166",
];

pub struct SceneDirector {
    pub orch: Arc<PipelineOrchestrator>,
    capsule_cache: RwLock<HashMap<String, Arc<VoiceDnaCapsule>>>,
    tile_tx: broadcast::Sender<TileUpdateEvent>,
    generation: Arc<AtomicU64>,
}

impl SceneDirector {
    pub fn new(orch: Arc<PipelineOrchestrator>) -> Self {
        let (tile_tx, _) = broadcast::channel(512);
        let mut cache = HashMap::new();
        for cap in builtin_neural_archetypes() {
            cache.insert(cap.meta.star_id.clone(), Arc::new(cap));
        }
        Self {
            orch,
            capsule_cache: RwLock::new(cache),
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

    fn star_node_from_capsule(
        cap: &VoiceDnaCapsule,
        kind: VoiceStarKind,
        capsule_path: Option<String>,
        capsule_bytes: usize,
        reference_blob: Option<String>,
    ) -> VoiceStarNode {
        VoiceStarNode {
            star_id: cap.meta.star_id.clone(),
            name: cap.meta.name.clone(),
            kind,
            color: cap.meta.color.clone(),
            x: cap.meta.brightness_x,
            y: cap.meta.register_y,
            formant_shift: cap.meta.formant_scale,
            capsule_path,
            capsule_bytes,
            training_loss: Some(cap.meta.training_loss_final),
            natural_vibrato_hz: cap.meta.natural_vibrato_hz,
            mean_hnr: cap.meta.mean_hnr,
            reference_blob,
            cepstral_env: cap.meta.cepstral_env.clone(),
            median_midi: cap.meta.median_midi,
        }
    }

    fn default_stars(&self) -> Vec<VoiceStarNode> {
        let mut stars: Vec<VoiceStarNode> = builtin_neural_archetypes()
            .into_iter()
            .map(|cap| {
                let bytes = cap.encode_vvoice().map(|b| b.len()).unwrap_or(0);
                let id = cap.meta.star_id.clone();
                self.capsule_cache
                    .write()
                    .unwrap()
                    .entry(id)
                    .or_insert_with(|| Arc::new(cap.clone()));
                Self::star_node_from_capsule(&cap, VoiceStarKind::Archetype, None, bytes, None)
            })
            .collect();

        // Also surface any previously imported `.vvoice` capsules saved in the native vault.
        if let Ok(models) = self.orch.db.list_models() {
            for m in models.into_iter().filter(|m| m.kind == "vvoice" && m.valid) {
                let p = Path::new(&m.weight_path);
                if let Ok(cap) = VoiceDnaCapsule::load_from_file(p) {
                    let bytes = p.metadata().map(|md| md.len() as usize).unwrap_or(0);
                    let id = cap.meta.star_id.clone();
                    if !stars.iter().any(|s| s.star_id == id) {
                        self.capsule_cache
                            .write()
                            .unwrap()
                            .insert(id, Arc::new(cap.clone()));
                        stars.push(Self::star_node_from_capsule(
                            &cap,
                            VoiceStarKind::ImportedCapsule,
                            Some(m.weight_path),
                            bytes,
                            None,
                        ));
                    }
                }
            }
        }
        stars
    }

    fn get_capsule(&self, node: &VoiceStarNode) -> Option<Arc<VoiceDnaCapsule>> {
        if let Some(c) = self.capsule_cache.read().unwrap().get(&node.star_id) {
            return Some(Arc::clone(c));
        }
        if let Some(ref p) = node.capsule_path {
            if let Ok(cap) = VoiceDnaCapsule::load_from_file(Path::new(p)) {
                let arc = Arc::new(cap);
                self.capsule_cache
                    .write()
                    .unwrap()
                    .insert(node.star_id.clone(), Arc::clone(&arc));
                return Some(arc);
            }
        }
        None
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

    /// Ingest any song and atomize it into a pure-native `LivingScene`.
    pub fn create_scene_from_song(&self, path: &Path) -> Result<LivingScene, CoreError> {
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

        let sep = separate_stems_dsp(&ingest_buf)?;
        let dr = dereverb_and_harmony_dsp(&sep.vocal, 0.55)?;
        let lead_dry = VocalHysteresisGate::new(GateParams::default()).process_buffer(&dr.lead_dry);

        let raw_voc_meta = self.orch.blobs.put_buffer(&sep.vocal)?;
        let backing_meta = self.orch.blobs.put_buffer(&sep.backing)?;
        let lead_meta = self.orch.blobs.put_buffer(&lead_dry)?;
        let hrm_meta = self.orch.blobs.put_buffer(&dr.harmony_bed)?;

        let track = extract_f0_yin_fft(
            &lead_dry.to_mono_vec(),
            INTERNAL_SAMPLE_RATE,
            F0_HOP_SAMPLES,
            70.0,
            950.0,
        );
        let source_f0 = track.f0_hz;
        let confidence = track.confidence;
        let scale = detect_musical_scale(&source_f0);
        let phrases = segment_vocal_phrases(
            &lead_dry.to_mono_vec(),
            &source_f0,
            INTERNAL_SAMPLE_RATE,
            F0_HOP_SAMPLES,
        );
        let n_f0 = source_f0.len();

        let stars = self.default_stars();
        let (tx, ty) = stars.first().map(|s| (s.x, s.y)).unwrap_or((0.55, 0.60));

        let lead_actor = SceneActor {
            actor_id: "actor-lead".to_string(),
            name: "Lead Vocal".to_string(),
            color: ACTOR_COLORS[0].to_string(),
            position: StagePosition { x: 0.0, y: 1.05, z: 0.0 },
            choreography: ChoreographyMode::Static,
            timbre_x: tx,
            timbre_y: ty,
            star_weights: Vec::new(),
            harmony: HarmonyRole::Lead,
            expression: ExpressionParams::default(),
            gain_db: 0.0,
            muted: false,
            solo: false,
            vibrato_depth: 0.18,
            protect: 0.35,
            formant_shift: 1.0,
            tiles: Self::make_empty_tiles(phrases.len()),
        };

        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("song.wav").to_string();
        let title = path.file_stem().and_then(|n| n.to_str()).unwrap_or("Untitled Scene").to_string();

        let mut scene = LivingScene {
            scene_id: Uuid::new_v4().to_string(),
            title,
            source_name: file_name,
            source_path: path.to_string_lossy().into_owned(),
            is_void_scene: false,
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
            breath_curve: vec![0.10; n_f0],
            vowel_curve: vec![0.15; n_f0],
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
                backing_peaks: Some(build_waveform_peaks(&sep.backing, 1024)),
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

    /// Generate the Obsidian Demo Stage and natively distill a real `.vvoice` capsule from its reference vocal!
    pub fn create_demo_scene(&self) -> Result<LivingScene, CoreError> {
        let demo_dir = self.orch.data_dir.join("demo_fixtures");
        let fixtures = generate_studio_demo_fixtures(&demo_dir)?;
        let mut scene = self.create_scene_from_song(&fixtures.song_path)?;
        scene.title = "Obsidian Demo Stage".to_string();
        self.orch.db.upsert_living_scene(&scene)?;

        let (mut updated, _report) =
            self.forge_voice_star(&scene.scene_id, &fixtures.reference_vocal_path, "Demo Reference DNA", false)?;
        if updated.actors.len() < 2 {
            updated.actors.push(SceneActor {
                actor_id: "actor-twin-1".to_string(),
                name: "+3rd Twin".to_string(),
                color: ACTOR_COLORS[1].to_string(),
                position: StagePosition { x: -1.45, y: 1.75, z: 0.20 },
                choreography: ChoreographyMode::BreathingSway,
                timbre_x: 0.72,
                timbre_y: 0.75,
                star_weights: Vec::new(),
                harmony: HarmonyRole::DiatonicThirdUp,
                expression: ExpressionParams { tension: 0.14, breath: 0.34, body: -0.18, warmth: 0.26 },
                gain_db: -4.5,
                muted: false,
                solo: false,
                vibrato_depth: 0.22,
                protect: 0.35,
                formant_shift: 1.04,
                tiles: Self::make_empty_tiles(updated.phrases.len()),
            });
            Self::recompute_weights(&mut updated, "actor-twin-1");
            self.orch.db.upsert_living_scene(&updated)?;
        }
        Ok(updated)
    }

    /// **Create From Void**: materialize a brand-new living acoustic world with zero input song!
    /// Ships with an expressive harmonic pad world, starter vocal melody ribbon, vowel curve,
    /// and 4 pre-trained neural archetype Stars ready to sculpt & sing live.
    pub fn create_void_scene(&self, duration_sec: f64) -> Result<LivingScene, CoreError> {
        let dur = duration_sec.clamp(4.0, 32.0);
        let sr = INTERNAL_SAMPLE_RATE;
        let frames = (dur * sr as f64).round() as usize;
        let n_f0 = frames.div_ceil(F0_HOP_SAMPLES);

        // Build lush wide stereo ambient harmonic bed (Am - F - C - G).
        let chords: [[f32; 3]; 4] = [
            [110.00, 130.81, 164.81],
            [87.31, 130.81, 174.61],
            [130.81, 164.81, 196.00],
            [98.00, 146.99, 196.00],
        ];
        let mut bl = vec![0.0_f32; frames];
        let mut br = vec![0.0_f32; frames];
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let bar = ((t / (dur as f32 / 4.0)).floor() as usize).min(3);
            let ch = chords[bar];
            let lfo_l = 0.6 + 0.4 * (2.0 * PI * 0.25 * t).sin();
            let lfo_r = 0.6 + 0.4 * (2.0 * PI * 0.25 * t + 1.4).sin();
            bl[i] = 0.08 * (2.0 * PI * ch[0] * t).sin()
                + 0.06 * lfo_l * (2.0 * PI * ch[1] * t).sin()
                + 0.04 * (2.0 * PI * ch[2] * 2.0 * t).sin();
            br[i] = 0.08 * (2.0 * PI * ch[0] * 1.002 * t).sin()
                + 0.06 * lfo_r * (2.0 * PI * ch[2] * t).sin()
                + 0.04 * (2.0 * PI * ch[1] * 2.0 * t).sin();
        }
        let backing = AudioBuffer::from_planar(sr, vec![bl, br])?;
        let empty = AudioBuffer::zeros(sr, 2, frames)?;

        // Expressive starter melody ribbon (A Minor).
        let melody = [
            (0.05, 0.22, 329.63), // E4
            (0.24, 0.42, 392.00), // G4
            (0.45, 0.68, 440.00), // A4
            (0.71, 0.94, 329.63), // E4
        ];
        let mut target_f0 = vec![0.0_f32; n_f0];
        let mut vowel_curve = vec![0.15_f32; n_f0];
        let mut tension_curve = vec![0.0_f32; n_f0];
        let mut breath_curve = vec![0.22_f32; n_f0];
        for i in 0..n_f0 {
            let p = i as f32 / n_f0.max(1) as f32;
            for &(s, e, hz) in &melody {
                if p >= s && p <= e {
                    target_f0[i] = hz;
                    vowel_curve[i] = ((p - s) / (e - s)).clamp(0.0, 1.0) * 0.65;
                    tension_curve[i] = if p > 0.42 && p < 0.68 { 0.45 } else { 0.05 };
                }
            }
            if p > 0.42 && p < 0.68 {
                breath_curve[i] = 0.34;
            }
        }

        let scale = detect_musical_scale(&target_f0);
        let phrases = segment_vocal_phrases(&vec![0.1_f32; frames], &target_f0, sr, F0_HOP_SAMPLES);
        let backing_meta = self.orch.blobs.put_buffer(&backing)?;
        let empty_meta = self.orch.blobs.put_buffer(&empty)?;
        let stars = self.default_stars();
        let (tx, ty) = stars.first().map(|s| (s.x, s.y)).unwrap_or((0.78, 0.82));

        let lead = SceneActor {
            actor_id: "actor-void-lead".to_string(),
            name: "Void Voice".to_string(),
            color: ACTOR_COLORS[0].to_string(),
            position: StagePosition { x: 0.0, y: 1.05, z: 0.1 },
            choreography: ChoreographyMode::BreathingSway,
            timbre_x: tx,
            timbre_y: ty,
            star_weights: Vec::new(),
            harmony: HarmonyRole::Lead,
            expression: ExpressionParams { tension: 0.18, breath: 0.28, body: -0.1, warmth: 0.28 },
            gain_db: 1.0,
            muted: false,
            solo: false,
            vibrato_depth: 0.32,
            protect: 0.35,
            formant_shift: 1.0,
            tiles: Self::make_empty_tiles(phrases.len()),
        };

        let mut scene = LivingScene {
            scene_id: Uuid::new_v4().to_string(),
            title: "Void Sanctuary".to_string(),
            source_name: "void_canvas".to_string(),
            source_path: "void://native".to_string(),
            is_void_scene: true,
            sample_rate: sr,
            duration_seconds: dur,
            f0_hop_samples: F0_HOP_SAMPLES,
            scale,
            venue: AcousticVenueParams::from_preset(VenuePreset::GlassCathedral),
            monitor_mode: SceneMonitorMode::LivingStage,
            master_target_lufs: -12.0,
            true_peak_ceiling_dbtp: -1.0,
            backing_gain_db: -2.0,
            harmony_bed_gain_db: -6.0,
            source_f0_hz: target_f0.clone(),
            target_f0_hz: target_f0,
            f0_confidence: vec![1.0; n_f0],
            tension_curve,
            breath_curve,
            vowel_curve,
            phrases,
            stars,
            actors: vec![lead],
            gestures: Vec::new(),
            artifacts: SceneArtifacts {
                ingest_blob: Some(backing_meta.hash.clone()),
                raw_vocal_blob: Some(empty_meta.hash.clone()),
                backing_blob: Some(backing_meta.hash),
                lead_dry_blob: Some(empty_meta.hash.clone()),
                harmony_bed_blob: Some(empty_meta.hash),
                hygiene: None,
                original_peaks: Some(build_waveform_peaks(&backing, 1024)),
                backing_peaks: Some(build_waveform_peaks(&backing, 1024)),
                vocal_peaks: Some(build_waveform_peaks(&empty, 1024)),
                master_loudness: None,
                master_true_peak_dbtp: None,
            },
            last_direction: Some("凭空造声 · 玻璃教堂".to_string()),
            updated_at: Utc::now().to_rfc3339(),
        };
        Self::recompute_weights(&mut scene, "actor-void-lead");
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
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

        let actors: Vec<ActorRuntimeState> = scene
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
                    choreography: a.choreography,
                    gain_db: a.gain_db,
                    muted: a.muted,
                    solo: a.solo,
                    harmony: a.harmony,
                    expression: a.expression,
                    phrase_tiles: tiles,
                }
            })
            .collect();

        // Hydrate recorded GestureKeyframes into zero-string runtime structs for audio-thread playback.
        let mut gestures: Vec<GesturePointRuntime> = scene
            .gestures
            .iter()
            .filter_map(|g| {
                scene
                    .actors
                    .iter()
                    .position(|a| a.actor_id == g.actor_id)
                    .map(|actor_idx| GesturePointRuntime {
                        time_sec: g.time_sec,
                        actor_idx,
                        x: g.x,
                        y: g.y,
                        z: g.z,
                        tension: g.tension,
                        breath: g.breath,
                        body: g.body,
                    })
            })
            .collect();
        gestures.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));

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
            gestures: Arc::new(gestures),
            actors,
        })
    }

    /// **On-Device Voice DNA Forging**: drop any audio clip → trains a real ~62 KB `.vvoice`
    /// neural capsule in `< 1 s` on CPU, persists it in `data_dir/voices/`, and lights up a Star.
    pub fn forge_voice_star(
        &self,
        scene_id: &str,
        audio_path: &Path,
        name: &str,
        auto_separate: bool,
    ) -> Result<(LivingScene, DistillationReport), CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let raw = decode_audio_file(audio_path)?;
        let (capsule, report) = distill_voice_capsule(&raw, name, auto_separate)?;
        let capsule_path = self
            .orch
            .models
            .models_dir()
            .join(format!("{}.vvoice", capsule.meta.star_id));
        let bytes = capsule.save_to_file(&capsule_path)?;
        let ref_meta = self.orch.blobs.put_buffer(&raw.to_stereo())?;

        let cap_arc = Arc::new(capsule.clone());
        self.capsule_cache
            .write()
            .unwrap()
            .insert(capsule.meta.star_id.clone(), cap_arc);

        let node = Self::star_node_from_capsule(
            &capsule,
            VoiceStarKind::DistilledNeural,
            Some(capsule_path.to_string_lossy().into_owned()),
            bytes,
            Some(ref_meta.hash),
        );
        scene.stars.retain(|s| s.star_id != node.star_id);
        scene.stars.push(node.clone());

        if let Some(lead) = scene.actors.first_mut() {
            let lid = lead.actor_id.clone();
            lead.timbre_x = node.x;
            lead.timbre_y = node.y;
            Self::recompute_weights(&mut scene, &lid);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok((scene, report))
    }

    /// Import an existing portable `.vvoice` Neural Voice DNA Capsule as a live Star.
    pub fn import_vvoice_star(
        &self,
        scene_id: &str,
        vvoice_path: &Path,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        let rec = self.orch.models.import_native_model(
            &self.orch.db,
            vvoice_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("VoiceDNA")
                .to_string(),
            vvoice_path,
        )?;
        let capsule = VoiceDnaCapsule::load_from_file(Path::new(&rec.weight_path))?;
        let bytes = std::fs::metadata(&rec.weight_path)?.len() as usize;
        self.capsule_cache
            .write()
            .unwrap()
            .insert(capsule.meta.star_id.clone(), Arc::new(capsule.clone()));

        let existing_ref_blob = scene
            .stars
            .iter()
            .find(|s| s.star_id == capsule.meta.star_id)
            .and_then(|s| s.reference_blob.clone());
        let node = Self::star_node_from_capsule(
            &capsule,
            VoiceStarKind::ImportedCapsule,
            Some(rec.weight_path),
            bytes,
            existing_ref_blob,
        );
        scene.stars.retain(|s| s.star_id != node.star_id);
        scene.stars.push(node.clone());
        if let Some(lead) = scene.actors.first_mut() {
            let lid = lead.actor_id.clone();
            lead.timbre_x = node.x;
            lead.timbre_y = node.y;
            Self::recompute_weights(&mut scene, &lid);
        }
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    /// Export any Voice Star (Archetype or Distilled Neural) as a portable ~62 KB `.vvoice` file.
    pub fn export_vvoice_star(
        &self,
        scene_id: &str,
        star_id: &str,
        out_path: &Path,
    ) -> Result<usize, CoreError> {
        let scene = self.load_scene_or_err(scene_id)?;
        let node = scene
            .stars
            .iter()
            .find(|s| s.star_id == star_id)
            .ok_or_else(|| CoreError::ModelNotFound(star_id.to_string()))?;
        let cap = self
            .get_capsule(node)
            .ok_or_else(|| CoreError::Other("capsule weights unavailable".into()))?;
        Ok(cap.save_to_file(out_path)?)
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

    pub fn set_actor_choreography(
        &self,
        scene_id: &str,
        actor_id: &str,
        mode: ChoreographyMode,
    ) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        if let Some(a) = scene.actors.iter_mut().find(|a| a.actor_id == actor_id) {
            a.choreography = mode;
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
            return Err(CoreError::Other(format!("maximum {MAX_SCENE_ACTORS} actors reached")));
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
            choreography: ChoreographyMode::BreathingSway,
            timbre_x: tx,
            timbre_y: ty,
            star_weights: Vec::new(),
            harmony,
            expression: expr,
            gain_db: -4.0,
            muted: false,
            solo: false,
            vibrato_depth: 0.22,
            protect: 0.35,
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

    pub fn update_venue(&self, scene_id: &str, venue: AcousticVenueParams) -> Result<LivingScene, CoreError> {
        let mut scene = self.load_scene_or_err(scene_id)?;
        scene.venue = venue;
        self.orch.db.upsert_living_scene(&scene)?;
        Ok(scene)
    }

    pub fn set_monitor_mode(&self, scene_id: &str, mode: SceneMonitorMode) -> Result<LivingScene, CoreError> {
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
                "vowel" if idx < scene.vowel_curve.len() => {
                    scene.vowel_curve[idx] = val.clamp(0.0, 1.0);
                    touched_frames.push(idx);
                }
                _ => {}
            }
        }
        let mut affected: Vec<usize> = scene
            .phrases
            .iter()
            .filter(|p| touched_frames.iter().any(|&f| f >= p.f0_start_idx && f < p.f0_end_idx))
            .map(|p| p.id)
            .collect();
        affected.sort_unstable();
        affected.dedup();
        self.orch.db.upsert_living_scene(&scene)?;
        Ok((scene, affected))
    }

    pub fn apply_semantic_direction(&self, scene_id: &str, prompt: &str) -> Result<DirectionOutcome, CoreError> {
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
        scene.gestures.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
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
        is_void: bool,
        lead_hash: &str,
        actor: &SceneActor,
        target_f0_slice: &[f32],
        tension_slice: &[f32],
        breath_slice: &[f32],
    ) -> String {
        let mut h = Sha256::new();
        h.update(if is_void {
            "veora-nn-void-v1\x1f".as_bytes()
        } else {
            "veora-nn-hnm-v1\x1f".as_bytes()
        });
        h.update(lead_hash.as_bytes());
        h.update(
            format!(
                "\x1f{:.3}:{:.3}:{:.3}:{:.3}:{:.3}:{:?}\x1f",
                actor.timbre_x,
                actor.timbre_y,
                actor.expression.tension,
                actor.expression.breath,
                actor.expression.body,
                actor.harmony,
            )
            .as_bytes(),
        );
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

    /// Playhead-first, multi-core parallel pure-Rust HNM neural tile crystallizer!
    /// Zero Python, zero IPC — invokes `on_tile_ready` immediately as each phrase tile finishes.
    pub fn crystallize_scene_streaming<F>(
        &self,
        scene_id: &str,
        playhead_sec: f64,
        priority_phrase: Option<usize>,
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

        // Resolve all actor star capsules upfront for lock-free parallel rendering.
        let mut actor_caps: Vec<Vec<(Arc<VoiceDnaCapsule>, f32)>> = Vec::new();
        for actor in &scene_snap.actors {
            let mut list = Vec::new();
            for sw in &actor.star_weights {
                if let Some(node) = scene_snap.stars.iter().find(|s| s.star_id == sw.star_id) {
                    if let Some(cap) = self.get_capsule(node) {
                        list.push((cap, sw.weight));
                    }
                }
            }
            if list.is_empty() {
                if let Some(first_star) = scene_snap.stars.first() {
                    if let Some(cap) = self.get_capsule(first_star) {
                        list.push((cap, 1.0));
                    }
                }
            }
            actor_caps.push(list);
        }

        let playhead_idx = scene_snap
            .phrases
            .iter()
            .position(|p| playhead_sec >= p.start_sec && playhead_sec < p.end_sec)
            .unwrap_or(0);
        let start_idx = priority_phrase.unwrap_or(playhead_idx).min(num_phrases - 1);
        let mut tasks = Vec::new();
        for offset in 0..num_phrases {
            let p_idx = (start_idx + offset) % num_phrases;
            for (a_idx, actor) in scene_snap.actors.iter().enumerate() {
                tasks.push((p_idx, a_idx, actor.clone()));
            }
        }
        let total_tiles = tasks.len();

        // Execute multi-core parallel synthesis across remaining tiles via a bounded worker pool
        // inside `std::thread::scope` so long multi-minute tracks never spawn hundreds of OS threads.
        type TileCrystalResult = Result<Option<(String, usize, String, String, u64)>, CoreError>;
        let lead_arc = Arc::new(lead_buf);
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(tasks.len())
            .max(1);
        let next_idx = AtomicUsize::new(0);
        let results: Vec<TileCrystalResult> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                let tasks_ref = &tasks;
                let cursor = &next_idx;
                let scene_ref = &scene_snap;
                let lead_ref = &lead_arc;
                let caps_all = &actor_caps;
                let gen_ref = &self.generation;
                let lead_h = &lead_hash;
                let cb = &on_tile_ready;

                handles.push(scope.spawn(move || {
                    let mut local_results: Vec<TileCrystalResult> = Vec::new();
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= tasks_ref.len() {
                            break;
                        }
                        if gen_ref.load(Ordering::Acquire) != my_gen {
                            break;
                        }
                        let (p_idx, a_idx, ref actor) = tasks_ref[idx];
                        let caps_ref = &caps_all[a_idx];
                        let phrase = &scene_ref.phrases[p_idx];
                        let s_frame = phrase.start_frame.min(lead_ref.num_frames());
                        let e_frame = phrase.end_frame.min(lead_ref.num_frames());
                        if e_frame <= s_frame {
                            continue;
                        }
                        let f0_s = phrase.f0_start_idx.min(scene_ref.source_f0_hz.len());
                        let f0_e = phrase.f0_end_idx.min(scene_ref.source_f0_hz.len()).max(f0_s);
                        let src_f0 = &scene_ref.source_f0_hz[f0_s..f0_e];
                        let base_tgt = &scene_ref.target_f0_hz[f0_s..f0_e.min(scene_ref.target_f0_hz.len())];
                        let ten = &scene_ref.tension_curve[f0_s..f0_e.min(scene_ref.tension_curve.len())];
                        let br = &scene_ref.breath_curve[f0_s..f0_e.min(scene_ref.breath_curve.len())];
                        let vow = if scene_ref.vowel_curve.len() >= f0_e {
                            &scene_ref.vowel_curve[f0_s..f0_e]
                        } else {
                            &[]
                        };

                        let actor_tgt: Vec<f32> = base_tgt
                            .iter()
                            .map(|&hz| {
                                if hz > 45.0 {
                                    (hz * actor.harmony.compute_ratio(hz, &scene_ref.scale))
                                        .clamp(50.0, 1200.0)
                                } else {
                                    0.0
                                }
                            })
                            .collect();

                        let fp = Self::tile_fingerprint(
                            scene_ref.is_void_scene,
                            lead_h,
                            actor,
                            &actor_tgt,
                            ten,
                            br,
                        );
                        if let Some(ex) = actor.tiles.get(p_idx) {
                            if ex.fingerprint == fp && ex.status == TileStatus::NeuralCrystallized {
                                if let Some(ref bh) = ex.blob_hash {
                                    if let Ok(cached) = self.orch.blobs.get_buffer(bh) {
                                        cb(&actor.actor_id, p_idx, Arc::new(cached));
                                        continue;
                                    }
                                }
                            }
                        }

                        let t0 = Instant::now();
                        let cap_refs: Vec<(&VoiceDnaCapsule, f32)> =
                            caps_ref.iter().map(|(c, w)| (c.as_ref(), *w)).collect();
                        let hnm_params = HnmSynthParams {
                            protect: actor.protect,
                            formant_shift: actor.formant_shift,
                            vibrato_depth: actor.vibrato_depth,
                            expression: actor.expression,
                            f0_hop_samples: scene_ref.f0_hop_samples,
                        };

                        let tile_res = if scene_ref.is_void_scene {
                            synthesize_from_void_phrase(
                                e_frame - s_frame,
                                scene_ref.sample_rate,
                                &cap_refs,
                                &actor_tgt,
                                vow,
                                ten,
                                br,
                                &hnm_params,
                            )
                        } else {
                            match AudioBuffer::from_planar(
                                lead_ref.sample_rate,
                                lead_ref
                                    .channels
                                    .iter()
                                    .map(|ch| ch[s_frame..e_frame].to_vec())
                                    .collect(),
                            ) {
                                Ok(phrase_audio) => synthesize_hnm_phrase(
                                    &phrase_audio,
                                    &cap_refs,
                                    src_f0,
                                    &actor_tgt,
                                    Some(ten),
                                    Some(br),
                                    &hnm_params,
                                ),
                                Err(e) => Err(e.into()),
                            }
                        };
                        let tile_buf = match tile_res {
                            Ok(buf) => buf,
                            Err(e) => {
                                local_results.push(Err(e.into()));
                                continue;
                            }
                        };
                        let elapsed = t0.elapsed().as_millis() as u64;
                        let meta = match self.orch.blobs.put_buffer(&tile_buf) {
                            Ok(m) => m,
                            Err(e) => {
                                local_results.push(Err(e));
                                continue;
                            }
                        };
                        cb(&actor.actor_id, p_idx, Arc::new(tile_buf));
                        local_results.push(Ok(Some((
                            actor.actor_id.clone(),
                            p_idx,
                            meta.hash,
                            fp,
                            elapsed,
                        ))));
                    }
                    local_results
                }));
            }
            let mut merged = Vec::new();
            for h in handles {
                merged.extend(h.join().expect("tile worker thread panicked"));
            }
            merged
        });

        let mut live = self.load_scene_or_err(scene_id)?;
        let backend_label = if live.is_void_scene {
            "veora-nn-void-hnm"
        } else {
            "veora-nn-hnm"
        };
        for item in results {
            if let Some((aid, p_idx, hash, fp, elapsed)) = item? {
                if let Some(la) = live.actors.iter_mut().find(|a| a.actor_id == aid) {
                    if la.tiles.len() <= p_idx {
                        la.tiles.resize_with(p_idx + 1, TileRealityState::default);
                    }
                    la.tiles[p_idx] = TileRealityState {
                        phrase_idx: p_idx,
                        status: TileStatus::NeuralCrystallized,
                        blob_hash: Some(hash.clone()),
                        fingerprint: fp,
                        backend_used: backend_label.into(),
                        elapsed_ms: elapsed,
                    };
                }
                self.emit_tile(TileUpdateEvent {
                    scene_id: scene_id.to_string(),
                    actor_id: aid,
                    phrase_idx: p_idx,
                    status: TileStatus::NeuralCrystallized,
                    blob_hash: Some(hash),
                    backend_used: backend_label.into(),
                    elapsed_ms: elapsed,
                    crystallized_count: live
                        .actors
                        .iter()
                        .flat_map(|a| a.tiles.iter())
                        .filter(|t| t.status == TileStatus::NeuralCrystallized)
                        .count(),
                    total_tiles,
                });
            }
        }
        self.orch.db.upsert_living_scene(&live)?;
        Ok(live)
    }

    /// Export a portable `.veora.json` Living Acoustic Scene capsule (tiny shareable blueprint).
    pub fn export_scene_capsule_json(&self, scene_id: &str, out_path: &Path) -> Result<usize, CoreError> {
        let scene = self.load_scene_or_err(scene_id)?;
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(&scene)?;
        std::fs::write(out_path, &bytes)?;
        Ok(bytes.len())
    }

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
            ExportBitDepth::Wav24 => export_wav(&master, out_path, WavBitDepth::Int24, req.target_sample_rate)?,
            ExportBitDepth::Wav32f => export_wav(&master, out_path, WavBitDepth::Float32, req.target_sample_rate)?,
            ExportBitDepth::Flac24 => export_flac_24bit(&master, out_path, req.target_sample_rate)?,
        }

        let mut stem_paths = Vec::new();
        if req.export_stems {
            let stems_dir = out_path.parent().unwrap_or_else(|| Path::new(".")).join("spatial_stems");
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
