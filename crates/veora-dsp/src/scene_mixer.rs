//! Living Acoustic Scene Mixer — zero-allocation multi-actor binaural rendering engine.
//!
//! Unifies Dual-Reality synthesis (0 ms `PhysicalLive` DSP vs sample-accurate hot-swapped
//! `NeuralCrystallized` phrase tiles with 15 ms raised-cosine crossfading), glottal expression
//! sculpting, 3D binaural ITD/ILD + 6-wall image-source early reflections, shared 8-ch
//! Walsh-Hadamard FDN diffusion, backing pocket sidechain ducking, and 4x True Peak brickwall
//! limiting into a single deterministic real-time & offline engine.

use std::f32::consts::PI;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::dynamics::{DeEsserParams, PocketDuckerParams, SidechainPocketDucker, SplitBandDeEsser};
use crate::expression::{ExpressionParams, GlottalExpressionProcessor};
use crate::fft_meter::{SpectrumAnalyzer, StereoCorrelationMeter, SPECTRUM_BANDS};
use crate::limiter::TruePeakLimiter;
use crate::loudness::{measure_loudness, RealtimeLoudnessTracker};
use crate::live_pitch::LivePitchShifter;
use crate::phrase::{DetectedScale, PhraseSegment};
use crate::reverb::{HadamardFdnReverb, ReverbParams};
use crate::spatial::{
    AcousticVenueParams, BinauralActorSpatializer, ChoreographyMode, StagePosition,
};
use crate::{db_to_linear, AudioBuffer, DspError, F0_HOP_SAMPLES};

pub const MAX_SCENE_ACTORS: usize = 8;
/// 15 ms raised-cosine tile boundary crossfade at 48 kHz.
pub const TILE_CROSSFADE_FRAMES: usize = 720;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum HarmonyRole {
    #[default]
    Lead,
    DiatonicThirdUp,
    DiatonicThirdDown,
    DiatonicFifthUp,
    OctaveDown,
    OctaveUp,
    WhisperDouble,
    CustomSemitones(f32),
}

impl HarmonyRole {
    /// Compute the exact musical frequency multiplier at `source_f0_hz` locked to `scale`.
    pub fn compute_ratio(&self, source_f0_hz: f32, scale: &DetectedScale) -> f32 {
        let semitones = match *self {
            Self::Lead | Self::WhisperDouble => 0.0,
            Self::OctaveDown => -12.0,
            Self::OctaveUp => 12.0,
            Self::CustomSemitones(st) => st.clamp(-24.0, 24.0),
            Self::DiatonicThirdUp => {
                if source_f0_hz > 45.0 {
                    let midi = 69.0 + 12.0 * (source_f0_hz / 440.0).log2();
                    scale.diatonic_shift_semitones(midi, 2)
                } else {
                    4.0
                }
            }
            Self::DiatonicThirdDown => {
                if source_f0_hz > 45.0 {
                    let midi = 69.0 + 12.0 * (source_f0_hz / 440.0).log2();
                    scale.diatonic_shift_semitones(midi, -2)
                } else {
                    -3.0
                }
            }
            Self::DiatonicFifthUp => {
                if source_f0_hz > 45.0 {
                    let midi = 69.0 + 12.0 * (source_f0_hz / 440.0).log2();
                    scale.diatonic_shift_semitones(midi, 4)
                } else {
                    7.0
                }
            }
        };
        2.0_f32.powf(semitones / 12.0)
    }

    pub fn display_label(&self) -> &'static str {
        match self {
            Self::Lead => "Lead",
            Self::DiatonicThirdUp => "+3rd Twin",
            Self::DiatonicThirdDown => "-3rd Twin",
            Self::DiatonicFifthUp => "+5th Twin",
            Self::OctaveDown => "-8va Sub",
            Self::OctaveUp => "+8va Air",
            Self::WhisperDouble => "Whisper",
            Self::CustomSemitones(_) => "Custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SceneMonitorMode {
    #[default]
    LivingStage,
    Original,
    ActorsOnly,
    WorldOnly,
}

/// Allocation-free automation keyframe sampled directly inside the real-time audio callback.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GesturePointRuntime {
    pub time_sec: f64,
    pub actor_idx: usize,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub tension: f32,
    pub breath: f32,
    pub body: f32,
}

#[derive(Debug, Clone)]
pub struct ActorRuntimeState {
    pub actor_id: String,
    pub position: StagePosition,
    pub choreography: ChoreographyMode,
    pub gain_db: f32,
    pub muted: bool,
    pub solo: bool,
    pub harmony: HarmonyRole,
    pub expression: ExpressionParams,
    /// Per-phrase crystallized neural audio buffers (aligned 1:1 with `scene.phrases`).
    pub phrase_tiles: Vec<Option<Arc<AudioBuffer>>>,
}

#[derive(Debug, Clone)]
pub struct SceneRuntimeAudio {
    pub sample_rate: u32,
    pub duration_frames: usize,
    pub f0_hop_samples: usize,
    pub scale: DetectedScale,
    pub venue: AcousticVenueParams,
    pub monitor_mode: SceneMonitorMode,
    pub master_target_lufs: f32,
    pub master_trim_db: f32,
    pub true_peak_ceiling_dbtp: f32,
    pub backing_gain_db: f32,
    pub harmony_bed_gain_db: f32,
    pub original: Arc<AudioBuffer>,
    pub lead_dry: Arc<AudioBuffer>,
    pub backing: Arc<AudioBuffer>,
    pub harmony_bed: Arc<AudioBuffer>,
    pub source_f0_hz: Arc<Vec<f32>>,
    pub target_f0_hz: Arc<Vec<f32>>,
    pub phrases: Arc<Vec<PhraseSegment>>,
    pub tension_curve: Arc<Vec<f32>>,
    pub breath_curve: Arc<Vec<f32>>,
    pub gestures: Arc<Vec<GesturePointRuntime>>,
    pub actors: Vec<ActorRuntimeState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorLiveTelemetry {
    pub actor_id: String,
    pub rms_level: f32,
    pub is_neural_active: bool,
    pub live_x: f32,
    pub live_y: f32,
    pub live_z: f32,
}

struct ActorDspLane {
    pitch_shifter: LivePitchShifter,
    expression: GlottalExpressionProcessor,
    spatializer: BinauralActorSpatializer,
    smooth_gain: f32,
    rms_sq: f32,
    last_neural_active: bool,
    live_x: f32,
    live_y: f32,
    live_z: f32,
}

impl ActorDspLane {
    fn new(sample_rate: u32) -> Self {
        Self {
            pitch_shifter: LivePitchShifter::new(sample_rate),
            expression: GlottalExpressionProcessor::new(sample_rate),
            spatializer: BinauralActorSpatializer::new(sample_rate),
            smooth_gain: 1.0,
            rms_sq: 0.0,
            last_neural_active: false,
            live_x: 0.0,
            live_y: 1.1,
            live_z: 0.0,
        }
    }

    fn reset(&mut self) {
        self.pitch_shifter.reset();
        self.expression.reset();
        self.spatializer.reset();
        self.rms_sq = 0.0;
        self.last_neural_active = false;
    }
}

#[inline]
fn sample_gesture_runtime(
    gestures: &[GesturePointRuntime],
    actor_idx: usize,
    time_sec: f64,
) -> Option<GesturePointRuntime> {
    if gestures.is_empty() {
        return None;
    }
    let mut prev: Option<&GesturePointRuntime> = None;
    let mut next: Option<&GesturePointRuntime> = None;
    for g in gestures {
        if g.actor_idx != actor_idx {
            continue;
        }
        if g.time_sec <= time_sec {
            prev = Some(g);
        } else {
            next = Some(g);
            break;
        }
    }
    match (prev, next) {
        (Some(a), Some(b)) => {
            let dt = (b.time_sec - a.time_sec).max(1.0e-5);
            let t = ((time_sec - a.time_sec) / dt).clamp(0.0, 1.0) as f32;
            let lerp = |u: f32, v: f32| u + (v - u) * t;
            Some(GesturePointRuntime {
                time_sec,
                actor_idx,
                x: lerp(a.x, b.x),
                y: lerp(a.y, b.y),
                z: lerp(a.z, b.z),
                tension: lerp(a.tension, b.tension),
                breath: lerp(a.breath, b.breath),
                body: lerp(a.body, b.body),
            })
        }
        (Some(a), None) => Some(*a),
        (None, Some(b)) => Some(*b),
        (None, None) => None,
    }
}

#[inline]
fn sample_mono_at(buf: &AudioBuffer, idx: usize) -> f32 {
    let chs = buf.num_channels();
    if chs == 0 {
        return 0.0;
    }
    if chs == 1 {
        buf.channels[0].get(idx).copied().unwrap_or(0.0)
    } else {
        let l = buf.channels[0].get(idx).copied().unwrap_or(0.0);
        let r = buf.channels[1].get(idx).copied().unwrap_or(0.0);
        0.5 * (l + r)
    }
}

#[inline]
fn sample_ch_at(buf: &AudioBuffer, ch: usize, idx: usize) -> f32 {
    let c = ch.min(buf.num_channels().saturating_sub(1));
    buf.channels
        .get(c)
        .and_then(|v| v.get(idx))
        .copied()
        .unwrap_or(0.0)
}

#[inline]
fn find_phrase_idx(phrases: &[PhraseSegment], frame_idx: usize) -> Option<usize> {
    if phrases.is_empty() {
        return None;
    }
    let idx = phrases.partition_point(|p| p.end_frame <= frame_idx);
    if idx < phrases.len() {
        Some(idx)
    } else {
        Some(phrases.len() - 1)
    }
}

/// Zero-allocation multi-actor living acoustic scene mixer.
/// Shared verbatim by real-time `LivingSceneAudioEngine` and offline lossless export.
pub struct LivingSceneMixer {
    sample_rate: u32,
    smooth_coeff: f32,
    lanes: [ActorDspLane; MAX_SCENE_ACTORS],
    deesser: SplitBandDeEsser,
    reverb: HadamardFdnReverb,
    ducker: SidechainPocketDucker,
    limiter: TruePeakLimiter,
    loudness: RealtimeLoudnessTracker,
    spectrum: SpectrumAnalyzer,
    correlation: StereoCorrelationMeter,
    smooth_master_gain: f32,
    active_phrase_idx: usize,
}

impl LivingSceneMixer {
    pub fn new(sample_rate: u32, ceiling_dbtp: f32) -> Self {
        let sr = sample_rate.max(1);
        let smooth_coeff = 1.0 - (-1.0 / (sr as f32 * 0.008)).exp();
        Self {
            sample_rate: sr,
            smooth_coeff,
            lanes: std::array::from_fn(|_| ActorDspLane::new(sr)),
            deesser: SplitBandDeEsser::new(sr, 6400.0),
            reverb: HadamardFdnReverb::new(sr),
            ducker: SidechainPocketDucker::new(sr),
            limiter: TruePeakLimiter::new(sr, ceiling_dbtp),
            loudness: RealtimeLoudnessTracker::new(sr),
            spectrum: SpectrumAnalyzer::new(sr),
            correlation: StereoCorrelationMeter::new(sr),
            smooth_master_gain: 1.0,
            active_phrase_idx: 0,
        }
    }

    pub fn reset(&mut self) {
        for lane in &mut self.lanes {
            lane.reset();
        }
        self.deesser.reset();
        self.reverb.reset();
        self.ducker.reset();
        self.limiter.reset();
        self.loudness.reset();
        self.spectrum.reset();
        self.correlation.reset();
        self.active_phrase_idx = 0;
    }

    pub fn limiter_latency_samples(&self) -> usize {
        self.limiter.latency_samples()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn active_phrase_idx(&self) -> usize {
        self.active_phrase_idx
    }

    pub fn true_peak_dbtp(&self) -> f32 {
        self.limiter.recent_true_peak_dbtp()
    }

    pub fn momentary_lufs(&self) -> f32 {
        self.loudness.momentary_lufs()
    }

    pub fn short_term_lufs(&self) -> f32 {
        self.loudness.short_term_lufs()
    }

    pub fn integrated_lufs(&self) -> f32 {
        self.loudness.integrated_lufs()
    }

    pub fn limiter_gr_db(&self) -> f32 {
        self.limiter.gain_reduction_db()
    }

    pub fn deesser_gr_db(&self) -> f32 {
        self.deesser.gain_reduction_db()
    }

    pub fn ducker_gr_db(&self) -> f32 {
        self.ducker.gain_reduction_db()
    }

    pub fn correlation(&self) -> f32 {
        self.correlation.value()
    }

    pub fn spectrum_bands_db(&self) -> &[f32; SPECTRUM_BANDS] {
        self.spectrum.bands_db()
    }

    pub fn fill_actor_telemetry(&self, scene: &SceneRuntimeAudio, out: &mut Vec<ActorLiveTelemetry>) {
        out.clear();
        for (idx, actor) in scene.actors.iter().take(MAX_SCENE_ACTORS).enumerate() {
            let lane = &self.lanes[idx];
            out.push(ActorLiveTelemetry {
                actor_id: actor.actor_id.clone(),
                rms_level: lane.rms_sq.sqrt().clamp(0.0, 1.0),
                is_neural_active: lane.last_neural_active,
                live_x: lane.live_x,
                live_y: lane.live_y,
                live_z: lane.live_z,
            });
        }
    }

    #[inline]
    fn sample_actor_source(
        lane: &mut ActorDspLane,
        actor: &ActorRuntimeState,
        scene: &SceneRuntimeAudio,
        frame_idx: usize,
        phrase_idx: Option<usize>,
        f0_hop: usize,
    ) -> (f32, bool) {
        let f0_idx = frame_idx / f0_hop;
        let src_f0 = scene.source_f0_hz.get(f0_idx).copied().unwrap_or(0.0);
        let tgt_f0 = scene.target_f0_hz.get(f0_idx).copied().unwrap_or(src_f0);

        // Layer 0 physical fallback sample at current frame (0 ms response).
        let compute_live = |shifter: &mut LivePitchShifter| -> f32 {
            let dry = sample_mono_at(&scene.lead_dry, frame_idx);
            let edit_ratio = if src_f0 > 45.0 && tgt_f0 > 45.0 {
                (tgt_f0 / src_f0).clamp(0.5, 2.0)
            } else {
                1.0
            };
            let harmony_ratio = actor.harmony.compute_ratio(
                if tgt_f0 > 45.0 { tgt_f0 } else { src_f0 },
                &scene.scale,
            );
            shifter.process_sample(dry, edit_ratio * harmony_ratio)
        };

        let Some(p_idx) = phrase_idx else {
            return (compute_live(&mut lane.pitch_shifter), false);
        };
        let phrase = &scene.phrases[p_idx];
        let local_idx = frame_idx.saturating_sub(phrase.start_frame);

        let cur_tile = actor.phrase_tiles.get(p_idx).and_then(|o| o.as_deref());
        let cur_is_neural = cur_tile.is_some();

        // Advance live pitch shifter smoothly even when neural tile is playing? Only if needed near crossfade.
        let mut out = if let Some(tile) = cur_tile {
            sample_mono_at(tile, local_idx)
        } else {
            compute_live(&mut lane.pitch_shifter)
        };

        // 15 ms raised-cosine crossfade across adjacent phrase boundary when reality source transitions.
        if local_idx < TILE_CROSSFADE_FRAMES && p_idx > 0 {
            let prev_phrase = &scene.phrases[p_idx - 1];
            let prev_tile = actor.phrase_tiles.get(p_idx - 1).and_then(|o| o.as_deref());
            let prev_is_neural = prev_tile.is_some();
            if prev_is_neural != cur_is_neural {
                let t = local_idx as f32 / TILE_CROSSFADE_FRAMES as f32;
                let w_cur = 0.5 - 0.5 * (PI * t).cos();
                let prev_sample = if let Some(pt) = prev_tile {
                    // Use last available frame from previous tile to blend seamlessly.
                    let pi = prev_phrase
                        .end_frame
                        .saturating_sub(prev_phrase.start_frame)
                        .saturating_sub(1);
                    sample_mono_at(pt, pi)
                } else {
                    compute_live(&mut lane.pitch_shifter)
                };
                out = prev_sample * (1.0 - w_cur) + out * w_cur;
            }
        }

        (out, cur_is_neural)
    }

    /// Process a single stereo frame of the Living Acoustic Scene with zero heap allocations.
    #[inline]
    pub fn process_scene_frame(
        &mut self,
        frame_idx: usize,
        scene: &SceneRuntimeAudio,
    ) -> (f32, f32) {
        self.process_scene_frame_with_limiter(frame_idx, scene, true)
    }

    #[inline]
    pub fn process_scene_frame_with_limiter(
        &mut self,
        frame_idx: usize,
        scene: &SceneRuntimeAudio,
        apply_limiter: bool,
    ) -> (f32, f32) {
        self.limiter.set_ceiling_dbtp(scene.true_peak_ceiling_dbtp);
        let f0_hop = scene.f0_hop_samples.max(1).max(F0_HOP_SAMPLES / 4);
        let f0_idx = frame_idx / f0_hop;
        let phrase_idx = find_phrase_idx(&scene.phrases, frame_idx);
        if let Some(pi) = phrase_idx {
            self.active_phrase_idx = pi;
        }

        let ribbon_tension = scene.tension_curve.get(f0_idx).copied().unwrap_or(0.0);
        let ribbon_breath = scene.breath_curve.get(f0_idx).copied().unwrap_or(0.0);

        let any_solo = scene.actors.iter().take(MAX_SCENE_ACTORS).any(|a| a.solo);
        let active_count = scene
            .actors
            .iter()
            .take(MAX_SCENE_ACTORS)
            .filter(|a| if any_solo { a.solo } else { !a.muted })
            .count();
        let multi_headroom = 1.0 / (active_count.max(1) as f32).powf(0.42);

        let mut actors_l = 0.0_f32;
        let mut actors_r = 0.0_f32;
        let mut late_send_sum = 0.0_f32;
        let mut sc_env = 0.0_f32;

        let time_sec = frame_idx as f64 / self.sample_rate as f64;
        let energy_rank = phrase_idx
            .and_then(|pi| scene.phrases.get(pi))
            .map(|p| p.energy_rank)
            .unwrap_or(0.5);

        for (i, actor) in scene.actors.iter().take(MAX_SCENE_ACTORS).enumerate() {
            let lane = &mut self.lanes[i];
            let audible = if any_solo { actor.solo } else { !actor.muted };
            let target_gain = if audible {
                db_to_linear(actor.gain_db) * multi_headroom
            } else {
                0.0
            };
            lane.smooth_gain += (target_gain - lane.smooth_gain) * self.smooth_coeff;

            let (raw_s, is_neural) = Self::sample_actor_source(
                lane, actor, scene, frame_idx, phrase_idx, f0_hop,
            );
            lane.last_neural_active = is_neural;

            let g_auto = sample_gesture_runtime(&scene.gestures, i, time_sec);
            let anchor_pos = g_auto
                .map(|g| StagePosition { x: g.x, y: g.y, z: g.z })
                .unwrap_or(actor.position);
            let live_pos = anchor_pos.animated(actor.choreography, time_sec as f32, energy_rank);
            lane.live_x = live_pos.x;
            lane.live_y = live_pos.y;
            lane.live_z = live_pos.z;

            // Combine actor base expression + gesture automation + live phrase ribbon sculpting curves.
            let is_whisper = matches!(actor.harmony, HarmonyRole::WhisperDouble);
            let base_t = g_auto.map(|g| g.tension).unwrap_or(actor.expression.tension);
            let base_b = g_auto.map(|g| g.breath).unwrap_or(actor.expression.breath);
            let base_body = g_auto.map(|g| g.body).unwrap_or(actor.expression.body);
            let eff_expr = ExpressionParams {
                tension: (base_t + ribbon_tension * 0.75)
                    .clamp(-1.0, 1.0)
                    - if is_whisper { 0.45 } else { 0.0 },
                breath: (base_b
                    + ribbon_breath * 0.65
                    + if is_whisper { 0.42 } else { 0.0 })
                .clamp(0.0, 1.0),
                body: base_body.clamp(-1.0, 1.0),
                warmth: actor.expression.warmth.clamp(0.0, 1.0),
            };
            let expressed = lane.expression.process_sample(raw_s, &eff_expr) * lane.smooth_gain;

            let sq = expressed * expressed;
            lane.rms_sq += (sq - lane.rms_sq) * 0.004;

            let (al, ar, late) =
                lane.spatializer
                    .process_sample(expressed, live_pos, &scene.venue);
            actors_l += al;
            actors_r += ar;
            late_send_sum += late;
            sc_env = sc_env.max(expressed.abs());
        }

        // Gentle shared sibilance control across summed vocal actors.
        let deess_params = DeEsserParams {
            enabled: true,
            freq_hz: 6600.0,
            threshold_db: -22.0,
            max_reduction_db: 5.5,
        };
        self.deesser
            .process_stereo(&mut actors_l, &mut actors_r, &deess_params);

        // Shared 8-channel Walsh-Hadamard FDN late room diffusion field.
        let mut rev_l = late_send_sum * 0.55;
        let mut rev_r = late_send_sum * 0.55;
        let rev_params = ReverbParams {
            enabled: true,
            pre_delay_ms: (scene.venue.room_depth_m * 1.4).clamp(12.0, 58.0),
            decay_seconds: scene.venue.decay_seconds,
            damping: scene.venue.damping,
            mix: 0.72,
            size: (scene.venue.room_depth_m / 9.0).clamp(0.65, 1.5),
        };
        self.reverb
            .process_stereo(&mut rev_l, &mut rev_r, &rev_params);

        // Stereo width shaping & vocal pocket sidechain ducking on the accompaniment world.
        let b_gain = db_to_linear(scene.backing_gain_db);
        let h_gain = db_to_linear(scene.harmony_bed_gain_db);
        let raw_bl = sample_ch_at(&scene.backing, 0, frame_idx) * b_gain;
        let raw_br = sample_ch_at(&scene.backing, 1, frame_idx) * b_gain;
        let mid = 0.5 * (raw_bl + raw_br);
        let side = 0.5 * (raw_bl - raw_br) * scene.venue.backing_width.clamp(0.0, 1.4);
        let dist_tame = (1.0 / (0.85 + 0.04 * scene.venue.backing_distance_m)).clamp(0.70, 1.0);
        let mut world_l = (mid + side) * dist_tame
            + sample_ch_at(&scene.harmony_bed, 0, frame_idx) * h_gain;
        let mut world_r = (mid - side) * dist_tame
            + sample_ch_at(&scene.harmony_bed, 1, frame_idx) * h_gain;

        let ducker_params = PocketDuckerParams {
            enabled: true,
            freq_hz: 2800.0,
            depth_db: 2.2,
            threshold_db: -27.0,
            mid_only: true,
        };
        self.ducker
            .process_stereo(sc_env, &mut world_l, &mut world_r, &ducker_params);

        let target_m_gain = db_to_linear(scene.master_trim_db);
        self.smooth_master_gain += (target_m_gain - self.smooth_master_gain) * self.smooth_coeff;

        let (mut out_l, mut out_r) = match scene.monitor_mode {
            SceneMonitorMode::Original => (
                sample_ch_at(&scene.original, 0, frame_idx),
                sample_ch_at(&scene.original, 1, frame_idx),
            ),
            SceneMonitorMode::ActorsOnly => (
                (actors_l + rev_l * 0.45) * self.smooth_master_gain,
                (actors_r + rev_r * 0.45) * self.smooth_master_gain,
            ),
            SceneMonitorMode::WorldOnly => (world_l, world_r),
            SceneMonitorMode::LivingStage => (
                (actors_l + rev_l * 0.45 + world_l) * self.smooth_master_gain,
                (actors_r + rev_r * 0.45 + world_r) * self.smooth_master_gain,
            ),
        };

        if apply_limiter {
            self.limiter.process_stereo(&mut out_l, &mut out_r);
        }
        self.loudness.process_stereo_sample(out_l, out_r);
        self.spectrum.push_mono(0.5 * (out_l + out_r));
        self.correlation.push_stereo(out_l, out_r);
        (out_l, out_r)
    }
}

pub type SceneRenderOutput = (AudioBuffer, f32, Vec<(String, AudioBuffer)>);

/// Offline lossless render of a `LivingScene` using the exact same `LivingSceneMixer` DSP graph,
/// with two-pass EBU R128 loudness normalization, PDC latency compensation, and optional
/// per-actor spatial stem capture.
pub fn render_scene_offline(
    scene: &SceneRuntimeAudio,
    capture_actor_stems: bool,
) -> Result<SceneRenderOutput, DspError> {
    let frames = scene.duration_frames;
    if frames == 0 {
        return Err(DspError::EmptyBuffer);
    }
    let sr = scene.sample_rate;

    let run_pass = |sc: &SceneRuntimeAudio, apply_limiter: bool| -> AudioBuffer {
        let mut mixer = LivingSceneMixer::new(sr, sc.true_peak_ceiling_dbtp);
        let la = if apply_limiter {
            mixer.limiter_latency_samples()
        } else {
            0
        };
        mixer.smooth_master_gain = db_to_linear(sc.master_trim_db);
        let mut out_l = Vec::with_capacity(frames);
        let mut out_r = Vec::with_capacity(frames);
        for i in 0..(frames + la) {
            let (l, r) = mixer.process_scene_frame_with_limiter(i, sc, apply_limiter);
            if i >= la {
                out_l.push(l);
                out_r.push(r);
            }
        }
        AudioBuffer {
            sample_rate: sr,
            channels: vec![out_l, out_r],
        }
    };

    // Pass 1: measure true pre-limiter loudness so hot mixes don't get masked by the ceiling.
    let mut pass1 = scene.clone();
    pass1.monitor_mode = SceneMonitorMode::LivingStage;
    pass1.master_trim_db = 0.0;
    let first = run_pass(&pass1, false);
    let measured = measure_loudness(&first)?.integrated_lufs;
    let mut trim_db = if measured > -55.0 {
        (scene.master_target_lufs - measured).clamp(-24.0, 14.0)
    } else {
        0.0
    };

    // Pass 2: render with target trim into the 4x True Peak limiter.
    let mut pass2 = pass1;
    pass2.master_trim_db = trim_db;
    let mut master = run_pass(&pass2, true);

    // Optional corrective Pass 3 if limiter compression shifted loudness by > 0.45 LU.
    let lufs2 = measure_loudness(&master)?.integrated_lufs;
    if lufs2 > -55.0 && (lufs2 - scene.master_target_lufs).abs() > 0.45 {
        trim_db = (trim_db + (scene.master_target_lufs - lufs2)).clamp(-24.0, 14.0);
        pass2.master_trim_db = trim_db;
        master = run_pass(&pass2, true);
    }

    let mut actor_stems = Vec::new();
    if capture_actor_stems {
        for actor in pass2.actors.iter().take(MAX_SCENE_ACTORS) {
            let mut solo_sc = pass2.clone();
            solo_sc.monitor_mode = SceneMonitorMode::ActorsOnly;
            for a in &mut solo_sc.actors {
                a.solo = a.actor_id == actor.actor_id;
                a.muted = a.actor_id != actor.actor_id;
            }
            let buf = run_pass(&solo_sc, true);
            actor_stems.push((actor.actor_id.clone(), buf));
        }
    }

    Ok((master, trim_db, actor_stems))
}
