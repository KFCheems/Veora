export type ExportBitDepth = "wav24" | "wav32f" | "flac24";

export type VenuePreset =
  | "intimate_booth"
  | "midnight_studio"
  | "concert_hall"
  | "glass_cathedral"
  | "neon_arena"
  | "open_void";

export type SceneMonitorMode =
  | "living_stage"
  | "original"
  | "actors_only"
  | "world_only";

export type TileStatus =
  | "physical_live"
  | "crystallizing"
  | "neural_crystallized";

export type ChoreographyMode =
  | "static"
  | "slow_orbit"
  | "breathing_sway"
  | "chorus_surge";

export type VoiceStarKind = "archetype" | "distilled_neural" | "imported_capsule";

export type HarmonyRole =
  | { kind: "lead" }
  | { kind: "diatonic_third_up" }
  | { kind: "diatonic_third_down" }
  | { kind: "diatonic_fifth_up" }
  | { kind: "octave_down" }
  | { kind: "octave_up" }
  | { kind: "whisper_double" }
  | { kind: "custom_semitones"; value: number };

export interface DetectedScale {
  tonic: number;
  mode: "major" | "minor";
  confidence: number;
  label: string;
}

export interface AcousticVenueParams {
  preset: VenuePreset;
  room_width_m: number;
  room_depth_m: number;
  room_height_m: number;
  wall_absorption: number;
  decay_seconds: number;
  damping: number;
  air_openness: number;
  backing_width: number;
  backing_distance_m: number;
}

export interface StagePosition {
  x: number;
  y: number;
  z: number;
}

export interface ExpressionParams {
  tension: number;
  breath: number;
  body: number;
  warmth: number;
}

export interface PhraseSegment {
  id: number;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  f0_start_idx: number;
  f0_end_idx: number;
  peak_rms: number;
  mean_rms: number;
  median_midi: number | null;
  breathiness: number;
  energy_rank: number;
}

export interface VoiceStarNode {
  star_id: string;
  name: string;
  kind: VoiceStarKind;
  color: string;
  x: number;
  y: number;
  formant_shift: number;
  capsule_path: string | null;
  capsule_bytes: number;
  training_loss: number | null;
  natural_vibrato_hz: number;
  mean_hnr: number;
  reference_blob: string | null;
  cepstral_env: number[];
  median_midi: number | null;
}

export interface StarWeightDisplay {
  star_id: string;
  name: string;
  color: string;
  weight: number;
}

export interface TileRealityState {
  phrase_idx: number;
  status: TileStatus;
  blob_hash: string | null;
  fingerprint: string;
  backend_used: string;
  elapsed_ms: number;
}

export interface SceneActor {
  actor_id: string;
  name: string;
  color: string;
  position: StagePosition;
  choreography: ChoreographyMode;
  timbre_x: number;
  timbre_y: number;
  star_weights: StarWeightDisplay[];
  harmony: HarmonyRole;
  expression: ExpressionParams;
  gain_db: number;
  muted: boolean;
  solo: boolean;
  vibrato_depth: number;
  protect: number;
  formant_shift: number;
  tiles: TileRealityState[];
}

export interface GestureKeyframe {
  time_sec: number;
  actor_id: string;
  x: number;
  y: number;
  z: number;
  tension: number;
  breath: number;
  body: number;
  timbre_x: number;
  timbre_y: number;
}

export interface WaveformPeaks {
  num_bins: number;
  duration_seconds: number;
  min_max: number[];
}

export interface HygieneReport {
  original_sample_rate: number;
  internal_sample_rate: number;
  channels: number;
  duration_seconds: number;
  peak_dbfs: number;
  dc_offset_before: number;
  dc_offset_after: number;
  sanitized_non_finite_count: number;
  clipped_sample_count: number;
  integrated_lufs: number;
  true_peak_dbtp: number;
}

export interface LoudnessReport {
  integrated_lufs: number;
  loudness_range_lu: number;
  max_momentary_lufs: number;
  max_short_term_lufs: number;
  sample_peak_dbfs: number;
}

export interface SceneArtifacts {
  ingest_blob: string | null;
  raw_vocal_blob: string | null;
  backing_blob: string | null;
  lead_dry_blob: string | null;
  harmony_bed_blob: string | null;
  hygiene: HygieneReport | null;
  original_peaks: WaveformPeaks | null;
  backing_peaks: WaveformPeaks | null;
  vocal_peaks: WaveformPeaks | null;
  master_loudness: LoudnessReport | null;
  master_true_peak_dbtp: number | null;
}

export interface LivingScene {
  scene_id: string;
  title: string;
  source_name: string;
  source_path: string;
  is_void_scene: boolean;
  sample_rate: number;
  duration_seconds: number;
  f0_hop_samples: number;
  scale: DetectedScale;
  venue: AcousticVenueParams;
  monitor_mode: SceneMonitorMode;
  master_target_lufs: number;
  true_peak_ceiling_dbtp: number;
  backing_gain_db: number;
  harmony_bed_gain_db: number;
  source_f0_hz: number[];
  target_f0_hz: number[];
  f0_confidence: number[];
  tension_curve: number[];
  breath_curve: number[];
  vowel_curve: number[];
  phrases: PhraseSegment[];
  stars: VoiceStarNode[];
  actors: SceneActor[];
  gestures: GestureKeyframe[];
  artifacts: SceneArtifacts;
  last_direction: string | null;
  updated_at: string;
}

export interface DirectionOutcome {
  summary: string;
  actions: string[];
  needs_recrystallize: boolean;
  scene: LivingScene;
}

export interface TileUpdateEvent {
  scene_id: string;
  actor_id: string;
  phrase_idx: number;
  status: TileStatus;
  blob_hash: string | null;
  backend_used: string;
  elapsed_ms: number;
  crystallized_count: number;
  total_tiles: number;
}

export interface ActorLiveTelemetry {
  actor_id: string;
  rms_level: number;
  is_neural_active: boolean;
  live_x: number;
  live_y: number;
  live_z: number;
}

export interface SceneMeterSnapshot {
  playhead_frame: number;
  playhead_seconds: number;
  duration_seconds: number;
  is_playing: boolean;
  backend_name: string;
  active_phrase_idx: number;
  peak_l_db: number;
  peak_r_db: number;
  rms_l_db: number;
  rms_r_db: number;
  true_peak_dbtp: number;
  momentary_lufs: number;
  short_term_lufs: number;
  integrated_lufs: number;
  deesser_gr_db: number;
  ducker_gr_db: number;
  limiter_gr_db: number;
  stereo_correlation: number;
  spectrum_db: number[];
  actors: ActorLiveTelemetry[];
}

export interface ModelRecord {
  model_id: string;
  name: string;
  kind: string;
  weight_path: string;
  index_path: string | null;
  sha256: string;
  sample_rate: number | null;
  version: string | null;
  valid: boolean;
  note: string;
  imported_at: string;
}

export interface HardwareStatus {
  backend: string;
  device_name: string;
  cpu_threads: number;
  simd_profile: string;
  capsule_count: number;
  capsule_total_bytes: number;
  audio_backend: string;
}

export interface DistillationReport {
  elapsed_ms: number;
  trained_frames: number;
  initial_loss: number;
  final_loss: number;
  capsule_bytes: number;
  median_midi: number | null;
  centroid_hz: number;
  vibrato_hz: number;
  mean_hnr: number;
}

export interface ForgeVoiceResult {
  scene: LivingScene;
  report: DistillationReport;
}

export interface CacheStats {
  blob_count: number;
  total_bytes: number;
}

export interface ExportResult {
  master_path: string;
  stem_paths: string[];
  sample_rate: number;
  format: ExportBitDepth;
  integrated_lufs: number;
  true_peak_dbtp: number;
  file_size_bytes: number;
}

export interface VideoExportResult {
  mp4_path: string;
  width: number;
  height: number;
  duration_seconds: number;
  file_size_bytes: number;
}

export interface LivingBootstrapState {
  scene: LivingScene | null;
  models: ModelRecord[];
  hardware: HardwareStatus;
  cache_stats: CacheStats;
  meter: SceneMeterSnapshot;
  data_dir: string;
}

export const VENUE_PRESETS: Record<
  VenuePreset,
  { label: string; desc: string; params: AcousticVenueParams }
> = {
  intimate_booth: {
    label: "Booth",
    desc: "贴耳录音棚 · 0.42s",
    params: {
      preset: "intimate_booth",
      room_width_m: 3.4,
      room_depth_m: 3.8,
      room_height_m: 2.6,
      wall_absorption: 0.72,
      decay_seconds: 0.42,
      damping: 0.52,
      air_openness: 0.85,
      backing_width: 0.92,
      backing_distance_m: 1.8,
    },
  },
  midnight_studio: {
    label: "Studio",
    desc: "午夜工作室 · 1.15s",
    params: {
      preset: "midnight_studio",
      room_width_m: 7.5,
      room_depth_m: 9.0,
      room_height_m: 3.6,
      wall_absorption: 0.45,
      decay_seconds: 1.15,
      damping: 0.34,
      air_openness: 0.9,
      backing_width: 1.05,
      backing_distance_m: 2.6,
    },
  },
  concert_hall: {
    label: "Hall",
    desc: "交响音乐厅 · 2.35s",
    params: {
      preset: "concert_hall",
      room_width_m: 19.0,
      room_depth_m: 26.0,
      room_height_m: 13.0,
      wall_absorption: 0.24,
      decay_seconds: 2.35,
      damping: 0.28,
      air_openness: 0.82,
      backing_width: 1.18,
      backing_distance_m: 5.5,
    },
  },
  glass_cathedral: {
    label: "Cathedral",
    desc: "玻璃教堂 · 4.10s",
    params: {
      preset: "glass_cathedral",
      room_width_m: 24.0,
      room_depth_m: 38.0,
      room_height_m: 21.0,
      wall_absorption: 0.14,
      decay_seconds: 4.1,
      damping: 0.16,
      air_openness: 0.96,
      backing_width: 1.25,
      backing_distance_m: 7.5,
    },
  },
  neon_arena: {
    label: "Arena",
    desc: "霓虹体育馆 · 2.95s",
    params: {
      preset: "neon_arena",
      room_width_m: 32.0,
      room_depth_m: 44.0,
      room_height_m: 16.0,
      wall_absorption: 0.28,
      decay_seconds: 2.95,
      damping: 0.38,
      air_openness: 0.78,
      backing_width: 1.32,
      backing_distance_m: 8.5,
    },
  },
  open_void: {
    label: "Void",
    desc: "无界虚空 · 3.40s",
    params: {
      preset: "open_void",
      room_width_m: 40.0,
      room_depth_m: 40.0,
      room_height_m: 25.0,
      wall_absorption: 0.94,
      decay_seconds: 3.4,
      damping: 0.12,
      air_openness: 1.0,
      backing_width: 1.15,
      backing_distance_m: 4.5,
    },
  },
};

export function harmonyLabel(role: HarmonyRole): string {
  switch (role.kind) {
    case "lead":
      return "Lead";
    case "diatonic_third_up":
      return "+3rd";
    case "diatonic_third_down":
      return "-3rd";
    case "diatonic_fifth_up":
      return "+5th";
    case "octave_down":
      return "-8va";
    case "octave_up":
      return "+8va";
    case "whisper_double":
      return "Whisper";
    case "custom_semitones":
      return `${role.value >= 0 ? "+" : ""}${role.value}st`;
  }
}
