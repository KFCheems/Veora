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

/* ==================== Three-Mode Studio Workbench Types ==================== */

export type DefectKind = "octave_jump" | "hard_clip" | "sibilance_spike" | "voicing_dropout";

export interface DefectCounts {
  octave_jumps: number;
  hard_clips: number;
  sibilance_spikes: number;
  voicing_dropouts: number;
}

export interface SuggestedPatch {
  pitch_shift_semitones: number;
  deess_amount: number;
  declip_strength: number;
  gain_db: number;
  protect_hint: number;
}

export interface VocalDefect {
  id: number;
  kind: DefectKind;
  start_sec: number;
  end_sec: number;
  peak_sec: number;
  severity: number;
  metric_value: number;
  summary: string;
  suggested_patch: SuggestedPatch;
}

export interface VocalQualityReport {
  duration_sec: number;
  health_score: number;
  voiced_ratio: number;
  peak_dbfs: number;
  defect_counts: DefectCounts;
  defects: VocalDefect[];
}

export interface SurgicalPatchRequest {
  start_sec: number;
  end_sec: number;
  crossfade_ms: number;
  pitch_shift_semitones: number;
  deess_amount: number;
  declip_strength: number;
  gain_db: number;
  resynth_with_voice: boolean;
  protect: number;
  formant_shift: number;
  neural_model_path?: string | null;
  neural_index_path?: string | null;
  neural_reference_clip_path?: string | null;
  pitch_brush_semitones?: number[];
}

export interface QuickPatchOutcome {
  output_path: string;
  result: SurgicalPatchResult;
}

export interface BatchPatchItemSummary {
  defect_id: number;
  kind: string;
  severity: number;
  start_sec: number;
  end_sec: number;
  backend_used: string;
}

export interface BatchAutoPatchResult {
  defects_targeted: number;
  defects_patched: number;
  items: BatchPatchItemSummary[];
  before: VocalQualityReport;
  after: VocalQualityReport;
  warnings: string[];
}

export interface SurgicalPatchResult {
  patched_start_sec: number;
  patched_end_sec: number;
  used_voice_resynth: boolean;
  backend_used: string;
  before: VocalQualityReport;
  after: VocalQualityReport;
  warnings: string[];
}

export type SliceRejectReason =
  | "too_short"
  | "low_snr"
  | "low_voicing"
  | "hard_clipped"
  | "off_speaker_outlier"
  | "near_duplicate";

export interface RejectionBreakdown {
  too_short: number;
  low_snr: number;
  low_voicing: number;
  hard_clipped: number;
  off_speaker_outlier: number;
  near_duplicate?: number;
}

export interface SpeakerClusterSummary {
  cluster_id: number;
  slice_count: number;
  total_duration_sec: number;
  mean_snr_db: number;
  mean_intra_similarity: number;
  representative_source: string;
  representative_start_sec: number;
  selected: boolean;
}

export interface CurationConfig {
  min_slice_sec: number;
  max_slice_sec: number;
  min_snr_db: number;
  min_voiced_ratio: number;
  max_peak_dbfs: number;
  min_speaker_similarity: number;
  separate_vocals: boolean;
  dereverb_lead: boolean;
  deduplicate_slices?: boolean;
  dedup_similarity_threshold?: number;
  target_speaker_cluster?: number | null;
}

export type SpectralBandwidthGrade =
  | "studio_fullband"
  | "lossy_transcode"
  | "narrowband_upsampled"
  | "unknown";

export interface SpectralCeilingAudit {
  median_cutoff_hz: number;
  min_cutoff_hz: number;
  max_cutoff_hz: number;
  bandwidth_limited_slices: number;
  total_audited_slices: number;
  bandwidth_limited_ratio: number;
  grade: SpectralBandwidthGrade;
  needs_bandwidth_extension: boolean;
  summary: string;
}

export interface CuratedSliceMeta {
  id: number;
  source_label: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  snr_db: number;
  voiced_ratio: number;
  peak_dbfs: number;
  speaker_similarity: number;
  speaker_cluster_id?: number | null;
  effective_cutoff_hz?: number | null;
  accepted: boolean;
  reject_reason: SliceRejectReason | null;
}

export interface CurationReport {
  total_input_files: number;
  total_input_sec: number;
  candidate_slices: number;
  accepted_slices: number;
  accepted_duration_sec: number;
  rejected_slices: number;
  rejection_breakdown: RejectionBreakdown;
  mean_snr_db: number;
  mean_speaker_similarity: number;
  selected_cluster_id?: number;
  speaker_clusters?: SpeakerClusterSummary[];
  spectral_ceiling?: SpectralCeilingAudit | null;
  warnings: string[];
  slices: CuratedSliceMeta[];
}

export type DatasetReadinessGrade =
  | "studio_ready"
  | "usable_with_caution"
  | "not_recommended";

export interface DatasetReadinessReport {
  score: number;
  grade: DatasetReadinessGrade;
  duration_score: number;
  snr_score: number;
  purity_score: number;
  voicing_score: number;
  recommended_epochs: number;
  risks: string[];
  suggested_config?: CurationConfig | null;
}

export interface PitchBandBucket {
  id: string;
  label: string;
  midi_min: number;
  midi_max: number;
  voiced_sec: number;
  ratio: number;
}

export interface DatasetCoverageReport {
  analyzed_slices: number;
  voiced_sec: number;
  min_midi: number | null;
  median_midi: number | null;
  max_midi: number | null;
  min_note: string | null;
  median_note: string | null;
  max_note: string | null;
  span_semitones: number;
  pitch_buckets: PitchBandBucket[];
  high_register_ratio: number;
  high_register_scarce: boolean;
  warm_formant_ratio: number;
  mid_formant_ratio: number;
  bright_formant_ratio: number;
  vowel_balance_score: number;
  coverage_score: number;
  suggestions: string[];
}

export interface DatasetStreamingIngestSummary {
  total_raw_sec: number;
  active_kept_sec: number;
  silence_stripped_sec: number;
  chunks_emitted: number;
  energy_map: number[];
}

export interface DatasetCurationOutcome {
  voice_name: string;
  output_dir: string;
  slices_dir: string;
  manifest_path: string;
  exported_slice_paths: string[];
  vvoice_capsule_path: string | null;
  pre_dereverb_backend?: string | null;
  bandwidth_extension_backend?: string | null;
  bandwidth_extended_slices?: number;
  readiness?: DatasetReadinessReport | null;
  coverage?: DatasetCoverageReport | null;
  streaming_ingest?: DatasetStreamingIngestSummary | null;
  curation: CurationReport;
}

export type ModelTier = "preview_vvoice" | "safetensors" | "studio_rvc_v2";
export type HuntTier =
  | "l1_local_vault_hit"
  | "l1_community_model_hit"
  | "l2_zero_shot_audition"
  | "l3_autonomous_sourcing_and_train";

export interface CoverIntent {
  raw_prompt: string;
  character_query: string;
  song_query: string;
  transpose_hint: number | null;
}

export interface VocalRangeProfile {
  low_midi: number;
  median_midi: number;
  high_midi: number;
  range_label: string;
  tessitura_class: string;
  voiced_ratio: number;
}

export interface CharacterAssetCard {
  asset_id: string;
  character_name: string;
  aliases: string[];
  model_tier: ModelTier;
  model_path: string;
  index_path: string | null;
  sample_preview_path: string | null;
  source_origin: string;
  created_at: string;
  vocal_range?: VocalRangeProfile | null;
}

export interface BatchCoverQueueItem {
  prompt: string;
  song_audio_path: string;
  character_override?: string | null;
  song_override?: string | null;
}

export interface BatchCoverQueueRequest {
  items: BatchCoverQueueItem[];
  output_root_dir: string;
  allow_online_lookup?: boolean;
  allow_public_sourcing?: boolean;
  allow_auto_train?: boolean;
  pre_dereverb?: boolean;
  export_preset?: LoudnessPreset | null;
  export_format?: ExportBitDepth | null;
  skip_completed?: boolean;
}

export interface BatchCoverQueueItemResult {
  index: number;
  prompt: string;
  song_audio_path: string;
  succeeded: boolean;
  skipped?: boolean;
  error: string | null;
  outcome: AutonomousCoverOutcome | null;
  exported_master_path: string | null;
  elapsed_ms: number;
}

export interface BatchCoverQueueOutcome {
  total_items: number;
  succeeded_items: number;
  skipped_items?: number;
  failed_items: number;
  cancelled: boolean;
  total_elapsed_ms: number;
  items: BatchCoverQueueItemResult[];
}

export interface RegisterAssetInput {
  character_name: string;
  aliases: string[];
  model_tier: ModelTier;
  model_path: string;
  index_path: string | null;
  sample_preview_path: string | null;
  source_origin: string;
}

export interface UpdateAssetInput {
  character_name?: string | null;
  aliases?: string[] | null;
  model_path?: string | null;
  index_path?: string | null;
}

export interface VaultAssetHealthItem {
  asset_id: string;
  character_name: string;
  model_tier: ModelTier;
  model_path: string;
  model_exists: boolean;
  model_size_bytes: number;
  model_sha256: string | null;
  index_path: string | null;
  index_exists: boolean | null;
  healthy: boolean;
  issues: string[];
}

export interface VaultHealthReport {
  total_assets: number;
  healthy_assets: number;
  broken_assets: number;
  items: VaultAssetHealthItem[];
}

export interface LocalModelCandidate {
  character_name: string;
  model_tier: ModelTier;
  model_path: string;
  index_path: string | null;
  match_score: number;
  from_vault: boolean;
}

export interface CommunityModelCandidate {
  repo_id: string;
  source: string;
  url: string;
  downloads: number;
  likes: number;
}

export interface SourcingQuerySpec {
  channel: string;
  query: string;
  target_minutes: number;
  suggested_command: string;
}

export interface VoiceHuntRequest {
  prompt: string;
  character_override: string | null;
  song_override: string | null;
  reference_clip_path: string | null;
  allow_online_lookup: boolean;
}

export interface VoiceHuntPlan {
  intent: CoverIntent;
  selected_tier: HuntTier;
  local_candidates: LocalModelCandidate[];
  community_candidates: CommunityModelCandidate[];
  sourcing_plan: SourcingQuerySpec[];
  execution_steps: string[];
  warnings: string[];
}

export type FallbackPolicy = "strict_studio" | "allow_preview_with_warning";

export interface NeuralNodeConfig {
  endpoint_url: string;
  api_token: string | null;
  timeout_secs: number;
  fallback_policy: FallbackPolicy;
}

export interface NeuralCapabilities {
  bs_roformer: boolean;
  rmvpe: boolean;
  rvc_v2_48k: boolean;
  seed_vc: boolean;
  uvr_dereverb: boolean;
  rvc_v2_train?: boolean;
}

export type TrainJobState =
  | "queued"
  | "preprocessing"
  | "extracting_f0"
  | "training"
  | "indexing"
  | "completed"
  | "failed"
  | "cancelled";

export interface NeuralTrainRequest {
  voice_name: string;
  aliases: string[];
  dataset_dir: string;
  manifest_path: string | null;
  sample_rate: number;
  f0_method: string;
  total_epochs: number;
  batch_size: number;
  save_every_epoch: number;
  build_faiss_index: boolean;
}

export interface TrainLossPoint {
  epoch: number;
  loss_g: number | null;
  loss_d: number | null;
  mel_loss?: number | null;
}

export interface NeuralTrainJobStatus {
  job_id: string;
  voice_name: string;
  state: TrainJobState;
  current_epoch: number;
  total_epochs: number;
  progress: number;
  loss_g: number | null;
  loss_d: number | null;
  mel_loss?: number | null;
  eta_secs: number | null;
  model_path: string | null;
  index_path: string | null;
  sample_preview_path: string | null;
  message: string;
  warnings: string[];
  loss_history?: TrainLossPoint[];
}

export interface TrainPollOutcome {
  status: NeuralTrainJobStatus;
  registered_asset: CharacterAssetCard | null;
}

export interface NeuralNodeHealth {
  status: string;
  device: string;
  vram_gb: number;
  version: string;
  capabilities: NeuralCapabilities;
}

export interface NeuralNodeStatus {
  configured_url: string;
  fallback_policy: FallbackPolicy;
  reachable: boolean;
  health: NeuralNodeHealth | null;
  error: string | null;
  warnings: string[];
}

export type DiagnosticState = "pass" | "warn" | "fail" | "skipped";

export interface NeuralDiagnosticCheck {
  name: string;
  state: DiagnosticState;
  latency_ms: number;
  detail: string;
}

export interface NeuralDiagnosticsReport {
  configured_url: string;
  fallback_policy: FallbackPolicy;
  reachable: boolean;
  health_latency_ms: number;
  overall_studio_ready: boolean;
  checks: NeuralDiagnosticCheck[];
  health: NeuralNodeHealth | null;
  warnings: string[];
}

export interface AutonomousProgressEvent {
  mode: string;
  stage: string;
  status: string;
  progress: number;
  detail: string;
  elapsed_ms: number;
}

export interface StemAuditionWindow {
  start_sec: number;
  end_sec: number;
  total_duration_sec: number;
  master_wav_b64: string | null;
  vocal_wav_b64: string | null;
  backing_wav_b64: string | null;
  master_peaks: WaveformPeaks | null;
  master_lufs?: number | null;
  vocal_lufs?: number | null;
  backing_lufs?: number | null;
}

export interface AbAuditionWindowBundle {
  start_sec: number;
  end_sec: number;
  a_wav_b64: string;
  b_wav_b64: string;
  a_lufs: number;
  b_lufs: number;
  match_gain_b_db: number;
}

export type AutonomousStageStatus =
  | "completed"
  | "skipped"
  | "degraded"
  | "blocked"
  | "pending_external_action";

export interface AutonomousStepReport {
  stage: string;
  status: AutonomousStageStatus;
  detail: string;
  elapsed_ms: number;
}

export type StudioHarmonyMode =
  | "off"
  | "diatonic_third_above"
  | "diatonic_third_below"
  | "octave_double"
  | "third_and_octave";

export interface StudioHarmonyReport {
  mode: StudioHarmonyMode;
  detected_scale: string;
  scale_confidence: number;
  harmony_gain_db: number;
  stereo_width: number;
  locked_to_backing?: boolean;
}

export interface VocalExpressionReport {
  breath_control: number;
  comp_amount: number;
  presence_db: number;
  breath_frames_attenuated_pct: number;
  air_shelf_boost_db: number;
  comp_threshold_db: number;
  comp_ratio: number;
  plosive_guard?: number;
  plosive_frames_attenuated_pct?: number;
  deesser_amount?: number;
  deesser_max_reduction_db?: number;
}

export type StudioMixProfile =
  | "custom"
  | "clean_studio"
  | "pop_radio"
  | "anime_jpop"
  | "ballad_intimate"
  | "rock_arena";

export interface AutonomousCoverRequest {
  prompt: string;
  song_audio_path: string;
  output_dir: string;
  character_override: string | null;
  song_override: string | null;
  reference_clip_path: string | null;
  raw_source_paths: string[];
  allow_online_lookup: boolean;
  allow_public_sourcing?: boolean;
  allow_auto_train: boolean;
  pre_dereverb?: boolean;
  train_epochs: number | null;
  run_post_qc: boolean;
  harmony_mode?: StudioHarmonyMode;
  harmony_gain_db?: number;
  breath_control?: number;
  comp_amount?: number;
  plosive_guard?: number;
  deesser_amount?: number;
  vocal_deharsh?: number;
  vocal_tuner?: number;
  vocal_formant_shift?: number;
  auto_formant_guard?: boolean;
  mix_profile?: StudioMixProfile;
}

export interface CommunityDownloadOutcome {
  repo_id: string;
  model_path: string;
  model_sha256: string;
  model_bytes: number;
  index_path: string | null;
  index_sha256: string | null;
  index_bytes: number;
  registered_asset: CharacterAssetCard;
  warnings: string[];
}

export interface PublicSourcingOutcome {
  output_dir: string;
  ytdlp_binary: string;
  queries_attempted: number;
  downloaded_files: string[];
  total_duration_sec: number;
  total_bytes: number;
  stopped_reason: string;
  warnings: string[];
}

export interface MasteringQcReport {
  before_lufs: number;
  after_lufs: number;
  before_true_peak_dbtp: number;
  after_true_peak_dbtp: number;
  target_lufs: number;
  true_peak_ceiling_dbtp: number;
  applied_gain_db: number;
  compliant: boolean;
}

export type LoudnessPreset = "spotify" | "apple_music" | "bilibili" | "club" | "custom";

export interface SpectralBandDelta {
  center_hz: number;
  applied_gain_db: number;
}

export interface SpectralMatchReport {
  strength: number;
  max_boost_db: number;
  max_cut_db: number;
  rms_delta_db: number;
  bands: SpectralBandDelta[];
}

export interface MasterExportRequest {
  input_path: string;
  output_path: string;
  format: ExportBitDepth;
  preset: LoudnessPreset;
  target_lufs_override?: number | null;
  true_peak_ceiling_override?: number | null;
  target_sample_rate?: number | null;
  reference_match_path?: string | null;
  reference_match_strength?: number;
}

export interface MasterExportResult {
  output_path: string;
  format: ExportBitDepth;
  preset: LoudnessPreset;
  sample_rate: number;
  channels: number;
  duration_sec: number;
  file_size_bytes: number;
  spectral_match?: SpectralMatchReport | null;
  qc: MasteringQcReport;
}

export interface PhraseTimingShift {
  phrase_id: number;
  start_sec: number;
  end_sec: number;
  detected_lag_ms: number;
  applied_shift_ms: number;
  confidence: number;
}

export interface PhraseAlignmentReport {
  max_shift_ms: number;
  total_phrases: number;
  aligned_phrases: number;
  mean_abs_shift_ms: number;
  max_abs_shift_ms: number;
  phrases: PhraseTimingShift[];
}

export type DelaySyncMode = "free_ms" | "eighth" | "dotted_eighth" | "quarter";

export interface VocalSpaceFxReport {
  stereo_doubler: number;
  delay_throw: number;
  delay_time_ms: number;
  delay_feedback: number;
  delay_sync_mode?: DelaySyncMode;
  detected_bpm?: number | null;
  side_rms_db: number;
  delay_ducked_frames_pct: number;
  max_delay_duck_db: number;
}

export interface VocalRiderReport {
  strength: number;
  target_offset_db: number;
  max_boost_db: number;
  max_cut_db: number;
  avg_abs_ride_db: number;
  active_voiced_pct: number;
}

export interface VocalWarmthReport {
  warmth: number;
  drive: number;
  harmonic_level_db: number;
  auto_makeup_db: number;
}

export interface VocalDeharshReport {
  applied: boolean;
  amount: number;
  tamed_frames: number;
  avg_reduction_db: number;
  max_reduction_db: number;
  peak_resonance_hz: number;
  auto_makeup_db: number;
}

export interface DetectedScale {
  tonic: number;
  mode: "major" | "minor";
  confidence: number;
  label: string;
}

export interface BackingKeyAnalysis {
  scale: DetectedScale;
  a4_hz: number;
  tuning_offset_cents: number;
  tuning_confidence: number;
  chroma: number[];
  analyzed_frames: number;
}

export interface VocalIntonationReport {
  strength: number;
  detected_scale: string;
  scale_confidence: number;
  used_scale_snap: boolean;
  voiced_frames: number;
  corrected_frames: number;
  in_tune_before_pct: number;
  in_tune_after_pct: number;
  mean_abs_correction_cents: number;
  max_abs_correction_cents: number;
  locked_to_backing?: boolean;
  reference_a4_hz?: number;
}

export interface VocalFormantReport {
  formant_shift_semitones: number;
  auto_recommended: boolean;
  source_transpose_semitones: number;
  warped_frames: number;
  avg_envelope_delta_db: number;
  auto_makeup_db: number;
}

export interface VocalBackingRemixResult {
  output_path: string;
  format: ExportBitDepth;
  preset: LoudnessPreset;
  sample_rate: number;
  channels: number;
  duration_sec: number;
  file_size_bytes: number;
  vocal_gain_db: number;
  backing_gain_db: number;
  reverb_wet: number;
  harmony_mode?: StudioHarmonyMode;
  harmony_gain_db?: number;
  harmony_report?: StudioHarmonyReport | null;
  expression_report?: VocalExpressionReport | null;
  spectral_match?: SpectralMatchReport | null;
  timing_alignment?: PhraseAlignmentReport | null;
  space_fx_report?: VocalSpaceFxReport | null;
  mid_side_pocket?: boolean;
  pocket_depth_db?: number;
  vocal_rider_report?: VocalRiderReport | null;
  vocal_warmth_report?: VocalWarmthReport | null;
  vocal_deharsh_report?: VocalDeharshReport | null;
  intonation_report?: VocalIntonationReport | null;
  formant_report?: VocalFormantReport | null;
  mix_profile?: StudioMixProfile;
  backing_key?: BackingKeyAnalysis | null;
  qc: MasteringQcReport;
}

export interface WaveformPitchOverlay {
  num_bins: number;
  duration_seconds: number;
  midi_bins: number[];
  min_midi: number;
  max_midi: number;
  voiced_ratio: number;
  backend: string;
}

export type LocalOnnxExecutionProvider = "auto" | "cpu" | "cuda" | "coreml" | "directml";

export interface OnnxSessionPoolStats {
  enabled: boolean;
  resident_sessions: number;
  resident_bytes: number;
  max_bytes: number;
  hits: number;
  misses: number;
  evictions: number;
}

export interface LocalOnnxStatus {
  compiled_in: boolean;
  enabled: boolean;
  execution_provider: LocalOnnxExecutionProvider;
  ort_dylib_resolved: string | null;
  ort_dylib_exists: boolean;
  separator_model_ready: boolean;
  separator_model_path: string | null;
  rmvpe_model_ready: boolean;
  rmvpe_model_path: string | null;
  contentvec_model_ready: boolean;
  contentvec_model_path: string | null;
  rvc_model_ready: boolean;
  rvc_model_path: string | null;
  rvc_index_ready?: boolean;
  rvc_index_path?: string | null;
  rvc_index_rate?: number;
  session_pool_max_mb?: number;
  prefer_fp16?: boolean;
  bwe_model_ready?: boolean;
  bwe_model_path?: string | null;
  bwe_sample_rate?: number;
  ctc_align_model_ready?: boolean;
  ctc_align_model_path?: string | null;
  ctc_vocab_ready?: boolean;
  ctc_vocab_path?: string | null;
  session_pool?: OnnxSessionPoolStats;
  warnings: string[];
}

export interface AlignedTokenSpan {
  line_index: number;
  token: string;
  start_sec: number;
  end_sec: number;
  confidence: number;
  is_unvoiced_consonant: boolean;
}

export interface ConsonantProtectionSpan {
  start_sec: number;
  end_sec: number;
  token: string;
  confidence: number;
}

export interface LocalOnnxCtcAlignResult {
  parsed_lyrics: ParsedLyrics;
  lrc_text: string;
  srt_text: string;
  ass_text?: string;
  aligned_tokens: AlignedTokenSpan[];
  consonant_mask: ConsonantProtectionSpan[];
  avg_confidence: number;
  frames_processed: number;
  elapsed_ms: number;
  backend: string;
}

export interface ConfigureLocalOnnxPayload {
  enabled: boolean;
  ort_dylib_path: string | null;
  separator_model_path: string | null;
  rmvpe_model_path: string | null;
  contentvec_model_path: string | null;
  rvc_model_path: string | null;
  rvc_index_path?: string | null;
  rvc_index_rate?: number;
  session_pool_max_mb?: number;
  prefer_fp16?: boolean;
  bwe_model_path?: string | null;
  bwe_sample_rate?: number;
  ctc_align_model_path?: string | null;
  ctc_vocab_path?: string | null;
  execution_provider: LocalOnnxExecutionProvider;
}

export interface LiveVcPreviewConfig {
  sample_rate: number;
  block_ms: number;
  context_ms: number;
  crossfade_ms: number;
  vad_threshold_db: number;
  vad_hangover_ms: number;
  semitone_shift: number;
  formant_shift: number;
  index_rate: number;
  rvc_model_path: string | null;
  rvc_index_path: string | null;
  reference_clip_path: string | null;
  fallback_policy: FallbackPolicy;
}

export interface LiveVcChunkResult {
  sample_rate: number;
  num_samples: number;
  audio_pcm16_b64: string;
  vad_active: boolean;
  skipped_silence: boolean;
  input_rms_db: number;
  output_rms_db: number;
  latency_ms: number;
  rtf: number;
  backend_used: string;
  is_studio_neural: boolean;
  warnings: string[];
}

export interface ArchivedStemEntry {
  role: string;
  archive_rel_path: string;
  source_path: string;
  size_bytes: number;
  sha256: string;
}

export interface CoverArchiveRequest {
  title: string;
  character_name?: string | null;
  output_dir: string;
  master_path?: string | null;
  vocal_path?: string | null;
  backing_path?: string | null;
  harmony_path?: string | null;
  backend_used?: string | null;
  executed_tier?: string | null;
  mastering_qc?: MasteringQcReport | null;
  vocal_qc?: VocalQualityReport | null;
  warnings?: string[];
  lyrics_lrc?: string | null;
  lyrics_ass?: string | null;
  create_zip?: boolean;
}

export type DuetVoiceRole = "lead_a" | "lead_b" | "both_duet";
export type DuetRoutingMode =
  | "alternating_phrases"
  | "strict_alternate"
  | "chorus_both";

export type LyricFormat = "lrc" | "srt";
export type LyricSpeakerTag = "lead_a" | "lead_b" | "both_duet";

export interface LyricLine {
  index: number;
  start_sec: number;
  end_sec: number;
  text: string;
  speaker_tag?: LyricSpeakerTag | null;
}

export interface ParsedLyrics {
  format: LyricFormat;
  offset_ms: number;
  duration_sec: number;
  has_speaker_tags: boolean;
  lines: LyricLine[];
}

export interface DuetSegment {
  index: number;
  start_sec: number;
  end_sec: number;
  role: DuetVoiceRole;
  rms_db: number;
  energy_rank: number;
  is_chorus: boolean;
  lyric_text?: string | null;
}

export interface DuetPhrasePlan {
  total_duration_sec: number;
  mode: DuetRoutingMode;
  chorus_threshold_rank: number;
  lead_a_sec: number;
  lead_b_sec: number;
  both_duet_sec: number;
  segments: DuetSegment[];
}

export interface DuetCoverRequest {
  vocal_a_path: string;
  vocal_b_path: string;
  backing_path?: string | null;
  output_dir: string;
  mode?: DuetRoutingMode;
  chorus_rank_threshold?: number;
  duet_pan_width?: number;
  balance_b_db?: number;
  crossfade_ms?: number;
  master_preset?: LoudnessPreset | null;
  master_format?: ExportBitDepth | null;
  lyrics_path?: string | null;
}

export interface DuetCoverOutcome {
  plan: DuetPhrasePlan;
  duet_vocal_path: string;
  master_mix_path?: string | null;
  master_qc?: MasteringQcReport | null;
  vocal_qc: VocalQualityReport;
  warnings: string[];
}

export interface CoverArchiveResult {
  slug: string;
  archive_dir: string;
  report_json_path: string;
  report_md_path: string;
  lyrics_lrc_path?: string | null;
  lyrics_ass_path?: string | null;
  zip_path: string | null;
  zip_size_bytes: number | null;
  stems: ArchivedStemEntry[];
  total_stem_bytes: number;
  created_at_utc: string;
  warnings: string[];
}

export interface AutonomousCoverOutcome {
  plan: VoiceHuntPlan;
  executed_tier: HuntTier;
  completed: boolean;
  backend_used: string;
  vocal_stem_path: string | null;
  backing_stem_path: string | null;
  converted_vocal_path: string | null;
  harmony_stem_path?: string | null;
  harmony_report?: StudioHarmonyReport | null;
  expression_report?: VocalExpressionReport | null;
  mix_profile?: StudioMixProfile;
  vocal_rider_report?: VocalRiderReport | null;
  vocal_warmth_report?: VocalWarmthReport | null;
  vocal_deharsh_report?: VocalDeharshReport | null;
  intonation_report?: VocalIntonationReport | null;
  formant_report?: VocalFormantReport | null;
  space_fx_report?: VocalSpaceFxReport | null;
  backing_key?: BackingKeyAnalysis | null;
  master_mix_path: string | null;
  master_qc?: MasteringQcReport | null;
  qc_report: VocalQualityReport | null;
  sourcing_outcome: PublicSourcingOutcome | null;
  curation_outcome: DatasetCurationOutcome | null;
  train_job: NeuralTrainJobStatus | null;
  registered_asset: CharacterAssetCard | null;
  steps: AutonomousStepReport[];
  warnings: string[];
}

export interface AutonomousDuetRequest {
  song_audio_path: string;
  character_a: string;
  character_b: string;
  song_title?: string | null;
  output_dir: string;
  transpose_a?: number | null;
  transpose_b?: number | null;
  mode: DuetRoutingMode;
  chorus_rank_threshold?: number;
  duet_pan_width?: number;
  balance_b_db?: number;
  crossfade_ms?: number;
  master_preset?: LoudnessPreset | null;
  master_format?: ExportBitDepth | null;
  allow_online_lookup?: boolean;
  lyrics_path?: string | null;
}

export interface AutonomousDuetOutcome {
  character_a: string;
  character_b: string;
  cover_a: AutonomousCoverOutcome;
  cover_b: AutonomousCoverOutcome;
  duet: DuetCoverOutcome;
  warnings: string[];
}

export interface StudioSessionSnapshot {
  schema_version: number;
  saved_at_unix_ms: number;
  active_tab: "qc_patch" | "curate" | "hunter";
  vocal_path: string;
  mode1_backing_path: string;
  capsule_path: string;
  patched_out_path: string;
  remix_vocal_gain_db: number;
  remix_backing_gain_db: number;
  remix_reverb_wet: number;
  remix_harmony_mode: StudioHarmonyMode;
  remix_harmony_gain_db: number;
  master_preset: LoudnessPreset;
  master_format: ExportBitDepth;
  curate_inputs: string[];
  curate_voice_name: string;
  curate_out_dir: string;
  forge_vvoice: boolean;
  curate_dereverb_lead: boolean;
  train_epochs: number;
  hunt_prompt: string;
  hunt_ref_path: string;
  auto_song_path: string;
  auto_out_dir: string;
  auto_raw_sources: string[];
  allow_online: boolean;
  allow_public_sourcing: boolean;
  allow_auto_train: boolean;
  auto_pre_dereverb: boolean;
  auto_harmony_mode: StudioHarmonyMode;
  auto_harmony_gain_db: number;
  batch_queue_character: string;
  batch_queue_items: BatchCoverQueueItem[];
  batch_queue_out_dir: string;
  batch_queue_preset: LoudnessPreset | "none";
}
