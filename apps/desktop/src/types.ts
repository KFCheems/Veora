export type MonitorMode = "original" | "cover" | "vocal_only" | "backing_only";
export type EqBandType = "high_pass24" | "low_shelf" | "peak" | "high_shelf";
export type ExportBitDepth = "wav24" | "wav32f" | "flac24";
export type StageId =
  | "ingest"
  | "separate"
  | "de_reverb"
  | "pitch_extract"
  | "voice_convert"
  | "mix_master";
export type StageStatus =
  | "pending"
  | "running"
  | "cached"
  | "completed"
  | "failed"
  | "cancelled";

export interface EqBandParams {
  enabled: boolean;
  band_type: EqBandType;
  freq_hz: number;
  gain_db: number;
  q: number;
}

export interface MixRackParams {
  monitor_mode: MonitorMode;
  vocal_gain_db: number;
  backing_gain_db: number;
  harmony_gain_db: number;
  dry_wet: number;
  auto_lufs_match: boolean;
  auto_vocal_match_gain_db: number;
  master_target_lufs: number;
  master_trim_db: number;
  true_peak_ceiling_dbtp: number;
  eq_bands: EqBandParams[];
  deesser: {
    enabled: boolean;
    freq_hz: number;
    threshold_db: number;
    max_reduction_db: number;
  };
  compressor: {
    enabled: boolean;
    threshold_db: number;
    ratio: number;
    knee_db: number;
    attack_ms: number;
    release_ms: number;
    makeup_db: number;
  };
  reverb: {
    enabled: boolean;
    pre_delay_ms: number;
    decay_seconds: number;
    damping: number;
    mix: number;
    size: number;
  };
  pocket_ducker: {
    enabled: boolean;
    freq_hz: number;
    depth_db: number;
    threshold_db: number;
  };
}

export type VoiceTargetConfig =
  | { kind: "rvc_model"; model_id: string; index_rate: number; protect: number }
  | {
      kind: "seed_vc_reference";
      reference_blob: string;
      diffusion_steps: number;
      cfg_rate: number;
    }
  | {
      kind: "acoustic_morph";
      reference_blob: string | null;
      formant_shift: number;
    };

export interface PipelineConfig {
  dereverb_strength: number;
  gate_enabled: boolean;
  pitch_method: string;
  semitones: number;
  index_rate: number;
  protect: number;
  formant_shift: number;
  voice_target: VoiceTargetConfig;
  mix_params: MixRackParams;
  force_dsp?: boolean;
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

export interface AlignmentResult {
  lag_samples: number;
  lag_ms: number;
  confidence: number;
}

export interface ReferenceVocalInfo {
  blob_hash: string;
  source_name: string;
  duration_seconds: number;
  snr_db: number;
  median_midi: number | null;
  best_start_sec: number;
  best_end_sec: number;
  peaks: WaveformPeaks;
}

export interface PitchContourData {
  sample_rate: number;
  hop_samples: number;
  original_f0_hz: number[];
  confidence: number[];
  edited_f0_hz: number[];
  source_median_midi: number | null;
  recommended_semitones: number;
}

export interface StageCheckpointRow {
  project_id: string;
  stage_id: string;
  input_fingerprint: string;
  output_manifest_json: string;
  elapsed_ms: number;
  backend_used: string;
  committed_at: string;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  source_name: string;
  source_path: string;
  config: PipelineConfig;
  reference_vocal: ReferenceVocalInfo | null;
  artifacts: {
    ingest_blob: string | null;
    raw_vocal_blob: string | null;
    backing_blob: string | null;
    lead_dry_blob: string | null;
    harmony_blob: string | null;
    converted_vocal_blob: string | null;
    master_blob: string | null;
    hygiene: HygieneReport | null;
    alignment: AlignmentResult | null;
    master_loudness: LoudnessReport | null;
    master_true_peak_dbtp: number | null;
    auto_vocal_match_gain_db: number | null;
    master_trim_db: number | null;
    vocal_peaks: WaveformPeaks | null;
    master_peaks: WaveformPeaks | null;
    backing_peaks: WaveformPeaks | null;
    original_peaks: WaveformPeaks | null;
    pitch: PitchContourData | null;
  };
  checkpoints: StageCheckpointRow[];
  updated_at: string;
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

export interface CrashRecoveryInfo {
  job_id: string;
  project_id: string;
  project_title: string;
  last_stage: string;
  completed_stages: string[];
  updated_at: string;
}

export interface HardwareStatus {
  backend: string;
  device_name: string;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_budget_mb: number;
  audio_backend: string;
  worker_connected: boolean;
  has_torch: boolean;
  has_onnxruntime: boolean;
  has_faiss: boolean;
}

export interface CacheStats {
  blob_count: number;
  total_bytes: number;
}

export interface MeterSnapshot {
  playhead_frame: number;
  playhead_seconds: number;
  duration_seconds: number;
  is_playing: boolean;
  backend_name: string;
  peak_l_db: number;
  peak_r_db: number;
  rms_l_db: number;
  rms_r_db: number;
  true_peak_dbtp: number;
  momentary_lufs: number;
  short_term_lufs: number;
  integrated_lufs: number;
  compressor_gr_db: number;
  deesser_gr_db: number;
  ducker_gr_db: number;
  limiter_gr_db: number;
  stereo_correlation: number;
  spectrum_db: number[];
}

export interface StageProgressEvent {
  job_id: string;
  project_id: string;
  stage: StageId;
  status: StageStatus;
  fraction: number;
  elapsed_ms: number;
  backend: string;
  message: string;
  cache_hit: boolean;
  vram_used_mb: number;
  vram_total_mb: number;
  warnings: string[];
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

export interface BootstrapState {
  project: ProjectSummary | null;
  models: ModelRecord[];
  recoveries: CrashRecoveryInfo[];
  hardware: HardwareStatus;
  cache_stats: CacheStats;
  meter: MeterSnapshot;
  data_dir: string;
}
