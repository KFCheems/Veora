//! Automated voice dataset curation and speaker-purity clustering engine.
//!
//! Turns arbitrary raw audio clips (songs, dialogue rips, multi-speaker videos) into a clean,
//! homogeneous single-speaker 48 kHz dataset ready for high-fidelity vocal model training:
//! 1. Optional vocal isolation & de-reverb pre-cleaning (with explicit backend transparency)
//! 2. Energy-based VAD slicing into `min_slice_sec..=max_slice_sec` utterances
//! 3. Per-slice SNR, voicing ratio, and hard-clipping hygiene gating
//! 4. 67-D normalized acoustic voiceprint embedding + medoid-seeded cosine clustering to
//!    automatically reject off-speaker narration, backing singers, and crowd bleed.

use serde::{Deserialize, Serialize};

use crate::{
    dereverb_and_harmony_dsp, extract_f0_yin_fft, extract_voice_fingerprint, linear_to_db,
    separate_stems_dsp, AudioBuffer, DspError, CEPSTRAL_BINS, F0_HOP_SAMPLES,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SliceRejectReason {
    TooShort,
    LowSnr,
    LowVoicing,
    HardClipped,
    OffSpeakerOutlier,
    NearDuplicate,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RejectionBreakdown {
    pub too_short: usize,
    pub low_snr: usize,
    pub low_voicing: usize,
    pub hard_clipped: usize,
    pub off_speaker_outlier: usize,
    #[serde(default)]
    pub near_duplicate: usize,
}

/// Maximum number of dominant speaker clusters discovered in multi-speaker curation.
pub const MAX_DISCOVERED_SPEAKER_CLUSTERS: usize = 4;

fn default_deduplicate_slices() -> bool {
    true
}

fn default_dedup_similarity_threshold() -> f32 {
    0.96
}

/// Summary of a discovered speaker voiceprint cluster in multi-speaker audio feeds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerClusterSummary {
    pub cluster_id: usize,
    pub slice_count: usize,
    pub total_duration_sec: f32,
    pub mean_snr_db: f32,
    pub mean_intra_similarity: f32,
    pub representative_source: String,
    pub representative_start_sec: f32,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurationConfig {
    pub min_slice_sec: f32,
    pub max_slice_sec: f32,
    pub min_snr_db: f32,
    pub min_voiced_ratio: f32,
    pub max_peak_dbfs: f32,
    /// Minimum cosine similarity (`0.0..=1.0`) to the selected speaker medoid cluster.
    pub min_speaker_similarity: f32,
    pub separate_vocals: bool,
    pub dereverb_lead: bool,
    /// When true, prune near-duplicate slices (e.g. repeated choruses or duplicate uploads)
    /// while keeping the highest-purity/highest-SNR take.
    #[serde(default = "default_deduplicate_slices")]
    pub deduplicate_slices: bool,
    /// Similarity threshold (`0.85..=0.999`) for near-duplicate slice pruning.
    #[serde(default = "default_dedup_similarity_threshold")]
    pub dedup_similarity_threshold: f32,
    /// Optional target speaker cluster index (`0` = dominant speaker, `1..3` = secondary speakers).
    /// When `None`, automatically selects dominant cluster `0`.
    #[serde(default)]
    pub target_speaker_cluster: Option<usize>,
}

impl Default for CurationConfig {
    fn default() -> Self {
        Self {
            min_slice_sec: 1.5,
            max_slice_sec: 8.0,
            min_snr_db: 10.0,
            min_voiced_ratio: 0.30,
            max_peak_dbfs: -0.20,
            min_speaker_similarity: 0.72,
            separate_vocals: false,
            dereverb_lead: false,
            deduplicate_slices: default_deduplicate_slices(),
            dedup_similarity_threshold: default_dedup_similarity_threshold(),
            target_speaker_cluster: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedSliceMeta {
    pub id: usize,
    pub source_label: String,
    pub start_sec: f32,
    pub end_sec: f32,
    pub duration_sec: f32,
    pub snr_db: f32,
    pub voiced_ratio: f32,
    pub peak_dbfs: f32,
    pub speaker_similarity: f32,
    #[serde(default)]
    pub speaker_cluster_id: Option<usize>,
    pub accepted: bool,
    pub reject_reason: Option<SliceRejectReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurationReport {
    pub total_input_files: usize,
    pub total_input_sec: f32,
    pub candidate_slices: usize,
    pub accepted_slices: usize,
    pub accepted_duration_sec: f32,
    pub rejected_slices: usize,
    pub rejection_breakdown: RejectionBreakdown,
    pub mean_snr_db: f32,
    pub mean_speaker_similarity: f32,
    #[serde(default)]
    pub selected_cluster_id: usize,
    #[serde(default)]
    pub speaker_clusters: Vec<SpeakerClusterSummary>,
    pub warnings: Vec<String>,
    pub slices: Vec<CuratedSliceMeta>,
}

fn slice_audio(buf: &AudioBuffer, start: usize, end: usize) -> Result<AudioBuffer, DspError> {
    let clamped_start = start.min(buf.num_frames());
    let clamped_end = end.min(buf.num_frames());
    if clamped_end <= clamped_start {
        return Err(DspError::EmptyBuffer);
    }
    let channels: Vec<Vec<f32>> = buf
        .channels
        .iter()
        .map(|ch| ch[clamped_start..clamped_end].to_vec())
        .collect();
    AudioBuffer::from_planar(buf.sample_rate, channels)
}

/// Segment an audio buffer into active vocal utterances bounded by pauses (`>= 240 ms`).
fn vad_slice_ranges(mono: &[f32], sr: u32, min_sec: f32, max_sec: f32) -> Vec<(usize, usize)> {
    let frames = mono.len();
    if frames == 0 {
        return Vec::new();
    }
    let hop = ((sr as usize) / 50).max(160); // 20 ms VAD hop
    let num_hops = frames.div_ceil(hop);
    let mut rms_db = Vec::with_capacity(num_hops);
    for h in 0..num_hops {
        let s = h * hop;
        let e = (s + hop).min(frames);
        let len = (e - s).max(1);
        let sum_sq: f64 = mono[s..e]
            .iter()
            .map(|&x| {
                let v = if x.is_finite() { x as f64 } else { 0.0 };
                v * v
            })
            .sum();
        rms_db.push(linear_to_db((sum_sq / len as f64).sqrt() as f32));
    }

    // Adaptive speech activity threshold anchored to 85th percentile active level.
    let mut sorted = rms_db.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p85 = sorted[(sorted.len() * 85 / 100).min(sorted.len() - 1)];
    let thresh_db = (p85 - 26.0).clamp(-48.0, -24.0);

    let min_pause_hops = 12usize; // 240 ms
    let min_frames = (min_sec.max(0.4) * sr as f32).round() as usize;
    let max_frames = (max_sec.max(min_sec + 0.5) * sr as f32).round() as usize;

    let mut raw_segments = Vec::new();
    let mut in_seg = false;
    let mut seg_start = 0usize;
    let mut silent_run = 0usize;

    for (h, &db) in rms_db.iter().enumerate() {
        if db >= thresh_db {
            if !in_seg {
                in_seg = true;
                seg_start = h * hop;
            }
            silent_run = 0;
        } else if in_seg {
            silent_run += 1;
            if silent_run >= min_pause_hops {
                let seg_end = ((h + 1 - silent_run) * hop).min(frames);
                if seg_end > seg_start {
                    raw_segments.push((seg_start, seg_end));
                }
                in_seg = false;
                silent_run = 0;
            }
        }
    }
    if in_seg {
        raw_segments.push((seg_start, frames));
    }

    // Split overly long segments cleanly at their quietest interior hop.
    let mut out = Vec::new();
    for (mut s, e) in raw_segments {
        while e.saturating_sub(s) > max_frames {
            let search_lo = s + (max_frames * 60 / 100);
            let search_hi = (s + max_frames).min(e);
            let hop_lo = (search_lo / hop).min(num_hops.saturating_sub(1));
            let hop_hi = (search_hi / hop).min(num_hops.saturating_sub(1));
            let mut best_hop = hop_hi;
            let mut best_db = f32::INFINITY;
            for (h_idx, &db) in rms_db.iter().enumerate().take(hop_hi + 1).skip(hop_lo) {
                if db < best_db {
                    best_db = db;
                    best_hop = h_idx;
                }
            }
            let split = (best_hop * hop).clamp(s + min_frames, e);
            if split <= s || split >= e {
                break;
            }
            out.push((s, split));
            s = split;
        }
        if e > s {
            out.push((s, e));
        }
    }
    out
}

fn estimate_slice_metrics(slice: &AudioBuffer) -> (f32, f32, f32, usize) {
    let sr = slice.sample_rate.max(1);
    let frames = slice.num_frames();
    let mono = slice.to_mono_vec();
    let hop = ((sr as usize * F0_HOP_SAMPLES) / 48_000).max(120);
    let num_hops = frames.div_ceil(hop);

    let mut frame_db = Vec::with_capacity(num_hops);
    let mut peak = 0.0_f32;
    let mut clipped = 0usize;

    for h in 0..num_hops {
        let s = h * hop;
        let e = (s + hop).min(frames);
        let len = (e - s).max(1);
        let mut sum_sq = 0.0_f64;
        for i in s..e {
            let m = mono[i];
            let mut non_finite = !m.is_finite();
            if !non_finite {
                sum_sq += (m as f64) * (m as f64);
            }
            let mut ch_max = if non_finite { 1.0 } else { m.abs() };
            for ch in &slice.channels {
                let v = ch[i];
                if !v.is_finite() {
                    non_finite = true;
                    ch_max = ch_max.max(1.0);
                } else {
                    ch_max = ch_max.max(v.abs());
                }
            }
            peak = peak.max(ch_max);
            if non_finite || ch_max >= 0.99 {
                clipped += 1;
            }
        }
        frame_db.push(linear_to_db((sum_sq / len as f64).sqrt() as f32));
    }

    frame_db.sort_by(|a, b| a.total_cmp(b));
    let p90 = frame_db[(frame_db.len() * 90 / 100).min(frame_db.len().saturating_sub(1))];
    let p10 = frame_db[(frame_db.len() * 10 / 100).min(frame_db.len().saturating_sub(1))];
    // Estimate effective SNR: dynamic range above noise floor; for clean continuous studio tones
    // without interior silence, fall back to headroom above -60 dBFS.
    let dynamic_snr = (p90 - p10).max(0.0);
    let floor_snr = if p10 > -36.0 && p90 > -28.0 {
        (p90 + 52.0).max(dynamic_snr)
    } else {
        dynamic_snr
    };

    let pitch = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
    let voiced_frames = pitch
        .f0_hz
        .iter()
        .zip(pitch.confidence.iter())
        .filter(|&(&f, &c)| f > 50.0 && c >= 0.42)
        .count();
    let voiced_ratio = if pitch.f0_hz.is_empty() {
        0.0
    } else {
        voiced_frames as f32 / pitch.f0_hz.len() as f32
    };

    (floor_snr, voiced_ratio, linear_to_db(peak), clipped)
}

/// Build an L2-normalized 67-D acoustic voiceprint embedding from a vocal slice.
fn build_speaker_embedding(slice: &AudioBuffer) -> Vec<f32> {
    let fp = extract_voice_fingerprint(slice);
    let mut emb = Vec::with_capacity(CEPSTRAL_BINS + 3);
    for &c in &fp.cepstral_env {
        emb.push(c);
    }
    while emb.len() < CEPSTRAL_BINS {
        emb.push(0.0);
    }
    // Weight register and spectral brightness so distinct speaker ranges separate cleanly.
    emb.push((fp.register_y - 0.5) * 3.5);
    emb.push((fp.brightness_x - 0.5) * 2.5);
    emb.push((fp.breathiness - 0.35) * 1.5);

    let norm = emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm > 1.0e-6 {
        for v in &mut emb {
            *v /= norm;
        }
    }
    emb
}

#[inline]
fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    dot.clamp(-1.0, 1.0)
}

const DEDUP_BINS: usize = 32;

/// Compact, gain-invariant temporal fingerprint for near-duplicate vocal slice detection.
/// Uses fixed stack arrays (`~260 bytes`) so deduplication adds negligible memory overhead.
#[derive(Debug, Clone, Copy)]
struct TemporalFingerprint {
    rms_env: [f32; DEDUP_BINS],
    zcr_env: [f32; DEDUP_BINS],
    mean_zcr: f32,
}

fn build_temporal_fingerprint(slice: &AudioBuffer) -> TemporalFingerprint {
    let mut rms_env = [0.0_f32; DEDUP_BINS];
    let mut zcr_env = [0.0_f32; DEDUP_BINS];
    let frames = slice.num_frames();
    let ch_count = slice.channels.len();
    if frames == 0 || ch_count == 0 {
        return TemporalFingerprint {
            rms_env,
            zcr_env,
            mean_zcr: 0.0,
        };
    }
    let inv_ch = 1.0_f32 / ch_count as f32;
    let mut zcr_sum = 0.0_f32;

    for b in 0..DEDUP_BINS {
        let start = (b * frames) / DEDUP_BINS;
        let end = ((b + 1) * frames) / DEDUP_BINS;
        let len = end.saturating_sub(start);
        if len == 0 {
            continue;
        }
        let mut sum_sq = 0.0_f64;
        let mut prev = 0.0_f32;
        let mut has_prev = false;
        let mut crossings = 0usize;
        for i in start..end {
            let mut m = 0.0_f32;
            for ch in &slice.channels {
                let v = ch[i];
                if v.is_finite() {
                    m += v;
                }
            }
            m *= inv_ch;
            sum_sq += (m as f64) * (m as f64);
            if has_prev && ((prev >= 0.0 && m < 0.0) || (prev < 0.0 && m >= 0.0)) {
                crossings += 1;
            }
            prev = m;
            has_prev = true;
        }
        rms_env[b] = (sum_sq / len as f64).sqrt() as f32;
        let z = if len > 1 {
            crossings as f32 / (len - 1) as f32
        } else {
            0.0
        };
        zcr_env[b] = z;
        zcr_sum += z;
    }

    let mean_zcr = zcr_sum / DEDUP_BINS as f32;
    let normalize = |arr: &mut [f32; DEDUP_BINS]| {
        let norm = arr.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if norm > 1.0e-6 {
            for v in arr.iter_mut() {
                *v /= norm;
            }
        }
    };
    normalize(&mut rms_env);
    normalize(&mut zcr_env);

    TemporalFingerprint {
        rms_env,
        zcr_env,
        mean_zcr,
    }
}

/// Shift-tolerant (`-1, 0, +1` bin) cosine similarity between two temporal envelopes.
fn shift_tolerant_cosine(a: &[f32; DEDUP_BINS], b: &[f32; DEDUP_BINS]) -> f32 {
    let mut best = -1.0_f32;
    for shift in -1isize..=1isize {
        let (a_start, b_start, len) = if shift < 0 {
            let s = (-shift) as usize;
            (0usize, s, DEDUP_BINS - s)
        } else {
            let s = shift as usize;
            (s, 0usize, DEDUP_BINS - s)
        };
        let mut dot = 0.0_f32;
        let mut na = 0.0_f32;
        let mut nb = 0.0_f32;
        for k in 0..len {
            let va = a[a_start + k];
            let vb = b[b_start + k];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        let denom = (na * nb).sqrt();
        if denom > 1.0e-6 {
            best = best.max((dot / denom).clamp(-1.0, 1.0));
        }
    }
    best
}

fn is_near_duplicate(
    a_dur: f32,
    a_emb: &[f32],
    a_tf: &TemporalFingerprint,
    b_dur: f32,
    b_emb: &[f32],
    b_tf: &TemporalFingerprint,
    threshold: f32,
) -> bool {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.85, 0.999)
    } else {
        default_dedup_similarity_threshold()
    };
    if !a_dur.is_finite() || !b_dur.is_finite() || a_dur <= 1.0e-6 || b_dur <= 1.0e-6 {
        return false;
    }
    let dur_ratio = a_dur.min(b_dur) / a_dur.max(b_dur);
    if dur_ratio < 0.88 {
        return false;
    }
    if !a_tf.mean_zcr.is_finite() || !b_tf.mean_zcr.is_finite() {
        return false;
    }
    if a_tf.mean_zcr > 1.0e-4 && b_tf.mean_zcr > 1.0e-4 {
        let zcr_ratio = a_tf.mean_zcr.min(b_tf.mean_zcr) / a_tf.mean_zcr.max(b_tf.mean_zcr);
        if zcr_ratio < 0.97 {
            return false;
        }
    }
    if cosine_sim(a_emb, b_emb) < thresh {
        return false;
    }
    if shift_tolerant_cosine(&a_tf.rms_env, &b_tf.rms_env) < thresh {
        return false;
    }
    shift_tolerant_cosine(&a_tf.zcr_env, &b_tf.zcr_env) >= thresh
}

/// Curate one or more raw audio inputs into purified single-speaker vocal slices.
pub fn curate_speaker_slices(
    sources: &[(String, AudioBuffer)],
    cfg: &CurationConfig,
) -> Result<(Vec<(CuratedSliceMeta, AudioBuffer)>, CurationReport), DspError> {
    if sources.is_empty() {
        return Err(DspError::EmptyBuffer);
    }

    let mut warnings = Vec::new();
    if cfg.separate_vocals {
        warnings.push(
            "Pre-separation used pure-Rust STFT Mid-Side DSP (for complex studio mixes, pre-separate with BS-RoFormer for maximum dataset purity)."
                .to_string(),
        );
    }
    if cfg.dereverb_lead {
        warnings.push(
            "De-reverb used pure-Rust spectral dereverb DSP (not UVR-DeReverb neural checkpoint)."
                .to_string(),
        );
    }

    struct Candidate {
        meta: CuratedSliceMeta,
        buffer: Option<AudioBuffer>,
        embedding: Option<Vec<f32>>,
        temporal_fp: Option<TemporalFingerprint>,
    }

    struct SourceCurationBatch {
        dur_sec: f32,
        breakdown: RejectionBreakdown,
        candidates: Vec<Candidate>,
    }

    let process_one_source = |label: &str, raw: &AudioBuffer| -> Result<SourceCurationBatch, DspError> {
        let mut local_breakdown = RejectionBreakdown::default();
        let mut local_candidates: Vec<Candidate> = Vec::new();
        if raw.num_frames() == 0 {
            return Ok(SourceCurationBatch {
                dur_sec: 0.0,
                breakdown: local_breakdown,
                candidates: local_candidates,
            });
        }
        let sr = raw.sample_rate.max(1);
        let dur_sec = raw.num_frames() as f32 / sr as f32;

        let owned_cleaned: Option<AudioBuffer> = if cfg.separate_vocals && cfg.dereverb_lead {
            let sep = separate_stems_dsp(raw)?.vocal;
            Some(dereverb_and_harmony_dsp(&sep, 0.55)?.lead_dry)
        } else if cfg.separate_vocals {
            Some(separate_stems_dsp(raw)?.vocal)
        } else if cfg.dereverb_lead {
            Some(dereverb_and_harmony_dsp(raw, 0.55)?.lead_dry)
        } else {
            None
        };
        let cleaned: &AudioBuffer = owned_cleaned.as_ref().unwrap_or(raw);

        let mono = cleaned.to_mono_vec();
        let ranges = vad_slice_ranges(&mono, sr, cfg.min_slice_sec, cfg.max_slice_sec);

        for (s_idx, e_idx) in ranges {
            let start_sec = s_idx as f32 / sr as f32;
            let end_sec = e_idx as f32 / sr as f32;
            let dur = end_sec - start_sec;

            if dur < cfg.min_slice_sec {
                local_breakdown.too_short += 1;
                local_candidates.push(Candidate {
                    meta: CuratedSliceMeta {
                        id: 0,
                        source_label: label.to_string(),
                        start_sec,
                        end_sec,
                        duration_sec: dur,
                        snr_db: 0.0,
                        voiced_ratio: 0.0,
                        peak_dbfs: -120.0,
                        speaker_similarity: 0.0,
                        speaker_cluster_id: None,
                        accepted: false,
                        reject_reason: Some(SliceRejectReason::TooShort),
                    },
                    buffer: None,
                    embedding: None,
                    temporal_fp: None,
                });
                continue;
            }

            let slice_buf = slice_audio(cleaned, s_idx, e_idx)?;
            let (snr_db, voiced_ratio, peak_dbfs, clipped_samples) =
                estimate_slice_metrics(&slice_buf);

            let reject = if clipped_samples >= 12 || peak_dbfs > cfg.max_peak_dbfs {
                local_breakdown.hard_clipped += 1;
                Some(SliceRejectReason::HardClipped)
            } else if snr_db < cfg.min_snr_db {
                local_breakdown.low_snr += 1;
                Some(SliceRejectReason::LowSnr)
            } else if voiced_ratio < cfg.min_voiced_ratio {
                local_breakdown.low_voicing += 1;
                Some(SliceRejectReason::LowVoicing)
            } else {
                None
            };

            if let Some(reason) = reject {
                local_candidates.push(Candidate {
                    meta: CuratedSliceMeta {
                        id: 0,
                        source_label: label.to_string(),
                        start_sec,
                        end_sec,
                        duration_sec: dur,
                        snr_db,
                        voiced_ratio,
                        peak_dbfs,
                        speaker_similarity: 0.0,
                        speaker_cluster_id: None,
                        accepted: false,
                        reject_reason: Some(reason),
                    },
                    buffer: None,
                    embedding: None,
                    temporal_fp: None,
                });
            } else {
                let emb = build_speaker_embedding(&slice_buf);
                let temporal_fp = if cfg.deduplicate_slices {
                    Some(build_temporal_fingerprint(&slice_buf))
                } else {
                    None
                };
                local_candidates.push(Candidate {
                    meta: CuratedSliceMeta {
                        id: 0,
                        source_label: label.to_string(),
                        start_sec,
                        end_sec,
                        duration_sec: dur,
                        snr_db,
                        voiced_ratio,
                        peak_dbfs,
                        speaker_similarity: 1.0,
                        speaker_cluster_id: None,
                        accepted: true,
                        reject_reason: None,
                    },
                    buffer: Some(slice_buf),
                    embedding: Some(emb),
                    temporal_fp,
                });
            }
        }
        Ok(SourceCurationBatch {
            dur_sec,
            breakdown: local_breakdown,
            candidates: local_candidates,
        })
    };

    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(sources.len().max(1));

    let per_source_results: Vec<Result<SourceCurationBatch, DspError>> =
        if worker_count <= 1 || sources.len() < 2 {
            sources
                .iter()
                .map(|(label, raw)| process_one_source(label, raw))
                .collect()
        } else {
            let chunk_size = sources.len().div_ceil(worker_count);
            std::thread::scope(|scope| {
                let handles: Vec<_> = sources
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|(label, raw)| process_one_source(label, raw))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                let mut merged = Vec::with_capacity(sources.len());
                for h in handles {
                    match h.join() {
                        Ok(batch) => merged.extend(batch),
                        Err(_) => {
                            merged.push(Err(DspError::Decode(
                                "parallel curation worker panicked".to_string(),
                            )));
                        }
                    }
                }
                merged
            })
        };

    let mut total_input_sec = 0.0_f32;
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut breakdown = RejectionBreakdown::default();
    for res in per_source_results {
        let batch = res?;
        total_input_sec += batch.dur_sec;
        breakdown.too_short += batch.breakdown.too_short;
        breakdown.low_snr += batch.breakdown.low_snr;
        breakdown.low_voicing += batch.breakdown.low_voicing;
        breakdown.hard_clipped += batch.breakdown.hard_clipped;
        breakdown.off_speaker_outlier += batch.breakdown.off_speaker_outlier;
        breakdown.near_duplicate += batch.breakdown.near_duplicate;
        candidates.extend(batch.candidates);
    }

    // Multi-speaker greedy medoid-peeling cosine clustering across all hygiene-passing candidates.
    let valid_indices: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.embedding.as_ref().map(|_| i))
        .collect();

    let min_sim_thresh = if cfg.min_speaker_similarity.is_finite() {
        cfg.min_speaker_similarity.clamp(0.0, 1.0)
    } else {
        0.72
    };

    let mut selected_cluster_id = 0usize;
    let mut speaker_clusters: Vec<SpeakerClusterSummary> = Vec::new();

    if valid_indices.len() == 1 {
        let idx = valid_indices[0];
        candidates[idx].meta.speaker_cluster_id = Some(0);
        speaker_clusters.push(SpeakerClusterSummary {
            cluster_id: 0,
            slice_count: 1,
            total_duration_sec: candidates[idx].meta.duration_sec,
            mean_snr_db: candidates[idx].meta.snr_db,
            mean_intra_similarity: 1.0,
            representative_source: candidates[idx].meta.source_label.clone(),
            representative_start_sec: candidates[idx].meta.start_sec,
            selected: true,
        });
        if let Some(req_id) = cfg.target_speaker_cluster {
            if req_id > 0 {
                warnings.push(format!(
                    "Requested target_speaker_cluster #{req_id} exceeds discovered clusters (1); falling back to dominant cluster #0."
                ));
            }
        }
    } else if valid_indices.len() >= 2 {
        let dim = candidates[valid_indices[0]]
            .embedding
            .as_ref()
            .map_or(CEPSTRAL_BINS + 3, Vec::len);

        struct RawCluster {
            medoid_idx: usize,
            centroid: Vec<f32>,
            total_dur: f32,
            slice_count: usize,
        }

        let mut unassigned = valid_indices.clone();
        let mut raw_clusters: Vec<RawCluster> = Vec::new();

        while !unassigned.is_empty() && raw_clusters.len() < MAX_DISCOVERED_SPEAKER_CLUSTERS {
            // 1. Find highest-density medoid among remaining unassigned candidates.
            let mut best_medoid = unassigned[0];
            let mut best_affinity = f32::NEG_INFINITY;
            for &i in &unassigned {
                let ei = candidates[i].embedding.as_ref().unwrap();
                let mut aff = 0.0_f32;
                for &j in &unassigned {
                    if i == j {
                        continue;
                    }
                    let ej = candidates[j].embedding.as_ref().unwrap();
                    let s = cosine_sim(ei, ej);
                    if s > 0.55 {
                        aff += s * candidates[j].meta.duration_sec;
                    }
                }
                if aff > best_affinity {
                    best_affinity = aff;
                    best_medoid = i;
                }
            }

            // 2. Refine centroid over unassigned inliers (2 iterations) to resist outlier contamination.
            let mut centroid = candidates[best_medoid].embedding.clone().unwrap();
            for _ in 0..2 {
                let mut acc = vec![0.0_f32; dim];
                let mut w_sum = 0.0_f32;
                for &i in &unassigned {
                    let ei = candidates[i].embedding.as_ref().unwrap();
                    let s = cosine_sim(ei, &centroid);
                    if s >= min_sim_thresh {
                        let w = s * candidates[i].meta.duration_sec;
                        for (a, &v) in acc.iter_mut().zip(ei.iter()) {
                            *a += v * w;
                        }
                        w_sum += w;
                    }
                }
                if w_sum > 1.0e-5 {
                    let norm = acc.iter().map(|&v| v * v).sum::<f32>().sqrt();
                    if norm > 1.0e-6 {
                        for v in &mut acc {
                            *v /= norm;
                        }
                        centroid = acc;
                    }
                }
            }

            // Peel inliers belonging to this cluster (always include medoid to guarantee progress).
            let mut members_dur = 0.0_f32;
            let mut members_count = 0usize;
            let mut next_unassigned = Vec::with_capacity(unassigned.len());
            for &i in &unassigned {
                let sim = cosine_sim(candidates[i].embedding.as_ref().unwrap(), &centroid);
                if i == best_medoid || sim >= min_sim_thresh {
                    members_dur += candidates[i].meta.duration_sec;
                    members_count += 1;
                } else {
                    next_unassigned.push(i);
                }
            }

            raw_clusters.push(RawCluster {
                medoid_idx: best_medoid,
                centroid,
                total_dur: members_dur,
                slice_count: members_count,
            });
            unassigned = next_unassigned;
        }

        // Order clusters deterministically so Cluster #0 is always the dominant speaker by duration.
        raw_clusters.sort_by(|a, b| {
            b.total_dur
                .total_cmp(&a.total_dur)
                .then_with(|| b.slice_count.cmp(&a.slice_count))
                .then_with(|| a.medoid_idx.cmp(&b.medoid_idx))
        });

        // Assign each valid candidate to its closest discovered cluster centroid.
        let k_count = raw_clusters.len();
        let mut cluster_slice_counts = vec![0usize; k_count];
        let mut cluster_dur_sums = vec![0.0_f32; k_count];
        let mut cluster_snr_sums = vec![0.0_f32; k_count];
        let mut cluster_sim_sums = vec![0.0_f32; k_count];

        for &i in &valid_indices {
            let ei = candidates[i].embedding.as_ref().unwrap();
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (cid, rc) in raw_clusters.iter().enumerate() {
                let s = cosine_sim(ei, &rc.centroid);
                if s > best_s {
                    best_s = s;
                    best_c = cid;
                }
            }
            if best_s >= min_sim_thresh {
                candidates[i].meta.speaker_cluster_id = Some(best_c);
                cluster_slice_counts[best_c] += 1;
                cluster_dur_sums[best_c] += candidates[i].meta.duration_sec;
                cluster_snr_sums[best_c] += candidates[i].meta.snr_db;
                cluster_sim_sums[best_c] += best_s.max(0.0);
            }
        }

        // Prune any 0-slice ghost clusters produced by nearest-centroid reassignment and
        // re-order surviving clusters strictly by post-assignment duration so Cluster #0 is
        // guaranteed to be the dominant speaker with dense 0..K IDs.
        let mut surviving_old_ids: Vec<usize> = (0..k_count)
            .filter(|&cid| cluster_slice_counts[cid] > 0)
            .collect();
        if surviving_old_ids.is_empty() {
            surviving_old_ids.push(0);
        } else {
            surviving_old_ids.sort_by(|&a, &b| {
                cluster_dur_sums[b]
                    .total_cmp(&cluster_dur_sums[a])
                    .then_with(|| cluster_slice_counts[b].cmp(&cluster_slice_counts[a]))
                    .then_with(|| a.cmp(&b))
            });
        }

        let new_k = surviving_old_ids.len();
        let mut old_to_new: Vec<Option<usize>> = vec![None; k_count];
        for (new_cid, &old_cid) in surviving_old_ids.iter().enumerate() {
            old_to_new[old_cid] = Some(new_cid);
        }
        for &i in &valid_indices {
            if let Some(old_cid) = candidates[i].meta.speaker_cluster_id {
                candidates[i].meta.speaker_cluster_id = old_to_new.get(old_cid).copied().flatten();
            }
        }

        // Resolve requested target speaker cluster safely against surviving dense clusters.
        selected_cluster_id = match cfg.target_speaker_cluster {
            Some(req_id) if req_id < new_k => req_id,
            Some(req_id) => {
                warnings.push(format!(
                    "Requested target_speaker_cluster #{req_id} exceeds discovered clusters ({new_k}); falling back to dominant cluster #0."
                ));
                0
            }
            None => 0,
        };

        for (new_cid, &old_cid) in surviving_old_ids.iter().enumerate() {
            let cnt = cluster_slice_counts[old_cid];
            let med = &candidates[raw_clusters[old_cid].medoid_idx].meta;
            speaker_clusters.push(SpeakerClusterSummary {
                cluster_id: new_cid,
                slice_count: cnt,
                total_duration_sec: cluster_dur_sums[old_cid],
                mean_snr_db: if cnt > 0 {
                    cluster_snr_sums[old_cid] / cnt as f32
                } else {
                    0.0
                },
                mean_intra_similarity: if cnt > 0 {
                    cluster_sim_sums[old_cid] / cnt as f32
                } else {
                    0.0
                },
                representative_source: med.source_label.clone(),
                representative_start_sec: med.start_sec,
                selected: new_cid == selected_cluster_id,
            });
        }

        // 3. Score every valid candidate against the selected speaker centroid.
        let target_centroid = &raw_clusters[surviving_old_ids[selected_cluster_id]].centroid;
        for &i in &valid_indices {
            let ei = candidates[i].embedding.as_ref().unwrap();
            let sim = cosine_sim(ei, target_centroid).max(0.0);
            candidates[i].meta.speaker_similarity = sim;
            let belongs_elsewhere = new_k >= 2
                && candidates[i]
                    .meta
                    .speaker_cluster_id
                    .is_some_and(|cid| cid != selected_cluster_id);
            if sim < min_sim_thresh || belongs_elsewhere {
                candidates[i].meta.accepted = false;
                candidates[i].meta.reject_reason = Some(SliceRejectReason::OffSpeakerOutlier);
                candidates[i].buffer = None;
                breakdown.off_speaker_outlier += 1;
            }
        }
    }

    // 4. Optional near-duplicate slice pruning (keeps highest speaker purity & SNR take).
    if cfg.deduplicate_slices {
        let mut accepted_order: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if c.meta.accepted && c.embedding.is_some() && c.temporal_fp.is_some() {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        if accepted_order.len() >= 2 {
            accepted_order.sort_by(|&a, &b| {
                let ma = &candidates[a].meta;
                let mb = &candidates[b].meta;
                mb.speaker_similarity
                    .total_cmp(&ma.speaker_similarity)
                    .then_with(|| mb.snr_db.total_cmp(&ma.snr_db))
                    .then_with(|| mb.duration_sec.total_cmp(&ma.duration_sec))
                    .then_with(|| a.cmp(&b))
            });

            let mut kept: Vec<usize> = Vec::with_capacity(accepted_order.len());
            for idx in accepted_order {
                let dup = {
                    let cand = &candidates[idx];
                    let cand_emb = cand.embedding.as_ref().unwrap();
                    let cand_tf = cand.temporal_fp.as_ref().unwrap();
                    kept.iter().any(|&k| {
                        let ref_c = &candidates[k];
                        is_near_duplicate(
                            cand.meta.duration_sec,
                            cand_emb,
                            cand_tf,
                            ref_c.meta.duration_sec,
                            ref_c.embedding.as_ref().unwrap(),
                            ref_c.temporal_fp.as_ref().unwrap(),
                            cfg.dedup_similarity_threshold,
                        )
                    })
                };
                if dup {
                    candidates[idx].meta.accepted = false;
                    candidates[idx].meta.reject_reason = Some(SliceRejectReason::NearDuplicate);
                    candidates[idx].buffer = None;
                    breakdown.near_duplicate += 1;
                } else {
                    kept.push(idx);
                }
            }
        }
    }

    let mut accepted_pairs = Vec::new();
    let mut all_metas = Vec::with_capacity(candidates.len());
    let mut accepted_dur = 0.0_f32;
    let mut snr_sum = 0.0_f32;
    let mut sim_sum = 0.0_f32;

    for (idx, mut c) in candidates.into_iter().enumerate() {
        c.meta.id = idx + 1;
        if c.meta.accepted {
            accepted_dur += c.meta.duration_sec;
            snr_sum += c.meta.snr_db;
            sim_sum += c.meta.speaker_similarity;
            if let Some(buf) = c.buffer.take() {
                accepted_pairs.push((c.meta.clone(), buf));
            }
        }
        all_metas.push(c.meta);
    }

    // Sort exported accepted slices by highest speaker purity first.
    accepted_pairs.sort_by(|a, b| {
        b.0.speaker_similarity
            .total_cmp(&a.0.speaker_similarity)
            .then_with(|| b.0.snr_db.total_cmp(&a.0.snr_db))
    });

    let accepted_count = accepted_pairs.len();
    let candidate_slices = all_metas.len();
    let report = CurationReport {
        total_input_files: sources.len(),
        total_input_sec,
        candidate_slices,
        accepted_slices: accepted_count,
        accepted_duration_sec: accepted_dur,
        rejected_slices: candidate_slices.saturating_sub(accepted_count),
        rejection_breakdown: breakdown,
        mean_snr_db: if accepted_count > 0 {
            snr_sum / accepted_count as f32
        } else {
            0.0
        },
        mean_speaker_similarity: if accepted_count > 0 {
            sim_sum / accepted_count as f32
        } else {
            0.0
        },
        selected_cluster_id,
        speaker_clusters,
        warnings,
        slices: all_metas,
    };

    Ok((accepted_pairs, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn synth_speaker_clip(sr: u32, sec: f32, f0: f32, harmonics: &[(f32, f32)], amp: f32) -> AudioBuffer {
        let n = (sr as f32 * sec) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let mut v = 0.0_f32;
                for &(mult, weight) in harmonics {
                    v += weight * (2.0 * PI * f0 * mult * t).sin();
                }
                amp * v
            })
            .collect();
        AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap()
    }

    #[test]
    fn speaker_clustering_rejects_off_speaker_outlier() {
        let sr = 48_000u32;
        // 4 bright high-soprano slices (dominant speaker)
        let soprano_harm = [(1.0, 0.55), (2.0, 0.40), (3.0, 0.30), (5.0, 0.22), (8.0, 0.15)];
        // 1 deep dark baritone narrator (off-speaker outlier)
        let narrator_harm = [(1.0, 0.85), (2.0, 0.15)];

        let sources = vec![
            ("take1.wav".into(), synth_speaker_clip(sr, 2.2, 440.0, &soprano_harm, 0.25)),
            ("take2.wav".into(), synth_speaker_clip(sr, 2.3, 466.16, &soprano_harm, 0.25)),
            ("take3.wav".into(), synth_speaker_clip(sr, 2.1, 493.88, &soprano_harm, 0.25)),
            ("take4.wav".into(), synth_speaker_clip(sr, 2.2, 415.30, &soprano_harm, 0.25)),
            ("narrator.wav".into(), synth_speaker_clip(sr, 2.2, 110.0, &narrator_harm, 0.25)),
        ];

        let cfg = CurationConfig {
            min_speaker_similarity: 0.78,
            ..Default::default()
        };
        let (accepted, report) = curate_speaker_slices(&sources, &cfg).unwrap();

        assert_eq!(accepted.len(), 4, "expected 4 dominant soprano takes, got {:?}", report.slices);
        assert_eq!(report.rejection_breakdown.off_speaker_outlier, 1);
        assert!(accepted.iter().all(|(m, _)| m.source_label != "narrator.wav"));
    }

    #[test]
    fn rejects_hard_clipped_and_too_short_slices() {
        let sr = 48_000u32;
        let clean = synth_speaker_clip(sr, 2.2, 330.0, &[(1.0, 0.6), (2.0, 0.3)], 0.28);
        let short = synth_speaker_clip(sr, 0.6, 330.0, &[(1.0, 0.6), (2.0, 0.3)], 0.28);
        let mut clipped = synth_speaker_clip(sr, 2.2, 330.0, &[(1.0, 0.6), (2.0, 0.3)], 0.28);
        for ch in &mut clipped.channels {
            for x in ch.iter_mut().take(500) {
                *x = 1.0;
            }
        }

        let sources = vec![
            ("clean.wav".into(), clean),
            ("short.wav".into(), short),
            ("clipped.wav".into(), clipped),
        ];
        let (accepted, report) = curate_speaker_slices(&sources, &CurationConfig::default()).unwrap();

        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].0.source_label, "clean.wav");
        assert_eq!(report.rejection_breakdown.too_short, 1);
        assert_eq!(report.rejection_breakdown.hard_clipped, 1);
    }

    #[test]
    fn curation_rejects_nan_poisoned_slice_without_nan_report() {
        let sr = 48_000u32;
        let clean = synth_speaker_clip(sr, 2.2, 330.0, &[(1.0, 0.6), (2.0, 0.3)], 0.26);
        let mut poisoned = synth_speaker_clip(sr, 2.2, 330.0, &[(1.0, 0.6), (2.0, 0.3)], 0.26);
        for x in poisoned.channels[0].iter_mut().skip(500).take(20) {
            *x = f32::NAN;
        }
        let sources = vec![
            ("clean.wav".into(), clean),
            ("poisoned.wav".into(), poisoned),
        ];
        let (accepted, report) = curate_speaker_slices(&sources, &CurationConfig::default()).unwrap();
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].0.source_label, "clean.wav");
        assert_eq!(report.rejection_breakdown.hard_clipped, 1);
        assert!(report.mean_snr_db.is_finite());
        assert!(report.mean_speaker_similarity.is_finite());
    }

    fn synth_phrase_clip(sr: u32, sec: f32, f0_start: f32, f0_end: f32, env_hz: f32, amp: f32) -> AudioBuffer {
        let n = (sr as f32 * sec) as usize;
        let mut phase = 0.0_f32;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let frac = t / sec.max(1e-6);
                let f0 = f0_start + (f0_end - f0_start) * frac;
                phase += 2.0 * PI * f0 / sr as f32;
                let env = 0.55 + 0.45 * (2.0 * PI * env_hz * t).sin();
                amp * env * (0.60 * phase.sin() + 0.30 * (2.0 * phase).sin() + 0.15 * (3.0 * phase).sin())
            })
            .collect();
        AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap()
    }

    #[test]
    fn near_duplicate_pruner_drops_repeated_chorus_and_keeps_distinct_phrases() {
        let sr = 48_000u32;
        let chorus_a = synth_phrase_clip(sr, 2.4, 330.0, 440.0, 1.5, 0.28);
        // Same repeated chorus re-uploaded with -3 dB gain shift
        let chorus_b = synth_phrase_clip(sr, 2.4, 330.0, 440.0, 1.5, 0.20);
        // Distinct verse phrase by the same speaker (different melody & syllable rhythm)
        let verse = synth_phrase_clip(sr, 2.4, 392.0, 293.66, 3.2, 0.26);

        let sources = vec![
            ("chorus_take1.wav".into(), chorus_a),
            ("chorus_take2.wav".into(), chorus_b),
            ("verse_take1.wav".into(), verse),
        ];

        let cfg = CurationConfig {
            min_speaker_similarity: 0.70,
            deduplicate_slices: true,
            dedup_similarity_threshold: 0.96,
            ..Default::default()
        };
        let (accepted, report) = curate_speaker_slices(&sources, &cfg).unwrap();
        assert_eq!(
            accepted.len(),
            2,
            "expected 1 chorus + 1 verse after deduplication, got {:?}",
            report.slices
        );
        assert_eq!(report.rejection_breakdown.near_duplicate, 1);
        assert!(accepted.iter().any(|(m, _)| m.source_label == "verse_take1.wav"));

        // Disabling deduplication retains all 3 takes.
        let no_dedup_cfg = CurationConfig {
            deduplicate_slices: false,
            ..cfg
        };
        let (all_kept, no_dedup_report) = curate_speaker_slices(&sources, &no_dedup_cfg).unwrap();
        assert_eq!(all_kept.len(), 3);
        assert_eq!(no_dedup_report.rejection_breakdown.near_duplicate, 0);
    }

    #[test]
    fn near_duplicate_pruner_sanitizes_nan_threshold_and_keeps_distinct_pitches() {
        let sr = 48_000u32;
        let harm = [(1.0, 0.6), (2.0, 0.3), (3.0, 0.15)];
        let note_a = synth_speaker_clip(sr, 2.2, 330.0, &harm, 0.26);
        let note_b = synth_speaker_clip(sr, 2.2, 440.0, &harm, 0.26);
        let note_a_dup = synth_speaker_clip(sr, 2.2, 330.0, &harm, 0.22);

        let sources = vec![
            ("e4.wav".into(), note_a),
            ("a4.wav".into(), note_b),
            ("e4_dup.wav".into(), note_a_dup),
        ];
        let cfg = CurationConfig {
            min_speaker_similarity: 0.65,
            deduplicate_slices: true,
            dedup_similarity_threshold: f32::NAN,
            ..Default::default()
        };
        let (accepted, report) = curate_speaker_slices(&sources, &cfg).unwrap();
        assert_eq!(accepted.len(), 2, "distinct pitches E4/A4 must both survive, dup pruned");
        assert_eq!(report.rejection_breakdown.near_duplicate, 1);
        assert!(report.mean_snr_db.is_finite());
        assert!(report.mean_speaker_similarity.is_finite());
    }

    #[test]
    fn red_team_is_near_duplicate_rejects_nan_durations_and_silent_slices() {
        let emb = vec![1.0_f32; CEPSTRAL_BINS + 3];
        let v = 1.0 / (DEDUP_BINS as f32).sqrt();
        let unit_env = [v; DEDUP_BINS];
        let valid_tf = TemporalFingerprint {
            rms_env: unit_env,
            zcr_env: unit_env,
            mean_zcr: 0.02,
        };
        let silent_tf = TemporalFingerprint {
            rms_env: [0.0; DEDUP_BINS],
            zcr_env: [0.0; DEDUP_BINS],
            mean_zcr: 0.0,
        };
        let nan_zcr_tf = TemporalFingerprint {
            rms_env: unit_env,
            zcr_env: unit_env,
            mean_zcr: f32::NAN,
        };

        // IEEE-754 f32::NAN.min(2.0) / f32::NAN.max(2.0) trap must fail closed.
        assert!(!is_near_duplicate(f32::NAN, &emb, &valid_tf, 2.0, &emb, &valid_tf, 0.96));
        assert!(!is_near_duplicate(2.0, &emb, &valid_tf, f32::INFINITY, &emb, &valid_tf, 0.96));
        assert!(!is_near_duplicate(-2.0, &emb, &valid_tf, 2.0, &emb, &valid_tf, 0.96));
        assert!(!is_near_duplicate(2.0, &emb, &nan_zcr_tf, 2.0, &emb, &valid_tf, 0.96));
        assert!(!is_near_duplicate(2.0, &emb, &silent_tf, 2.0, &emb, &silent_tf, 0.96));
    }

    #[test]
    fn multi_speaker_cluster_selector_discovers_two_speakers_and_switches_target_cleanly() {
        let sr = 48_000;
        let bass_harm = [(1.0, 1.0), (2.0, 0.45), (3.0, 0.20), (4.0, 0.08), (5.0, 0.03)];
        let soprano_harm = [(1.0, 0.55), (2.0, 1.0), (3.0, 0.85), (4.0, 0.70), (5.0, 0.50)];

        // 4 distinct slices of Speaker A (deep bass ~120..145 Hz) + 3 distinct slices of Speaker B (bright soprano ~440..510 Hz)
        let sources = vec![
            ("speaker_a_1.wav".into(), synth_speaker_clip(sr, 2.1, 120.0, &bass_harm, 0.24)),
            ("speaker_a_2.wav".into(), synth_speaker_clip(sr, 2.2, 130.0, &bass_harm, 0.24)),
            ("speaker_a_3.wav".into(), synth_speaker_clip(sr, 2.0, 138.0, &bass_harm, 0.24)),
            ("speaker_a_4.wav".into(), synth_speaker_clip(sr, 2.3, 145.0, &bass_harm, 0.24)),
            ("speaker_b_1.wav".into(), synth_speaker_clip(sr, 2.1, 440.0, &soprano_harm, 0.24)),
            ("speaker_b_2.wav".into(), synth_speaker_clip(sr, 2.0, 475.0, &soprano_harm, 0.24)),
            ("speaker_b_3.wav".into(), synth_speaker_clip(sr, 2.2, 510.0, &soprano_harm, 0.24)),
        ];

        let cfg_dom = CurationConfig {
            min_speaker_similarity: 0.78,
            deduplicate_slices: false,
            target_speaker_cluster: None,
            ..Default::default()
        };
        let (acc_0, rep_0) = curate_speaker_slices(&sources, &cfg_dom).unwrap();
        assert!(
            rep_0.speaker_clusters.len() >= 2,
            "expected >=2 discovered speaker clusters, got {:?}",
            rep_0.speaker_clusters
        );
        assert_eq!(rep_0.selected_cluster_id, 0);
        assert!(
            acc_0.iter().all(|(m, _)| m.source_label.starts_with("speaker_a_")),
            "dominant cluster #0 should retain Speaker A: {:?}",
            acc_0.iter().map(|(m, _)| &m.source_label).collect::<Vec<_>>()
        );

        let cfg_second = CurationConfig {
            target_speaker_cluster: Some(1),
            ..cfg_dom
        };
        let (acc_1, rep_1) = curate_speaker_slices(&sources, &cfg_second).unwrap();
        assert_eq!(rep_1.selected_cluster_id, 1);
        assert!(rep_1.speaker_clusters[1].selected);
        assert!(!rep_1.speaker_clusters[0].selected);
        assert!(
            !acc_1.is_empty() && acc_1.iter().all(|(m, _)| m.source_label.starts_with("speaker_b_")),
            "cluster #1 should retain Speaker B: {:?}",
            acc_1.iter().map(|(m, _)| &m.source_label).collect::<Vec<_>>()
        );
    }

    #[test]
    fn red_team_out_of_range_speaker_cluster_falls_back_to_dominant_with_warning() {
        let sr = 48_000;
        let harm = [(1.0, 1.0), (2.0, 0.5), (3.0, 0.25)];
        let sources = vec![
            ("solo_1.wav".into(), synth_speaker_clip(sr, 2.0, 220.0, &harm, 0.24)),
            ("solo_2.wav".into(), synth_speaker_clip(sr, 2.1, 235.0, &harm, 0.24)),
        ];
        let cfg = CurationConfig {
            target_speaker_cluster: Some(99),
            deduplicate_slices: false,
            ..Default::default()
        };
        let (accepted, report) = curate_speaker_slices(&sources, &cfg).unwrap();
        assert_eq!(report.selected_cluster_id, 0);
        assert!(!accepted.is_empty());
        assert!(
            report.warnings.iter().any(|w| w.contains("target_speaker_cluster #99")),
            "expected transparent fallback warning, got {:?}",
            report.warnings
        );
    }

    #[test]
    fn red_team_multi_speaker_clusters_never_emit_zero_slice_ghost_clusters() {
        let sr = 48_000;
        let bass_harm = [(1.0, 1.0), (2.0, 0.35), (3.0, 0.12)];
        let mid_harm = [(1.0, 0.8), (2.0, 0.75), (3.0, 0.45), (4.0, 0.2)];
        let soprano_harm = [(1.0, 0.55), (2.0, 1.0), (3.0, 0.85), (4.0, 0.70), (5.0, 0.50)];
        // Mix of 3 distinct timbres with high similarity threshold to stress cluster peeling + reassignment.
        let sources = vec![
            ("a1.wav".into(), synth_speaker_clip(sr, 2.0, 125.0, &bass_harm, 0.24)),
            ("a2.wav".into(), synth_speaker_clip(sr, 2.1, 132.0, &bass_harm, 0.24)),
            ("m1.wav".into(), synth_speaker_clip(sr, 2.0, 260.0, &mid_harm, 0.24)),
            ("s1.wav".into(), synth_speaker_clip(sr, 2.0, 480.0, &soprano_harm, 0.24)),
            ("s2.wav".into(), synth_speaker_clip(sr, 2.1, 505.0, &soprano_harm, 0.24)),
        ];
        let cfg = CurationConfig {
            min_speaker_similarity: 0.86,
            deduplicate_slices: false,
            ..Default::default()
        };
        let (accepted, report) = curate_speaker_slices(&sources, &cfg).unwrap();
        assert!(!accepted.is_empty());
        assert!(!report.speaker_clusters.is_empty());
        for (idx, cl) in report.speaker_clusters.iter().enumerate() {
            assert_eq!(cl.cluster_id, idx, "cluster IDs must be dense 0..K");
            assert!(
                cl.slice_count > 0,
                "ghost 0-slice cluster detected: {:?}",
                report.speaker_clusters
            );
        }
        // Clusters must be ordered non-increasing by post-assignment duration.
        for w in report.speaker_clusters.windows(2) {
            assert!(
                w[0].total_duration_sec + 1e-4 >= w[1].total_duration_sec,
                "clusters not sorted by duration: {:?}",
                report.speaker_clusters
            );
        }
    }
}
