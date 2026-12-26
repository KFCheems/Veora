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
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RejectionBreakdown {
    pub too_short: usize,
    pub low_snr: usize,
    pub low_voicing: usize,
    pub hard_clipped: usize,
    pub off_speaker_outlier: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurationConfig {
    pub min_slice_sec: f32,
    pub max_slice_sec: f32,
    pub min_snr_db: f32,
    pub min_voiced_ratio: f32,
    pub max_peak_dbfs: f32,
    /// Minimum cosine similarity (`0.0..=1.0`) to the dominant speaker medoid cluster.
    pub min_speaker_similarity: f32,
    pub separate_vocals: bool,
    pub dereverb_lead: bool,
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
                        accepted: false,
                        reject_reason: Some(SliceRejectReason::TooShort),
                    },
                    buffer: None,
                    embedding: None,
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
                        accepted: false,
                        reject_reason: Some(reason),
                    },
                    buffer: None,
                    embedding: None,
                });
            } else {
                let emb = build_speaker_embedding(&slice_buf);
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
                        accepted: true,
                        reject_reason: None,
                    },
                    buffer: Some(slice_buf),
                    embedding: Some(emb),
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
        candidates.extend(batch.candidates);
    }

    // Medoid-seeded dominant-speaker cosine clustering across all hygiene-passing candidates.
    let valid_indices: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.embedding.as_ref().map(|_| i))
        .collect();

    if valid_indices.len() >= 2 {
        let dim = candidates[valid_indices[0]]
            .embedding
            .as_ref()
            .map_or(CEPSTRAL_BINS + 3, Vec::len);

        // 1. Find highest-density medoid (weighted by positive pairwise cosine affinity).
        let mut best_medoid = valid_indices[0];
        let mut best_affinity = f32::NEG_INFINITY;
        for &i in &valid_indices {
            let ei = candidates[i].embedding.as_ref().unwrap();
            let mut aff = 0.0_f32;
            for &j in &valid_indices {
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

        // 2. Refine centroid over inliers (2 iterations) to resist outlier contamination.
        let mut centroid = candidates[best_medoid].embedding.clone().unwrap();
        for _ in 0..2 {
            let mut acc = vec![0.0_f32; dim];
            let mut w_sum = 0.0_f32;
            for &i in &valid_indices {
                let ei = candidates[i].embedding.as_ref().unwrap();
                let s = cosine_sim(ei, &centroid);
                if s >= cfg.min_speaker_similarity {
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

        // 3. Score every valid candidate against the purified dominant speaker centroid.
        for &i in &valid_indices {
            let sim = cosine_sim(candidates[i].embedding.as_ref().unwrap(), &centroid).max(0.0);
            candidates[i].meta.speaker_similarity = sim;
            if sim < cfg.min_speaker_similarity {
                candidates[i].meta.accepted = false;
                candidates[i].meta.reject_reason = Some(SliceRejectReason::OffSpeakerOutlier);
                candidates[i].buffer = None;
                breakdown.off_speaker_outlier += 1;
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
}
