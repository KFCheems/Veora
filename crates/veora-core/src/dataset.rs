//! Batch raw-audio dataset curation & purified training-slice exporter.
//!
//! Accepts a list of audio files and/or directories, decodes and normalizes them to 48 kHz,
//! runs `veora_dsp::curate_speaker_slices` (VAD slicing + SNR/clipping hygiene + dominant-speaker
//! voiceprint clustering), writes clean 24-bit WAV slices ready for RVC v2 studio training,
//! emits `curation_manifest.json`, and optionally distills a quick `.vvoice` preview capsule.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use veora_dsp::{
    curate_speaker_slices, decode_audio_file, decode_audio_file_streaming_chunks, export_wav,
    extract_f0_yin_fft, resample_buffer, summarize_spectral_ceiling_audit, AudioBuffer,
    CurationConfig, CurationReport, SpectralBandwidthGrade, StreamingChunkConfig,
    StreamingChunkReport, WavBitDepth, INTERNAL_SAMPLE_RATE, SPECTRAL_CEILING_LIMITED_HZ,
};
use veora_nn::{distill_voice_capsule, DistillationReport};

use crate::local_onnx::{enhance_bandwidth_local_onnx, probe_local_onnx, LocalOnnxConfig};
use crate::neural_bridge::{
    probe_neural_node, request_neural_separate, FallbackPolicy, NeuralNodeConfig,
    NeuralSeparateRequest,
};
use crate::CoreError;

const AUDIO_EXTS: &[&str] = &["wav", "flac", "mp3", "ogg", "m4a", "aac"];

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Quantified pre-training readiness tier for a curated voice dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetReadinessGrade {
    /// Score >= 80: clean, cohesive, long enough for studio RVC v2 48k fine-tuning.
    StudioReady,
    /// Score 55..80: usable for training, but review risk flags or adjust epochs/curation.
    UsableWithCaution,
    /// Score < 55: high risk of noisy/overfit/bleed model; re-curate or add cleaner source audio.
    NotRecommended,
}

/// Quantified 0–100 pre-training readiness gate preventing wasted remote GPU training runs on
/// noisy, short, or multi-speaker datasets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetReadinessReport {
    pub score: u8,
    pub grade: DatasetReadinessGrade,
    pub duration_score: u8,
    pub snr_score: u8,
    pub purity_score: u8,
    pub voicing_score: u8,
    pub recommended_epochs: u32,
    pub risks: Vec<String>,
    #[serde(default)]
    pub suggested_config: Option<CurationConfig>,
}

fn lerp_score(val: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    if !val.is_finite() {
        return 0.0;
    }
    if val <= x0 {
        return y0;
    }
    if val >= x1 {
        return y1;
    }
    let t = (val - x0) / (x1 - x0).max(1e-6);
    y0 + t * (y1 - y0)
}

/// Evaluate a curated dataset's readiness (0–100) for studio RVC v2 48k / Seed-VC training.
///
/// Scores accepted clean vocal duration (35%), mean SNR (25%), dominant-speaker cosine purity
/// (25%), and mean voiced ratio (15%), emitting actionable risk warnings and an auto-tuned
/// `CurationConfig` suggestion whenever readiness falls below `75/100`.
pub fn evaluate_dataset_readiness(
    report: &CurationReport,
    current_cfg: Option<&CurationConfig>,
) -> DatasetReadinessReport {
    let dur = if report.accepted_duration_sec.is_finite() {
        report.accepted_duration_sec.max(0.0)
    } else {
        0.0
    };
    let snr = if report.mean_snr_db.is_finite() {
        report.mean_snr_db
    } else {
        0.0
    };
    let sim = if report.mean_speaker_similarity.is_finite() {
        report.mean_speaker_similarity.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut voiced_sum = 0.0_f32;
    let mut voiced_cnt = 0usize;
    for s in &report.slices {
        if s.accepted && s.voiced_ratio.is_finite() {
            voiced_sum += s.voiced_ratio.clamp(0.0, 1.0);
            voiced_cnt += 1;
        }
    }
    let mean_voiced = if voiced_cnt > 0 {
        voiced_sum / voiced_cnt as f32
    } else {
        0.0
    };

    let dur_f = if dur >= 300.0 {
        lerp_score(dur, 300.0, 85.0, 600.0, 100.0)
    } else if dur >= 120.0 {
        lerp_score(dur, 120.0, 65.0, 300.0, 85.0)
    } else if dur >= 30.0 {
        lerp_score(dur, 30.0, 35.0, 120.0, 65.0)
    } else {
        lerp_score(dur, 0.0, 0.0, 30.0, 35.0)
    };
    let snr_f = if snr >= 18.0 {
        lerp_score(snr, 18.0, 80.0, 24.0, 100.0)
    } else if snr >= 12.0 {
        lerp_score(snr, 12.0, 55.0, 18.0, 80.0)
    } else {
        lerp_score(snr, 6.0, 10.0, 12.0, 55.0)
    };
    let purity_f = if sim >= 0.82 {
        lerp_score(sim, 0.82, 80.0, 0.90, 100.0)
    } else if sim >= 0.72 {
        lerp_score(sim, 0.72, 55.0, 0.82, 80.0)
    } else {
        lerp_score(sim, 0.55, 10.0, 0.72, 55.0)
    };
    let voicing_f = if mean_voiced >= 0.45 {
        lerp_score(mean_voiced, 0.45, 75.0, 0.65, 100.0)
    } else {
        lerp_score(mean_voiced, 0.20, 15.0, 0.45, 75.0)
    };

    let mut weighted = 0.35 * dur_f + 0.25 * snr_f + 0.25 * purity_f + 0.15 * voicing_f;
    if let Some(ref sc) = report.spectral_ceiling {
        match sc.grade {
            SpectralBandwidthGrade::NarrowbandUpsampled => {
                weighted = (weighted - 12.0).max(0.0);
            }
            SpectralBandwidthGrade::LossyTranscode => {
                weighted = (weighted - 5.0).max(0.0);
            }
            SpectralBandwidthGrade::StudioFullband | SpectralBandwidthGrade::Unknown => {}
        }
    }
    if report.accepted_slices == 0 || dur < 10.0 {
        weighted = weighted.min(25.0);
    }
    let score = weighted.round().clamp(0.0, 100.0) as u8;
    let grade = if score >= 80 {
        DatasetReadinessGrade::StudioReady
    } else if score >= 55 {
        DatasetReadinessGrade::UsableWithCaution
    } else {
        DatasetReadinessGrade::NotRecommended
    };

    let recommended_epochs = if dur < 60.0 {
        120
    } else if dur < 300.0 {
        200
    } else {
        300
    };

    let mut risks = Vec::new();
    if report.accepted_slices == 0 || dur < 10.0 {
        risks.push(
            "有效干声时长不足 10s，无法支撑高保真 RVC v2 声学收敛，请补充干声或放宽筛选阈值。"
                .to_string(),
        );
    } else if dur < 60.0 {
        risks.push(format!(
            "有效干声仅 {:.1}s（< 1 分钟），高轮数训练易过拟合电音，建议补充素材或将训练轮数控制在 120 epoch 内。",
            dur
        ));
    } else if dur < 180.0 {
        risks.push(format!(
            "有效干声 {:.1}s（建议 3–10 分钟以覆盖完整音域与情感动态）。",
            dur
        ));
    }
    if report.accepted_slices > 0 && snr < 14.0 {
        risks.push(format!(
            "平均信噪比偏低（{:.1} dB < 14 dB），建议开启「前置去混响 + 人声分离」再重筛。",
            snr
        ));
    }
    if report.accepted_slices > 0 && sim < 0.78 {
        risks.push(format!(
            "声纹凝聚度偏低（{:.1}% < 78%），可能混入旁白/和声，建议提高声纹相似度阈值并人工剔除异类切片。",
            sim * 100.0
        ));
    }
    if report.candidate_slices > 0 {
        let clip_ratio =
            report.rejection_breakdown.hard_clipped as f32 / report.candidate_slices as f32;
        if clip_ratio > 0.15 {
            risks.push(format!(
                "削波淘汰率高达 {:.0}%（{} 段），源音频存在明显爆音过载。",
                clip_ratio * 100.0,
                report.rejection_breakdown.hard_clipped
            ));
        }
        let reject_ratio = report.rejected_slices as f32 / report.candidate_slices as f32;
        if reject_ratio > 0.75 && dur < 120.0 {
            risks.push(format!(
                "整体淘汰率 {:.0}% 偏高，可尝试开启前置人声分离/去混响或适度下调 SNR 阈值。",
                reject_ratio * 100.0
            ));
        }
    }

    if let Some(ref sc) = report.spectral_ceiling {
        match sc.grade {
            SpectralBandwidthGrade::NarrowbandUpsampled => {
                risks.push(format!(
                    "高频频谱上限仅 {:.1} kHz（疑似低采样率/假无损升频，受限切片 {:.0}%），48k 炼丹极易缺失泛音气声，建议更换真无损干声或启用神经带宽扩展。",
                    sc.median_cutoff_hz / 1000.0,
                    sc.bandwidth_limited_ratio * 100.0
                ));
            }
            SpectralBandwidthGrade::LossyTranscode => {
                risks.push(format!(
                    "高频频谱上限约 {:.1} kHz（疑似有损 MP3/AAC 砖墙截断，受限切片 {:.0}%），空气感泛音偏弱，建议优先使用无损源或后续带宽扩展。",
                    sc.median_cutoff_hz / 1000.0,
                    sc.bandwidth_limited_ratio * 100.0
                ));
            }
            SpectralBandwidthGrade::StudioFullband | SpectralBandwidthGrade::Unknown => {}
        }
    }

    let suggested_config = if score < 75 {
        let mut tuned = current_cfg.cloned().unwrap_or_default();
        let defaults = CurationConfig::default();
        if !tuned.min_snr_db.is_finite() {
            tuned.min_snr_db = defaults.min_snr_db;
        }
        if !tuned.min_speaker_similarity.is_finite() {
            tuned.min_speaker_similarity = defaults.min_speaker_similarity;
        }
        if !tuned.min_slice_sec.is_finite() {
            tuned.min_slice_sec = defaults.min_slice_sec;
        }
        if !tuned.dedup_similarity_threshold.is_finite() {
            tuned.dedup_similarity_threshold = defaults.dedup_similarity_threshold;
        }
        let mut changed = false;
        if snr < 16.0 || report.rejection_breakdown.low_snr > report.accepted_slices {
            if !tuned.dereverb_lead {
                tuned.dereverb_lead = true;
                changed = true;
            }
            if !tuned.separate_vocals {
                tuned.separate_vocals = true;
                changed = true;
            }
            if dur < 60.0 && tuned.min_snr_db > 8.0 {
                tuned.min_snr_db = 8.0;
                changed = true;
            }
        }
        if sim < 0.80 || report.rejection_breakdown.off_speaker_outlier > 0 {
            if tuned.min_speaker_similarity < 0.80 {
                tuned.min_speaker_similarity = 0.80;
                changed = true;
            }
            if !tuned.separate_vocals {
                tuned.separate_vocals = true;
                changed = true;
            }
        }
        if dur < 60.0 && tuned.min_slice_sec > 1.2 {
            tuned.min_slice_sec = 1.2;
            changed = true;
        }
        if changed {
            Some(tuned)
        } else {
            None
        }
    } else {
        None
    };

    DatasetReadinessReport {
        score,
        grade,
        duration_score: dur_f.round().clamp(0.0, 100.0) as u8,
        snr_score: snr_f.round().clamp(0.0, 100.0) as u8,
        purity_score: purity_f.round().clamp(0.0, 100.0) as u8,
        voicing_score: voicing_f.round().clamp(0.0, 100.0) as u8,
        recommended_epochs,
        risks,
        suggested_config,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchBandBucket {
    pub id: String,
    pub label: String,
    pub midi_min: u8,
    pub midi_max: u8,
    pub voiced_sec: f32,
    pub ratio: f32,
}

/// Pure-Rust pitch-register & vowel/formant balance diagnostic for Mode 2/3 training datasets.
///
/// Helps identify narrow vocal range, high-register sample scarcity (a leading cause of RVC v2 48k
/// high-note cracking), and skewed vowel/spectral timbre before launching GPU fine-tuning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetCoverageReport {
    pub analyzed_slices: usize,
    pub voiced_sec: f32,
    pub min_midi: Option<f32>,
    pub median_midi: Option<f32>,
    pub max_midi: Option<f32>,
    pub min_note: Option<String>,
    pub median_note: Option<String>,
    pub max_note: Option<String>,
    pub span_semitones: f32,
    pub pitch_buckets: Vec<PitchBandBucket>,
    pub high_register_ratio: f32,
    pub high_register_scarce: bool,
    pub warm_formant_ratio: f32,
    pub mid_formant_ratio: f32,
    pub bright_formant_ratio: f32,
    pub vowel_balance_score: u8,
    pub coverage_score: u8,
    pub suggestions: Vec<String>,
}

fn midi_to_note_name(midi: f32) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let rounded = midi.round() as i32;
    let pc = rounded.rem_euclid(12) as usize;
    let oct = rounded.div_euclid(12) - 1;
    format!("{}{}", NAMES[pc], oct)
}

const MIDI_HIST_MIN: f32 = 24.0;
const MIDI_HIST_MAX: f32 = 108.0;
const MIDI_HIST_STEPS_PER_SEMITONE: f32 = 4.0;
const MIDI_HIST_BINS: usize = 337; // ((108 - 24) * 4) + 1 quarter-tone bins (~2.7 KB O(1))

struct CoverageAccumulator {
    analyzed_slices: usize,
    voiced_sec: f32,
    voiced_frames: u64,
    bucket_sec: [f32; 5],
    midi_hist: [u64; MIDI_HIST_BINS],
    warm_energy: f64,
    mid_energy: f64,
    bright_energy: f64,
}

impl Default for CoverageAccumulator {
    fn default() -> Self {
        Self {
            analyzed_slices: 0,
            voiced_sec: 0.0,
            voiced_frames: 0,
            bucket_sec: [0.0; 5],
            midi_hist: [0; MIDI_HIST_BINS],
            warm_energy: 0.0,
            mid_energy: 0.0,
            bright_energy: 0.0,
        }
    }
}

fn midi_hist_quantile(hist: &[u64; MIDI_HIST_BINS], total: u64, q: f64) -> f32 {
    let target = (((total.saturating_sub(1)) as f64) * q).round() as u64;
    let mut cum = 0u64;
    for (idx, &cnt) in hist.iter().enumerate() {
        cum = cum.saturating_add(cnt);
        if cum > target {
            return MIDI_HIST_MIN + idx as f32 / MIDI_HIST_STEPS_PER_SEMITONE;
        }
    }
    MIDI_HIST_MAX
}

impl CoverageAccumulator {
    fn ingest_slice(&mut self, buf: &AudioBuffer) {
        self.analyzed_slices += 1;
        let sr = buf.sample_rate.max(1);
        let n = buf.num_frames();
        if n == 0 || buf.channels.is_empty() {
            return;
        }
        let mut mono = vec![0.0_f32; n];
        let ch_count = buf.channels.len() as f32;
        for ch in &buf.channels {
            for (dst, &s) in mono.iter_mut().zip(ch.iter()) {
                if s.is_finite() {
                    *dst += s / ch_count;
                }
            }
        }

        // 1) Fast 50 Hz YIN F0 histogram across musical vocal registers.
        let hop = (sr / 50).max(1) as usize;
        let frame_sec = hop as f32 / sr as f32;
        let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
        for (&f0, &conf) in track.f0_hz.iter().zip(track.confidence.iter()) {
            if f0.is_finite() && conf.is_finite() && f0 > 55.0 && conf >= 0.45 {
                let midi = 69.0 + 12.0 * (f0 / 440.0).log2();
                if midi.is_finite() && (MIDI_HIST_MIN..=MIDI_HIST_MAX).contains(&midi) {
                    self.voiced_sec += frame_sec;
                    self.voiced_frames = self.voiced_frames.saturating_add(1);
                    let bin = ((midi - MIDI_HIST_MIN) * MIDI_HIST_STEPS_PER_SEMITONE)
                        .round()
                        .clamp(0.0, (MIDI_HIST_BINS - 1) as f32) as usize;
                    self.midi_hist[bin] = self.midi_hist[bin].saturating_add(1);
                    let bucket_idx = if midi < 48.0 {
                        0 // < C3
                    } else if midi < 60.0 {
                        1 // C3..C4
                    } else if midi < 67.0 {
                        2 // C4..G4
                    } else if midi < 72.0 {
                        3 // G4..C5
                    } else {
                        4 // >= C5
                    };
                    self.bucket_sec[bucket_idx] += frame_sec;
                }
            }
        }

        // 2) Single-pass 3-band formant/vowel spectral balance (<800 Hz, 800..2200 Hz, 2200..5500 Hz).
        let two_pi = std::f64::consts::TAU;
        let sr_f = sr as f64;
        let a_warm = 1.0 - (-two_pi * 800.0 / sr_f).exp();
        let a_mid = 1.0 - (-two_pi * 2200.0 / sr_f).exp();
        let a_bright = 1.0 - (-two_pi * 5500.0 / sr_f).exp();
        let mut lp_warm = 0.0_f64;
        let mut lp_mid = 0.0_f64;
        let mut lp_bright = 0.0_f64;

        // Only accumulate energy on active windows above -48 dBFS to ignore silence tails.
        let win = (sr / 50).max(64) as usize;
        for chunk in mono.chunks(win) {
            let mut sq = 0.0_f64;
            for &s in chunk {
                let x = s as f64;
                sq += x * x;
            }
            let rms = (sq / chunk.len().max(1) as f64).sqrt();
            let active = rms >= 0.004;
            for &s in chunk {
                let x = s as f64;
                lp_warm += a_warm * (x - lp_warm);
                lp_mid += a_mid * (x - lp_mid);
                lp_bright += a_bright * (x - lp_bright);
                if active {
                    let b_warm = lp_warm;
                    let b_mid = lp_mid - lp_warm;
                    let b_bright = lp_bright - lp_mid;
                    self.warm_energy += b_warm * b_warm;
                    self.mid_energy += b_mid * b_mid;
                    self.bright_energy += b_bright * b_bright;
                }
            }
        }
    }

    fn finish(self) -> DatasetCoverageReport {
        let bucket_specs: [(&str, &str, u8, u8); 5] = [
            ("low", "< C3", 0, 47),
            ("chest", "C3–C4", 48, 59),
            ("mid", "C4–G4", 60, 66),
            ("high", "G4–C5", 67, 71),
            ("super_high", "≥ C5", 72, 127),
        ];

        let voiced_denom = self.voiced_sec.max(1e-6);
        let pitch_buckets: Vec<PitchBandBucket> = bucket_specs
            .iter()
            .enumerate()
            .map(|(i, &(id, label, midi_min, midi_max))| {
                let sec = self.bucket_sec[i];
                let ratio = if self.voiced_sec > 0.0 {
                    (sec / voiced_denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                PitchBandBucket {
                    id: id.to_string(),
                    label: label.to_string(),
                    midi_min,
                    midi_max,
                    voiced_sec: (sec * 100.0).round() / 100.0,
                    ratio: (ratio * 1000.0).round() / 1000.0,
                }
            })
            .collect();

        let (min_midi, median_midi, max_midi, span_semitones) = if self.voiced_frames == 0 {
            (None, None, None, 0.0)
        } else {
            let p5 = midi_hist_quantile(&self.midi_hist, self.voiced_frames, 0.05);
            let p50 = midi_hist_quantile(&self.midi_hist, self.voiced_frames, 0.50);
            let p95 = midi_hist_quantile(&self.midi_hist, self.voiced_frames, 0.95);
            let span = (p95 - p5).max(0.0);
            (
                Some((p5 * 10.0).round() / 10.0),
                Some((p50 * 10.0).round() / 10.0),
                Some((p95 * 10.0).round() / 10.0),
                (span * 10.0).round() / 10.0,
            )
        };

        let high_sec = self.bucket_sec[3] + self.bucket_sec[4];
        let high_register_ratio = if self.voiced_sec > 0.0 {
            (high_sec / voiced_denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let high_register_scarce = self.voiced_sec > 0.0
            && (high_register_ratio < 0.08 || (self.voiced_sec >= 12.0 && high_sec < 2.0));

        let total_formant = self.warm_energy + self.mid_energy + self.bright_energy;
        let (warm_ratio, mid_ratio, bright_ratio, vowel_balance_score) = if total_formant > 1e-12 {
            let p_w = (self.warm_energy / total_formant).clamp(0.0, 1.0);
            let p_m = (self.mid_energy / total_formant).clamp(0.0, 1.0);
            let p_b = (self.bright_energy / total_formant).clamp(0.0, 1.0);
            let mut entropy = 0.0_f64;
            for p in [p_w, p_m, p_b] {
                if p > 1e-6 {
                    entropy -= p * p.ln();
                }
            }
            let norm_h = (entropy / 3.0_f64.ln()).clamp(0.0, 1.0);
            (
                ((p_w as f32) * 1000.0).round() / 1000.0,
                ((p_m as f32) * 1000.0).round() / 1000.0,
                ((p_b as f32) * 1000.0).round() / 1000.0,
                (norm_h * 100.0).round().clamp(0.0, 100.0) as u8,
            )
        } else {
            (0.0, 0.0, 0.0, 0)
        };

        let span_score = lerp_score(span_semitones, 3.0, 20.0, 16.0, 100.0);
        let high_score = lerp_score(high_register_ratio, 0.0, 15.0, 0.20, 100.0);
        let coverage_score = if self.voiced_sec < 0.2 {
            0
        } else {
            (0.50 * span_score + 0.25 * high_score + 0.25 * vowel_balance_score as f32)
                .round()
                .clamp(0.0, 100.0) as u8
        };

        let mut suggestions = Vec::new();
        if self.voiced_sec < 0.2 {
            suggestions.push(
                "未检测到有效有声基频，请检查输入音频是否为静音、纯伴奏或未成功分离的干声。"
                    .to_string(),
            );
        } else {
            if high_register_scarce {
                suggestions.push(format!(
                    "高音区样本稀缺（G4 及以上仅占 {:.1}%，约 {:.1}s）：RVC v2 48k 翻唱副歌高音易破音或变电音，建议补充 30–60s 高音/强混声/假声副歌干声。",
                    high_register_ratio * 100.0,
                    high_sec
                ));
            }
            if span_semitones < 8.0 {
                suggestions.push(format!(
                    "有效音域跨度较窄（{:.1} 半音）：建议混入不同调式或情绪起伏更大的演唱片段，将音域覆盖拉宽至 12+ 半音。",
                    span_semitones
                ));
            }
            if vowel_balance_score < 60 {
                if bright_ratio < 0.08 {
                    suggestions.push(
                        "高频前元音与齿音能量偏少（< 8%）：模型咬字清晰度可能偏闷，建议补充咬字清晰、高频通透的近场清唱素材。"
                            .to_string(),
                    );
                } else if warm_ratio < 0.12 {
                    suggestions.push(
                        "低频胸声/后元音能量偏少（< 12%）：建议补充中低音区厚实共鸣干声以防模型发虚。"
                            .to_string(),
                    );
                } else {
                    suggestions.push(format!(
                        "元音共振峰分布偏斜（均衡分 {}/100）：建议补充涵盖开/闭元音与不同发声位置的清唱段落。",
                        vowel_balance_score
                    ));
                }
            }
        }

        DatasetCoverageReport {
            analyzed_slices: self.analyzed_slices,
            voiced_sec: (self.voiced_sec * 100.0).round() / 100.0,
            min_midi,
            median_midi,
            max_midi,
            min_note: min_midi.map(midi_to_note_name),
            median_note: median_midi.map(midi_to_note_name),
            max_note: max_midi.map(midi_to_note_name),
            span_semitones,
            pitch_buckets,
            high_register_ratio: (high_register_ratio * 1000.0).round() / 1000.0,
            high_register_scarce,
            warm_formant_ratio: warm_ratio,
            mid_formant_ratio: mid_ratio,
            bright_formant_ratio: bright_ratio,
            vowel_balance_score,
            coverage_score,
            suggestions,
        }
    }
}

/// Analyze MIDI pitch-register distribution and 3-band formant/vowel balance across curated slices.
pub fn analyze_dataset_pitch_and_phoneme_coverage(slices: &[AudioBuffer]) -> DatasetCoverageReport {
    let mut acc = CoverageAccumulator::default();
    for buf in slices {
        acc.ingest_slice(buf);
    }
    acc.finish()
}

/// Aggregated streaming ingest & silence-stripping telemetry for Mode 2/3 long recordings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetStreamingIngestSummary {
    pub total_raw_sec: f32,
    pub active_kept_sec: f32,
    pub silence_stripped_sec: f32,
    pub chunks_emitted: usize,
    pub energy_map: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetCurationOutcome {
    pub voice_name: String,
    pub output_dir: String,
    pub slices_dir: String,
    pub manifest_path: String,
    pub exported_slice_paths: Vec<String>,
    pub vvoice_capsule_path: Option<String>,
    pub vvoice_report: Option<DistillationReport>,
    #[serde(default)]
    pub pre_dereverb_backend: Option<String>,
    #[serde(default)]
    pub bandwidth_extension_backend: Option<String>,
    #[serde(default)]
    pub bandwidth_extended_slices: usize,
    #[serde(default)]
    pub readiness: Option<DatasetReadinessReport>,
    #[serde(default)]
    pub coverage: Option<DatasetCoverageReport>,
    #[serde(default)]
    pub streaming_ingest: Option<DatasetStreamingIngestSummary>,
    pub curation: CurationReport,
}

fn collect_audio_files(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            if let Ok(entries) = fs::read_dir(p) {
                let mut sub: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|ent| ent.path()))
                    .filter(|path| {
                        path.is_file()
                            && path
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|ext| {
                                    AUDIO_EXTS.iter().any(|&ok| ok.eq_ignore_ascii_case(ext))
                                })
                    })
                    .collect();
                sub.sort();
                files.extend(sub);
            }
        }
    }
    files
}

fn concat_top_slices(slices: &[AudioBuffer], max_seconds: f32) -> Result<AudioBuffer, CoreError> {
    let max_frames = (max_seconds * INTERNAL_SAMPLE_RATE as f32).round() as usize;
    let total_frames: usize = slices.iter().map(|s| s.num_frames()).sum();
    let cap = max_frames.min(total_frames);
    let mut left = Vec::with_capacity(cap);
    let mut right = Vec::with_capacity(cap);
    for s in slices {
        let st = s.to_stereo();
        let remaining = max_frames.saturating_sub(left.len());
        if remaining == 0 {
            break;
        }
        let take = st.num_frames().min(remaining);
        left.extend_from_slice(&st.channels[0][..take]);
        right.extend_from_slice(&st.channels[1][..take]);
    }
    Ok(AudioBuffer::from_planar(
        INTERNAL_SAMPLE_RATE,
        vec![left, right],
    )?)
}

/// Batch-curate raw audio files/folders into purified 48 kHz 24-bit training slices + manifest.
pub fn curate_dataset_files(
    inputs: &[PathBuf],
    output_dir: &Path,
    voice_name: &str,
    cfg: &CurationConfig,
    forge_vvoice: bool,
) -> Result<DatasetCurationOutcome, CoreError> {
    curate_dataset_files_with_node(inputs, output_dir, voice_name, cfg, forge_vvoice, None)
}

/// Batch-curate raw audio files/folders with parallel decoding/resampling and optional remote
/// UVR-DeReverb neural pre-cleaning when `cfg.dereverb_lead` is enabled and a GPU neural node
/// with `uvr_dereverb` capability is online.
pub fn curate_dataset_files_with_node(
    inputs: &[PathBuf],
    output_dir: &Path,
    voice_name: &str,
    cfg: &CurationConfig,
    forge_vvoice: bool,
    data_dir: Option<&Path>,
) -> Result<DatasetCurationOutcome, CoreError> {
    curate_dataset_files_with_options(
        inputs,
        output_dir,
        voice_name,
        cfg,
        forge_vvoice,
        data_dir,
        false,
    )
}

/// Batch-curate raw audio files/folders with optional remote UVR-DeReverb pre-cleaning and
/// optional local ONNX neural bandwidth extension (Apollo / FlashSR) targeting only slices
/// below `SPECTRAL_CEILING_LIMITED_HZ` (16.5 kHz).
pub fn curate_dataset_files_with_options(
    inputs: &[PathBuf],
    output_dir: &Path,
    voice_name: &str,
    cfg: &CurationConfig,
    forge_vvoice: bool,
    data_dir: Option<&Path>,
    auto_bwe: bool,
) -> Result<DatasetCurationOutcome, CoreError> {
    let audio_files = collect_audio_files(inputs);
    if audio_files.is_empty() {
        return Err(CoreError::Other(
            "no supported audio files found in input paths".to_string(),
        ));
    }

    let stream_cfg = StreamingChunkConfig::default();
    let decode_one =
        |path: &Path| -> Result<(Vec<(String, AudioBuffer)>, StreamingChunkReport), CoreError> {
            let label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("audio")
                .to_string();
            let (chunks, rep) = decode_audio_file_streaming_chunks(path, &stream_cfg)?;
            if chunks.is_empty() {
                if rep.total_input_sec <= 30.0 {
                    // Preserve short-file silence handling semantics for small inputs.
                    let raw = decode_audio_file(path)?;
                    let normalized = if raw.sample_rate != INTERNAL_SAMPLE_RATE {
                        resample_buffer(&raw, INTERNAL_SAMPLE_RATE)?
                    } else {
                        raw
                    };
                    return Ok((vec![(label, normalized)], rep));
                }
                return Ok((Vec::new(), rep));
            }
            let multi = chunks.len() > 1;
            let mut out = Vec::with_capacity(chunks.len());
            for ch in chunks {
                let normalized = if ch.buffer.sample_rate != INTERNAL_SAMPLE_RATE {
                    resample_buffer(&ch.buffer, INTERNAL_SAMPLE_RATE)?
                } else {
                    ch.buffer
                };
                let chunk_label = if multi {
                    format!("{label}#c{:02}@{}s", ch.chunk_index + 1, ch.start_sec.round() as u64)
                } else {
                    label.clone()
                };
                out.push((chunk_label, normalized));
            }
            Ok((out, rep))
        };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(audio_files.len());

    let per_file_decoded: Vec<(Vec<(String, AudioBuffer)>, StreamingChunkReport)> =
        if workers <= 1 || audio_files.len() < 2 {
            let mut out = Vec::with_capacity(audio_files.len());
            for path in &audio_files {
                out.push(decode_one(path)?);
            }
            out
        } else {
            let chunk_size = audio_files.len().div_ceil(workers);
            let batches = std::thread::scope(|scope| {
                let handles: Vec<_> = audio_files
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|p| decode_one(p))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                let mut merged = Vec::with_capacity(audio_files.len());
                for h in handles {
                    match h.join() {
                        Ok(b) => merged.extend(b),
                        Err(_) => merged.push(Err(CoreError::Other(
                            "parallel dataset decode worker panicked".to_string(),
                        ))),
                    }
                }
                merged
            });
            let mut out = Vec::with_capacity(audio_files.len());
            for item in batches {
                out.push(item?);
            }
            out
        };

    let mut decoded_sources: Vec<(String, AudioBuffer)> = Vec::new();
    let mut total_raw_sec = 0.0_f32;
    let mut active_kept_sec = 0.0_f32;
    let mut silence_stripped_sec = 0.0_f32;
    let mut chunks_emitted = 0usize;
    let mut raw_energy_bins: Vec<f32> = Vec::new();
    for (chunks, rep) in per_file_decoded {
        decoded_sources.extend(chunks);
        total_raw_sec += rep.total_input_sec;
        active_kept_sec += rep.active_kept_sec;
        silence_stripped_sec += rep.silence_stripped_sec;
        chunks_emitted += rep.chunks_emitted;
        raw_energy_bins.extend(rep.energy_map);
    }
    if decoded_sources.is_empty() {
        return Err(CoreError::Other(
            "all input audio files contained only silence below -46 dBFS".to_string(),
        ));
    }
    let energy_map = if raw_energy_bins.len() <= 64 {
        raw_energy_bins
    } else {
        let bins = 64usize;
        (0..bins)
            .map(|b| {
                let s = (b * raw_energy_bins.len()) / bins;
                let e = (((b + 1) * raw_energy_bins.len()) / bins)
                    .max(s + 1)
                    .min(raw_energy_bins.len());
                raw_energy_bins[s..e]
                    .iter()
                    .copied()
                    .fold(0.0_f32, f32::max)
            })
            .collect()
    };
    let streaming_ingest = Some(DatasetStreamingIngestSummary {
        total_raw_sec: (total_raw_sec * 100.0).round() / 100.0,
        active_kept_sec: (active_kept_sec * 100.0).round() / 100.0,
        silence_stripped_sec: (silence_stripped_sec * 100.0).round() / 100.0,
        chunks_emitted,
        energy_map,
    });

    let mut effective_cfg = cfg.clone();
    let mut pre_dereverb_backend: Option<String> = None;
    let mut extra_warnings: Vec<String> = Vec::new();

    if cfg.dereverb_lead {
        if let Some(dd) = data_dir {
            let node_cfg = NeuralNodeConfig::load(dd).unwrap_or_default();
            let status = probe_neural_node(&node_cfg);
            let has_uvr_dereverb = status.reachable
                && status
                    .health
                    .as_ref()
                    .is_some_and(|h| h.capabilities.uvr_dereverb);
            if has_uvr_dereverb {
                let tmp_guard = TempDirGuard(std::env::temp_dir().join(format!(
                    "veora_curate_dereverb_{}",
                    uuid::Uuid::new_v4().simple()
                )));
                fs::create_dir_all(&tmp_guard.0)?;
                for (idx, (_label, buf)) in decoded_sources.iter_mut().enumerate() {
                    let item_dir = tmp_guard.0.join(format!("item_{idx:04}"));
                    fs::create_dir_all(&item_dir)?;
                    let in_wav = item_dir.join("raw.wav");
                    export_wav(buf, &in_wav, WavBitDepth::Float32, INTERNAL_SAMPLE_RATE)?;
                    let resp = request_neural_separate(
                        &node_cfg,
                        &NeuralSeparateRequest {
                            input_wav_path: in_wav.to_string_lossy().into_owned(),
                            output_dir: item_dir.to_string_lossy().into_owned(),
                            model: "uvr-dereverb".to_string(),
                        },
                    )?;
                    let dry_raw = decode_audio_file(Path::new(&resp.vocal_path))?;
                    *buf = if dry_raw.sample_rate != INTERNAL_SAMPLE_RATE {
                        resample_buffer(&dry_raw, INTERNAL_SAMPLE_RATE)?
                    } else {
                        dry_raw
                    };
                    extra_warnings.extend(resp.warnings);
                }
                effective_cfg.dereverb_lead = false;
                pre_dereverb_backend = Some("uvr-dereverb-neural".to_string());
            } else {
                let reason = if !status.reachable {
                    format!(
                        "remote neural node ({}) unreachable",
                        status.configured_url
                    )
                } else {
                    format!(
                        "remote neural node ({}) does not advertise uvr_dereverb capability",
                        status.configured_url
                    )
                };
                if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                    return Err(CoreError::Other(format!(
                        "StrictStudio policy blocked --pre-dereverb pure-Rust spectral fallback: {reason}"
                    )));
                }
                pre_dereverb_backend = Some("dsp-spectral-dereverb-v1".to_string());
                extra_warnings.push(format!(
                    "Pre-DeReverb fell back to pure-Rust spectral dereverb ({reason}); connect a GPU node with UVR-DeReverb for studio-grade dry vocal cleaning."
                ));
            }
        } else {
            pre_dereverb_backend = Some("dsp-spectral-dereverb-v1".to_string());
        }
    }

    let (mut accepted_pairs, mut curation) =
        curate_speaker_slices(&decoded_sources, &effective_cfg)?;
    if !extra_warnings.is_empty() {
        curation.warnings.extend(extra_warnings);
    }

    let mut bandwidth_extension_backend: Option<String> = None;
    let mut bandwidth_extended_slices: usize = 0;
    if auto_bwe && !accepted_pairs.is_empty() {
        let limited_count = accepted_pairs
            .iter()
            .filter(|(m, _)| {
                m.effective_cutoff_hz
                    .is_some_and(|c| c.is_finite() && c > 0.0 && c < SPECTRAL_CEILING_LIMITED_HZ)
            })
            .count();
        if limited_count > 0 {
            let onnx_cfg = data_dir
                .and_then(|d| LocalOnnxConfig::load(d).ok())
                .unwrap_or_default();
            let onnx_status = probe_local_onnx(&onnx_cfg);
            let strict_studio = data_dir
                .and_then(|d| NeuralNodeConfig::load(d).ok())
                .is_some_and(|nc| nc.fallback_policy == FallbackPolicy::StrictStudio);
            if onnx_status.can_run_bwe() {
                let slice_idx_by_id: std::collections::HashMap<usize, usize> = curation
                    .slices
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.id, idx))
                    .collect();
                let mut refreshed_cutoffs = Vec::with_capacity(accepted_pairs.len());
                for (meta, buf) in &mut accepted_pairs {
                    let needs_bwe = meta.effective_cutoff_hz.is_some_and(|c| {
                        c.is_finite() && c > 0.0 && c < SPECTRAL_CEILING_LIMITED_HZ
                    });
                    if needs_bwe {
                        match enhance_bandwidth_local_onnx(buf, &onnx_cfg) {
                            Ok(res) => {
                                *buf = res.audio;
                                let new_cutoff = if res.output_cutoff_hz.is_finite()
                                    && res.output_cutoff_hz > 0.0
                                {
                                    Some(res.output_cutoff_hz)
                                } else {
                                    meta.effective_cutoff_hz
                                };
                                meta.effective_cutoff_hz = new_cutoff;
                                if let Some(&slice_idx) = slice_idx_by_id.get(&meta.id) {
                                    curation.slices[slice_idx].effective_cutoff_hz = new_cutoff;
                                }
                                bandwidth_extension_backend = Some(res.backend);
                                bandwidth_extended_slices += 1;
                            }
                            Err(err) => {
                                if strict_studio {
                                    return Err(CoreError::Other(format!(
                                        "StrictStudio policy blocked fallback after Local ONNX BWE failed on slice #{}: {err}",
                                        meta.id
                                    )));
                                }
                                curation.warnings.push(format!(
                                    "Local ONNX BWE failed on slice #{}: {err}; kept original slice.",
                                    meta.id
                                ));
                            }
                        }
                    }
                    if let Some(c) = meta.effective_cutoff_hz {
                        if c.is_finite() && c > 0.0 {
                            refreshed_cutoffs.push(c);
                        }
                    }
                }
                if bandwidth_extended_slices > 0 {
                    curation.spectral_ceiling =
                        summarize_spectral_ceiling_audit(&refreshed_cutoffs);
                }
            } else {
                let reason = onnx_status
                    .warnings
                    .first()
                    .cloned()
                    .unwrap_or_else(|| {
                        "local ONNX Apollo/FlashSR BWE checkpoint is not configured".to_string()
                    });
                if strict_studio {
                    return Err(CoreError::Other(format!(
                        "StrictStudio policy blocked --auto-bwe for {limited_count} bandwidth-limited slice(s): {reason}"
                    )));
                }
                curation.warnings.push(format!(
                    "Auto-BWE skipped for {limited_count} bandwidth-limited slice(s) (<16.5 kHz) because local ONNX Apollo/FlashSR is not ready ({reason}); kept original slices unmodified."
                ));
            }
        }
    }

    let slices_dir = output_dir.join("slices");
    fs::create_dir_all(&slices_dir)?;

    let mut exported_slice_paths = Vec::with_capacity(accepted_pairs.len());
    let mut accepted_bufs = if forge_vvoice {
        Vec::with_capacity(accepted_pairs.len())
    } else {
        Vec::new()
    };
    let mut coverage_acc = CoverageAccumulator::default();

    for (idx, (meta, buf)) in accepted_pairs.into_iter().enumerate() {
        let sim_pct = (meta.speaker_similarity * 100.0).round() as u32;
        let snr_int = meta.snr_db.round().max(0.0) as u32;
        let fname = format!("{:04}_sim{:03}_snr{:02}.wav", idx + 1, sim_pct, snr_int);
        let out_path = slices_dir.join(fname);
        export_wav(&buf, &out_path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
        exported_slice_paths.push(out_path.to_string_lossy().into_owned());
        coverage_acc.ingest_slice(&buf);
        if forge_vvoice {
            accepted_bufs.push(buf);
        }
    }
    let coverage = Some(coverage_acc.finish());

    let mut vvoice_capsule_path = None;
    let mut vvoice_report = None;
    if forge_vvoice && !accepted_bufs.is_empty() {
        let combined = concat_top_slices(&accepted_bufs, 30.0)?;
        let (capsule, report) = distill_voice_capsule(&combined, voice_name, false)?;
        let safe_name: String = voice_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let cap_path = output_dir.join(format!("{safe_name}.vvoice"));
        capsule.save_to_file(&cap_path)?;
        vvoice_capsule_path = Some(cap_path.to_string_lossy().into_owned());
        vvoice_report = Some(report);
        curation.warnings.push(
            "Distilled .vvoice is a lightweight pure-Rust preview capsule (~62 KB); feed the exported slices/ folder to RVC v2 TITAN-48k for studio-grade vocal cloning."
                .to_string(),
        );
    }

    let manifest_path = output_dir.join("curation_manifest.json");
    let outcome = DatasetCurationOutcome {
        voice_name: voice_name.to_string(),
        output_dir: output_dir.to_string_lossy().into_owned(),
        slices_dir: slices_dir.to_string_lossy().into_owned(),
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        exported_slice_paths,
        vvoice_capsule_path,
        vvoice_report,
        pre_dereverb_backend,
        bandwidth_extension_backend,
        bandwidth_extended_slices,
        readiness: Some(evaluate_dataset_readiness(&curation, Some(cfg))),
        coverage,
        streaming_ingest,
        curation,
    };

    write_manifest_atomic(&manifest_path, &outcome)?;
    Ok(outcome)
}

fn write_manifest_atomic(manifest_path: &Path, outcome: &DatasetCurationOutcome) -> Result<(), CoreError> {
    let manifest_parent = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp_manifest = manifest_parent.join(format!(
        ".curation_manifest.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let serialized = serde_json::to_string_pretty(outcome)?;
    if let Err(e) = fs::write(&tmp_manifest, serialized) {
        let _ = fs::remove_file(&tmp_manifest);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&tmp_manifest, manifest_path) {
        let _ = fs::remove_file(&tmp_manifest);
        return Err(e.into());
    }
    Ok(())
}

/// Manually prune user-rejected slices out of a curated dataset's `slices/` directory before
/// submitting to remote GPU `/v1/train`.
///
/// Security: every path in `excluded_slice_paths` must be an existing file strictly inside the
/// manifest's canonical `slices_dir` and registered in `exported_slice_paths` (blocks path
/// traversal). Excluded files are safely moved into `{output_dir}/slices_excluded/` rather than
/// permanently deleted, and `curation_manifest.json` is atomically rewritten with updated metrics.
pub fn prune_curated_dataset_slices(
    manifest_path: &Path,
    excluded_slice_paths: &[String],
) -> Result<DatasetCurationOutcome, CoreError> {
    let raw = fs::read_to_string(manifest_path)?;
    let mut outcome: DatasetCurationOutcome = serde_json::from_str(&raw)?;
    if excluded_slice_paths.is_empty() {
        return Ok(outcome);
    }

    let slices_dir = PathBuf::from(&outcome.slices_dir);
    let canon_slices_dir = fs::canonicalize(&slices_dir).map_err(|e| {
        CoreError::Other(format!(
            "curated slices directory '{}' not accessible: {e}",
            slices_dir.display()
        ))
    })?;
    let excluded_dir = PathBuf::from(&outcome.output_dir).join("slices_excluded");

    let mut exported_index: std::collections::HashMap<PathBuf, usize> =
        std::collections::HashMap::with_capacity(outcome.exported_slice_paths.len());
    for (idx, ep) in outcome.exported_slice_paths.iter().enumerate() {
        if let Ok(canon_ep) = fs::canonicalize(ep) {
            exported_index.insert(canon_ep, idx);
        }
    }

    let mut targets_to_remove: Vec<(usize, PathBuf)> = Vec::new();
    let mut seen_positions = std::collections::HashSet::with_capacity(excluded_slice_paths.len());
    for raw_target in excluded_slice_paths {
        let p = PathBuf::from(raw_target.trim());
        let canon = fs::canonicalize(&p).map_err(|e| {
            CoreError::Other(format!("invalid excluded slice path '{}': {e}", raw_target))
        })?;
        if !canon.starts_with(&canon_slices_dir) || canon == canon_slices_dir {
            return Err(CoreError::Other(format!(
                "refusing to prune path outside curated slices_dir: '{}'",
                raw_target
            )));
        }
        let Some(&pos) = exported_index.get(&canon) else {
            return Err(CoreError::Other(format!(
                "path '{}' is not registered in curated exported_slice_paths",
                raw_target
            )));
        };
        if seen_positions.insert(pos) {
            targets_to_remove.push((pos, canon));
        }
    }

    if targets_to_remove.is_empty() {
        return Ok(outcome);
    }
    if targets_to_remove.len() >= outcome.exported_slice_paths.len() {
        return Err(CoreError::Other(
            "cannot exclude all curated slices; at least 1 clean slice must remain for training"
                .to_string(),
        ));
    }

    fs::create_dir_all(&excluded_dir)?;
    let mut excluded_indices = std::collections::HashSet::with_capacity(targets_to_remove.len());
    for (idx, canon_src) in targets_to_remove {
        let fname = canon_src
            .file_name()
            .ok_or_else(|| CoreError::Other("slice path missing file name".to_string()))?;
        let dest = excluded_dir.join(fname);
        if fs::rename(&canon_src, &dest).is_err() {
            fs::copy(&canon_src, &dest)?;
            fs::remove_file(&canon_src)?;
        }
        excluded_indices.insert(idx);
    }

    // Update exported_slice_paths and corresponding accepted flags in curation.slices
    let mut new_exported = Vec::with_capacity(outcome.exported_slice_paths.len());
    for (i, path_str) in outcome.exported_slice_paths.iter().enumerate() {
        if !excluded_indices.contains(&i) {
            new_exported.push(path_str.clone());
        }
    }
    outcome.exported_slice_paths = new_exported;

    let mut accepted_cursor = 0usize;
    let mut kept_dur = 0.0_f32;
    let mut snr_sum = 0.0_f32;
    let mut sim_sum = 0.0_f32;
    let mut kept_count = 0usize;
    let mut kept_cutoffs = Vec::new();
    for slice in &mut outcome.curation.slices {
        if slice.accepted {
            if excluded_indices.contains(&accepted_cursor) {
                slice.accepted = false;
            } else {
                kept_dur += slice.duration_sec;
                snr_sum += slice.snr_db;
                sim_sum += slice.speaker_similarity;
                if let Some(cutoff) = slice.effective_cutoff_hz {
                    if cutoff.is_finite() && cutoff > 0.0 {
                        kept_cutoffs.push(cutoff);
                    }
                }
                kept_count += 1;
            }
            accepted_cursor += 1;
        }
    }
    outcome.curation.accepted_slices = kept_count;
    outcome.curation.rejected_slices = outcome
        .curation
        .candidate_slices
        .saturating_sub(kept_count);
    outcome.curation.accepted_duration_sec = kept_dur;
    outcome.curation.mean_snr_db = if kept_count > 0 {
        snr_sum / kept_count as f32
    } else {
        0.0
    };
    outcome.curation.mean_speaker_similarity = if kept_count > 0 {
        sim_sum / kept_count as f32
    } else {
        0.0
    };
    outcome.curation.spectral_ceiling = summarize_spectral_ceiling_audit(&kept_cutoffs);
    outcome.readiness = Some(evaluate_dataset_readiness(&outcome.curation, None));
    if outcome.exported_slice_paths.len() <= 200 {
        let mut acc = CoverageAccumulator::default();
        for p in &outcome.exported_slice_paths {
            if let Ok(buf) = decode_audio_file(Path::new(p)) {
                acc.ingest_slice(&buf);
            }
        }
        outcome.coverage = Some(acc.finish());
    }

    write_manifest_atomic(manifest_path, &outcome)?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn curates_batch_directory_exports_wavs_manifest_and_vvoice() {
        let tmp = std::env::temp_dir().join(format!("veora_curate_test_{}", uuid::Uuid::new_v4()));
        let in_dir = tmp.join("raw");
        let out_dir = tmp.join("curated");
        fs::create_dir_all(&in_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        let write_tone = |name: &str, f0: f32, harmonics: &[(f32, f32)]| {
            let n = (sr as f32 * 2.1) as usize;
            let samples: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    let mut v = 0.0_f32;
                    for &(m, w) in harmonics {
                        v += w * (2.0 * PI * f0 * m * t).sin();
                    }
                    0.26 * v
                })
                .collect();
            let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
            export_wav(&buf, &in_dir.join(name), WavBitDepth::Int24, sr).unwrap();
        };

        let main_h = [(1.0, 0.55), (2.0, 0.40), (3.0, 0.25), (6.0, 0.18)];
        let other_h = [(1.0, 0.90), (2.0, 0.10)];
        write_tone("01_soprano.wav", 440.0, &main_h);
        write_tone("02_soprano.wav", 466.16, &main_h);
        write_tone("03_soprano.wav", 493.88, &main_h);
        write_tone("04_narrator.wav", 105.0, &other_h);

        let cfg = CurationConfig {
            min_speaker_similarity: 0.78,
            ..Default::default()
        };
        let outcome =
            curate_dataset_files(&[in_dir], &out_dir, "TestStar", &cfg, true).unwrap();

        assert_eq!(outcome.curation.accepted_slices, 3);
        assert_eq!(outcome.curation.rejection_breakdown.off_speaker_outlier, 1);
        assert_eq!(outcome.exported_slice_paths.len(), 3);
        assert!(Path::new(&outcome.manifest_path).is_file());
        let cap_path = outcome.vvoice_capsule_path.as_deref().unwrap();
        assert!(Path::new(cap_path).is_file());
        veora_nn::VoiceDnaCapsule::load_from_file(Path::new(cap_path)).unwrap();

        // Test manual slice pruning with duplicate input entries (idempotent, atomic manifest, zero .tmp leftovers)
        let to_prune = outcome.exported_slice_paths[0].clone();
        let pruned = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &[to_prune.clone(), to_prune.clone()],
        )
        .unwrap();
        assert_eq!(pruned.exported_slice_paths.len(), 2);
        assert_eq!(pruned.curation.accepted_slices, 2);
        let leftover_tmps: Vec<_> = fs::read_dir(&out_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "atomic manifest rewrite must leave zero .tmp files");
        assert!(!Path::new(&to_prune).exists(), "pruned slice must be moved out of slices/");
        let moved = out_dir
            .join("slices_excluded")
            .join(Path::new(&to_prune).file_name().unwrap());
        assert!(moved.is_file(), "pruned slice should be preserved in slices_excluded/");

        // Persisted manifest on disk must match
        let reloaded: DatasetCurationOutcome =
            serde_json::from_str(&fs::read_to_string(&outcome.manifest_path).unwrap()).unwrap();
        assert_eq!(reloaded.curation.accepted_slices, 2);
        assert_eq!(reloaded.exported_slice_paths.len(), 2);

        // Red-team: path traversal outside slices_dir must be rejected and leave external file intact
        let outside_file = tmp.join("secret_outside.wav");
        fs::write(&outside_file, b"do-not-touch").unwrap();
        let err = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &[outside_file.to_string_lossy().into_owned()],
        )
        .expect_err("path outside slices_dir must be rejected");
        assert!(err.to_string().contains("outside curated slices_dir"));
        assert!(outside_file.is_file());

        // Red-team: refusing to prune all remaining slices
        let err_all = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &pruned.exported_slice_paths,
        )
        .expect_err("pruning all slices must be rejected");
        assert!(err_all.to_string().contains("at least 1 clean slice"));

        // Readiness report is populated on curate and refreshed after manual slice pruning.
        let r_before = outcome.readiness.as_ref().expect("curate must populate readiness");
        let r_after = pruned.readiness.as_ref().expect("prune must refresh readiness");
        assert!(r_before.score <= 100 && r_after.score <= 100);
        assert!(r_after.duration_score <= r_before.duration_score);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dataset_readiness_gate_scores_studio_vs_poor_and_suggests_tuning() {
        use veora_dsp::{CuratedSliceMeta, RejectionBreakdown};

        let studio_report = CurationReport {
            total_input_files: 6,
            total_input_sec: 720.0,
            candidate_slices: 120,
            accepted_slices: 110,
            accepted_duration_sec: 540.0,
            rejected_slices: 10,
            rejection_breakdown: RejectionBreakdown::default(),
            mean_snr_db: 25.0,
            mean_speaker_similarity: 0.92,
            selected_cluster_id: 0,
            speaker_clusters: vec![],
            spectral_ceiling: None,
            warnings: vec![],
            slices: vec![CuratedSliceMeta {
                id: 0,
                source_label: "s0".into(),
                start_sec: 0.0,
                end_sec: 5.0,
                duration_sec: 5.0,
                snr_db: 25.0,
                voiced_ratio: 0.70,
                peak_dbfs: -3.0,
                speaker_similarity: 0.92,
                speaker_cluster_id: Some(0),
                effective_cutoff_hz: Some(20_500.0),
                accepted: true,
                reject_reason: None,
            }],
        };
        let good = evaluate_dataset_readiness(&studio_report, None);
        assert_eq!(good.grade, DatasetReadinessGrade::StudioReady);
        assert!(good.score >= 90, "expected >= 90, got {}", good.score);
        assert_eq!(good.recommended_epochs, 300);
        assert!(good.suggested_config.is_none());

        let poor_report = CurationReport {
            total_input_files: 2,
            total_input_sec: 60.0,
            candidate_slices: 10,
            accepted_slices: 2,
            accepted_duration_sec: 8.0,
            rejected_slices: 8,
            rejection_breakdown: RejectionBreakdown {
                low_snr: 6,
                off_speaker_outlier: 2,
                ..Default::default()
            },
            mean_snr_db: 9.0,
            mean_speaker_similarity: 0.68,
            selected_cluster_id: 0,
            speaker_clusters: vec![],
            spectral_ceiling: None,
            warnings: vec![],
            slices: vec![CuratedSliceMeta {
                id: 0,
                source_label: "p0".into(),
                start_sec: 0.0,
                end_sec: 4.0,
                duration_sec: 4.0,
                snr_db: 9.0,
                voiced_ratio: f32::NAN,
                peak_dbfs: -1.0,
                speaker_similarity: 0.68,
                speaker_cluster_id: Some(0),
                effective_cutoff_hz: None,
                accepted: true,
                reject_reason: None,
            }],
        };
        let bad = evaluate_dataset_readiness(&poor_report, Some(&CurationConfig::default()));
        assert_eq!(bad.grade, DatasetReadinessGrade::NotRecommended);
        assert!(bad.score <= 25, "expected hard cap <= 25 for <10s dataset, got {}", bad.score);
        assert_eq!(bad.recommended_epochs, 120);
        assert!(!bad.risks.is_empty());
        let tuned = bad.suggested_config.expect("poor dataset should propose tuned CurationConfig");
        assert!(tuned.dereverb_lead);
        assert!(tuned.separate_vocals);
        assert!(tuned.min_speaker_similarity >= 0.80);
    }

    #[test]
    fn pre_dereverb_dispatches_to_remote_uvr_dereverb_node_when_online() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let tmp = std::env::temp_dir().join(format!(
            "veora_curate_uvr_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let in_dir = tmp.join("raw");
        let out_dir = tmp.join("curated");
        let data_dir = tmp.join("data");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        let n = (sr as f32 * 2.0) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.24 * (0.6 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 880.0 * t).sin())
            })
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        export_wav(&buf, &in_dir.join("take01.wav"), WavBitDepth::Int24, sr).unwrap();
        export_wav(&buf, &in_dir.join("take02.wav"), WavBitDepth::Int24, sr).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = vec![0u8; 8192];
                let n = stream.read(&mut raw).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&raw[..n]);
                let body = if req_str.starts_with("GET /health") {
                    r#"{"status":"ok","device":"MockGPU","vram_gb":24.0,"version":"test","capabilities":{"bs_roformer":true,"rmvpe":true,"rvc_v2_48k":true,"seed_vc":true,"uvr_dereverb":true,"rvc_v2_train":false}}"#.to_string()
                } else {
                    let body_start = req_str.find("\r\n\r\n").map(|i| i + 4).unwrap_or(req_str.len());
                    let parsed: NeuralSeparateRequest =
                        serde_json::from_str(&req_str[body_start..]).unwrap();
                    assert_eq!(parsed.model, "uvr-dereverb");
                    let dry_out = PathBuf::from(&parsed.output_dir).join("dry_uvr.wav");
                    fs::copy(&parsed.input_wav_path, &dry_out).unwrap();
                    serde_json::json!({
                        "vocal_path": dry_out.to_string_lossy(),
                        "backing_path": parsed.input_wav_path,
                        "model_used": "uvr-dereverb",
                        "elapsed_ms": 5,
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
            }
        });

        let node_cfg = NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: None,
            timeout_secs: 10,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        node_cfg.save(&data_dir).unwrap();

        let cfg = CurationConfig {
            dereverb_lead: true,
            min_speaker_similarity: 0.70,
            deduplicate_slices: false,
            ..Default::default()
        };
        let outcome = curate_dataset_files_with_node(
            &[in_dir],
            &out_dir,
            "UvrStar",
            &cfg,
            false,
            Some(&data_dir),
        )
        .unwrap();
        server.join().unwrap();

        assert_eq!(
            outcome.pre_dereverb_backend.as_deref(),
            Some("uvr-dereverb-neural")
        );
        assert_eq!(outcome.curation.accepted_slices, 2);
        assert!(
            outcome
                .curation
                .warnings
                .iter()
                .all(|w| !w.contains("spectral dereverb")),
            "UVR-DeReverb neural run should not emit DSP fallback warnings: {:?}",
            outcome.curation.warnings
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pre_dereverb_strict_studio_blocks_when_offline_and_preview_warns_transparently() {
        let tmp = std::env::temp_dir().join(format!(
            "veora_curate_strict_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let in_dir = tmp.join("raw");
        let out_dir = tmp.join("curated");
        let data_dir = tmp.join("data");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        let n = (sr as f32 * 2.0) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        export_wav(&buf, &in_dir.join("take01.wav"), WavBitDepth::Int24, sr).unwrap();

        let strict_cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 1,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        strict_cfg.save(&data_dir).unwrap();

        let cfg = CurationConfig {
            dereverb_lead: true,
            ..Default::default()
        };
        let err = curate_dataset_files_with_node(
            std::slice::from_ref(&in_dir),
            &out_dir,
            "StrictStar",
            &cfg,
            false,
            Some(&data_dir),
        )
        .expect_err("StrictStudio must block DSP dereverb fallback when node offline");
        assert!(err.to_string().contains("StrictStudio"));

        let preview_cfg = NeuralNodeConfig {
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
            ..strict_cfg
        };
        preview_cfg.save(&data_dir).unwrap();

        let outcome = curate_dataset_files_with_node(
            &[in_dir],
            &out_dir,
            "PreviewStar",
            &cfg,
            false,
            Some(&data_dir),
        )
        .unwrap();
        assert_eq!(
            outcome.pre_dereverb_backend.as_deref(),
            Some("dsp-spectral-dereverb-v1")
        );
        assert!(
            outcome
                .curation
                .warnings
                .iter()
                .any(|w| w.contains("spectral dereverb")),
            "preview fallback must emit explicit warning"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_readiness_gate_sanitizes_nan_inf_report_and_config() {
        let poisoned = CurationReport {
            total_input_files: 1,
            total_input_sec: f32::NAN,
            candidate_slices: 2,
            accepted_slices: 1,
            rejected_slices: 1,
            accepted_duration_sec: f32::INFINITY,
            mean_snr_db: f32::NEG_INFINITY,
            mean_speaker_similarity: f32::NAN,
            selected_cluster_id: 0,
            speaker_clusters: vec![],
            spectral_ceiling: None,
            rejection_breakdown: Default::default(),
            warnings: vec![],
            slices: vec![],
        };
        let poisoned_cfg = CurationConfig {
            min_snr_db: f32::NAN,
            min_speaker_similarity: f32::INFINITY,
            min_slice_sec: f32::NEG_INFINITY,
            ..Default::default()
        };
        let res = evaluate_dataset_readiness(&poisoned, Some(&poisoned_cfg));
        assert!(res.score <= 25);
        assert_eq!(res.grade, DatasetReadinessGrade::NotRecommended);
        if let Some(cfg) = res.suggested_config {
            assert!(cfg.min_snr_db.is_finite());
            assert!(cfg.min_speaker_similarity.is_finite());
            assert!(cfg.min_slice_sec.is_finite());
        }
    }

    #[test]
    fn readiness_gate_flags_narrowband_fake_lossless_dataset() {
        use veora_dsp::{CuratedSliceMeta, RejectionBreakdown};

        let base_slice = CuratedSliceMeta {
            id: 0,
            source_label: "s0".into(),
            start_sec: 0.0,
            end_sec: 5.0,
            duration_sec: 5.0,
            snr_db: 24.0,
            voiced_ratio: 0.68,
            peak_dbfs: -3.0,
            speaker_similarity: 0.90,
            speaker_cluster_id: Some(0),
            effective_cutoff_hz: Some(20_000.0),
            accepted: true,
            reject_reason: None,
        };
        let fullband = CurationReport {
            total_input_files: 4,
            total_input_sec: 400.0,
            candidate_slices: 80,
            accepted_slices: 72,
            accepted_duration_sec: 360.0,
            rejected_slices: 8,
            rejection_breakdown: RejectionBreakdown::default(),
            mean_snr_db: 24.0,
            mean_speaker_similarity: 0.90,
            selected_cluster_id: 0,
            speaker_clusters: vec![],
            spectral_ceiling: summarize_spectral_ceiling_audit(&[20_000.0, 19_500.0, 20_500.0]),
            warnings: vec![],
            slices: vec![base_slice.clone()],
        };
        let mut narrowband = fullband.clone();
        narrowband.spectral_ceiling =
            summarize_spectral_ceiling_audit(&[10_500.0, 10_250.0, 10_750.0]);
        let mut lossy = fullband.clone();
        lossy.spectral_ceiling =
            summarize_spectral_ceiling_audit(&[15_500.0, 15_750.0, 15_250.0]);

        let g_full = evaluate_dataset_readiness(&fullband, None);
        let g_lossy = evaluate_dataset_readiness(&lossy, None);
        let g_narrow = evaluate_dataset_readiness(&narrowband, None);

        assert!(
            g_lossy.score + 4 <= g_full.score,
            "lossy transcode should deduct ~5 pts: full={} lossy={}",
            g_full.score,
            g_lossy.score
        );
        assert!(
            g_narrow.score + 10 <= g_full.score,
            "narrowband upsample should deduct ~12 pts: full={} narrow={}",
            g_full.score,
            g_narrow.score
        );
        assert!(g_lossy.risks.iter().any(|r| r.contains("MP3/AAC")));
        assert!(g_narrow.risks.iter().any(|r| r.contains("假无损升频")));
    }

    #[test]
    fn dataset_auto_bwe_fails_closed_in_strict_studio_and_warns_transparently_when_unconfigured() {
        let tmp = std::env::temp_dir().join(format!(
            "veora_auto_bwe_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let in_dir = tmp.join("in");
        let out_strict = tmp.join("out_strict");
        let out_warn = tmp.join("out_warn");
        let data_strict = tmp.join("data_strict");
        let data_warn = tmp.join("data_warn");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&data_strict).unwrap();
        fs::create_dir_all(&data_warn).unwrap();

        // Synthesize a narrowband 48 kHz clip (harmonics <= 4 kHz -> cutoff < 16.5 kHz).
        let sr = INTERNAL_SAMPLE_RATE;
        let dur_sec = 4.0_f32;
        let n = (sr as f32 * dur_sec) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let env = if (t * 2.0).sin() > -0.8 { 0.35 } else { 0.05 };
                env * (0.55 * (2.0 * PI * 320.0 * t).sin()
                    + 0.30 * (2.0 * PI * 960.0 * t).sin()
                    + 0.15 * (2.0 * PI * 2240.0 * t).sin())
            })
            .collect();
        let wav_path = in_dir.join("narrow_take.wav");
        export_wav(
            &AudioBuffer {
                sample_rate: sr,
                channels: vec![samples],
            },
            &wav_path,
            WavBitDepth::Int24,
            sr,
        )
        .unwrap();

        let strict_nc = NeuralNodeConfig {
            fallback_policy: FallbackPolicy::StrictStudio,
            ..Default::default()
        };
        strict_nc.save(&data_strict).unwrap();

        let warn_nc = NeuralNodeConfig {
            fallback_policy: FallbackPolicy::AllowPreviewWithWarning,
            ..Default::default()
        };
        warn_nc.save(&data_warn).unwrap();

        let cfg = CurationConfig {
            min_slice_sec: 1.0,
            min_snr_db: 5.0,
            min_voiced_ratio: 0.2,
            min_speaker_similarity: 0.5,
            deduplicate_slices: false,
            ..Default::default()
        };

        // StrictStudio must fail closed when auto_bwe is requested without local ONNX BWE.
        let strict_err = curate_dataset_files_with_options(
            std::slice::from_ref(&wav_path),
            &out_strict,
            "NarrowVoice",
            &cfg,
            false,
            Some(&data_strict),
            true,
        )
        .expect_err("StrictStudio should block unconfigured auto-bwe");
        assert!(strict_err.to_string().contains("StrictStudio"));

        // AllowPreviewWithWarning keeps original slices untouched and emits explicit warning.
        let warn_res = curate_dataset_files_with_options(
            &[wav_path],
            &out_warn,
            "NarrowVoice",
            &cfg,
            false,
            Some(&data_warn),
            true,
        )
        .expect("AllowPreviewWithWarning should succeed with explicit Auto-BWE warning");
        assert_eq!(warn_res.bandwidth_extended_slices, 0);
        assert!(warn_res.bandwidth_extension_backend.is_none());
        assert!(warn_res
            .curation
            .warnings
            .iter()
            .any(|w| w.contains("Auto-BWE skipped")));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn coverage_analyzer_detects_high_register_scarcity_vs_wide_range() {
        let sr = INTERNAL_SAMPLE_RATE;
        let synth = |f0: f32, dur_sec: f32, bright_boost: f32| -> AudioBuffer {
            let n = (sr as f32 * dur_sec) as usize;
            let k_mid = (1350.0 / f0).round().max(2.0);
            let k_bright = (3200.0 / f0).round().max(k_mid + 1.0);
            let samples: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.38 * (2.0 * PI * f0 * t).sin()
                        + 0.22 * (2.0 * PI * f0 * 2.0 * t).sin()
                        + 0.16 * (2.0 * PI * f0 * k_mid * t).sin()
                        + bright_boost * (2.0 * PI * f0 * k_bright * t).sin()
                })
                .collect();
            AudioBuffer::from_planar(sr, vec![samples]).unwrap()
        };

        // Narrow low-chest only dataset (D3 = 146.83 Hz, F3 = 174.61 Hz) -> high register scarce
        let narrow = vec![synth(146.83, 1.5, 0.08), synth(174.61, 1.5, 0.08)];
        let rep_narrow = analyze_dataset_pitch_and_phoneme_coverage(&narrow);
        assert_eq!(rep_narrow.analyzed_slices, 2);
        assert!(rep_narrow.voiced_sec > 2.0);
        assert!(rep_narrow.high_register_scarce);
        assert!(rep_narrow.high_register_ratio < 0.08);
        assert!(rep_narrow.span_semitones < 8.0);
        assert!(
            rep_narrow.suggestions.iter().any(|s| s.contains("高音区样本稀缺")),
            "expected high-register scarcity suggestion, got {:?}",
            rep_narrow.suggestions
        );

        // Wide dataset spanning chest (E3=164.81), mid (D4=293.66), high (A4=440.0), super-high (D5=587.33)
        let wide = vec![
            synth(164.81, 1.2, 0.15),
            synth(293.66, 1.2, 0.18),
            synth(440.0, 1.2, 0.20),
            synth(587.33, 1.2, 0.22),
        ];
        let rep_wide = analyze_dataset_pitch_and_phoneme_coverage(&wide);
        assert!(!rep_wide.high_register_scarce);
        assert!(rep_wide.high_register_ratio >= 0.35);
        assert!(rep_wide.span_semitones >= 18.0);
        assert!(rep_wide.vowel_balance_score >= 60);
        assert!(rep_wide.coverage_score > rep_narrow.coverage_score);
        assert_eq!(rep_wide.pitch_buckets.len(), 5);
    }

    #[test]
    fn coverage_analyzer_handles_silence_and_nan_gracefully() {
        let sr = INTERNAL_SAMPLE_RATE;
        let poisoned = AudioBuffer::from_planar(
            sr,
            vec![[f32::NAN, f32::INFINITY, 0.0, f32::NEG_INFINITY].repeat(2048)],
        )
        .unwrap();
        let rep = analyze_dataset_pitch_and_phoneme_coverage(&[poisoned]);
        assert_eq!(rep.analyzed_slices, 1);
        assert_eq!(rep.coverage_score, 0);
        assert_eq!(rep.vowel_balance_score, 0);
        assert!(!rep.high_register_scarce);
        assert!(rep.min_midi.is_none());
        assert!(!rep.suggestions.is_empty());
    }

    #[test]
    fn red_team_midi_histogram_quantiles_are_o1_and_accurate() {
        let mut hist = [0u64; MIDI_HIST_BINS];
        // Populate 1000 samples linearly across C3 (48.0) .. C5 (72.0)
        for i in 0..1000 {
            let midi = 48.0 + (i as f32 / 999.0) * 24.0;
            let bin = ((midi - MIDI_HIST_MIN) * MIDI_HIST_STEPS_PER_SEMITONE)
                .round()
                .clamp(0.0, (MIDI_HIST_BINS - 1) as f32) as usize;
            hist[bin] += 1;
        }
        let p5 = midi_hist_quantile(&hist, 1000, 0.05);
        let p50 = midi_hist_quantile(&hist, 1000, 0.50);
        let p95 = midi_hist_quantile(&hist, 1000, 0.95);
        assert!((p5 - 49.2).abs() <= 0.3, "p5={p5}");
        assert!((p50 - 60.0).abs() <= 0.3, "p50={p50}");
        assert!((p95 - 70.8).abs() <= 0.3, "p95={p95}");
    }
}
