//! Breath-bounded vocal phrase atomization and Krumhansl-Schmuckler 24-key scale detection.
//!
//! Instead of slicing songs blindly by fixed seconds or bars, Veora atomizes vocal performances
//! at real physiological breath and silence valleys (1.4–4.2 s) and extracts musical tonality so
//! harmonic twins always lock cleanly to the song's scale.

use serde::{Deserialize, Serialize};

const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Krumhansl-Schmuckler key-finding profiles (major & minor).
const KS_MAJOR: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const KS_MINOR: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

const MAJOR_INTERVALS: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR_INTERVALS: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MusicalMode {
    Major,
    Minor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedScale {
    /// Tonic pitch class (`0 = C .. 11 = B`).
    pub tonic: u8,
    pub mode: MusicalMode,
    /// Normalized Pearson correlation confidence (`0.0..=1.0`).
    pub confidence: f32,
    /// Human-readable label, e.g. `"C Major"` or `"A Minor"`.
    pub label: String,
}

impl Default for DetectedScale {
    fn default() -> Self {
        Self {
            tonic: 0,
            mode: MusicalMode::Major,
            confidence: 0.0,
            label: "C Major".to_string(),
        }
    }
}

impl DetectedScale {
    fn intervals(&self) -> &'static [i32; 7] {
        match self.mode {
            MusicalMode::Major => &MAJOR_INTERVALS,
            MusicalMode::Minor => &MINOR_INTERVALS,
        }
    }

    /// Shift a MIDI note number by `scale_steps` diatonic degrees within this key.
    ///
    /// For example, `scale_steps = 2` produces a musically correct diatonic third above
    /// (switching automatically between major and minor thirds based on the scale degree).
    pub fn diatonic_shift_semitones(&self, source_midi: f32, scale_steps: i32) -> f32 {
        if scale_steps == 0 || !source_midi.is_finite() {
            return 0.0;
        }
        let intervals = self.intervals();
        let tonic = self.tonic as i32;
        let base_note = source_midi.round() as i32;
        let rel_pc = (base_note - tonic).rem_euclid(12);
        let octave = (base_note - tonic).div_euclid(12);

        // Snap to the closest scale degree (0..=6).
        let mut best_deg = 0usize;
        let mut best_dist = i32::MAX;
        for (deg, &iv) in intervals.iter().enumerate() {
            let d = (rel_pc - iv).abs().min(12 - (rel_pc - iv).abs());
            if d < best_dist {
                best_dist = d;
                best_deg = deg;
            }
        }

        let target_total = best_deg as i32 + scale_steps;
        let target_oct = octave + target_total.div_euclid(7);
        let target_deg = target_total.rem_euclid(7) as usize;
        let target_midi = tonic + target_oct * 12 + intervals[target_deg];
        let src_snapped = tonic + octave * 12 + intervals[best_deg];
        (target_midi - src_snapped) as f32
    }
}

fn pearson_correlation(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let mean_a: f64 = a.iter().sum::<f64>() / 12.0;
    let mean_b: f64 = b.iter().sum::<f64>() / 12.0;
    let mut num = 0.0;
    let mut den_a = 0.0;
    let mut den_b = 0.0;
    for i in 0..12 {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        num += da * db;
        den_a += da * da;
        den_b += db * db;
    }
    let den = (den_a * den_b).sqrt();
    if den <= 1.0e-12 {
        0.0
    } else {
        num / den
    }
}

/// Detect the most likely major/minor musical key from an extracted F0 curve (Hz)
/// using Krumhansl-Schmuckler pitch-class profile correlation.
pub fn detect_musical_scale(f0_hz: &[f32]) -> DetectedScale {
    let mut hist = [0.0_f64; 12];
    let mut total = 0.0_f64;

    for &hz in f0_hz {
        if hz.is_finite() && hz > 50.0 && hz < 1800.0 {
            let midi = 69.0 + 12.0 * (hz as f64 / 440.0).log2();
            let rounded = midi.round();
            let cents_err = (midi - rounded).abs();
            // Weight on-pitch frames slightly higher so vibrato slides do not skew the tonic.
            let weight = (1.0 - cents_err).max(0.2);
            let pc = (rounded as i32).rem_euclid(12) as usize;
            hist[pc] += weight;
            total += weight;
        }
    }

    if total < 3.0 {
        return DetectedScale::default();
    }

    let mut best_tonic = 0u8;
    let mut best_mode = MusicalMode::Major;
    let mut best_corr = -2.0_f64;

    for tonic in 0..12usize {
        let mut rotated = [0.0_f64; 12];
        for i in 0..12 {
            rotated[i] = hist[(i + tonic) % 12];
        }
        let corr_maj = pearson_correlation(&rotated, &KS_MAJOR);
        if corr_maj > best_corr {
            best_corr = corr_maj;
            best_tonic = tonic as u8;
            best_mode = MusicalMode::Major;
        }
        let corr_min = pearson_correlation(&rotated, &KS_MINOR);
        if corr_min > best_corr {
            best_corr = corr_min;
            best_tonic = tonic as u8;
            best_mode = MusicalMode::Minor;
        }
    }

    let mode_label = match best_mode {
        MusicalMode::Major => "Major",
        MusicalMode::Minor => "Minor",
    };
    DetectedScale {
        tonic: best_tonic,
        mode: best_mode,
        confidence: best_corr.clamp(0.0, 1.0) as f32,
        label: format!("{} {}", NOTE_NAMES[best_tonic as usize], mode_label),
    }
}

/// A natural breath-bounded phrase atom inside a vocal performance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhraseSegment {
    pub id: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub f0_start_idx: usize,
    pub f0_end_idx: usize,
    pub peak_rms: f32,
    pub mean_rms: f32,
    pub median_midi: Option<f32>,
    /// Heuristic unvoiced/air ratio (`0.0..=1.0`).
    pub breathiness: f32,
    /// Normalized phrase intensity rank across the song (`0.0` quietest verse .. `1.0` peak chorus).
    pub energy_rank: f32,
}

/// Atomize a mono vocal track into contiguous breath-bounded phrases (`1.4–4.2 s`).
/// Guarantees exact full-track coverage `[0, mono.len())` with zero gaps or overlaps.
pub fn segment_vocal_phrases(
    mono: &[f32],
    f0_hz: &[f32],
    sample_rate: u32,
    hop_samples: usize,
) -> Vec<PhraseSegment> {
    let n = mono.len();
    if n == 0 {
        return Vec::new();
    }
    let sr = sample_rate.max(1) as f64;
    let hop = hop_samples.max(1);
    let min_frames = (sr * 1.4).round() as usize;
    let target_frames = (sr * 2.8).round() as usize;
    let max_frames = (sr * 4.2).round() as usize;

    // Short songs stay as a single atomic phrase.
    let boundaries: Vec<usize> = if n <= max_frames {
        vec![0, n]
    } else {
        let win = ((sr * 0.025).round() as usize).max(64);
        let step = ((sr * 0.020).round() as usize).max(32);
        let mut bounds = vec![0usize];
        let mut cursor = 0usize;

        while cursor + max_frames < n {
            let search_start = cursor + min_frames;
            let search_end = (cursor + max_frames).min(n.saturating_sub(min_frames / 2));
            if search_end <= search_start + win {
                break;
            }

            let mut best_pos = (cursor + target_frames).min(search_end);
            let mut best_score = f64::MAX;

            let mut pos = search_start;
            while pos + win <= search_end {
                let mut e = 0.0_f64;
                for &s in &mono[pos..pos + win] {
                    e += (s as f64) * (s as f64);
                }
                let rms = (e / win as f64).sqrt();
                let f0_idx = (pos + win / 2) / hop;
                let voiced_penalty = match f0_hz.get(f0_idx).copied() {
                    Some(f) if f > 45.0 => 0.035,
                    _ => 0.0,
                };
                // Gently prefer cuts near the 2.8 s sweet spot when multiple breath gaps exist.
                let dist_norm = (pos as f64 - (cursor + target_frames) as f64).abs() / (sr * 2.0);
                let score = rms + voiced_penalty + dist_norm * 0.008;
                if score < best_score {
                    best_score = score;
                    best_pos = pos + win / 2;
                }
                pos += step;
            }

            if best_pos <= cursor + (sr * 0.5) as usize {
                best_pos = cursor + target_frames;
            }
            bounds.push(best_pos.min(n));
            cursor = best_pos;
        }
        bounds.push(n);
        bounds
    };

    let f0_len = f0_hz.len();
    let mut phrases = Vec::with_capacity(boundaries.len().saturating_sub(1));
    let mut rms_values = Vec::with_capacity(boundaries.len().saturating_sub(1));

    for (id, pair) in boundaries.windows(2).enumerate() {
        let start_frame = pair[0];
        let end_frame = pair[1].max(start_frame);
        let slice = &mono[start_frame..end_frame];
        let win = 480usize;
        let mut peak_rms = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        let mut zc_sum = 0.0_f64;
        for chunk in slice.chunks(win) {
            if chunk.is_empty() {
                continue;
            }
            let e: f64 = chunk.iter().map(|&s| (s as f64) * (s as f64)).sum();
            sum_sq += e;
            let r = (e / chunk.len() as f64).sqrt() as f32;
            if r > peak_rms {
                peak_rms = r;
            }
        }
        for w in slice.windows(2) {
            if (w[0] >= 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] >= 0.0) {
                zc_sum += 1.0;
            }
        }
        let mean_rms = if slice.is_empty() {
            0.0
        } else {
            (sum_sq / slice.len() as f64).sqrt() as f32
        };

        let f0_start_idx = (start_frame / hop).min(f0_len);
        let f0_end_idx = (end_frame.div_ceil(hop)).min(f0_len).max(f0_start_idx);
        let mut midi_vals: Vec<f32> = Vec::new();
        let mut voiced_count = 0usize;
        let f0_total = f0_end_idx.saturating_sub(f0_start_idx);
        if f0_total > 0 {
            for &hz in &f0_hz[f0_start_idx..f0_end_idx] {
                if hz.is_finite() && hz > 45.0 {
                    voiced_count += 1;
                    midi_vals.push(69.0 + 12.0 * (hz / 440.0).log2());
                }
            }
        }
        midi_vals.sort_by(|a, b| a.total_cmp(b));
        let median_midi = if midi_vals.is_empty() {
            None
        } else {
            Some(midi_vals[midi_vals.len() / 2])
        };

        let unvoiced_frac = if f0_total > 0 {
            1.0 - voiced_count as f32 / f0_total as f32
        } else {
            0.25
        };
        let zcr = if slice.len() > 1 {
            (zc_sum / (slice.len() - 1) as f64) as f32
        } else {
            0.0
        };
        let breathiness = (unvoiced_frac * 0.65 + (zcr * 4.5).clamp(0.0, 1.0) * 0.35).clamp(0.0, 1.0);

        rms_values.push(mean_rms);
        phrases.push(PhraseSegment {
            id,
            start_frame,
            end_frame,
            start_sec: start_frame as f64 / sr,
            end_sec: end_frame as f64 / sr,
            f0_start_idx,
            f0_end_idx,
            peak_rms,
            mean_rms,
            median_midi,
            breathiness,
            energy_rank: 0.5,
        });
    }

    // Compute normalized energy_rank across phrases (0 = quietest verse, 1 = loudest chorus).
    if phrases.len() == 1 {
        phrases[0].energy_rank = 0.7;
    } else if !phrases.is_empty() {
        let min_r = rms_values.iter().copied().fold(f32::INFINITY, f32::min);
        let max_r = rms_values.iter().copied().fold(0.0_f32, f32::max);
        let span = (max_r - min_r).max(1.0e-5);
        for p in &mut phrases {
            p.energy_rank = ((p.mean_rms - min_r) / span).clamp(0.0, 1.0);
        }
    }

    phrases
}
