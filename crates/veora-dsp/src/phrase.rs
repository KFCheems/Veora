//! Breath-bounded vocal phrase atomization and Krumhansl-Schmuckler 24-key scale detection.
//!
//! Instead of slicing songs blindly by fixed seconds or bars, Veora atomizes vocal performances
//! at real physiological breath and silence valleys (1.4–4.2 s) and extracts musical tonality so
//! harmonic twins always lock cleanly to the song's scale.

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::AudioBuffer;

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

    /// Snap a continuous MIDI note number to the nearest diatonic scale degree in this key.
    pub fn nearest_scale_midi(&self, midi: f32) -> f32 {
        if !midi.is_finite() {
            return midi;
        }
        let intervals = self.intervals();
        let tonic = self.tonic as i32;
        let lo = midi.floor() as i32 - 2;
        let hi = midi.ceil() as i32 + 2;
        let mut best_midi = midi.round();
        let mut best_dist = f32::INFINITY;
        for cand in lo..=hi {
            let pc = (cand - tonic).rem_euclid(12);
            if intervals.contains(&pc) {
                let d = (cand as f32 - midi).abs();
                if d < best_dist {
                    best_dist = d;
                    best_midi = cand as f32;
                }
            }
        }
        best_midi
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

/// Verified musical tempo (BPM) estimate and derived note-value delay times (ms).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TempoEstimate {
    /// Estimated tempo in beats per minute (`60.0..=180.0`, or `0.0` if undetermined/silent).
    pub bpm: f32,
    /// Normalized autocorrelation peak confidence (`0.0..=1.0`).
    pub confidence: f32,
    /// Quarter-note duration in ms (`60_000 / bpm`, or `0.0` if undetermined).
    pub quarter_ms: f32,
    /// Dotted eighth-note duration in ms (`45_000 / bpm`, or `0.0` if undetermined).
    pub dotted_eighth_ms: f32,
    /// Eighth-note duration in ms (`30_000 / bpm`, or `0.0` if undetermined).
    pub eighth_ms: f32,
}

impl Default for TempoEstimate {
    fn default() -> Self {
        Self {
            bpm: 0.0,
            confidence: 0.0,
            quarter_ms: 0.0,
            dotted_eighth_ms: 0.0,
            eighth_ms: 0.0,
        }
    }
}

/// Zero-extra-full-buffer streaming musical tempo (BPM) estimator (`60..=180 BPM`).
///
/// Extracts a multi-band (low-end `< 250 Hz` kick/bass + full-band percussive) half-wave rectified
/// log-energy onset strength envelope directly from planar channels over up to 90 seconds of centered
/// audio (bounded ~35 KB RAM), then runs harmonic-reinforced autocorrelation with a gentle musical
/// prior (`118 BPM` center) and parabolic peak interpolation. NaN/Inf/silence safe.
pub fn estimate_tempo_bpm(audio: &AudioBuffer) -> TempoEstimate {
    let total_frames = audio.num_frames();
    let channels = audio.num_channels();
    let sr = audio.sample_rate;
    if total_frames == 0 || channels == 0 || sr < 8_000 {
        return TempoEstimate::default();
    }
    let duration_sec = total_frames as f64 / sr as f64;
    if duration_sec < 2.0 {
        return TempoEstimate::default();
    }

    // Cap analysis window to <= 90 s centered on the track (captures verse/chorus beat cleanly in O(1) RAM).
    let max_analyze_frames = (sr as usize).saturating_mul(90);
    let (start_frame, analyze_len) = if total_frames > max_analyze_frames {
        ((total_frames - max_analyze_frames) / 2, max_analyze_frames)
    } else {
        (0, total_frames)
    };

    // ~10.67 ms hop at 48 kHz (scaled proportionally for other sample rates).
    let hop = ((sr as f64 * 0.0106666667).round() as usize).max(64);
    let num_hops = analyze_len / hop;
    if num_hops < 160 {
        return TempoEstimate::default();
    }

    let hop_rate = sr as f64 / hop as f64;
    let lp_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 250.0 / sr as f64).exp();
    let mut lp_state = 0.0_f64;
    let mut prev_log_low = 0.0_f64;
    let mut prev_log_full = 0.0_f64;
    let mut onset = Vec::with_capacity(num_hops);
    let inv_ch = 1.0 / channels as f64;
    let mut total_energy = 0.0_f64;

    for h in 0..num_hops {
        let base = start_frame + h * hop;
        let mut e_low = 0.0_f64;
        let mut e_full = 0.0_f64;
        for i in 0..hop {
            let idx = base + i;
            let mut mono = 0.0_f64;
            for ch in &audio.channels {
                let s = ch[idx];
                if s.is_finite() {
                    mono += s as f64;
                }
            }
            mono *= inv_ch;
            lp_state += (mono - lp_state) * lp_alpha;
            e_low += lp_state * lp_state;
            e_full += mono * mono;
        }
        total_energy += e_full;
        let log_low = (1.0 + 1000.0 * (e_low / hop as f64)).ln();
        let log_full = (1.0 + 1000.0 * (e_full / hop as f64)).ln();
        let flux_low = (log_low - prev_log_low).max(0.0);
        let flux_full = (log_full - prev_log_full).max(0.0);
        prev_log_low = log_low;
        prev_log_full = log_full;
        onset.push(if h == 0 {
            0.0
        } else {
            0.65 * flux_low + 0.35 * flux_full
        });
    }

    let global_rms = (total_energy / (num_hops * hop) as f64).sqrt();
    if !global_rms.is_finite() || global_rms < 1.0e-5 {
        return TempoEstimate::default();
    }

    // Zero-mean onset envelope for unbiased autocorrelation.
    let mean = onset.iter().sum::<f64>() / onset.len() as f64;
    let mut var = 0.0_f64;
    for v in &mut onset {
        *v -= mean;
        var += (*v) * (*v);
    }
    if var <= 1.0e-12 {
        return TempoEstimate::default();
    }

    let min_lag = ((60.0 * hop_rate / 185.0).floor() as usize).max(4);
    let max_lag = ((60.0 * hop_rate / 58.0).ceil() as usize).min(onset.len() / 2);
    if max_lag <= min_lag + 2 {
        return TempoEstimate::default();
    }

    let autocorr_at = |lag: usize| -> f64 {
        if lag == 0 || lag >= onset.len() {
            return 0.0;
        }
        let n = onset.len() - lag;
        let mut acc = 0.0_f64;
        for i in 0..n {
            acc += onset[i] * onset[i + lag];
        }
        let norm = var * (n as f64 / onset.len() as f64);
        if norm <= 1.0e-12 {
            0.0
        } else {
            (acc / norm).clamp(-1.0, 1.0)
        }
    };

    let mut ac_table = vec![0.0_f64; max_lag + 2];
    for (lag, slot) in ac_table.iter_mut().enumerate().skip(min_lag) {
        *slot = autocorr_at(lag);
    }

    // Score lags in 60..=180 BPM with harmonic reinforcement (2*lag, 3*lag) and gentle 118 BPM octave prior.
    let mut best_lag = min_lag;
    let mut best_score = -1.0_f64;
    let mut best_raw_ac = 0.0_f64;
    for (lag, &ac_val) in ac_table.iter().enumerate().take(max_lag + 1).skip(min_lag) {
        let bpm = 60.0 * hop_rate / lag as f64;
        if !(60.0..=180.0).contains(&bpm) {
            continue;
        }
        let ac1 = ac_val.max(0.0);
        let ac2 = ac_table
            .get(lag * 2)
            .copied()
            .unwrap_or_else(|| autocorr_at(lag * 2))
            .max(0.0);
        let ac3 = ac_table
            .get(lag * 3)
            .copied()
            .unwrap_or_else(|| autocorr_at(lag * 3))
            .max(0.0);
        let oct_dist = (bpm / 118.0).log2();
        let prior = (-0.5 * (oct_dist / 0.65).powi(2)).exp();
        let score = (ac1 + 0.45 * ac2 + 0.20 * ac3) * (0.72 + 0.28 * prior);
        if score > best_score {
            best_score = score;
            best_lag = lag;
            best_raw_ac = ac1;
        }
    }

    if best_raw_ac < 0.04 {
        return TempoEstimate::default();
    }

    // Parabolic interpolation around best_lag for sub-hop BPM precision.
    let refined_lag = if best_lag > min_lag && best_lag < max_lag {
        let y0 = ac_table[best_lag - 1];
        let y1 = ac_table[best_lag];
        let y2 = ac_table[best_lag + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1.0e-12 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            best_lag as f64 + delta
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };

    let bpm = (60.0 * hop_rate / refined_lag).clamp(60.0, 180.0) as f32;
    let confidence = (best_raw_ac as f32).clamp(0.0, 1.0);
    let quarter_ms = 60_000.0 / bpm;
    TempoEstimate {
        bpm,
        confidence,
        quarter_ms,
        dotted_eighth_ms: quarter_ms * 0.75,
        eighth_ms: quarter_ms * 0.5,
    }
}

/// Polyphonic backing-track harmonic key and concert-pitch (A4) analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackingKeyAnalysis {
    /// Detected musical scale (tonic, major/minor, confidence, label).
    pub scale: DetectedScale,
    /// Estimated concert pitch reference for A4 in Hz (`430.0..=450.0`, default `440.0`).
    pub a4_hz: f32,
    /// Concert pitch deviation relative to A4 = 440 Hz in cents (`-40.0..=+40.0`, default `0.0`).
    pub tuning_offset_cents: f32,
    /// Confidence of the concert-pitch A4 estimate (`0.0..=1.0`).
    pub tuning_confidence: f32,
    /// Normalized 12-bin pitch-class chromagram (`C..B`).
    pub chroma: [f32; 12],
    /// Number of active tonal STFT frames analyzed.
    pub analyzed_frames: usize,
}

impl Default for BackingKeyAnalysis {
    fn default() -> Self {
        Self {
            scale: DetectedScale::default(),
            a4_hz: 440.0,
            tuning_offset_cents: 0.0,
            tuning_confidence: 0.0,
            chroma: [0.0; 12],
            analyzed_frames: 0,
        }
    }
}

/// Analyze a polyphonic backing track in O(1) streaming memory (<= 90 s centered window,
/// zero full-buffer clone) to extract its true harmonic key (Krumhansl-Schmuckler 24-key
/// correlation over a tuning-compensated 120-bin pitch-class histogram) and exact concert-pitch
/// A4 reference (`430..=450 Hz`) via parabolic spectral-peak interpolation.
pub fn detect_backing_key_and_tuning(buffer: &AudioBuffer) -> BackingKeyAnalysis {
    let total_frames = buffer.num_frames();
    let sr = buffer.sample_rate;
    if total_frames < 4096 || buffer.num_channels() == 0 || sr < 8_000 {
        return BackingKeyAnalysis::default();
    }

    let fft_len: usize = if sr >= 32_000 { 8192 } else { 4096 };
    if total_frames < fft_len {
        return BackingKeyAnalysis::default();
    }

    // Cap analysis to a centered 90-second window and <= 280 evenly spaced frames for <10 ms latency.
    let max_window_frames = (sr as usize).saturating_mul(90);
    let (start_frame, end_frame) = if total_frames > max_window_frames {
        let trim = (total_frames - max_window_frames) / 2;
        (trim, trim + max_window_frames)
    } else {
        (0, total_frames)
    };
    let span = end_frame - start_frame;
    let max_steps = 280usize;
    let raw_steps = (span.saturating_sub(fft_len)) / (fft_len / 2) + 1;
    let hop = if raw_steps > max_steps {
        (span - fft_len) / max_steps.max(1)
    } else {
        fft_len / 2
    }
    .max(1);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_len);
    let mut hann = Vec::with_capacity(fft_len);
    for i in 0..fft_len {
        let phase = 2.0 * std::f32::consts::PI * i as f32 / fft_len as f32;
        hann.push(0.5 - 0.5 * phase.cos());
    }

    let nyq_bins = fft_len / 2;
    let bin_hz = sr as f64 / fft_len as f64;
    let min_bin = ((65.0 / bin_hz).floor() as usize).max(2);
    let max_bin = ((2400.0 / bin_hz).ceil() as usize).min(nyq_bins.saturating_sub(2));
    if max_bin <= min_bin + 2 {
        return BackingKeyAnalysis::default();
    }

    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    let mut mag = vec![0.0_f32; max_bin + 2];
    // 120-bin (10-cent resolution) circular pitch-class accumulator on stack.
    let mut fine_chroma = [0.0_f64; 120];
    let mut cos_tune = 0.0_f64;
    let mut sin_tune = 0.0_f64;
    let mut tune_weight = 0.0_f64;
    let mut analyzed_frames = 0usize;

    let ch_count = buffer.num_channels();
    let ch0 = &buffer.channels[0];
    let ch1 = if ch_count >= 2 {
        Some(&buffer.channels[1])
    } else {
        None
    };

    let mut pos = start_frame;
    while pos + fft_len <= end_frame {
        let mut energy_sum = 0.0_f64;
        for i in 0..fft_len {
            let s = match ch1 {
                Some(r) => 0.5 * (ch0[pos + i] + r[pos + i]),
                None => ch0[pos + i],
            };
            let clean = if s.is_finite() { s } else { 0.0 };
            energy_sum += (clean as f64) * (clean as f64);
            fft_buf[i] = Complex::new(clean * hann[i], 0.0);
        }
        let rms = (energy_sum / fft_len as f64).sqrt();
        if rms < 1.0e-4 {
            pos += hop;
            continue;
        }

        fft.process(&mut fft_buf);

        let mut frame_max_mag = 0.0_f32;
        for k in (min_bin - 1)..=(max_bin + 1) {
            let c = fft_buf[k];
            let m = (c.re * c.re + c.im * c.im).sqrt();
            mag[k] = m;
            if k >= min_bin && k <= max_bin && m > frame_max_mag {
                frame_max_mag = m;
            }
        }
        if frame_max_mag <= 1.0e-6 {
            pos += hop;
            continue;
        }

        let peak_floor = frame_max_mag * 0.035;
        let mut frame_had_peaks = false;

        for k in min_bin..=max_bin {
            let m1 = mag[k];
            if m1 < peak_floor {
                continue;
            }
            let m0 = mag[k - 1];
            let m2 = mag[k + 1];
            if m1 <= m0 || m1 < m2 {
                continue;
            }

            // Parabolic interpolation in log-magnitude domain for sub-cent peak frequency accuracy.
            let y0 = (m0.max(1.0e-12) as f64).ln();
            let y1 = (m1 as f64).ln();
            let y2 = (m2.max(1.0e-12) as f64).ln();
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1.0e-12 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let freq_hz = (k as f64 + delta) * bin_hz;
            if !(65.0..=2400.0).contains(&freq_hz) {
                continue;
            }

            let midi = 69.0 + 12.0 * (freq_hz / 440.0).log2();
            if !midi.is_finite() {
                continue;
            }

            // Sublinear amplitude weighting + gentle mid-register emphasis (110..1400 Hz).
            let register_w = if (110.0..=1400.0).contains(&freq_hz) {
                1.0
            } else {
                0.65
            };
            let w = (m1 as f64).sqrt() * register_w;

            // Accumulate into 120-bin (10-cent) circular pitch-class histogram.
            let fine_pos = midi.rem_euclid(12.0) * 10.0;
            let idx0 = (fine_pos.floor() as usize) % 120;
            let idx1 = (idx0 + 1) % 120;
            let frac = fine_pos - fine_pos.floor();
            fine_chroma[idx0] += w * (1.0 - frac);
            fine_chroma[idx1] += w * frac;
            frame_had_peaks = true;

            // Concert pitch A4 deviation estimation from sharper mid-high harmonic peaks (180..1800 Hz).
            if (180.0..=1800.0).contains(&freq_hz) {
                let dev_cents = (midi - midi.round()) * 100.0; // [-50, +50]
                let angle = dev_cents * (std::f64::consts::PI / 50.0);
                cos_tune += w * angle.cos();
                sin_tune += w * angle.sin();
                tune_weight += w;
            }
        }

        if frame_had_peaks {
            analyzed_frames += 1;
        }
        pos += hop;
    }

    if analyzed_frames == 0 {
        return BackingKeyAnalysis::default();
    }

    let (tuning_offset_cents, tuning_confidence, a4_hz) = if tune_weight > 1.0e-9 {
        let r = (cos_tune * cos_tune + sin_tune * sin_tune).sqrt() / tune_weight;
        let conf = r.clamp(0.0, 1.0) as f32;
        if conf >= 0.25 {
            let raw_cents = sin_tune.atan2(cos_tune) * (50.0 / std::f64::consts::PI);
            let clamped = raw_cents.clamp(-40.0, 40.0);
            let hz = (440.0 * 2.0_f64.powf(clamped / 1200.0)).clamp(430.0, 450.0);
            (clamped as f32, conf, hz as f32)
        } else {
            (0.0, conf, 440.0)
        }
    } else {
        (0.0, 0.0, 440.0)
    };

    // Fold 120-bin pitch-class histogram into 12 pitch classes compensated by tuning_offset_cents.
    let shift_bins = (tuning_offset_cents as f64) / 10.0;
    let mut chroma_f64 = [0.0_f64; 12];
    for (bin, &val) in fine_chroma.iter().enumerate() {
        if val <= 0.0 {
            continue;
        }
        let comp = (bin as f64 - shift_bins).rem_euclid(120.0);
        let nearest_pc = ((comp / 10.0).round() as usize) % 12;
        let center = (nearest_pc as f64) * 10.0;
        let mut dist = (comp - center).abs();
        if dist > 60.0 {
            dist = 120.0 - dist;
        }
        // Raised-cosine weighting within ±35 cents around semitone center suppresses off-pitch noise.
        if dist <= 3.5 {
            let kernel = 0.5 * (1.0 + (std::f64::consts::PI * dist / 3.5).cos());
            chroma_f64[nearest_pc] += val * kernel;
        }
    }

    let chroma_sum: f64 = chroma_f64.iter().sum();
    if chroma_sum <= 1.0e-12 {
        return BackingKeyAnalysis::default();
    }

    let mut best_tonic = 0u8;
    let mut best_mode = MusicalMode::Major;
    let mut best_corr = -2.0_f64;
    for tonic in 0..12usize {
        let mut rotated = [0.0_f64; 12];
        for i in 0..12 {
            rotated[i] = chroma_f64[(i + tonic) % 12];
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

    let mut chroma = [0.0_f32; 12];
    for i in 0..12 {
        chroma[i] = (chroma_f64[i] / chroma_sum) as f32;
    }
    let mode_label = match best_mode {
        MusicalMode::Major => "Major",
        MusicalMode::Minor => "Minor",
    };

    BackingKeyAnalysis {
        scale: DetectedScale {
            tonic: best_tonic,
            mode: best_mode,
            confidence: best_corr.clamp(0.0, 1.0) as f32,
            label: format!("{} {}", NOTE_NAMES[best_tonic as usize], mode_label),
        },
        a4_hz,
        tuning_offset_cents,
        tuning_confidence,
        chroma,
        analyzed_frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_click_track(sr: u32, duration_sec: f32, bpm: f32) -> AudioBuffer {
        let frames = (sr as f32 * duration_sec) as usize;
        let beat_frames = ((sr as f64 * 60.0) / bpm as f64).round() as usize;
        let mut l = vec![0.0_f32; frames];
        let click_len = (sr as usize / 25).min(frames);
        let mut pos = 0usize;
        while pos < frames {
            for i in 0..click_len.min(frames - pos) {
                let env = (-12.0 * i as f32 / click_len as f32).exp();
                let t = i as f32 / sr as f32;
                l[pos + i] += 0.7 * env * (2.0 * std::f32::consts::PI * 95.0 * t).sin();
            }
            pos += beat_frames;
        }
        AudioBuffer::from_planar(sr, vec![l.clone(), l]).unwrap()
    }

    #[test]
    fn estimate_tempo_bpm_detects_120_and_92_bpm_backing_tracks_accurately() {
        let track_120 = synth_click_track(48_000, 8.0, 120.0);
        let est_120 = estimate_tempo_bpm(&track_120);
        assert!(
            (est_120.bpm - 120.0).abs() < 2.0,
            "expected ~120 BPM, got {:?}",
            est_120
        );
        assert!(est_120.confidence > 0.35);
        assert!((est_120.quarter_ms - 500.0).abs() < 10.0);
        assert!((est_120.dotted_eighth_ms - 375.0).abs() < 8.0);
        assert!((est_120.eighth_ms - 250.0).abs() < 6.0);

        let track_92 = synth_click_track(48_000, 10.0, 92.0);
        let est_92 = estimate_tempo_bpm(&track_92);
        assert!(
            (est_92.bpm - 92.0).abs() < 2.0,
            "expected ~92 BPM, got {:?}",
            est_92
        );
        assert!(est_92.confidence > 0.30);
    }

    #[test]
    fn red_team_estimate_tempo_bpm_handles_silence_nan_and_tiny_buffer() {
        let silent = AudioBuffer::zeros(48_000, 2, 48_000 * 4).unwrap();
        assert_eq!(estimate_tempo_bpm(&silent).bpm, 0.0);

        let tiny = AudioBuffer::zeros(48_000, 1, 1024).unwrap();
        assert_eq!(estimate_tempo_bpm(&tiny).bpm, 0.0);

        let dc = AudioBuffer::from_planar(48_000, vec![vec![0.25_f32; 48_000 * 4]]).unwrap();
        assert_eq!(estimate_tempo_bpm(&dc).bpm, 0.0);

        let mut nan_poisoned = synth_click_track(48_000, 6.0, 128.0);
        nan_poisoned.channels[0][500] = f32::NAN;
        nan_poisoned.channels[1][1200] = f32::INFINITY;
        let est = estimate_tempo_bpm(&nan_poisoned);
        assert!(est.bpm.is_finite() && (est.bpm - 128.0).abs() < 2.5, "got {:?}", est);
        assert!(est.confidence.is_finite() && est.confidence > 0.25);
    }

    fn synth_chord_progression(sr: u32, chords: &[&[f32]], a4_hz: f32) -> AudioBuffer {
        let chord_frames = sr as usize; // 1 second per chord
        let total = chord_frames * chords.len();
        let mut l = vec![0.0_f32; total];
        for (ci, notes) in chords.iter().enumerate() {
            let start = ci * chord_frames;
            for i in 0..chord_frames {
                let t = i as f32 / sr as f32;
                let mut sum = 0.0_f32;
                for &midi in *notes {
                    let freq = a4_hz * 2.0_f32.powf((midi - 69.0) / 12.0);
                    sum += (2.0 * std::f32::consts::PI * freq * t).sin()
                        + 0.35 * (2.0 * std::f32::consts::PI * (freq * 2.0) * t).sin();
                }
                l[start + i] = sum / (notes.len() as f32 * 1.6);
            }
        }
        AudioBuffer::from_planar(sr, vec![l.clone(), l]).unwrap()
    }

    #[test]
    fn detect_backing_key_and_tuning_recovers_d_major_a442_and_a_minor_a440() {
        // D Major progression: D - G - A - D at A4 = 442.5 Hz (+9.81 cents).
        let d_maj_chords: &[&[f32]] = &[
            &[50.0, 62.0, 66.0, 69.0], // D4 F#4 A4
            &[55.0, 62.0, 67.0, 71.0], // G4 B4 D4
            &[57.0, 61.0, 64.0, 69.0], // A4 C#4 E4
            &[50.0, 62.0, 66.0, 69.0], // D4 F#4 A4
        ];
        let backing_d = synth_chord_progression(48_000, d_maj_chords, 442.5);
        let res_d = detect_backing_key_and_tuning(&backing_d);
        assert_eq!(res_d.scale.label, "D Major", "got {:?}", res_d);
        assert!(res_d.scale.confidence > 0.65, "got {:?}", res_d);
        assert!(
            (res_d.a4_hz - 442.5).abs() < 0.8,
            "expected A4 ~442.5 Hz, got {:?}",
            res_d
        );
        assert!(
            (res_d.tuning_offset_cents - 9.8).abs() < 3.0,
            "expected ~+9.8 cents, got {:?}",
            res_d
        );
        assert!(res_d.tuning_confidence > 0.8);

        // A Minor progression: Am - Dm - E7 - Am at A4 = 440.0 Hz.
        let a_min_chords: &[&[f32]] = &[
            &[45.0, 57.0, 60.0, 64.0], // A C E
            &[50.0, 57.0, 62.0, 65.0], // D F A
            &[52.0, 59.0, 64.0, 68.0], // E G# B
            &[45.0, 57.0, 60.0, 64.0], // A C E
        ];
        let backing_am = synth_chord_progression(48_000, a_min_chords, 440.0);
        let res_am = detect_backing_key_and_tuning(&backing_am);
        assert_eq!(res_am.scale.label, "A Minor", "got {:?}", res_am);
        assert!(res_am.scale.confidence > 0.60, "got {:?}", res_am);
        assert!((res_am.a4_hz - 440.0).abs() < 0.8, "got {:?}", res_am);
    }

    #[test]
    fn red_team_detect_backing_key_handles_silence_tiny_and_nan_poisoned_audio() {
        let silent = AudioBuffer::zeros(48_000, 2, 48_000 * 2).unwrap();
        let r0 = detect_backing_key_and_tuning(&silent);
        assert_eq!(r0.analyzed_frames, 0);
        assert_eq!(r0.a4_hz, 440.0);
        assert_eq!(r0.scale.confidence, 0.0);

        let tiny = AudioBuffer::zeros(48_000, 1, 512).unwrap();
        assert_eq!(detect_backing_key_and_tuning(&tiny).analyzed_frames, 0);

        let mut poisoned = synth_chord_progression(
            48_000,
            &[&[48.0, 60.0, 64.0, 67.0], &[53.0, 60.0, 65.0, 69.0]],
            436.0,
        );
        poisoned.channels[0][100] = f32::NAN;
        poisoned.channels[1][2048] = f32::INFINITY;
        let r_p = detect_backing_key_and_tuning(&poisoned);
        assert!(r_p.a4_hz.is_finite() && (r_p.a4_hz - 436.0).abs() < 1.2, "got {:?}", r_p);
        assert!(r_p.tuning_offset_cents.is_finite() && r_p.tuning_offset_cents < -10.0);
        assert!(r_p.chroma.iter().all(|v| v.is_finite()));
    }
}
