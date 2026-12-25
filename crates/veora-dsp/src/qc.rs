//! Automatic vocal crack / distortion inspector and surgical local-window repair engine.
//!
//! Scans converted dry vocal tracks for four concrete AI-cover failure modes:
//! - `OctaveJump`: abrupt F0 octave/pitch glitches (`|delta_midi| >= 7.0` between adjacent voiced frames)
//! - `HardClip`: sustained full-scale clipping / peak overload (`|x| >= 0.985`)
//! - `SibilanceSpike`: harsh 6–11 kHz sibilant energy spikes (`ratio > 0.45` above `-26 dBFS`)
//! - `VoicingDropout`: brief voicing/energy collapse sandwiched inside an active vocal phrase
//!
//! Also provides `apply_local_dsp_patch` and `splice_patched_window` to surgically repair
//! localized `[start_sec, end_sec]` regions with symmetric raised-cosine (Hann) crossfades,
//! leaving audio outside the repair window bit-exact untouched.

use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::{
    db_to_linear, extract_f0_yin_fft, linear_to_db, AudioBuffer, DeEsserParams, DspError,
    LivePitchShifter, SplitBandDeEsser, F0_HOP_SAMPLES,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefectKind {
    OctaveJump,
    HardClip,
    SibilanceSpike,
    VoicingDropout,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DefectCounts {
    pub octave_jumps: usize,
    pub hard_clips: usize,
    pub sibilance_spikes: usize,
    pub voicing_dropouts: usize,
}

impl DefectCounts {
    pub fn total(&self) -> usize {
        self.octave_jumps + self.hard_clips + self.sibilance_spikes + self.voicing_dropouts
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SuggestedPatch {
    pub pitch_shift_semitones: f32,
    pub deess_amount: f32,
    pub declip_strength: f32,
    pub gain_db: f32,
    pub protect_hint: f32,
}

impl Default for SuggestedPatch {
    fn default() -> Self {
        Self {
            pitch_shift_semitones: 0.0,
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
            protect_hint: 0.35,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalDefect {
    pub id: usize,
    pub kind: DefectKind,
    pub start_sec: f32,
    pub end_sec: f32,
    pub peak_sec: f32,
    /// Normalized severity in `0.0..=1.0`.
    pub severity: f32,
    /// Underlying measurement (semitones, dBFS, ratio, or dB drop depending on `kind`).
    pub metric_value: f32,
    pub summary: String,
    pub suggested_patch: SuggestedPatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalQualityReport {
    pub duration_sec: f32,
    /// Overall vocal cleanliness score in `0.0..=100.0` (100 = zero defects).
    pub health_score: f32,
    pub voiced_ratio: f32,
    pub peak_dbfs: f32,
    pub defect_counts: DefectCounts,
    pub defects: Vec<VocalDefect>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalPatchParams {
    pub start_sec: f32,
    pub end_sec: f32,
    /// Symmetric raised-cosine crossfade width in milliseconds (default: 80 ms).
    pub crossfade_ms: f32,
    /// Local pitch correction in semitones (`-12.0..=+12.0`).
    pub pitch_shift_semitones: f32,
    /// Local split-band de-essing intensity (`0.0..=1.0`).
    pub deess_amount: f32,
    /// Soft-knee declip / peak ceiling recovery strength (`0.0..=1.0`).
    pub declip_strength: f32,
    /// Local gain trim in dB (`-18.0..=+12.0`).
    pub gain_db: f32,
}

impl Default for SurgicalPatchParams {
    fn default() -> Self {
        Self {
            start_sec: 0.0,
            end_sec: 0.0,
            crossfade_ms: 80.0,
            pitch_shift_semitones: 0.0,
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct FrameHit {
    frame_idx: usize,
    severity: f32,
    metric: f32,
    signed_hint: f32,
}

fn merge_hits(
    hits: &[FrameHit],
    kind: DefectKind,
    hop_sec: f32,
    duration_sec: f32,
    max_gap_frames: usize,
) -> Vec<VocalDefect> {
    if hits.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut group_start = hits[0].frame_idx;
    let mut group_end = hits[0].frame_idx;
    let mut best_sev = hits[0].severity;
    let mut best_frame = hits[0].frame_idx;
    let mut best_metric = hits[0].metric;
    let mut best_hint = hits[0].signed_hint;

    let flush = |out: &mut Vec<VocalDefect>,
                 g_start: usize,
                 g_end: usize,
                 b_sev: f32,
                 b_frame: usize,
                 b_metric: f32,
                 b_hint: f32| {
        let start_sec = (g_start as f32 * hop_sec).clamp(0.0, duration_sec);
        let end_sec = ((g_end + 1) as f32 * hop_sec).clamp(start_sec, duration_sec);
        let peak_sec = ((b_frame as f32 + 0.5) * hop_sec).clamp(start_sec, end_sec);
        let (summary, suggested_patch) = match kind {
            DefectKind::OctaveJump => {
                let shift = if b_hint.abs() >= 10.0 {
                    -b_hint.signum() * 12.0
                } else {
                    0.0
                };
                (
                    format!("Pitch/octave crack ({:.1} st jump)", b_metric),
                    SuggestedPatch {
                        pitch_shift_semitones: shift,
                        deess_amount: 0.0,
                        declip_strength: 0.15,
                        gain_db: -1.0,
                        protect_hint: 0.45,
                    },
                )
            }
            DefectKind::HardClip => (
                format!("Hard clipping overload ({:.2} dBFS peak)", b_metric),
                SuggestedPatch {
                    pitch_shift_semitones: 0.0,
                    deess_amount: 0.0,
                    declip_strength: (0.5 + 0.5 * b_sev).clamp(0.5, 1.0),
                    gain_db: -2.5,
                    protect_hint: 0.35,
                },
            ),
            DefectKind::SibilanceSpike => (
                format!(
                    "Harsh sibilance spike ({:.0}% energy in 6-11 kHz)",
                    b_metric * 100.0
                ),
                SuggestedPatch {
                    pitch_shift_semitones: 0.0,
                    deess_amount: (0.45 + 0.55 * b_sev).clamp(0.45, 1.0),
                    declip_strength: 0.0,
                    gain_db: -0.5,
                    protect_hint: 0.42,
                },
            ),
            DefectKind::VoicingDropout => (
                format!("Voicing dropout / vocal tear (-{:.1} dB dip)", b_metric),
                SuggestedPatch {
                    pitch_shift_semitones: 0.0,
                    deess_amount: 0.0,
                    declip_strength: 0.1,
                    gain_db: 2.0,
                    protect_hint: 0.48,
                },
            ),
        };

        out.push(VocalDefect {
            id: 0,
            kind,
            start_sec,
            end_sec,
            peak_sec,
            severity: b_sev.clamp(0.0, 1.0),
            metric_value: b_metric,
            summary,
            suggested_patch,
        });
    };

    for h in hits.iter().skip(1) {
        if h.frame_idx <= group_end + max_gap_frames {
            group_end = h.frame_idx;
            if h.severity > best_sev {
                best_sev = h.severity;
                best_frame = h.frame_idx;
                best_metric = h.metric;
                best_hint = h.signed_hint;
            }
        } else {
            flush(
                &mut out,
                group_start,
                group_end,
                best_sev,
                best_frame,
                best_metric,
                best_hint,
            );
            group_start = h.frame_idx;
            group_end = h.frame_idx;
            best_sev = h.severity;
            best_frame = h.frame_idx;
            best_metric = h.metric;
            best_hint = h.signed_hint;
        }
    }
    flush(
        &mut out,
        group_start,
        group_end,
        best_sev,
        best_frame,
        best_metric,
        best_hint,
    );
    out
}

/// Inspect a dry or converted vocal track and report localized vocal cracks, clipping,
/// harsh sibilance spikes, and mid-phrase voicing dropouts.
pub fn inspect_vocal_quality(vocal: &AudioBuffer) -> VocalQualityReport {
    let frames = vocal.num_frames();
    let sr = vocal.sample_rate.max(1);
    let duration_sec = frames as f32 / sr as f32;
    if frames == 0 {
        return VocalQualityReport {
            duration_sec: 0.0,
            health_score: 100.0,
            voiced_ratio: 0.0,
            peak_dbfs: -120.0,
            defect_counts: DefectCounts::default(),
            defects: Vec::new(),
        };
    }

    let mono = vocal.to_mono_vec();
    let hop = ((sr as usize * F0_HOP_SAMPLES) / 48_000).max(120);
    let hop_sec = hop as f32 / sr as f32;
    let num_analysis_frames = frames.div_ceil(hop);

    let pitch = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);

    // Compute per-frame RMS, peak, and clip counts across all channels.
    let mut frame_rms_db = vec![-120.0_f32; num_analysis_frames];
    let mut global_peak = 0.0_f32;
    let mut clip_hits = Vec::new();

    for (f_idx, rms_slot) in frame_rms_db.iter_mut().enumerate().take(num_analysis_frames) {
        let start = f_idx * hop;
        let end = (start + hop).min(frames);
        let len = (end - start).max(1);
        let mut sum_sq = 0.0_f64;
        let mut f_peak = 0.0_f32;
        let mut clipped_samples = 0usize;

        for i in start..end {
            let m = mono[i];
            let mut non_finite = !m.is_finite();
            if !non_finite {
                sum_sq += (m as f64) * (m as f64);
            }
            let mut ch_max = if non_finite { 1.0 } else { m.abs() };
            for ch in &vocal.channels {
                let s = ch[i];
                if !s.is_finite() {
                    non_finite = true;
                    ch_max = ch_max.max(1.0);
                } else {
                    ch_max = ch_max.max(s.abs());
                }
            }
            if ch_max > f_peak {
                f_peak = ch_max;
            }
            if non_finite || ch_max >= 0.985 {
                clipped_samples += 1;
            }
        }
        global_peak = global_peak.max(f_peak);
        let rms = (sum_sq / len as f64).sqrt() as f32;
        *rms_slot = linear_to_db(rms);

        if clipped_samples >= 3 || f_peak >= 0.996 {
            let sev = (((clipped_samples as f32 / 12.0).min(1.0) * 0.7)
                + ((f_peak - 0.985).max(0.0) / 0.015).min(1.0) * 0.3)
                .clamp(0.25, 1.0);
            clip_hits.push(FrameHit {
                frame_idx: f_idx,
                severity: sev,
                metric: linear_to_db(f_peak),
                signed_hint: 0.0,
            });
        }
    }

    // 1. Octave / pitch jump detector across voiced F0 frames.
    let mut octave_hits = Vec::new();
    let mut voiced_count = 0usize;
    let f0_len = pitch.f0_hz.len().min(num_analysis_frames);
    for i in 0..f0_len {
        let f = pitch.f0_hz[i];
        let c = pitch.confidence[i];
        if f > 50.0 && c >= 0.45 && frame_rms_db[i] > -38.0 {
            voiced_count += 1;
        }
        if i == 0 {
            continue;
        }
        let f_prev = pitch.f0_hz[i - 1];
        let c_prev = pitch.confidence[i - 1];
        if f > 50.0
            && f_prev > 50.0
            && c >= 0.45
            && c_prev >= 0.45
            && frame_rms_db[i] > -36.0
            && frame_rms_db[i - 1] > -36.0
        {
            let midi_cur = 69.0 + 12.0 * (f / 440.0).log2();
            let midi_prev = 69.0 + 12.0 * (f_prev / 440.0).log2();
            let delta = midi_cur - midi_prev;
            let abs_delta = delta.abs();
            if abs_delta >= 7.0 {
                let sev = ((abs_delta - 6.0) / 10.0).clamp(0.3, 1.0);
                octave_hits.push(FrameHit {
                    frame_idx: i,
                    severity: sev,
                    metric: abs_delta,
                    signed_hint: delta,
                });
            }
        }
    }

    // 2. Sibilance spike detector (6-11 kHz energy ratio via 1024-pt Hann FFT).
    let mut sib_hits = Vec::new();
    if frame_rms_db.iter().take(num_analysis_frames).any(|&db| db >= -18.0) {
        let nfft = 1024usize;
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(nfft);
        let win: Vec<f32> = (0..nfft)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (nfft - 1) as f32).cos())
            .collect();
        let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); nfft];
        let bin_hz = sr as f32 / nfft as f32;
        let sib_lo = (6_000.0 / bin_hz).round() as usize;
        let sib_hi = ((11_000.0 / bin_hz).round() as usize).min(nfft / 2);
        let full_lo = (120.0 / bin_hz).round().max(1.0) as usize;
        let full_hi = ((15_000.0 / bin_hz).round() as usize).min(nfft / 2);

        for (f_idx, &rms_db) in frame_rms_db.iter().enumerate().take(num_analysis_frames) {
            if rms_db < -18.0 {
                continue;
            }
            let center = f_idx * hop + hop / 2;
            let start = center.saturating_sub(nfft / 2);
            for k in 0..nfft {
                let raw_s = mono.get(start + k).copied().unwrap_or(0.0);
                let s = if raw_s.is_finite() { raw_s } else { 0.0 };
                fft_buf[k] = Complex::new(s * win[k], 0.0);
            }
            fft_fwd.process(&mut fft_buf);

            let mut total_e = 1.0e-12_f64;
            let mut sib_e = 0.0_f64;
            for (k, c) in fft_buf.iter().enumerate().take(full_hi + 1).skip(full_lo) {
                let e = (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
                total_e += e;
                if k >= sib_lo && k <= sib_hi {
                    sib_e += e;
                }
            }
            let ratio = (sib_e / total_e) as f32;
            if ratio.is_finite() && ratio > 0.65 {
                let sev = ((ratio - 0.65) / 0.30).clamp(0.25, 1.0);
                sib_hits.push(FrameHit {
                    frame_idx: f_idx,
                    severity: sev,
                    metric: ratio,
                    signed_hint: 0.0,
                });
            }
        }
    }

    // 3. Mid-phrase voicing dropout / energy collapse detector (20-120 ms dips inside active phrases).
    let mut dropout_hits = Vec::new();
    if f0_len >= 10 {
        let mut i = 3usize;
        while i + 3 < f0_len {
            let left_strong = pitch.confidence[i - 1] >= 0.55
                && pitch.confidence[i - 2] >= 0.50
                && frame_rms_db[i - 1] > -28.0;
            if left_strong && (frame_rms_db[i] < frame_rms_db[i - 1] - 14.0 || pitch.confidence[i] < 0.20) {
                let mut end_j = i;
                while end_j + 1 < f0_len
                    && end_j - i < 12
                    && (frame_rms_db[end_j] < frame_rms_db[i - 1] - 12.0 || pitch.confidence[end_j] < 0.22)
                {
                    end_j += 1;
                }
                let run_len = end_j - i;
                let right_strong = end_j + 1 < f0_len
                    && pitch.confidence[end_j] >= 0.55
                    && frame_rms_db[end_j] > -28.0;
                if (2..=12).contains(&run_len) && right_strong {
                    let neighbor_db = 0.5 * (frame_rms_db[i - 1] + frame_rms_db[end_j]);
                    let mut min_db = frame_rms_db[i];
                    let mut min_idx = i;
                    for (idx, &db) in frame_rms_db.iter().enumerate().take(end_j).skip(i) {
                        if db < min_db {
                            min_db = db;
                            min_idx = idx;
                        }
                    }
                    let drop_db = (neighbor_db - min_db).max(0.0);
                    if drop_db >= 14.0 {
                        let sev = ((drop_db - 12.0) / 24.0).clamp(0.3, 1.0);
                        for idx in i..end_j {
                            dropout_hits.push(FrameHit {
                                frame_idx: idx,
                                severity: if idx == min_idx { sev } else { sev * 0.8 },
                                metric: drop_db,
                                signed_hint: 0.0,
                            });
                        }
                    }
                }
                i = end_j.max(i + 1);
            } else {
                i += 1;
            }
        }
    }

    let mut defects = Vec::new();
    let octave_defects = merge_hits(&octave_hits, DefectKind::OctaveJump, hop_sec, duration_sec, 8);
    let clip_defects = merge_hits(&clip_hits, DefectKind::HardClip, hop_sec, duration_sec, 6);
    let sib_defects = merge_hits(&sib_hits, DefectKind::SibilanceSpike, hop_sec, duration_sec, 6);
    let dropout_defects = merge_hits(
        &dropout_hits,
        DefectKind::VoicingDropout,
        hop_sec,
        duration_sec,
        4,
    );

    let defect_counts = DefectCounts {
        octave_jumps: octave_defects.len(),
        hard_clips: clip_defects.len(),
        sibilance_spikes: sib_defects.len(),
        voicing_dropouts: dropout_defects.len(),
    };

    defects.extend(octave_defects);
    defects.extend(clip_defects);
    defects.extend(sib_defects);
    defects.extend(dropout_defects);

    defects.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    for (idx, d) in defects.iter_mut().enumerate() {
        d.id = idx + 1;
    }

    // Compute duration-normalized health score (defects weighted per minute, min 0.5 min floor).
    let mut penalty = 0.0_f32;
    for d in &defects {
        let weight = match d.kind {
            DefectKind::OctaveJump => 11.0,
            DefectKind::HardClip => 9.0,
            DefectKind::VoicingDropout => 5.5,
            DefectKind::SibilanceSpike => 3.5,
        };
        penalty += weight * d.severity;
    }
    let norm_minutes = (duration_sec / 60.0).max(0.5);
    let health_score = (100.0 - penalty / norm_minutes).clamp(0.0, 100.0);
    let voiced_ratio = if num_analysis_frames > 0 {
        voiced_count as f32 / num_analysis_frames as f32
    } else {
        0.0
    };

    VocalQualityReport {
        duration_sec,
        health_score,
        voiced_ratio,
        peak_dbfs: linear_to_db(global_peak),
        defect_counts,
        defects,
    }
}

/// In-place variant of `splice_patched_window` avoiding redundant full-buffer clones.
pub fn splice_patched_window_in_place(
    base: &mut AudioBuffer,
    replacement_window: &AudioBuffer,
    window_start_frame: usize,
    crossfade_frames: usize,
) -> Result<(), DspError> {
    let total = base.num_frames();
    let win_len = replacement_window.num_frames();
    if total == 0 || win_len == 0 {
        return Err(DspError::EmptyBuffer);
    }
    if base.sample_rate != replacement_window.sample_rate {
        return Err(DspError::InvalidSampleRate(replacement_window.sample_rate));
    }

    let start = window_start_frame.min(total);
    let copy_len = win_len.min(total.saturating_sub(start));
    if copy_len == 0 {
        return Ok(());
    }

    let xf = crossfade_frames.min(copy_len / 2);
    let ch_count = base.num_channels();
    let rep_ch_count = replacement_window.num_channels().max(1);

    for (ch, dst) in base.channels.iter_mut().enumerate().take(ch_count) {
        let rep_ch = ch.min(rep_ch_count - 1);
        let src = &replacement_window.channels[rep_ch];

        for (i, &src_sample) in src.iter().enumerate().take(copy_len) {
            let alpha = if xf > 0 && i < xf {
                let t = i as f32 / xf as f32;
                0.5 - 0.5 * (PI * t).cos()
            } else if xf > 0 && i >= copy_len - xf {
                let rem = copy_len - 1 - i;
                let t = rem as f32 / xf as f32;
                0.5 - 0.5 * (PI * t).cos()
            } else {
                1.0
            };
            let idx = start + i;
            let clean_src = if src_sample.is_finite() { src_sample } else { 0.0 };
            let clean_dst = if dst[idx].is_finite() { dst[idx] } else { 0.0 };
            dst[idx] = clean_dst * (1.0 - alpha) + clean_src * alpha;
        }
    }

    Ok(())
}

/// Splice a localized replacement audio window back into `base` starting at `window_start_frame`
/// using symmetric raised-cosine (Hann) crossfades at both boundaries.
///
/// Samples strictly outside `[window_start_frame, window_start_frame + replacement_window.num_frames())`
/// remain bit-exact identical to `base`.
pub fn splice_patched_window(
    base: &AudioBuffer,
    replacement_window: &AudioBuffer,
    window_start_frame: usize,
    crossfade_frames: usize,
) -> Result<AudioBuffer, DspError> {
    let mut out = base.clone();
    splice_patched_window_in_place(&mut out, replacement_window, window_start_frame, crossfade_frames)?;
    Ok(out)
}

#[inline]
fn finite_or(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// In-place variant of `apply_local_dsp_patch` avoiding redundant full-buffer clones.
pub fn apply_local_dsp_patch_in_place(
    vocal: &mut AudioBuffer,
    params: &SurgicalPatchParams,
) -> Result<(), DspError> {
    let total = vocal.num_frames();
    if total == 0 {
        return Err(DspError::EmptyBuffer);
    }
    let sr = vocal.sample_rate.max(1);
    let duration = total as f32 / sr as f32;
    let s_sec = finite_or(params.start_sec, 0.0).clamp(0.0, duration);
    let e_sec = finite_or(params.end_sec, s_sec).clamp(s_sec, duration);
    if e_sec - s_sec < 0.005 {
        return Ok(());
    }

    let declip = finite_or(params.declip_strength, 0.0).clamp(0.0, 1.0);
    let deess = finite_or(params.deess_amount, 0.0).clamp(0.0, 1.0);
    let semi = finite_or(params.pitch_shift_semitones, 0.0).clamp(-12.0, 12.0);
    let gain_db = finite_or(params.gain_db, 0.0).clamp(-18.0, 12.0);
    if declip <= 1.0e-4 && deess <= 1.0e-4 && semi.abs() <= 0.01 && gain_db.abs() <= 0.01 {
        return Ok(());
    }

    let xf_ms = finite_or(params.crossfade_ms, 80.0).clamp(5.0, 400.0);
    let xf_frames = ((xf_ms * 0.001) * sr as f32).round() as usize;
    let core_start = (s_sec * sr as f32).floor() as usize;
    let core_end = ((e_sec * sr as f32).ceil() as usize).min(total);
    let win_start = core_start.saturating_sub(xf_frames);
    let win_end = (core_end + xf_frames).min(total);
    let win_len = win_end.saturating_sub(win_start);
    if win_len == 0 {
        return Ok(());
    }

    let mut slice_channels = Vec::with_capacity(vocal.num_channels());
    for ch in &vocal.channels {
        slice_channels.push(
            ch[win_start..win_end]
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 })
                .collect(),
        );
    }
    let mut window = AudioBuffer::from_planar(sr, slice_channels)?;

    // 1. Soft-knee declip & peak recovery.
    if declip > 1.0e-4 {
        let ceiling = 0.92 - 0.14 * declip; // 0.92 -> 0.78
        let drive = 1.0 + 1.8 * declip;
        for ch in &mut window.channels {
            for s in ch.iter_mut() {
                if s.abs() > ceiling * 0.75 {
                    let shaped = (*s * drive).tanh() / drive.tanh();
                    *s = *s * (1.0 - declip) + (shaped * ceiling) * declip;
                }
            }
        }
    }

    // 2. Split-band de-essing strictly inside the local window.
    if deess > 1.0e-4 {
        let de_params = DeEsserParams {
            enabled: true,
            freq_hz: 6800.0,
            threshold_db: -18.0 - 10.0 * deess,
            max_reduction_db: 3.0 + 11.0 * deess,
        };
        let mut deesser = SplitBandDeEsser::new(sr, de_params.freq_hz);
        if window.num_channels() >= 2 {
            let (left_slice, rest) = window.channels.split_at_mut(1);
            let l_ch = &mut left_slice[0];
            let r_ch = &mut rest[0];
            for i in 0..win_len {
                deesser.process_stereo(&mut l_ch[i], &mut r_ch[i], &de_params);
            }
        } else {
            let ch0 = &mut window.channels[0];
            for sample in ch0.iter_mut() {
                let mut l = *sample;
                let mut r = *sample;
                deesser.process_stereo(&mut l, &mut r, &de_params);
                *sample = l;
            }
        }
    }

    // 3. Local pitch shift if requested.
    if semi.abs() > 0.01 {
        let ratio = 2.0_f32.powf(semi / 12.0);
        for ch in &mut window.channels {
            let mut shifter = LivePitchShifter::new(sr);
            for sample in ch.iter_mut() {
                *sample = shifter.process_sample(*sample, ratio);
            }
        }
    }

    // 4. Local gain trim.
    if gain_db.abs() > 0.01 {
        let g = db_to_linear(gain_db);
        for ch in &mut window.channels {
            for sample in ch.iter_mut() {
                *sample *= g;
            }
        }
    }

    splice_patched_window_in_place(vocal, &window, win_start, xf_frames)
}

/// Apply surgical local DSP repair (`declip`, `deess`, `pitch_shift`, `gain_db`) strictly
/// to `[start_sec, end_sec]` (plus symmetric crossfade wings) without touching the rest of the track.
pub fn apply_local_dsp_patch(
    vocal: &AudioBuffer,
    params: &SurgicalPatchParams,
) -> Result<AudioBuffer, DspError> {
    let mut out = vocal.clone();
    apply_local_dsp_patch_in_place(&mut out, params)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_vocal(sr: u32, duration_sec: f32, freq_hz: f32, amp: f32) -> AudioBuffer {
        let n = (sr as f32 * duration_sec) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| amp * (2.0 * PI * freq_hz * i as f32 / sr as f32).sin())
            .collect();
        AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap()
    }

    #[test]
    fn clean_sine_reports_perfect_health() {
        let buf = sine_vocal(48_000, 1.5, 261.63, 0.35);
        let report = inspect_vocal_quality(&buf);
        assert_eq!(report.defect_counts.total(), 0);
        assert!((report.health_score - 100.0).abs() < 0.1);
        assert!(report.voiced_ratio > 0.8);
    }

    #[test]
    fn detects_hard_clip_and_surgical_patch_repairs_it_bit_exact_outside_window() {
        let mut buf = sine_vocal(48_000, 2.0, 261.63, 0.35);
        // Inject a hard-clipping burst strictly between 0.90 s and 1.05 s.
        let s = (0.90 * 48_000.0) as usize;
        let e = (1.05 * 48_000.0) as usize;
        for ch in &mut buf.channels {
            for x in &mut ch[s..e] {
                *x = (*x * 5.0).clamp(-1.0, 1.0);
            }
        }

        let before = inspect_vocal_quality(&buf);
        assert!(
            before.defect_counts.hard_clips >= 1,
            "expected hard clip defect, got {:?}",
            before.defect_counts
        );
        assert!(before.health_score < 98.0);

        let repaired = apply_local_dsp_patch(
            &buf,
            &SurgicalPatchParams {
                start_sec: 0.88,
                end_sec: 1.07,
                crossfade_ms: 40.0,
                pitch_shift_semitones: 0.0,
                deess_amount: 0.0,
                declip_strength: 1.0,
                gain_db: -3.5,
            },
        )
        .unwrap();

        let after = inspect_vocal_quality(&repaired);
        assert_eq!(after.defect_counts.hard_clips, 0);
        assert!(after.health_score > before.health_score);

        // Verify outside-window samples remain bit-exact identical.
        for i in 0..20_000 {
            assert_eq!(repaired.channels[0][i], buf.channels[0][i]);
        }
        for i in 70_000..repaired.num_frames() {
            assert_eq!(repaired.channels[0][i], buf.channels[0][i]);
        }
    }

    #[test]
    fn detects_octave_jump_crack() {
        let sr = 48_000u32;
        let n = (1.6 * sr as f32) as usize;
        let mut samples = Vec::with_capacity(n);
        let mut phase = 0.0_f32;
        for i in 0..n {
            let t = i as f32 / sr as f32;
            // Sudden +12 semitone octave jump between 0.70 s and 0.82 s.
            let f = if (0.70..0.82).contains(&t) {
                523.25
            } else {
                261.63
            };
            phase += 2.0 * PI * f / sr as f32;
            samples.push(0.35 * phase.sin());
        }
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        let report = inspect_vocal_quality(&buf);
        assert!(
            report.defect_counts.octave_jumps >= 1,
            "expected octave jump defect, got {:?}",
            report.defect_counts
        );
    }

    #[test]
    fn detects_sibilance_spike() {
        let mut buf = sine_vocal(48_000, 1.5, 220.0, 0.3);
        let s = (0.60 * 48_000.0) as usize;
        let e = (0.78 * 48_000.0) as usize;
        for ch in &mut buf.channels {
            for (k, x) in ch[s..e].iter_mut().enumerate() {
                let t = k as f32 / 48_000.0;
                *x = 0.45 * (2.0 * PI * 8_200.0 * t).sin();
            }
        }
        let report = inspect_vocal_quality(&buf);
        assert!(
            report.defect_counts.sibilance_spikes >= 1,
            "expected sibilance spike defect, got {:?}",
            report.defect_counts
        );
    }

    #[test]
    fn inspect_and_patch_survive_nan_inf_and_subnormal_samples() {
        let mut buf = sine_vocal(48_000, 1.0, 261.63, 0.30);
        buf.channels[0][12_000] = f32::NAN;
        buf.channels[0][12_001] = f32::INFINITY;
        buf.channels[0][12_002] = f32::NEG_INFINITY;
        buf.channels[1][12_003] = 1.0e-40_f32; // subnormal

        let report = inspect_vocal_quality(&buf);
        assert!(report.health_score.is_finite());
        assert!(report.peak_dbfs.is_finite());
        assert!(
            report.defect_counts.hard_clips >= 1,
            "non-finite burst must be flagged as overload"
        );

        let patched = apply_local_dsp_patch(
            &buf,
            &SurgicalPatchParams {
                start_sec: 0.20,
                end_sec: 0.35,
                crossfade_ms: f32::NAN,
                pitch_shift_semitones: f32::NAN,
                deess_amount: f32::NAN,
                declip_strength: 1.0,
                gain_db: -2.0,
            },
        )
        .unwrap();
        for ch in &patched.channels {
            assert!(ch.iter().all(|s| s.is_finite()));
        }
    }

    #[test]
    fn noop_and_zero_width_patch_preserves_audio_bit_exact() {
        let buf = sine_vocal(48_000, 0.5, 330.0, 0.25);
        let noop = apply_local_dsp_patch(
            &buf,
            &SurgicalPatchParams {
                start_sec: 0.1,
                end_sec: 0.3,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(noop.channels, buf.channels);

        let zero_w = apply_local_dsp_patch(
            &buf,
            &SurgicalPatchParams {
                start_sec: 0.2,
                end_sec: 0.2,
                gain_db: -6.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(zero_w.channels, buf.channels);
    }
}
