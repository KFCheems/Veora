use std::f64::consts::PI;
use std::path::Path;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::alignment::{
    micro_align_vocal_phrases_in_place, PhraseAlignmentReport,
    PHRASE_MICRO_ALIGN_DEFAULT_MAX_SHIFT_MS,
};
use crate::codec::{decode_audio_file, export_flac_24bit, export_wav, ExportBitDepth, WavBitDepth};
use crate::dynamics::{
    DeEsserParams, PocketDuckerParams, SidechainPocketDucker, SplitBandDeEsser, VocalCompressor,
    VocalCompressorParams,
};
use crate::eq::{default_vocal_eq_bands, EqBandParams, ParametricEq4Band};
use crate::fft_meter::{SpectrumAnalyzer, StereoCorrelationMeter, SPECTRUM_BANDS};
use crate::limiter::{measure_true_peak_dbtp, TruePeakLimiter};
use crate::live_pitch::LivePitchShifter;
use crate::loudness::{measure_loudness, RealtimeLoudnessTracker};
use crate::phrase::{
    detect_backing_key_and_tuning, detect_musical_scale, estimate_tempo_bpm, BackingKeyAnalysis,
    DetectedScale,
};
use crate::pitch::extract_f0_yin_fft;
use crate::resampler::resample_buffer;
use crate::reverb::{HadamardFdnReverb, ReverbParams};
use crate::{db_to_linear, AudioBuffer, DspError};

/// Real-time A/B auditioning mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MonitorMode {
    Original,
    #[default]
    Cover,
    VocalOnly,
    BackingOnly,
}

/// Complete real-time & offline mixing/mastering rack parameters.
/// Shared atomically via `ArcSwap<MixRackParams>` with the real-time audio thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixRackParams {
    pub monitor_mode: MonitorMode,
    /// Converted vocal trim in dB (relative to auto-LUFS baseline).
    pub vocal_gain_db: f32,
    /// Backing track trim in dB.
    pub backing_gain_db: f32,
    /// Harmony/reverb residual bed trim in dB.
    pub harmony_gain_db: f32,
    /// Mix ratio between original dry vocal (0.0) and AI converted vocal (1.0).
    pub dry_wet: f32,
    /// Automatically match converted vocal LUFS to original dry vocal baseline.
    pub auto_lufs_match: bool,
    /// Pre-computed auto-LUFS makeup gain in dB (applied when `auto_lufs_match` is true).
    pub auto_vocal_match_gain_db: f32,
    /// Master target loudness in LUFS (e.g., `-14.0` streaming, `-11.0` modern pop, `-9.0` loud).
    pub master_target_lufs: f32,
    /// Pre-computed master bus gain in dB to hit target LUFS cleanly before the limiter.
    pub master_trim_db: f32,
    /// Brickwall True Peak ceiling in dBTP (`-1.0` recommended).
    pub true_peak_ceiling_dbtp: f32,
    pub eq_bands: [EqBandParams; 4],
    pub deesser: DeEsserParams,
    pub compressor: VocalCompressorParams,
    pub reverb: ReverbParams,
    pub pocket_ducker: PocketDuckerParams,
}

impl Default for MixRackParams {
    fn default() -> Self {
        Self {
            monitor_mode: MonitorMode::Cover,
            vocal_gain_db: 0.0,
            backing_gain_db: 0.0,
            harmony_gain_db: -6.0,
            dry_wet: 1.0,
            auto_lufs_match: true,
            auto_vocal_match_gain_db: 0.0,
            master_target_lufs: -14.0,
            master_trim_db: 0.0,
            true_peak_ceiling_dbtp: -1.0,
            eq_bands: default_vocal_eq_bands(),
            deesser: DeEsserParams::default(),
            compressor: VocalCompressorParams::default(),
            reverb: ReverbParams::default(),
            pocket_ducker: PocketDuckerParams::default(),
        }
    }
}

/// Compute dB gain needed so `converted_vocal` matches `original_vocal` integrated LUFS,
/// clamped to a safe `[-18.0, +18.0]` dB range.
pub fn compute_auto_vocal_match_gain_db(
    original_vocal: &AudioBuffer,
    converted_vocal: &AudioBuffer,
) -> f32 {
    let orig_lufs = measure_loudness(original_vocal)
        .map(|r| r.integrated_lufs)
        .unwrap_or(-20.0);
    let conv_lufs = measure_loudness(converted_vocal)
        .map(|r| r.integrated_lufs)
        .unwrap_or(-20.0);
    if orig_lufs < -60.0 || conv_lufs < -60.0 {
        0.0
    } else {
        (orig_lufs - conv_lufs).clamp(-18.0, 18.0)
    }
}

/// Zero-allocation mastering mixer shared identically by the real-time audio engine
/// and the offline lossless exporter ("what you hear is what you export").
pub struct MasteringMixer {
    sample_rate: u32,
    smooth_coeff: f32,
    smooth_vocal_gain: f32,
    smooth_backing_gain: f32,
    smooth_harmony_gain: f32,
    smooth_dry_wet: f32,
    smooth_master_gain: f32,
    eq: ParametricEq4Band,
    deesser: SplitBandDeEsser,
    compressor: VocalCompressor,
    reverb: HadamardFdnReverb,
    ducker: SidechainPocketDucker,
    limiter: TruePeakLimiter,
    loudness: RealtimeLoudnessTracker,
    spectrum: SpectrumAnalyzer,
    correlation: StereoCorrelationMeter,
}

impl MasteringMixer {
    pub fn new(sample_rate: u32, initial: &MixRackParams) -> Self {
        let sr = sample_rate.max(1);
        let smooth_coeff = 1.0 - (-1.0 / (sr as f32 * 0.008)).exp(); // 8 ms zipper-free smoothing
        Self {
            sample_rate: sr,
            smooth_coeff,
            smooth_vocal_gain: 1.0,
            smooth_backing_gain: 1.0,
            smooth_harmony_gain: db_to_linear(initial.harmony_gain_db),
            smooth_dry_wet: initial.dry_wet.clamp(0.0, 1.0),
            smooth_master_gain: 1.0,
            eq: ParametricEq4Band::new(sr, initial.eq_bands),
            deesser: SplitBandDeEsser::new(sr, initial.deesser.freq_hz),
            compressor: VocalCompressor::new(sr),
            reverb: HadamardFdnReverb::new(sr),
            ducker: SidechainPocketDucker::new(sr),
            limiter: TruePeakLimiter::new(sr, initial.true_peak_ceiling_dbtp),
            loudness: RealtimeLoudnessTracker::new(sr),
            spectrum: SpectrumAnalyzer::new(sr),
            correlation: StereoCorrelationMeter::new(sr),
        }
    }

    pub fn reset(&mut self) {
        self.eq.reset();
        self.deesser.reset();
        self.compressor.reset();
        self.reverb.reset();
        self.ducker.reset();
        self.limiter.reset();
        self.loudness.reset();
        self.spectrum.reset();
        self.correlation.reset();
    }

    pub fn reset_peak_hold(&mut self) {
        self.limiter.reset_peak_hold();
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn deesser_gr_db(&self) -> f32 {
        self.deesser.gain_reduction_db()
    }

    pub fn compressor_gr_db(&self) -> f32 {
        self.compressor.gain_reduction_db()
    }

    pub fn ducker_gr_db(&self) -> f32 {
        self.ducker.gain_reduction_db()
    }

    pub fn limiter_gr_db(&self) -> f32 {
        self.limiter.gain_reduction_db()
    }

    pub fn recent_true_peak_dbtp(&self) -> f32 {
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

    pub fn correlation(&self) -> f32 {
        self.correlation.value()
    }

    pub fn spectrum_bands_db(&self) -> &[f32; SPECTRUM_BANDS] {
        self.spectrum.bands_db()
    }

    /// Process a single stereo frame across all stems with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process_frame(
        &mut self,
        orig_l: f32,
        orig_r: f32,
        conv_voc_l: f32,
        conv_voc_r: f32,
        dry_voc_l: f32,
        dry_voc_r: f32,
        backing_l: f32,
        backing_r: f32,
        harmony_l: f32,
        harmony_r: f32,
        params: &MixRackParams,
    ) -> (f32, f32) {
        self.process_frame_with_limiter(
            orig_l,
            orig_r,
            conv_voc_l,
            conv_voc_r,
            dry_voc_l,
            dry_voc_r,
            backing_l,
            backing_r,
            harmony_l,
            harmony_r,
            params,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process_frame_with_limiter(
        &mut self,
        orig_l: f32,
        orig_r: f32,
        conv_voc_l: f32,
        conv_voc_r: f32,
        dry_voc_l: f32,
        dry_voc_r: f32,
        backing_l: f32,
        backing_r: f32,
        harmony_l: f32,
        harmony_r: f32,
        params: &MixRackParams,
        apply_limiter: bool,
    ) -> (f32, f32) {
        self.eq.update_bands(&params.eq_bands);
        self.limiter.set_ceiling_dbtp(params.true_peak_ceiling_dbtp);

        let vocal_target_db = params.vocal_gain_db
            + if params.auto_lufs_match {
                params.auto_vocal_match_gain_db
            } else {
                0.0
            };
        let target_v_gain = db_to_linear(vocal_target_db);
        let target_b_gain = db_to_linear(params.backing_gain_db);
        let target_h_gain = db_to_linear(params.harmony_gain_db);
        let target_dw = params.dry_wet.clamp(0.0, 1.0);
        let target_m_gain = db_to_linear(params.master_trim_db);

        let c = self.smooth_coeff;
        self.smooth_vocal_gain += (target_v_gain - self.smooth_vocal_gain) * c;
        self.smooth_backing_gain += (target_b_gain - self.smooth_backing_gain) * c;
        self.smooth_harmony_gain += (target_h_gain - self.smooth_harmony_gain) * c;
        self.smooth_dry_wet += (target_dw - self.smooth_dry_wet) * c;
        self.smooth_master_gain += (target_m_gain - self.smooth_master_gain) * c;

        // Dry/wet blend between phase-aligned original dry vocal and converted AI vocal.
        let dw = self.smooth_dry_wet;
        let mut vl = (dry_voc_l * (1.0 - dw) + conv_voc_l * dw) * self.smooth_vocal_gain;
        let mut vr = (dry_voc_r * (1.0 - dw) + conv_voc_r * dw) * self.smooth_vocal_gain;

        // Vocal processing strip: EQ -> De-Esser -> Optical/VCA Compressor -> FDN Space Reverb.
        self.eq.process_stereo(&mut vl, &mut vr);
        self.deesser.process_stereo(&mut vl, &mut vr, &params.deesser);
        self.compressor
            .process_stereo(&mut vl, &mut vr, &params.compressor);
        let voc_sc = 0.5 * (vl.abs() + vr.abs());
        self.reverb.process_stereo(&mut vl, &mut vr, &params.reverb);

        // Backing + vocal-pocket sidechain ducking so the lead vocal sits in the mix.
        let mut bl = backing_l * self.smooth_backing_gain;
        let mut br = backing_r * self.smooth_backing_gain;
        self.ducker
            .process_stereo(voc_sc, &mut bl, &mut br, &params.pocket_ducker);

        let hl = harmony_l * self.smooth_harmony_gain;
        let hr = harmony_r * self.smooth_harmony_gain;

        let (mut out_l, mut out_r) = match params.monitor_mode {
            MonitorMode::Original => (orig_l, orig_r),
            MonitorMode::VocalOnly => (vl, vr),
            MonitorMode::BackingOnly => (bl + hl, br + hr),
            MonitorMode::Cover => (
                (vl + bl + hl) * self.smooth_master_gain,
                (vr + br + hr) * self.smooth_master_gain,
            ),
        };

        // True Peak brickwall limiter runs on all monitored outputs to guarantee ear/DAC safety.
        if apply_limiter {
            self.limiter.process_stereo(&mut out_l, &mut out_r);
        }
        self.loudness.process_stereo_sample(out_l, out_r);
        self.spectrum.push_mono(0.5 * (out_l + out_r));
        self.correlation.push_stereo(out_l, out_r);

        (out_l, out_r)
    }
}

/// Offline mastering render using the exact same `MasteringMixer` DSP graph as real-time playback,
/// with automatic two-pass LUFS target normalization + PDC latency compensation + True Peak safety.
pub fn render_master_offline(
    original: &AudioBuffer,
    converted_vocal: &AudioBuffer,
    dry_vocal: &AudioBuffer,
    backing: &AudioBuffer,
    harmony: &AudioBuffer,
    params: &MixRackParams,
) -> Result<(AudioBuffer, f32), DspError> {
    let sr = backing.sample_rate;
    let frames = backing.num_frames();
    if frames == 0 {
        return Err(DspError::EmptyBuffer);
    }

    let run_pass = |p: &MixRackParams, apply_limiter: bool| -> AudioBuffer {
        let mut mixer = MasteringMixer::new(sr, p);
        let la = if apply_limiter {
            mixer.limiter.latency_samples()
        } else {
            0
        };
        let mut out_l = Vec::with_capacity(frames);
        let mut out_r = Vec::with_capacity(frames);

        // Pre-snap smoothers to exact initial values for offline bounce.
        mixer.smooth_vocal_gain = db_to_linear(
            p.vocal_gain_db
                + if p.auto_lufs_match {
                    p.auto_vocal_match_gain_db
                } else {
                    0.0
                },
        );
        mixer.smooth_backing_gain = db_to_linear(p.backing_gain_db);
        mixer.smooth_harmony_gain = db_to_linear(p.harmony_gain_db);
        mixer.smooth_dry_wet = p.dry_wet.clamp(0.0, 1.0);
        mixer.smooth_master_gain = db_to_linear(p.master_trim_db);

        let sample_at = |buf: &AudioBuffer, ch: usize, i: usize| -> f32 {
            let c = ch.min(buf.num_channels().saturating_sub(1));
            buf.channels
                .get(c)
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or(0.0)
        };

        for i in 0..(frames + la) {
            let (l, r) = mixer.process_frame_with_limiter(
                sample_at(original, 0, i),
                sample_at(original, 1, i),
                sample_at(converted_vocal, 0, i),
                sample_at(converted_vocal, 1, i),
                sample_at(dry_vocal, 0, i),
                sample_at(dry_vocal, 1, i),
                sample_at(backing, 0, i),
                sample_at(backing, 1, i),
                sample_at(harmony, 0, i),
                sample_at(harmony, 1, i),
                p,
                apply_limiter,
            );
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

    // Pass 1: measure true pre-limiter loudness with user trims.
    let mut pass1_params = params.clone();
    pass1_params.monitor_mode = MonitorMode::Cover;
    pass1_params.master_trim_db = 0.0;
    let first = run_pass(&pass1_params, false);
    let measured = measure_loudness(&first)?.integrated_lufs;
    drop(first);
    let mut trim_db = if measured > -55.0 {
        (params.master_target_lufs - measured).clamp(-24.0, 14.0)
    } else {
        0.0
    };

    // Pass 2: bounce with exact loudness trim into the 4x True Peak limiter.
    let mut pass2_params = pass1_params;
    pass2_params.master_trim_db = trim_db;
    let mut final_buf = run_pass(&pass2_params, true);

    // Optional corrective Pass 3 if limiter compression shifted loudness by > 0.45 LU.
    let lufs2 = measure_loudness(&final_buf)?.integrated_lufs;
    if lufs2 > -55.0 && (lufs2 - params.master_target_lufs).abs() > 0.45 {
        drop(final_buf);
        trim_db = (trim_db + (params.master_target_lufs - lufs2)).clamp(-24.0, 14.0);
        pass2_params.master_trim_db = trim_db;
        final_buf = run_pass(&pass2_params, true);
    }
    Ok((final_buf, trim_db))
}

/// Streaming & club loudness mastering presets (ITU-R BS.1770-4 LUFS + 4x True-Peak ceiling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoudnessPreset {
    #[default]
    Spotify,
    AppleMusic,
    Bilibili,
    Club,
    Custom,
}

impl LoudnessPreset {
    /// Returns `(target_lufs, true_peak_ceiling_dbtp)` for the preset.
    pub fn target_lufs_and_ceiling(self) -> (f32, f32) {
        match self {
            Self::Spotify => (-14.0, -1.0),
            Self::AppleMusic => (-16.0, -1.0),
            Self::Bilibili => (-14.0, -1.0),
            Self::Club => (-11.0, -0.8),
            Self::Custom => (-14.0, -1.0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Spotify => "Spotify (-14 LUFS / -1.0 dBTP)",
            Self::AppleMusic => "Apple Music (-16 LUFS / -1.0 dBTP)",
            Self::Bilibili => "Bilibili (-14 LUFS / -1.0 dBTP)",
            Self::Club => "Club (-11 LUFS / -0.8 dBTP)",
            Self::Custom => "Custom",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "spotify" => Some(Self::Spotify),
            "apple" | "apple_music" | "apple-music" | "applemusic" => Some(Self::AppleMusic),
            "bilibili" | "bili" => Some(Self::Bilibili),
            "club" | "loud" => Some(Self::Club),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Maximum safe tonal boost/cut applied per band by the reference spectral balance matcher (±4 dB).
pub const SPECTRAL_MATCH_MAX_GAIN_DB: f32 = 4.0;

/// Standard ISO studio mastering center frequencies (Hz) for 1/3-octave smoothed spectral matching.
pub const SPECTRAL_MATCH_BANDS_HZ: [f32; 9] = [
    63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0,
];

fn default_spectral_match_strength() -> f32 {
    0.65
}

/// Per-band applied EQ delta reported by [`match_spectral_balance_in_place`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpectralBandDelta {
    pub center_hz: f32,
    pub applied_gain_db: f32,
}

/// Verified telemetry returned by [`match_spectral_balance_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralMatchReport {
    pub strength: f32,
    pub max_boost_db: f32,
    pub max_cut_db: f32,
    pub rms_delta_db: f32,
    pub bands: Vec<SpectralBandDelta>,
}

/// Compute energy-weighted 1/3-octave smoothed band profile in dB across active frames.
fn compute_smoothed_band_profile_db(buffer: &AudioBuffer) -> Option<[f64; 9]> {
    let frames = buffer.num_frames();
    let channels = buffer.num_channels();
    let sr = buffer.sample_rate;
    if frames == 0 || channels == 0 || sr < 8_000 {
        return None;
    }

    const FFT_SIZE: usize = 4096;
    let max_windows = 128usize;
    let base_hop = FFT_SIZE / 2;
    let total_windows = if frames <= FFT_SIZE {
        1
    } else {
        (frames - FFT_SIZE) / base_hop + 1
    };
    let stride = (total_windows / max_windows).max(1);
    let step = base_hop * stride;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    let hann: Vec<f32> = (0..FFT_SIZE)
        .map(|i| {
            let phase = 2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32;
            0.5 * (1.0 - phase.cos())
        })
        .collect();

    // Precompute triangular log-frequency weights around each mastering band (±0.42 octave).
    let half_bins = FFT_SIZE / 2;
    let bin_hz = sr as f64 / FFT_SIZE as f64;
    let nyquist_guard = sr as f64 * 0.46;
    let mut band_weights: [Vec<(usize, f64)>; 9] = std::array::from_fn(|_| Vec::new());
    let mut band_weight_sums = [0.0_f64; 9];

    for (b, &fc) in SPECTRAL_MATCH_BANDS_HZ.iter().enumerate() {
        let fc_f64 = fc as f64;
        if fc_f64 >= nyquist_guard {
            continue;
        }
        let lo_hz = (fc_f64 * 2.0_f64.powf(-0.42)).max(bin_hz);
        let hi_hz = (fc_f64 * 2.0_f64.powf(0.42)).min(nyquist_guard);
        let lo_bin = ((lo_hz / bin_hz).floor() as usize).clamp(1, half_bins - 1);
        let hi_bin = ((hi_hz / bin_hz).ceil() as usize).clamp(lo_bin, half_bins - 1);
        for k in lo_bin..=hi_bin {
            let f = k as f64 * bin_hz;
            let oct_dist = (f / fc_f64).log2().abs();
            let w = (1.0 - oct_dist / 0.42).max(0.0);
            if w > 0.0 {
                band_weights[b].push((k, w));
                band_weight_sums[b] += w;
            }
        }
    }

    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut band_power_acc = [0.0_f64; 9];
    let mut active_windows = 0usize;
    let min_active_rms_sq = 1.78e-3_f64 * 1.78e-3_f64; // ~ -55 dBFS gate

    let mut pos = 0usize;
    while pos < frames {
        let mut energy = 0.0_f64;
        for i in 0..FFT_SIZE {
            let idx = pos + i;
            let mono = if idx < frames {
                let mut sum = 0.0_f32;
                for ch in &buffer.channels {
                    let s = ch[idx];
                    if s.is_finite() {
                        sum += s;
                    }
                }
                sum / channels as f32
            } else {
                0.0
            };
            energy += (mono as f64) * (mono as f64);
            fft_buf[i] = Complex::new(mono * hann[i], 0.0);
        }

        let valid_len = (frames - pos).clamp(1, FFT_SIZE) as f64;
        if energy / valid_len >= min_active_rms_sq {
            fft.process(&mut fft_buf);
            for b in 0..9 {
                if band_weight_sums[b] <= 0.0 {
                    continue;
                }
                let mut p = 0.0_f64;
                for &(k, w) in &band_weights[b] {
                    let c = fft_buf[k];
                    let mag_sq = (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
                    p += mag_sq * w;
                }
                band_power_acc[b] += p / band_weight_sums[b];
            }
            active_windows += 1;
        }

        if frames <= FFT_SIZE {
            break;
        }
        pos = pos.saturating_add(step);
        if pos + FFT_SIZE > frames && pos < frames {
            break;
        }
    }

    if active_windows == 0 {
        return None;
    }

    let inv_w = 1.0 / active_windows as f64;
    let mut profile_db = [0.0_f64; 9];
    for b in 0..9 {
        let avg_p = (band_power_acc[b] * inv_w).max(1.0e-18);
        profile_db[b] = 10.0 * avg_p.log10();
    }
    Some(profile_db)
}

#[derive(Debug, Clone, Copy)]
struct MasteringBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl MasteringBiquad {
    fn from_band(sample_rate: f64, band_idx: usize, freq_hz: f64, gain_db: f64) -> Self {
        let freq = freq_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * freq / sample_rate;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let a = 10.0_f64.powf(gain_db / 40.0);

        if band_idx == 0 {
            // Smooth LowShelf for 63 Hz sub/bass anchor
            let q = 0.707_f64;
            let alpha = sin_w / (2.0 * q);
            let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
            let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
            Self {
                b0: a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
                b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
                b2: a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                a1: -2.0 * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
                a2: ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            }
        } else if band_idx == 8 {
            // Smooth HighShelf for 12 kHz air band
            let q = 0.707_f64;
            let alpha = sin_w / (2.0 * q);
            let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
            let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
            Self {
                b0: a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
                b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
                b2: a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
                a1: 2.0 * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
                a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            }
        } else {
            // Gentle mastering Peak bell (Q = 1.05) for smooth octave-spaced transitions
            let q = 1.05_f64;
            let alpha = sin_w / (2.0 * q);
            let a0 = 1.0 + alpha / a;
            Self {
                b0: (1.0 + alpha * a) / a0,
                b1: -2.0 * cos_w / a0,
                b2: (1.0 - alpha * a) / a0,
                a1: -2.0 * cos_w / a0,
                a2: (1.0 - alpha / a) / a0,
            }
        }
    }
}

/// Match `target`'s long-term 1/3-octave smoothed spectral balance toward `reference` in-place
/// using a 9-band minimum-phase mastering EQ strictly clamped to `±4.0 dB` per band.
///
/// Mean-centers relative spectral deltas so only tonal tilt/timbre is matched while overall
/// loudness remains governed by downstream ITU-R BS.1770-4 LUFS normalization.
pub fn match_spectral_balance_in_place(
    target: &mut AudioBuffer,
    reference: &AudioBuffer,
    strength: f32,
) -> SpectralMatchReport {
    let clean_strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    sanitize_non_finite_in_place(target);

    let zero_report = || SpectralMatchReport {
        strength: clean_strength,
        max_boost_db: 0.0,
        max_cut_db: 0.0,
        rms_delta_db: 0.0,
        bands: SPECTRAL_MATCH_BANDS_HZ
            .iter()
            .map(|&center_hz| SpectralBandDelta {
                center_hz,
                applied_gain_db: 0.0,
            })
            .collect(),
    };

    if clean_strength <= 0.01
        || target.num_frames() == 0
        || target.num_channels() == 0
        || reference.num_frames() == 0
        || reference.num_channels() == 0
    {
        return zero_report();
    }

    let (Some(target_db), Some(ref_db)) = (
        compute_smoothed_band_profile_db(target),
        compute_smoothed_band_profile_db(reference),
    ) else {
        return zero_report();
    };

    let nyquist_guard = target.sample_rate.min(reference.sample_rate) as f64 * 0.45;
    let mut raw_delta = [0.0_f64; 9];
    let mut active = [false; 9];
    let mut sum_delta = 0.0_f64;
    let mut active_count = 0usize;

    for i in 0..9 {
        if (SPECTRAL_MATCH_BANDS_HZ[i] as f64) < nyquist_guard {
            let d = (ref_db[i] - target_db[i]).clamp(-24.0, 24.0);
            raw_delta[i] = d;
            active[i] = true;
            sum_delta += d;
            active_count += 1;
        }
    }
    if active_count == 0 {
        return zero_report();
    }

    let mean_delta = sum_delta / active_count as f64;
    let mut centered = [0.0_f64; 9];
    let mut sq_sum = 0.0_f64;
    for i in 0..9 {
        if active[i] {
            centered[i] = raw_delta[i] - mean_delta;
            sq_sum += centered[i] * centered[i];
        }
    }
    let rms_delta_db = (sq_sum / active_count as f64).sqrt() as f32;

    // 3-tap [0.2, 0.6, 0.2] 1/3-octave neighbor smoothing to avoid sharp resonant notches.
    let mut applied_db = [0.0_f32; 9];
    let mut max_boost_db = 0.0_f32;
    let mut max_cut_db = 0.0_f32;
    for i in 0..9 {
        if !active[i] {
            continue;
        }
        let mut num = 0.6 * centered[i];
        let mut den = 0.6;
        if i > 0 && active[i - 1] {
            num += 0.2 * centered[i - 1];
            den += 0.2;
        }
        if i + 1 < 9 && active[i + 1] {
            num += 0.2 * centered[i + 1];
            den += 0.2;
        }
        let g = ((num / den) as f32 * clean_strength)
            .clamp(-SPECTRAL_MATCH_MAX_GAIN_DB, SPECTRAL_MATCH_MAX_GAIN_DB);
        applied_db[i] = g;
        if g > max_boost_db {
            max_boost_db = g;
        }
        if g < max_cut_db {
            max_cut_db = g;
        }
    }

    let sr_f64 = target.sample_rate.max(8_000) as f64;
    let active_filters: Vec<MasteringBiquad> = (0..9)
        .filter(|&i| active[i] && applied_db[i].abs() >= 0.05)
        .map(|i| {
            MasteringBiquad::from_band(
                sr_f64,
                i,
                SPECTRAL_MATCH_BANDS_HZ[i] as f64,
                applied_db[i] as f64,
            )
        })
        .collect();

    if !active_filters.is_empty() {
        for ch in &mut target.channels {
            let mut states = vec![(0.0_f64, 0.0_f64); active_filters.len()];
            for sample in ch.iter_mut() {
                let mut x = if sample.is_finite() { *sample as f64 } else { 0.0 };
                for (f, st) in active_filters.iter().zip(states.iter_mut()) {
                    let y = f.b0 * x + st.0;
                    st.0 = f.b1 * x - f.a1 * y + st.1;
                    st.1 = f.b2 * x - f.a2 * y;
                    x = y;
                }
                *sample = if x.is_finite() { x as f32 } else { 0.0 };
            }
        }
    }

    SpectralMatchReport {
        strength: clean_strength,
        max_boost_db,
        max_cut_db,
        rms_delta_db,
        bands: SPECTRAL_MATCH_BANDS_HZ
            .iter()
            .enumerate()
            .map(|(i, &center_hz)| SpectralBandDelta {
                center_hz,
                applied_gain_db: applied_db[i],
            })
            .collect(),
    }
}

fn apply_optional_reference_spectral_match(
    target: &mut AudioBuffer,
    reference_path: Option<&str>,
    strength: f32,
) -> Result<Option<SpectralMatchReport>, DspError> {
    let Some(raw_path) = reference_path else {
        return Ok(None);
    };
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let clean_strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if clean_strength <= 0.01 {
        return Ok(None);
    }
    let reference = decode_audio_file(Path::new(trimmed))?;
    Ok(Some(match_spectral_balance_in_place(
        target,
        &reference,
        clean_strength,
    )))
}

/// Request to master and export an audio file (Mode 3 master mix or Mode 1 patched vocal)
/// using a streaming loudness preset and lossless 24-bit WAV / 32-bit float WAV / 24-bit FLAC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasterExportRequest {
    pub input_path: String,
    pub output_path: String,
    pub format: ExportBitDepth,
    #[serde(default)]
    pub preset: LoudnessPreset,
    #[serde(default)]
    pub target_lufs_override: Option<f32>,
    #[serde(default)]
    pub true_peak_ceiling_override: Option<f32>,
    #[serde(default)]
    pub target_sample_rate: Option<u32>,
    /// Optional reference audio track for 1/3-octave smoothed mastering spectral balance matching (±4 dB clamp).
    #[serde(default)]
    pub reference_match_path: Option<String>,
    /// Spectral balance match strength (`0.0..=1.0`, default `0.65`, ignored when `reference_match_path` is `None`).
    #[serde(default = "default_spectral_match_strength")]
    pub reference_match_strength: f32,
}

/// Verified outcome of [`export_master_audio_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasterExportResult {
    pub output_path: String,
    pub format: ExportBitDepth,
    pub preset: LoudnessPreset,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_sec: f32,
    pub file_size_bytes: u64,
    #[serde(default)]
    pub spectral_match: Option<SpectralMatchReport>,
    pub qc: MasteringQcReport,
}

/// Decode an input audio file, resample (if requested), apply ITU-R BS.1770-4 integrated LUFS
/// normalization + 4x True-Peak brickwall limiting for the chosen streaming preset, and atomically
/// export 24-bit WAV, 32-bit float WAV, or 24-bit FLAC with a verified [`MasteringQcReport`].
pub fn export_master_audio_file(req: &MasterExportRequest) -> Result<MasterExportResult, DspError> {
    let in_path = Path::new(req.input_path.trim());
    let out_path = Path::new(req.output_path.trim());
    if req.input_path.trim().is_empty() || req.output_path.trim().is_empty() {
        return Err(DspError::Encode(
            "input_path and output_path must not be empty".to_string(),
        ));
    }

    let mut buffer = decode_audio_file(in_path)?;
    if buffer.num_frames() == 0 || buffer.num_channels() == 0 {
        return Err(DspError::EmptyBuffer);
    }

    let target_sr = req.target_sample_rate.unwrap_or(buffer.sample_rate);
    if !(8_000..=192_000).contains(&target_sr) {
        return Err(DspError::InvalidSampleRate(target_sr));
    }
    if buffer.sample_rate != target_sr {
        buffer = resample_buffer(&buffer, target_sr)?;
    }

    let (preset_lufs, preset_ceiling) = req.preset.target_lufs_and_ceiling();
    let target_lufs = req.target_lufs_override.unwrap_or(preset_lufs);
    let ceiling_dbtp = req.true_peak_ceiling_override.unwrap_or(preset_ceiling);

    let spectral_match = apply_optional_reference_spectral_match(
        &mut buffer,
        req.reference_match_path.as_deref(),
        req.reference_match_strength,
    )?;

    let qc = normalize_master_lufs_true_peak(&mut buffer, target_lufs, ceiling_dbtp)?;

    match req.format {
        ExportBitDepth::Wav24 => export_wav(&buffer, out_path, WavBitDepth::Int24, target_sr)?,
        ExportBitDepth::Wav32f => export_wav(&buffer, out_path, WavBitDepth::Float32, target_sr)?,
        ExportBitDepth::Flac24 => export_flac_24bit(&buffer, out_path, target_sr)?,
    }

    let file_size_bytes = std::fs::metadata(out_path)?.len();
    let duration_sec = buffer.num_frames() as f32 / target_sr as f32;

    Ok(MasterExportResult {
        output_path: out_path.to_string_lossy().to_string(),
        format: req.format,
        preset: req.preset,
        sample_rate: target_sr,
        channels: buffer.num_channels(),
        duration_sec,
        file_size_bytes,
        spectral_match,
        qc,
    })
}

fn default_remix_reverb_wet() -> f32 {
    0.12
}

fn default_remix_format() -> ExportBitDepth {
    ExportBitDepth::Flac24
}

fn default_remix_harmony_gain_db() -> f32 {
    -9.0
}

fn default_remix_harmony_width() -> f32 {
    0.65
}

fn default_vocal_comp_amount() -> f32 {
    0.35
}

fn default_vocal_deesser_amount() -> f32 {
    0.35
}

/// Pure-Rust studio vocal expression, smart breath control, plosive pop guard, adaptive de-esser,
/// soft-knee compression & presence profile.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VocalExpressionParams {
    /// `-1.0..=1.0` (`< 0`: smart high-band breath attenuation up to -14 dB; `> 0`: 7.5 kHz air/breathiness preserver up to +4.5 dB).
    #[serde(default)]
    pub breath_control: f32,
    /// `0.0..=1.0` soft-knee vocal compressor intensity (`0.0` = bypass, `0.35` = studio pop, `1.0` = tight broadcast/rock).
    #[serde(default = "default_vocal_comp_amount")]
    pub comp_amount: f32,
    /// `-4.0..=6.0` dB vocal presence trim around 3.2 kHz for sitting naturally inside dense backing tracks.
    #[serde(default)]
    pub presence_db: f32,
    /// `0.0..=1.0` dynamic 40–110 Hz sub-bass plosive/pop suppressor (`0.0` = bypass, `1.0` = up to -18 dB sub-band transient ducking).
    #[serde(default)]
    pub plosive_guard: f32,
    /// `0.0..=1.0` adaptive split-band de-esser intensity (`0.0` = bypass, `0.35` = studio default, `1.0` = up to -10 dB sibilance taming).
    #[serde(default = "default_vocal_deesser_amount")]
    pub deesser_amount: f32,
}

impl Default for VocalExpressionParams {
    fn default() -> Self {
        Self {
            breath_control: 0.0,
            comp_amount: default_vocal_comp_amount(),
            presence_db: 0.0,
            plosive_guard: 0.0,
            deesser_amount: default_vocal_deesser_amount(),
        }
    }
}

impl VocalExpressionParams {
    pub fn sanitized(self) -> Self {
        Self {
            breath_control: if self.breath_control.is_finite() {
                self.breath_control.clamp(-1.0, 1.0)
            } else {
                0.0
            },
            comp_amount: if self.comp_amount.is_finite() {
                self.comp_amount.clamp(0.0, 1.0)
            } else {
                default_vocal_comp_amount()
            },
            presence_db: if self.presence_db.is_finite() {
                self.presence_db.clamp(-4.0, 6.0)
            } else {
                0.0
            },
            plosive_guard: if self.plosive_guard.is_finite() {
                self.plosive_guard.clamp(0.0, 1.0)
            } else {
                0.0
            },
            deesser_amount: if self.deesser_amount.is_finite() {
                self.deesser_amount.clamp(0.0, 1.0)
            } else {
                default_vocal_deesser_amount()
            },
        }
    }
}

/// Verified telemetry returned by [`apply_vocal_expression_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalExpressionReport {
    pub breath_control: f32,
    pub comp_amount: f32,
    pub presence_db: f32,
    pub breath_frames_attenuated_pct: f32,
    pub air_shelf_boost_db: f32,
    pub comp_threshold_db: f32,
    pub comp_ratio: f32,
    #[serde(default)]
    pub plosive_guard: f32,
    #[serde(default)]
    pub plosive_frames_attenuated_pct: f32,
    #[serde(default = "default_vocal_deesser_amount")]
    pub deesser_amount: f32,
    #[serde(default)]
    pub deesser_max_reduction_db: f32,
}

/// Map [`VocalExpressionParams`] onto `MixRackParams` soft-knee vocal compressor, adaptive
/// split-band de-esser, and presence EQ band.
pub fn configure_mix_rack_expression(rack: &mut MixRackParams, expr: VocalExpressionParams) -> (f32, f32) {
    let clean = expr.sanitized();
    if clean.comp_amount <= 0.01 {
        rack.compressor.enabled = false;
    } else {
        let a = clean.comp_amount;
        rack.compressor.enabled = true;
        rack.compressor.threshold_db = -14.0 - 10.0 * a;
        rack.compressor.ratio = 1.6 + 2.9 * a;
        rack.compressor.knee_db = 5.0 + 3.0 * a;
        rack.compressor.attack_ms = 18.0 - 10.0 * a;
        rack.compressor.release_ms = 110.0 - 35.0 * a;
        rack.compressor.makeup_db = 1.8 * a;
    }
    if clean.deesser_amount <= 0.01 {
        rack.deesser.enabled = false;
        rack.deesser.max_reduction_db = 0.0;
    } else {
        let d = clean.deesser_amount;
        rack.deesser.enabled = true;
        rack.deesser.freq_hz = 6600.0;
        rack.deesser.threshold_db = -12.0 - 12.0 * d;
        rack.deesser.max_reduction_db = 1.5 + 8.5 * d;
    }
    // Band 2 in default_vocal_eq_bands() is the upper-mid presence peaking bell (~3.2 kHz).
    rack.eq_bands[2].gain_db = (rack.eq_bands[2].gain_db + clean.presence_db).clamp(-9.0, 9.0);
    (
        if rack.compressor.enabled {
            rack.compressor.threshold_db
        } else {
            0.0
        },
        if rack.compressor.enabled {
            rack.compressor.ratio
        } else {
            1.0
        },
    )
}

/// Zero-allocation in-place vocal plosive pop guard and breath/air expression shaper
/// (pure Rust, NaN/Inf safe).
///
/// - When `plosive_guard > 0.0`: detects close-mic 40–110 Hz sub-bass plosive bursts (`> -24 dBFS`
///   where sub-bass energy dominates the 250–3500 Hz vocal body) and dynamically ducks ONLY the
///   `< 120 Hz` low band by up to `-18 dB` (2.5 ms attack / 45 ms release), preserving mid/high vocal clarity.
/// - When `breath_control < 0.0`: detects quiet high-frequency unvoiced breath regions (`-54..-20 dBFS`
///   where `> 2.2 kHz` energy exceeds `< 2.2 kHz` fundamental) and smoothly ducks them up to `-14 dB`
///   with a 12 ms attack / 65 ms release envelope without harming voiced singing.
/// - When `breath_control > 0.0`: applies a phase-clean 1-pole high-shelf air boost above `7.5 kHz`
///   (up to `+4.5 dB`) with soft saturation protection above `0.92` linear.
pub fn apply_vocal_expression_in_place(
    vocal: &mut AudioBuffer,
    expr: VocalExpressionParams,
    rack_comp_info: Option<(f32, f32)>,
) -> VocalExpressionReport {
    let clean = expr.sanitized();
    let default_comp = if clean.comp_amount <= 0.01 {
        (0.0, 1.0)
    } else {
        (-14.0 - 10.0 * clean.comp_amount, 1.6 + 2.9 * clean.comp_amount)
    };
    let (comp_threshold_db, comp_ratio) = rack_comp_info.unwrap_or(default_comp);
    let deesser_max_reduction_db = if clean.deesser_amount <= 0.01 {
        0.0
    } else {
        1.5 + 8.5 * clean.deesser_amount
    };
    let frames = vocal.num_frames();
    let channels = vocal.num_channels();
    if frames == 0
        || channels == 0
        || (clean.breath_control.abs() < 1e-3 && clean.plosive_guard < 1e-3)
    {
        return VocalExpressionReport {
            breath_control: clean.breath_control,
            comp_amount: clean.comp_amount,
            presence_db: clean.presence_db,
            breath_frames_attenuated_pct: 0.0,
            air_shelf_boost_db: 0.0,
            comp_threshold_db,
            comp_ratio,
            plosive_guard: clean.plosive_guard,
            plosive_frames_attenuated_pct: 0.0,
            deesser_amount: clean.deesser_amount,
            deesser_max_reduction_db,
        };
    }

    let sr = vocal.sample_rate.max(8_000) as f64;
    let mut plosive_frames = 0usize;
    let mut breath_frames = 0usize;
    let mut air_boost_db = 0.0_f32;

    // Stage 1: Zero-allocation dynamic 40-110 Hz sub-bass plosive/pop suppressor.
    if clean.plosive_guard >= 1e-3 {
        let strength = clean.plosive_guard;
        let max_pop_atten = db_to_linear(-18.0 * strength) as f64;
        // Sidechain split: sub-bass plosive band (35..115 Hz) vs vocal body band (250..3500 Hz).
        let hp_sub_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 35.0 / sr).exp();
        let lp_sub_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 115.0 / sr).exp();
        let hp_body_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 250.0 / sr).exp();
        let lp_body_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 3500.0 / sr).exp();
        let lp_split_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 150.0 / sr).exp();

        let env_sub_alpha = 1.0 - (-1.0 / (sr * 0.004)).exp(); // 4 ms fast pop detector
        let env_body_alpha = 1.0 - (-1.0 / (sr * 0.015)).exp(); // 15 ms vocal body detector
        let att_alpha = 1.0 - (-1.0 / (sr * 0.0025)).exp(); // 2.5 ms attack
        let rel_alpha = 1.0 - (-1.0 / (sr * 0.045)).exp(); // 45 ms release

        let pop_thresh_lin = db_to_linear(-24.0) as f64;

        let mut hp_sub_lp = 0.0_f64;
        let mut lp_sub = 0.0_f64;
        let mut hp_body_lp = 0.0_f64;
        let mut lp_body = 0.0_f64;
        let mut env_sub = 0.0_f64;
        let mut env_body = 0.0_f64;
        let mut low_gain = 1.0_f64;
        // 2-pole cascaded LPF per channel on stack (zero heap allocation for mono/stereo/surround).
        let mut ch_lp1_state = [0.0_f64; 8];
        let mut ch_lp2_state = [0.0_f64; 8];
        let active_ch = channels.min(ch_lp1_state.len());

        for i in 0..frames {
            let mut mono = 0.0_f64;
            for ch in vocal.channels.iter_mut().take(active_ch) {
                let s = ch[i];
                if s.is_finite() {
                    mono += s as f64;
                } else {
                    ch[i] = 0.0;
                }
            }
            mono /= active_ch.max(1) as f64;

            // Bandpass 35..115 Hz
            hp_sub_lp += (mono - hp_sub_lp) * hp_sub_alpha;
            let sub_hp = mono - hp_sub_lp;
            lp_sub += (sub_hp - lp_sub) * lp_sub_alpha;

            // Bandpass 250..3500 Hz
            hp_body_lp += (mono - hp_body_lp) * hp_body_alpha;
            let body_hp = mono - hp_body_lp;
            lp_body += (body_hp - lp_body) * lp_body_alpha;

            env_sub += (lp_sub * lp_sub - env_sub) * env_sub_alpha;
            env_body += (lp_body * lp_body - env_body) * env_body_alpha;

            let rms_sub = env_sub.sqrt();
            let rms_body = env_body.sqrt();

            let is_plosive = rms_sub >= pop_thresh_lin && rms_sub > rms_body * 0.90;
            let target_gain = if is_plosive {
                plosive_frames += 1;
                max_pop_atten
            } else {
                1.0
            };
            let coeff = if target_gain < low_gain {
                att_alpha
            } else {
                rel_alpha
            };
            low_gain += (target_gain - low_gain) * coeff;

            for (c_idx, ch) in vocal.channels.iter_mut().take(active_ch).enumerate() {
                let x = ch[i] as f64;
                // 2-pole cascaded dynamic HPF @ 150 Hz: bit-exact pass-through when low_gain == 1.0,
                // smoothly morphing to 12 dB/oct sub-bass attenuation during plosive bursts.
                ch_lp1_state[c_idx] += (x - ch_lp1_state[c_idx]) * lp_split_alpha;
                let hp1 = x - ch_lp1_state[c_idx];
                ch_lp2_state[c_idx] += (hp1 - ch_lp2_state[c_idx]) * lp_split_alpha;
                let hp2 = hp1 - ch_lp2_state[c_idx];
                ch[i] = (x * low_gain + hp2 * (1.0 - low_gain)) as f32;
            }
        }
    }

    if clean.breath_control < -1e-3 {
        let strength = -clean.breath_control;
        let max_atten_lin = db_to_linear(-14.0 * strength) as f64;
        // 1-pole lowpass at 2.2 kHz to split fundamental vs unvoiced breath sibilance/air.
        let lp_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 2200.0 / sr).exp();
        let env_alpha = 1.0 - (-1.0 / (sr * 0.012)).exp(); // 12 ms detector
        let att_alpha = 1.0 - (-1.0 / (sr * 0.012)).exp(); // 12 ms attack
        let rel_alpha = 1.0 - (-1.0 / (sr * 0.065)).exp(); // 65 ms release

        let mut lp_state = 0.0_f64;
        let mut env_low = 0.0_f64;
        let mut env_high = 0.0_f64;
        let mut env_total = 0.0_f64;
        let mut gain = 1.0_f64;

        let min_breath_lin = db_to_linear(-54.0) as f64;
        let max_breath_lin = db_to_linear(-18.0) as f64;

        for i in 0..frames {
            let mut mono = 0.0_f64;
            for ch in &mut vocal.channels {
                let s = ch[i];
                if s.is_finite() {
                    mono += s as f64;
                } else {
                    ch[i] = 0.0;
                }
            }
            mono /= channels as f64;

            lp_state += (mono - lp_state) * lp_alpha;
            let low = lp_state;
            let high = mono - lp_state;

            env_low += (low * low - env_low) * env_alpha;
            env_high += (high * high - env_high) * env_alpha;
            env_total += (mono * mono - env_total) * env_alpha;

            let rms_total = env_total.sqrt();
            let rms_low = env_low.sqrt();
            let rms_high = env_high.sqrt();

            let is_breath = rms_total >= min_breath_lin
                && rms_total <= max_breath_lin
                && rms_high > rms_low * 1.15;
            let target_gain = if is_breath {
                breath_frames += 1;
                max_atten_lin
            } else {
                1.0
            };
            let coeff = if target_gain < gain { att_alpha } else { rel_alpha };
            gain += (target_gain - gain) * coeff;
            let g32 = gain as f32;
            for ch in &mut vocal.channels {
                ch[i] *= g32;
            }
        }
    } else if clean.breath_control > 1e-3 {
        // Positive breath_control: smooth 1-pole high-shelf air preserver above 7.5 kHz.
        air_boost_db = 4.5 * clean.breath_control;
        let air_gain = (db_to_linear(air_boost_db) - 1.0) as f64;
        let lp_alpha = 1.0 - (-2.0 * std::f64::consts::PI * 7500.0 / sr).exp();
        for ch in &mut vocal.channels {
            let mut lp_state = 0.0_f64;
            for sample in ch.iter_mut() {
                let x = if sample.is_finite() { *sample as f64 } else { 0.0 };
                lp_state += (x - lp_state) * lp_alpha;
                let high = x - lp_state;
                let mut y = x + high * air_gain;
                // Gentle soft-clip protection above 0.92 so air lift never introduces hard clipping.
                if y.abs() > 0.92 {
                    let sign = y.signum();
                    y = sign * (0.92 + 0.075 * ((y.abs() - 0.92) / 0.075).tanh());
                }
                *sample = y as f32;
            }
        }
    }

    VocalExpressionReport {
        breath_control: clean.breath_control,
        comp_amount: clean.comp_amount,
        presence_db: clean.presence_db,
        breath_frames_attenuated_pct: (breath_frames as f32 / frames as f32) * 100.0,
        air_shelf_boost_db: air_boost_db,
        comp_threshold_db,
        comp_ratio,
        plosive_guard: clean.plosive_guard,
        plosive_frames_attenuated_pct: (plosive_frames as f32 / frames as f32) * 100.0,
        deesser_amount: clean.deesser_amount,
        deesser_max_reduction_db,
    }
}

/// Optional studio harmony backing-vocal generator mode for Mode 1 remix & Mode 3 master mixdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StudioHarmonyMode {
    #[default]
    Off,
    /// Krumhansl-Schmuckler scale-locked diatonic 3rd above the lead melody.
    DiatonicThirdAbove,
    /// Scale-locked diatonic 3rd below the lead melody.
    DiatonicThirdBelow,
    /// Stereo octave double (-12 st warm anchor + subtle +12 st air layer).
    OctaveDouble,
    /// Studio chorus stack: scale-locked diatonic 3rd above + warm octave below (-12 st).
    ThirdAndOctave,
}

impl StudioHarmonyMode {
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::DiatonicThirdAbove => "Diatonic 3rd Above",
            Self::DiatonicThirdBelow => "Diatonic 3rd Below",
            Self::OctaveDouble => "Octave Double",
            Self::ThirdAndOctave => "3rd + Octave Chorus",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "" => Some(Self::Off),
            "third_above" | "diatonic_third_above" | "3rd_above" | "third" => {
                Some(Self::DiatonicThirdAbove)
            }
            "third_below" | "diatonic_third_below" | "3rd_below" => {
                Some(Self::DiatonicThirdBelow)
            }
            "octave" | "octave_double" | "8va" => Some(Self::OctaveDouble),
            "third_and_octave" | "chorus" | "stack" | "3rd_and_octave" => {
                Some(Self::ThirdAndOctave)
            }
            _ => None,
        }
    }
}

/// Telemetry returned when generating an automatic studio harmony stem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioHarmonyReport {
    pub mode: StudioHarmonyMode,
    pub detected_scale: String,
    pub scale_confidence: f32,
    pub harmony_gain_db: f32,
    pub stereo_width: f32,
    /// Whether the harmony diatonic scale was locked to the backing track's polyphonic key.
    #[serde(default)]
    pub locked_to_backing: bool,
}

/// Generate a scale-locked stereo studio harmony stem (diatonic 3rd / octave double / chorus stack)
/// from a lead vocal buffer using Krumhansl-Schmuckler key detection, smooth dual-grain pitch
/// shifting, vocal-pocket band-shaping (HP ~140 Hz / LP ~5.5 kHz), and Haas stereo spread.
///
/// When `mode == StudioHarmonyMode::Off`, returns a zero-allocation empty stereo buffer.
pub fn generate_studio_harmony_stem(
    lead_vocal: &AudioBuffer,
    mode: StudioHarmonyMode,
    harmony_gain_db: f32,
    stereo_width: f32,
) -> Result<(AudioBuffer, StudioHarmonyReport), DspError> {
    generate_studio_harmony_stem_with_scale(lead_vocal, mode, harmony_gain_db, stereo_width, None)
}

/// Generate a stereo studio harmony stem with an optional backing-track [`DetectedScale`] override
/// so diatonic 3rd harmonies lock strictly to the backing chords rather than vocal-only heuristics.
pub fn generate_studio_harmony_stem_with_scale(
    lead_vocal: &AudioBuffer,
    mode: StudioHarmonyMode,
    harmony_gain_db: f32,
    stereo_width: f32,
    scale_override: Option<&DetectedScale>,
) -> Result<(AudioBuffer, StudioHarmonyReport), DspError> {
    let sr = lead_vocal.sample_rate;
    let frames = lead_vocal.num_frames();
    if sr == 0 {
        return Err(DspError::InvalidSampleRate(sr));
    }
    let clean_gain_db = if harmony_gain_db.is_finite() {
        harmony_gain_db.clamp(-30.0, 6.0)
    } else {
        default_remix_harmony_gain_db()
    };
    let width = if stereo_width.is_finite() {
        stereo_width.clamp(0.0, 1.0)
    } else {
        default_remix_harmony_width()
    };

    if !mode.is_enabled() || frames == 0 || lead_vocal.num_channels() == 0 {
        return Ok((
            AudioBuffer {
                sample_rate: sr,
                channels: vec![Vec::new(), Vec::new()],
            },
            StudioHarmonyReport {
                mode: StudioHarmonyMode::Off,
                detected_scale: "Off".to_string(),
                scale_confidence: 0.0,
                harmony_gain_db: clean_gain_db,
                stereo_width: width,
                locked_to_backing: false,
            },
        ));
    }

    // Build mono analysis signal with non-finite sanitization.
    let mut mono = vec![0.0_f32; frames];
    if lead_vocal.num_channels() >= 2 {
        let l = &lead_vocal.channels[0];
        let r = &lead_vocal.channels[1];
        for i in 0..frames {
            let s = 0.5 * (l[i] + r[i]);
            mono[i] = if s.is_finite() { s } else { 0.0 };
        }
    } else {
        for (dst, &s) in mono.iter_mut().zip(lead_vocal.channels[0].iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
    }

    let needs_scale = matches!(
        mode,
        StudioHarmonyMode::DiatonicThirdAbove
            | StudioHarmonyMode::DiatonicThirdBelow
            | StudioHarmonyMode::ThirdAndOctave
    );
    let hop = ((sr as f32 * 0.020).round() as usize).clamp(160, 1024);
    let (pitch_track, detected_scale, locked_to_backing) = if needs_scale {
        let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
        if let Some(backing_scale) = scale_override.filter(|s| s.confidence >= 0.22) {
            (Some(track), backing_scale.clone(), true)
        } else {
            let scale = detect_musical_scale(&track.f0_hz);
            (Some(track), scale, false)
        }
    } else {
        (None, DetectedScale::default(), false)
    };

    // Precompute per-frame diatonic shift ratio for 3rd voice (with hold-last-ratio on brief unvoiced gaps).
    let diatonic_steps = match mode {
        StudioHarmonyMode::DiatonicThirdAbove | StudioHarmonyMode::ThirdAndOctave => 2,
        StudioHarmonyMode::DiatonicThirdBelow => -2,
        _ => 0,
    };
    let default_third_ratio = if diatonic_steps >= 0 {
        2.0_f32.powf(3.5 / 12.0)
    } else {
        2.0_f32.powf(-3.5 / 12.0)
    };
    let frame_ratios: Vec<f32> = if let Some(ref track) = pitch_track {
        let mut out = Vec::with_capacity(track.f0_hz.len());
        let mut last_ratio = default_third_ratio;
        for (&f0, &conf) in track.f0_hz.iter().zip(track.confidence.iter()) {
            if f0.is_finite() && f0 > 55.0 && f0 < 1500.0 && conf >= 0.35 {
                let midi = 69.0 + 12.0 * (f0 / 440.0).log2();
                let semi = detected_scale.diatonic_shift_semitones(midi, diatonic_steps);
                last_ratio = 2.0_f32.powf(semi / 12.0);
            }
            out.push(last_ratio);
        }
        out
    } else {
        Vec::new()
    };
    drop(pitch_track);

    let mut shifter_a = LivePitchShifter::new(sr);
    let mut shifter_b = LivePitchShifter::new(sr);

    // Subtle vocal-pocket band-shaping (1-pole HP ~140 Hz + 1-pole LP ~5.5 kHz) so harmony sits behind lead.
    let hp_alpha = (-2.0 * std::f32::consts::PI * 140.0 / sr as f32).exp();
    let lp_alpha = 1.0 - (-2.0 * std::f32::consts::PI * 5_500.0 / sr as f32).exp();
    let mut hp_prev_x_l = 0.0_f32;
    let mut hp_prev_y_l = 0.0_f32;
    let mut lp_y_l = 0.0_f32;
    let mut hp_prev_x_r = 0.0_f32;
    let mut hp_prev_y_r = 0.0_f32;
    let mut lp_y_r = 0.0_f32;

    // Stereo Haas micro-spread (~11 ms scaled by stereo_width) for lush backing separation.
    let haas_samples = ((sr as f32 * 0.011 * width).round() as usize).min(2048);
    let mut haas_ring = vec![0.0_f32; haas_samples.max(1)];
    let mut haas_idx = 0usize;

    let mut out_l = vec![0.0_f32; frames];
    let mut out_r = vec![0.0_f32; frames];

    for i in 0..frames {
        let x = mono[i];
        let (raw_l, raw_r) = match mode {
            StudioHarmonyMode::Off => (0.0, 0.0),
            StudioHarmonyMode::DiatonicThirdAbove | StudioHarmonyMode::DiatonicThirdBelow => {
                let ratio = frame_ratios
                    .get(i / hop)
                    .copied()
                    .unwrap_or(default_third_ratio);
                // Slight +-4 cent stereo choir detune across L/R scaled by width.
                let detune = 1.0 + 0.0023 * width;
                let sl = shifter_a.process_sample(x, ratio * detune);
                let sr_s = shifter_b.process_sample(x, ratio / detune);
                (sl, sr_s)
            }
            StudioHarmonyMode::OctaveDouble => {
                // Warm octave below (0.5x) + airy octave above (2.0x) blended wide.
                let low = shifter_a.process_sample(x, 0.5);
                let high = shifter_b.process_sample(x, 2.0) * 0.35;
                let pan = 0.25 * width;
                (
                    low * (0.72 + pan) + high * (0.72 - pan),
                    low * (0.72 - pan) + high * (0.72 + pan),
                )
            }
            StudioHarmonyMode::ThirdAndOctave => {
                let ratio = frame_ratios
                    .get(i / hop)
                    .copied()
                    .unwrap_or(default_third_ratio);
                let third = shifter_a.process_sample(x, ratio);
                let oct_low = shifter_b.process_sample(x, 0.5);
                let pan = 0.28 * width;
                (
                    third * (0.62 + pan) + oct_low * (0.48 - pan * 0.5),
                    third * (0.62 - pan) + oct_low * (0.48 + pan * 0.5),
                )
            }
        };

        // Apply Haas delay on right channel when width > 0.
        let delayed_r = if haas_samples > 0 {
            let d = haas_ring[haas_idx];
            haas_ring[haas_idx] = raw_r;
            haas_idx = (haas_idx + 1) % haas_samples;
            d
        } else {
            raw_r
        };

        // 1-pole HP (140 Hz) + LP (5.5 kHz) vocal pocket filter.
        let hp_l = hp_alpha * (hp_prev_y_l + raw_l - hp_prev_x_l);
        hp_prev_x_l = raw_l;
        hp_prev_y_l = hp_l;
        lp_y_l += (hp_l - lp_y_l) * lp_alpha;

        let hp_r = hp_alpha * (hp_prev_y_r + delayed_r - hp_prev_x_r);
        hp_prev_x_r = delayed_r;
        hp_prev_y_r = hp_r;
        lp_y_r += (hp_r - lp_y_r) * lp_alpha;

        out_l[i] = if lp_y_l.is_finite() { lp_y_l } else { 0.0 };
        out_r[i] = if lp_y_r.is_finite() { lp_y_r } else { 0.0 };
    }

    let scale_label = if needs_scale {
        detected_scale.label.clone()
    } else {
        "Fixed Octave".to_string()
    };
    let scale_conf = if needs_scale {
        detected_scale.confidence
    } else {
        1.0
    };

    Ok((
        AudioBuffer {
            sample_rate: sr,
            channels: vec![out_l, out_r],
        },
        StudioHarmonyReport {
            mode,
            detected_scale: scale_label,
            scale_confidence: scale_conf,
            harmony_gain_db: clean_gain_db,
            stereo_width: width,
            locked_to_backing,
        },
    ))
}

fn default_timing_align_max_ms() -> f32 {
    PHRASE_MICRO_ALIGN_DEFAULT_MAX_SHIFT_MS
}

fn default_space_delay_time_ms() -> f32 {
    260.0
}

fn default_space_delay_feedback() -> f32 {
    0.35
}

fn default_pocket_mid_only() -> bool {
    true
}

fn default_pocket_depth_db() -> f32 {
    2.4
}

/// Tempo-sync subdivision mode for the vocal ping-pong delay throw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DelaySyncMode {
    /// Manual delay time in milliseconds (`delay_time_ms`).
    #[default]
    FreeMs,
    /// Tempo-locked 1/8 note (`30_000 / bpm` ms).
    Eighth,
    /// Tempo-locked dotted 1/8 note (`45_000 / bpm` ms — classic pop vocal throw).
    DottedEighth,
    /// Tempo-locked 1/4 note (`60_000 / bpm` ms).
    Quarter,
}

impl DelaySyncMode {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "free" | "free_ms" | "ms" => Ok(Self::FreeMs),
            "eighth" | "1/8" | "8th" => Ok(Self::Eighth),
            "dotted_eighth" | "dotted-eighth" | "dotted8" | "3/16" => Ok(Self::DottedEighth),
            "quarter" | "1/4" | "4th" => Ok(Self::Quarter),
            other => Err(format!(
                "Unsupported delay sync mode '{other}' (expected free|eighth|dotted-eighth|quarter)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FreeMs => "Free ms",
            Self::Eighth => "1/8",
            Self::DottedEighth => "Dotted 1/8",
            Self::Quarter => "1/4",
        }
    }

    /// Resolve delay time in ms from an optional detected BPM (clamped `80.0..=800.0`).
    pub fn resolve_delay_ms(self, bpm: Option<f32>, fallback_ms: f32) -> f32 {
        let fb = if fallback_ms.is_finite() {
            fallback_ms.clamp(80.0, 800.0)
        } else {
            default_space_delay_time_ms()
        };
        let Some(b) = bpm.filter(|v| v.is_finite() && *v >= 60.0 && *v <= 180.0) else {
            return fb;
        };
        let raw = match self {
            Self::FreeMs => fb,
            Self::Eighth => 30_000.0 / b,
            Self::DottedEighth => 45_000.0 / b,
            Self::Quarter => 60_000.0 / b,
        };
        raw.clamp(80.0, 800.0)
    }
}

/// Pure-Rust studio vocal stereo micro-doubler & sidechain-ducked ping-pong delay throw parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VocalSpaceFxParams {
    /// `0.0..=1.0` band-limited (220 Hz–7.5 kHz) Haas + opposite-phase LFO micro-chorus stereo doubler (`0.0` = bypass).
    #[serde(default)]
    pub stereo_doubler: f32,
    /// `0.0..=1.0` sidechain-ducked warm bandpass (320 Hz–4.2 kHz) ping-pong delay throw (`0.0` = bypass).
    #[serde(default)]
    pub delay_throw: f32,
    /// Ping-pong delay primary tap time in ms (`80.0..=800.0`, default `260.0`; right tap is `0.5 * T`).
    #[serde(default = "default_space_delay_time_ms")]
    pub delay_time_ms: f32,
    /// Cross-coupled ping-pong feedback ratio (`0.0..=0.72`, default `0.35`, hard-capped for unconditional stability).
    #[serde(default = "default_space_delay_feedback")]
    pub delay_feedback: f32,
    /// Optional musical tempo-sync mode (`FreeMs` default; when tempo-synced, `remix_vocal_with_backing_file` locks delay to backing BPM).
    #[serde(default)]
    pub delay_sync_mode: DelaySyncMode,
}

impl Default for VocalSpaceFxParams {
    fn default() -> Self {
        Self {
            stereo_doubler: 0.0,
            delay_throw: 0.0,
            delay_time_ms: default_space_delay_time_ms(),
            delay_feedback: default_space_delay_feedback(),
            delay_sync_mode: DelaySyncMode::FreeMs,
        }
    }
}

impl VocalSpaceFxParams {
    pub fn sanitized(self) -> Self {
        Self {
            stereo_doubler: if self.stereo_doubler.is_finite() {
                self.stereo_doubler.clamp(0.0, 1.0)
            } else {
                0.0
            },
            delay_throw: if self.delay_throw.is_finite() {
                self.delay_throw.clamp(0.0, 1.0)
            } else {
                0.0
            },
            delay_time_ms: if self.delay_time_ms.is_finite() {
                self.delay_time_ms.clamp(80.0, 800.0)
            } else {
                default_space_delay_time_ms()
            },
            delay_feedback: if self.delay_feedback.is_finite() {
                self.delay_feedback.clamp(0.0, 0.72)
            } else {
                default_space_delay_feedback()
            },
            delay_sync_mode: self.delay_sync_mode,
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        let clean = self.sanitized();
        clean.stereo_doubler >= 1e-3 || clean.delay_throw >= 1e-3
    }
}

/// Verified telemetry returned by [`apply_vocal_space_fx_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalSpaceFxReport {
    pub stereo_doubler: f32,
    pub delay_throw: f32,
    pub delay_time_ms: f32,
    pub delay_feedback: f32,
    #[serde(default)]
    pub delay_sync_mode: DelaySyncMode,
    #[serde(default)]
    pub detected_bpm: Option<f32>,
    pub side_rms_db: f32,
    pub delay_ducked_frames_pct: f32,
    pub max_delay_duck_db: f32,
}

/// Streaming in-place studio vocal stereo micro-doubler and sidechain-ducked ping-pong delay throw
/// (pure Rust, bounded ring buffers, NaN/Inf safe, bit-exact zero-allocation bypass when inactive).
///
/// - **Stereo Micro-Doubler**: Band-limits a mono sum to `220 Hz–7.5 kHz` (keeping sub/bass mono-tight),
///   then taps two fractional-interpolated Haas delays (`L = 11 ms`, `R = 19 ms`) modulated in opposite
///   phase (`±0.45 ms @ 0.55 Hz`) and injects stereo side width (`+L / -R` decorrelation) cleanly.
/// - **Ducking Ping-Pong Delay Throw**: Feeds a warm bandpass (`320 Hz–4.2 kHz`) send into a cross-coupled
///   `L = T` / `R = 0.5 * T` ping-pong loop (`feedback <= 0.72`), dynamically ducked up to `-14 dB` by the
///   dry vocal RMS envelope (`12 ms` attack / `160 ms` release) so sung lyrics stay crystal clear while
///   phrase endings bloom smoothly across the stereo field.
pub fn apply_vocal_space_fx_in_place(
    vocal: &mut AudioBuffer,
    params: VocalSpaceFxParams,
) -> VocalSpaceFxReport {
    let clean = params.sanitized();
    let frames = vocal.num_frames();
    if frames == 0 || vocal.num_channels() == 0 || !clean.is_active() {
        return VocalSpaceFxReport {
            stereo_doubler: clean.stereo_doubler,
            delay_throw: clean.delay_throw,
            delay_time_ms: clean.delay_time_ms,
            delay_feedback: clean.delay_feedback,
            delay_sync_mode: clean.delay_sync_mode,
            detected_bpm: None,
            side_rms_db: -120.0,
            delay_ducked_frames_pct: 0.0,
            max_delay_duck_db: 0.0,
        };
    }

    // Ensure at least stereo L/R so stereo micro-doubler and ping-pong delay produce true stereo spread.
    if vocal.num_channels() == 1 {
        let ch0 = vocal.channels[0].clone();
        vocal.channels.push(ch0);
    }

    let sr = vocal.sample_rate.max(8_000) as f64;
    let use_doubler = clean.stereo_doubler >= 1e-3;
    let use_delay = clean.delay_throw >= 1e-3;

    // Micro-doubler state (bounded ~30 ms ring buffer, ~11 KB @ 48 kHz).
    let dbl_len = if use_doubler {
        ((sr * 0.032).ceil() as usize).max(64)
    } else {
        1
    };
    let mut dbl_ring = vec![0.0_f64; dbl_len];
    let mut dbl_w = 0usize;
    let dbl_hp_alpha = 1.0 - (-2.0 * PI * 220.0 / sr).exp();
    let dbl_lp_alpha = 1.0 - (-2.0 * PI * 7500.0 / sr).exp();
    let mut dbl_hp_lp = 0.0_f64;
    let mut dbl_lp = 0.0_f64;
    let lfo_inc = 2.0 * PI * 0.55 / sr;
    let mut lfo_phase = 0.0_f64;
    let dbl_base_l = sr * 0.011;
    let dbl_base_r = sr * 0.019;
    let dbl_mod_depth = sr * 0.00045;
    let dbl_gain = 0.28 * clean.stereo_doubler as f64;

    // Ping-pong delay state (bounded <= 800 ms ring buffers).
    let tap_l_samples = ((sr * (clean.delay_time_ms as f64 / 1000.0)).round() as usize).max(16);
    let tap_r_samples = (tap_l_samples / 2).max(8);
    let dly_len = if use_delay { tap_l_samples + 8 } else { 1 };
    let mut dly_ring_l = vec![0.0_f64; dly_len];
    let mut dly_ring_r = vec![0.0_f64; dly_len];
    let mut dly_w = 0usize;
    let dly_hp_alpha = 1.0 - (-2.0 * PI * 320.0 / sr).exp();
    let dly_lp_alpha = 1.0 - (-2.0 * PI * 4200.0 / sr).exp();
    let mut dly_in_hp_lp = 0.0_f64;
    let mut dly_in_lp = 0.0_f64;
    let mut dly_fb_lp_l = 0.0_f64;
    let mut dly_fb_lp_r = 0.0_f64;
    let dly_fb = clean.delay_feedback as f64;
    let dly_wet_gain = 0.42 * clean.delay_throw as f64;

    // Sidechain vocal RMS envelope ducker for ping-pong delay.
    let env_alpha = 1.0 - (-1.0 / (sr * 0.015)).exp();
    let duck_att_alpha = 1.0 - (-1.0 / (sr * 0.012)).exp();
    let duck_rel_alpha = 1.0 - (-1.0 / (sr * 0.160)).exp();
    let duck_thresh_lin = db_to_linear(-28.0) as f64;
    let min_duck_gain = db_to_linear(-14.0) as f64;
    let mut vocal_env_sq = 0.0_f64;
    let mut duck_gain = 1.0_f64;
    let mut min_duck_seen = 1.0_f64;
    let mut ducked_frames = 0usize;
    let mut side_energy_acc = 0.0_f64;

    let (ch_l, ch_r) = {
        let (left_slice, right_slice) = vocal.channels.split_at_mut(1);
        (&mut left_slice[0], &mut right_slice[0])
    };

    for i in 0..frames {
        let dry_l = if ch_l[i].is_finite() { ch_l[i] as f64 } else { 0.0 };
        let dry_r = if ch_r[i].is_finite() { ch_r[i] as f64 } else { 0.0 };
        let mono = 0.5 * (dry_l + dry_r);

        let mut wet_l = 0.0_f64;
        let mut wet_r = 0.0_f64;

        if use_doubler {
            dbl_hp_lp += (mono - dbl_hp_lp) * dbl_hp_alpha;
            let hp = mono - dbl_hp_lp;
            dbl_lp += (hp - dbl_lp) * dbl_lp_alpha;
            dbl_ring[dbl_w] = dbl_lp;

            let lfo = lfo_phase.sin();
            lfo_phase += lfo_inc;
            if lfo_phase >= 2.0 * PI {
                lfo_phase -= 2.0 * PI;
            }

            let delay_l = (dbl_base_l + dbl_mod_depth * lfo).clamp(1.0, (dbl_len - 2) as f64);
            let delay_r = (dbl_base_r - dbl_mod_depth * lfo).clamp(1.0, (dbl_len - 2) as f64);

            let read_frac = |ring: &[f64], w: usize, d: f64| -> f64 {
                let len = ring.len();
                let d_int = d.floor() as usize;
                let frac = d - d_int as f64;
                let idx0 = (w + len - d_int) % len;
                let idx1 = (w + len - d_int - 1) % len;
                ring[idx0] * (1.0 - frac) + ring[idx1] * frac
            };

            let tap_l = read_frac(&dbl_ring, dbl_w, delay_l);
            let tap_r = read_frac(&dbl_ring, dbl_w, delay_r);
            wet_l += tap_l * dbl_gain;
            wet_r -= tap_r * dbl_gain;
            dbl_w = (dbl_w + 1) % dbl_len;
        }

        if use_delay {
            vocal_env_sq += (mono * mono - vocal_env_sq) * env_alpha;
            let rms = vocal_env_sq.sqrt();
            let target_duck = if rms > duck_thresh_lin {
                ducked_frames += 1;
                let excess = ((rms / duck_thresh_lin).min(8.0) - 1.0) / 7.0;
                1.0 - excess * (1.0 - min_duck_gain)
            } else {
                1.0
            };
            let coeff = if target_duck < duck_gain {
                duck_att_alpha
            } else {
                duck_rel_alpha
            };
            duck_gain += (target_duck - duck_gain) * coeff;
            if duck_gain < min_duck_seen {
                min_duck_seen = duck_gain;
            }

            dly_in_hp_lp += (mono - dly_in_hp_lp) * dly_hp_alpha;
            let send_hp = mono - dly_in_hp_lp;
            dly_in_lp += (send_hp - dly_in_lp) * dly_lp_alpha;

            let r_idx_l = (dly_w + dly_len - tap_l_samples) % dly_len;
            let r_idx_r = (dly_w + dly_len - tap_r_samples) % dly_len;
            let out_l = dly_ring_l[r_idx_l];
            let out_r = dly_ring_r[r_idx_r];

            dly_fb_lp_l += (out_l - dly_fb_lp_l) * dly_lp_alpha;
            dly_fb_lp_r += (out_r - dly_fb_lp_r) * dly_lp_alpha;
            dly_ring_l[dly_w] = dly_in_lp + dly_fb_lp_r * dly_fb;
            dly_ring_r[dly_w] = dly_fb_lp_l * dly_fb;
            dly_w = (dly_w + 1) % dly_len;

            let scaled_wet = dly_wet_gain * duck_gain;
            wet_l += out_l * scaled_wet;
            wet_r += out_r * scaled_wet;
        }

        let soft_clip = |v: f64| -> f32 {
            if !v.is_finite() {
                return 0.0;
            }
            if v.abs() > 0.95 {
                let sign = v.signum();
                (sign * (0.95 + 0.05 * ((v.abs() - 0.95) / 0.05).tanh())) as f32
            } else {
                v as f32
            }
        };

        let out_l = soft_clip(dry_l + wet_l);
        let out_r = soft_clip(dry_r + wet_r);
        ch_l[i] = out_l;
        ch_r[i] = out_r;
        let side = 0.5 * (out_l as f64 - out_r as f64);
        side_energy_acc += side * side;
    }

    let side_rms = (side_energy_acc / frames.max(1) as f64).sqrt() as f32;
    let side_rms_db = crate::linear_to_db(side_rms);
    let max_delay_duck_db = if use_delay && min_duck_seen < 0.999 {
        crate::linear_to_db(min_duck_seen as f32)
    } else {
        0.0
    };

    VocalSpaceFxReport {
        stereo_doubler: clean.stereo_doubler,
        delay_throw: clean.delay_throw,
        delay_time_ms: clean.delay_time_ms,
        delay_feedback: clean.delay_feedback,
        delay_sync_mode: clean.delay_sync_mode,
        detected_bpm: None,
        side_rms_db,
        delay_ducked_frames_pct: if use_delay {
            (ducked_frames as f32 / frames.max(1) as f32) * 100.0
        } else {
            0.0
        },
        max_delay_duck_db,
    }
}

/// Studio automatic vocal-to-backing loudness rider telemetry returned by
/// [`apply_auto_vocal_rider_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalRiderReport {
    /// Applied rider strength (`0.0..=1.0`).
    pub strength: f32,
    /// Target median vocal-to-backing loudness offset (dB) measured across voiced frames.
    pub target_offset_db: f32,
    /// Peak upward fader ride applied (dB, `>= 0.0`).
    pub max_boost_db: f32,
    /// Peak downward fader ride applied (dB, `<= 0.0`).
    pub max_cut_db: f32,
    /// Mean absolute fader ride movement across active voiced frames (dB).
    pub avg_abs_ride_db: f32,
    /// Percentage of analysis frames classified as active voiced singing (`0.0..=100.0`).
    pub active_voiced_pct: f32,
}

/// Studio automatic vocal-to-backing loudness rider (Waves Vocal Rider style) operating in-place
/// with zero extra full-length audio buffer allocation.
///
/// Measures short-term (150 ms window / 20 ms hop) RMS loudness of both `vocal` and `backing`,
/// finds the song's natural median vocal-to-backing balance across active voiced frames
/// (`> -45 dBFS`), and smoothly rides the vocal fader within `±4.0 * strength` dB (80 ms active
/// tracking / 220 ms release back to unity on silence or breath gaps) with sample-accurate linear
/// gain interpolation. Non-finite samples are safely sanitized and `strength < 1e-3` performs a
/// zero-allocation bit-exact bypass.
pub fn apply_auto_vocal_rider_in_place(
    vocal: &mut AudioBuffer,
    backing: &AudioBuffer,
    strength: f32,
) -> VocalRiderReport {
    let strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let n_frames = vocal.num_frames().min(backing.num_frames());
    if strength < 1e-3
        || n_frames == 0
        || vocal.num_channels() == 0
        || backing.num_channels() == 0
    {
        return VocalRiderReport {
            strength: 0.0,
            target_offset_db: 0.0,
            max_boost_db: 0.0,
            max_cut_db: 0.0,
            avg_abs_ride_db: 0.0,
            active_voiced_pct: 0.0,
        };
    }

    let sr = vocal.sample_rate.max(8_000) as f32;
    let win = ((sr * 0.150).round() as usize).clamp(64, 16_384).min(n_frames).max(1);
    let hop = ((sr * 0.020).round() as usize).clamp(1, win);
    let num_hops = n_frames.div_ceil(hop);

    let v_ch = vocal.num_channels();
    let b_ch = backing.num_channels();

    let mut frame_metrics: Vec<(f32, f32, bool)> = Vec::with_capacity(num_hops);
    let mut voiced_diffs: Vec<f32> = Vec::with_capacity(num_hops / 2);
    let mut voiced_backing_dbs: Vec<f32> = Vec::with_capacity(num_hops / 2);
    let mut voiced_count: usize = 0;

    for h in 0..num_hops {
        let start = h * hop;
        let end = (start + win).min(n_frames);
        let len = (end - start).max(1);

        let mut v_sum_sq = 0.0_f64;
        for ch_buf in &vocal.channels {
            for &s in &ch_buf[start..end] {
                if s.is_finite() {
                    let sf = s as f64;
                    v_sum_sq += sf * sf;
                }
            }
        }
        let v_ms = (v_sum_sq / (len * v_ch) as f64).max(1.0e-12);
        let v_db = (10.0 * v_ms.log10()).clamp(-120.0, 24.0) as f32;

        let mut b_sum_sq = 0.0_f64;
        for ch_buf in &backing.channels {
            for &s in &ch_buf[start..end] {
                if s.is_finite() {
                    let sf = s as f64;
                    b_sum_sq += sf * sf;
                }
            }
        }
        let b_ms = (b_sum_sq / (len * b_ch) as f64).max(1.0e-12);
        let b_db = (10.0 * b_ms.log10()).clamp(-120.0, 24.0) as f32;

        let voiced = v_db > -45.0;
        if voiced {
            voiced_count += 1;
            if b_db > -60.0 {
                voiced_diffs.push(v_db - b_db);
                voiced_backing_dbs.push(b_db);
            }
        }
        frame_metrics.push((v_db, b_db, voiced));
    }

    if voiced_count == 0 || voiced_diffs.is_empty() {
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
        }
        return VocalRiderReport {
            strength,
            target_offset_db: 0.0,
            max_boost_db: 0.0,
            max_cut_db: 0.0,
            avg_abs_ride_db: 0.0,
            active_voiced_pct: (voiced_count as f32 / num_hops.max(1) as f32) * 100.0,
        };
    }

    voiced_diffs.sort_by(|a, b| a.total_cmp(b));
    let q_lo = voiced_diffs.len() / 4;
    let q_hi = (voiced_diffs.len() * 3 / 4).min(voiced_diffs.len() - 1);
    let iqm_slice = &voiced_diffs[q_lo..=q_hi];
    let iqm_sum: f64 = iqm_slice.iter().map(|&v| v as f64).sum();
    let target_offset_db = ((iqm_sum / iqm_slice.len().max(1) as f64) as f32).clamp(-6.0, 12.0);
    voiced_backing_dbs.sort_by(|a, b| a.total_cmp(b));
    let median_backing_db = voiced_backing_dbs[voiced_backing_dbs.len() / 2];
    let backing_floor_db = (median_backing_db - 15.0).max(-55.0);

    let max_ride_db = 4.0 * strength;
    let dt = hop as f32 / sr;
    let alpha_atk = 1.0 - (-dt / 0.080).exp();
    let alpha_rel = 1.0 - (-dt / 0.220).exp();

    let mut smoothed_db = 0.0_f32;
    let mut prev_gain_lin = 1.0_f32;
    let mut max_boost_db = 0.0_f32;
    let mut max_cut_db = 0.0_f32;
    let mut sum_abs_ride_db = 0.0_f64;

    for (h, &(v_db, b_db, voiced)) in frame_metrics.iter().enumerate() {
        let desired_db = if voiced {
            let eff_b_db = b_db.max(backing_floor_db);
            ((target_offset_db - (v_db - eff_b_db)) * strength).clamp(-max_ride_db, max_ride_db)
        } else {
            0.0
        };
        let alpha = if voiced { alpha_atk } else { alpha_rel };
        smoothed_db += alpha * (desired_db - smoothed_db);
        if voiced {
            if smoothed_db > max_boost_db {
                max_boost_db = smoothed_db;
            }
            if smoothed_db < max_cut_db {
                max_cut_db = smoothed_db;
            }
            sum_abs_ride_db += smoothed_db.abs() as f64;
        }

        let next_gain_lin = db_to_linear(smoothed_db);
        let start = h * hop;
        let end = (start + hop).min(n_frames);
        let span = (end - start).max(1) as f32;

        for ch_buf in &mut vocal.channels {
            let slice = &mut ch_buf[start..end];
            for (i, sample) in slice.iter_mut().enumerate() {
                let s = if sample.is_finite() { *sample } else { 0.0 };
                let t = (i + 1) as f32 / span;
                let g = prev_gain_lin + (next_gain_lin - prev_gain_lin) * t;
                *sample = s * g;
            }
        }
        prev_gain_lin = next_gain_lin;
    }

    // If vocal is longer than backing, smoothly ramp gain back to unity to prevent clicks
    // and sanitize any non-finite tail samples.
    if vocal.num_frames() > n_frames {
        let tail_len = vocal.num_frames() - n_frames;
        let fade_len = hop.min(tail_len).max(1);
        let fade_span = fade_len as f32;
        for ch_buf in &mut vocal.channels {
            for (i, sample) in ch_buf[n_frames..n_frames + fade_len].iter_mut().enumerate() {
                let s = if sample.is_finite() { *sample } else { 0.0 };
                let t = (i + 1) as f32 / fade_span;
                let g = prev_gain_lin + (1.0 - prev_gain_lin) * t;
                *sample = s * g;
            }
            for sample in &mut ch_buf[n_frames + fade_len..] {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
        }
    }

    VocalRiderReport {
        strength,
        target_offset_db,
        max_boost_db,
        max_cut_db,
        avg_abs_ride_db: (sum_abs_ride_db / voiced_count as f64) as f32,
        active_voiced_pct: (voiced_count as f32 / num_hops.max(1) as f32) * 100.0,
    }
}

/// Studio 2x-oversampled analog vocal warmth & harmonic exciter telemetry returned by
/// [`apply_vocal_warmth_exciter_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalWarmthReport {
    /// Applied analog warmth / harmonic exciter amount (`0.0..=1.0`).
    pub warmth: f32,
    /// Effective tube-tape saturation drive multiplier (`1.0..=4.5`).
    pub drive: f32,
    /// RMS level of injected 2nd/3rd harmonic content relative to dry vocal RMS (dB).
    pub harmonic_level_db: f32,
    /// Auto-makeup gain applied to keep perceived loudness neutral (dB).
    pub auto_makeup_db: f32,
}

/// Pure-Rust, zero-extra-full-buffer 2x-oversampled analog vocal warmth & harmonic exciter.
///
/// Isolates the `220 Hz–6.8 kHz` vocal presence/body band, synthesizes warm even (2nd) and
/// controlled odd (3rd) harmonics via an asymmetric tube-tape transfer curve at `2x` sample rate
/// with 2-pole Butterworth anti-aliasing decimation and a `20 Hz` DC blocker, blends harmonics in
/// parallel, and applies RMS auto-makeup so harmonic richness never causes loudness inflation.
/// Non-finite samples are safely sanitized and `warmth < 1e-3` performs a zero-allocation
/// bit-exact bypass.
pub fn apply_vocal_warmth_exciter_in_place(
    vocal: &mut AudioBuffer,
    warmth: f32,
) -> VocalWarmthReport {
    let warmth = if warmth.is_finite() {
        warmth.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if warmth < 1e-3 || vocal.num_frames() == 0 || vocal.num_channels() == 0 {
        return VocalWarmthReport {
            warmth: 0.0,
            drive: 1.0,
            harmonic_level_db: -120.0,
            auto_makeup_db: 0.0,
        };
    }

    let sr = vocal.sample_rate.max(8_000) as f64;
    let drive = 1.0 + 3.5 * warmth as f64;
    let bias = 0.18 * warmth as f64;
    let bias_tanh = bias.tanh();
    let harm_mix = 0.90 * warmth as f64;

    // Band-limit saturation side-path to 220 Hz .. 6.8 kHz (keeps sub-bass clean & sibilance smooth).
    let hp_a = (-2.0 * std::f64::consts::PI * 220.0 / sr).exp();
    let lp_a = (-2.0 * std::f64::consts::PI * 6_800.0_f64.min(sr * 0.42) / sr).exp();
    // 20 Hz DC blocker to remove even-harmonic rectification offset.
    let dc_r = 1.0 - (2.0 * std::f64::consts::PI * 20.0 / sr).min(0.1);

    // 2-pole Butterworth anti-aliasing LPF at 2x sample rate (cutoff = 0.42 * sr = 0.21 * fs_2x).
    let fs2 = 2.0 * sr;
    let fc_aa = 0.42 * sr;
    let w0 = 2.0 * std::f64::consts::PI * fc_aa / fs2;
    let cos_w0 = w0.cos();
    let alpha_aa = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha_aa;
    let b0 = ((1.0 - cos_w0) * 0.5) / a0;
    let b1 = (1.0 - cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha_aa) / a0;

    let mut dry_sum_sq = 0.0_f64;
    let mut out_sum_sq = 0.0_f64;
    let mut harm_sum_sq = 0.0_f64;

    for ch_buf in &mut vocal.channels {
        let mut hp_prev_x = 0.0_f64;
        let mut hp_prev_y = 0.0_f64;
        let mut lp_prev_y = 0.0_f64;
        let mut prev_band = 0.0_f64;
        let mut aa_z1 = 0.0_f64;
        let mut aa_z2 = 0.0_f64;
        let mut dc_x1 = 0.0_f64;
        let mut dc_y1 = 0.0_f64;

        for sample in ch_buf.iter_mut() {
            let x = if sample.is_finite() { *sample as f64 } else { 0.0 };
            dry_sum_sq += x * x;

            // 1st-order HPF @ 220 Hz + LPF @ 6.8 kHz
            let hp = hp_a * (hp_prev_y + x - hp_prev_x);
            hp_prev_x = x;
            hp_prev_y = hp;
            let band = (1.0 - lp_a) * hp + lp_a * lp_prev_y;
            lp_prev_y = band;

            // 2x oversampled asymmetric tube-tape harmonic delta
            let u0 = 0.5 * (prev_band + band);
            let u1 = band;
            prev_band = band;

            let h0 = (((u0 * drive + bias).tanh() - bias_tanh) / drive) - u0;
            let h1 = (((u1 * drive + bias).tanh() - bias_tanh) / drive) - u1;

            // Direct Form II Transposed Butterworth anti-aliasing LPF @ 2x rate
            let y0 = b0 * h0 + aa_z1;
            aa_z1 = b1 * h0 - a1 * y0 + aa_z2;
            aa_z2 = b2 * h0 - a2 * y0;

            let y1 = b0 * h1 + aa_z1;
            aa_z1 = b1 * h1 - a1 * y1 + aa_z2;
            aa_z2 = b2 * h1 - a2 * y1;

            // 20 Hz DC blocker on decimated harmonic stream
            let h_dc = y1 - dc_x1 + dc_r * dc_y1;
            dc_x1 = y1;
            dc_y1 = h_dc;

            let added = harm_mix * h_dc;
            harm_sum_sq += added * added;

            let out = (x + added).clamp(-1.5, 1.5);
            out_sum_sq += out * out;
            *sample = out as f32;
        }
    }

    let n_total = (vocal.num_frames() * vocal.num_channels()).max(1) as f64;
    let dry_rms = (dry_sum_sq / n_total).sqrt();
    let out_rms = (out_sum_sq / n_total).sqrt();
    let harm_rms = (harm_sum_sq / n_total).sqrt();

    let harmonic_level_db = if dry_rms > 1.0e-6 && harm_rms > 1.0e-9 {
        (20.0 * (harm_rms / dry_rms).log10()).clamp(-120.0, 0.0) as f32
    } else {
        -120.0
    };

    // Preserve perceived loudness neutrality via bounded RMS auto-makeup.
    let makeup_lin = if dry_rms > 1.0e-5 && out_rms > 1.0e-5 {
        (dry_rms / out_rms).clamp(0.75, 1.35)
    } else {
        1.0
    };
    let raw_makeup_db = (20.0 * makeup_lin.log10()) as f32;
    let auto_makeup_db = if raw_makeup_db.abs() > 0.05 {
        let g = makeup_lin as f32;
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                *sample = (*sample * g).clamp(-1.5, 1.5);
            }
        }
        raw_makeup_db
    } else {
        0.0
    };

    VocalWarmthReport {
        warmth,
        drive: drive as f32,
        harmonic_level_db,
        auto_makeup_db,
    }
}

/// Studio vibrato-preserving vocal intonation & pitch-drift tuner telemetry returned by
/// [`apply_vocal_intonation_tuner_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalIntonationReport {
    /// Applied intonation correction strength (`0.0..=1.0`).
    pub strength: f32,
    /// Detected musical key/scale label (e.g. `"A Minor"`, or `"Chromatic"` when low confidence).
    pub detected_scale: String,
    /// Krumhansl-Schmuckler key-detection confidence (`0.0..=1.0`).
    pub scale_confidence: f32,
    /// Whether scale-aware snapping was active (`false` falls back to chromatic semitone snap).
    pub used_scale_snap: bool,
    /// Number of active voiced 20 ms analysis frames.
    pub voiced_frames: usize,
    /// Number of voiced frames receiving pitch-drift correction beyond the ±8-cent deadzone.
    pub corrected_frames: usize,
    /// Percentage of voiced frames within ±15 cents of target pitch before tuning (`0.0..=100.0`).
    pub in_tune_before_pct: f32,
    /// Percentage of voiced frames within ±15 cents of target pitch after tuning (`0.0..=100.0`).
    pub in_tune_after_pct: f32,
    /// Mean absolute pitch correction applied across corrected frames (cents).
    pub mean_abs_correction_cents: f32,
    /// Peak absolute pitch correction applied (cents).
    pub max_abs_correction_cents: f32,
    /// Whether the scale and concert-pitch reference were locked to the backing track.
    #[serde(default)]
    pub locked_to_backing: bool,
    /// Concert-pitch A4 reference used during tuning (`440.0` Hz standard, or backing track A4).
    #[serde(default = "default_a4_hz")]
    pub reference_a4_hz: f32,
}

fn default_a4_hz() -> f32 {
    440.0
}

fn default_lock_key_to_backing() -> bool {
    true
}

/// Pure-Rust studio vibrato-preserving vocal intonation & pitch-drift corrector operating in-place.
///
/// Tracks per-frame F0 via 20 ms-hop YIN-FFT, detects the song's musical key via Krumhansl-Schmuckler
/// correlation (falling back to chromatic semitone snapping when confidence < 0.18), separates each
/// note's slow pitch center (~180 ms same-note window) from natural 4–7 Hz singing vibrato so vibrato
/// rides untouched, ignores already in-tune frames inside a ±8-cent deadzone, clamps studio drift
/// correction to ±55 cents with 40 ms retune smoothing, and applies in-place Hermite dual-grain pitch
/// shifting (`LivePitchShifter`) while leaving unvoiced consonants and breaths untouched.
/// `strength < 1e-3` performs a zero-allocation bit-exact bypass.
pub fn apply_vocal_intonation_tuner_in_place(
    vocal: &mut AudioBuffer,
    strength: f32,
) -> VocalIntonationReport {
    apply_vocal_intonation_tuner_with_mask_in_place(vocal, strength, None)
}

/// Vibrato-preserving studio vocal intonation tuner with optional unvoiced-consonant protection
/// mask (`(start_sec, end_sec)` spans from Local ONNX CTC Forced Alignment).
///
/// Any frame falling inside a protected consonant span is held at unity pitch ratio so voiceless
/// plosives/fricatives (`p/t/k/s/sh/ch/f/h`) retain crisp articulation without pitch-shift smearing.
pub fn apply_vocal_intonation_tuner_with_mask_in_place(
    vocal: &mut AudioBuffer,
    strength: f32,
    consonant_mask: Option<&[(f64, f64)]>,
) -> VocalIntonationReport {
    apply_vocal_intonation_tuner_with_guide_in_place(vocal, strength, consonant_mask, None, 0.0)
}

/// Vibrato-preserving studio vocal intonation tuner with optional CTC consonant protection mask,
/// optional backing-track [`DetectedScale`] override, and concert-pitch A4 offset (`-40..=+40` cents)
/// so the tuned vocal locks to non-440 Hz backing masters (e.g. J-Pop/orchestral A4=442 Hz).
pub fn apply_vocal_intonation_tuner_with_guide_in_place(
    vocal: &mut AudioBuffer,
    strength: f32,
    consonant_mask: Option<&[(f64, f64)]>,
    scale_override: Option<&DetectedScale>,
    tuning_offset_cents: f32,
) -> VocalIntonationReport {
    let strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clean_tuning_cents = if tuning_offset_cents.is_finite() {
        tuning_offset_cents.clamp(-40.0, 40.0)
    } else {
        0.0
    };
    let reference_a4_hz = (440.0 * 2.0_f64.powf(clean_tuning_cents as f64 / 1200.0)) as f32;
    let frames = vocal.num_frames();
    if strength < 1e-3 || frames == 0 || vocal.num_channels() == 0 {
        return VocalIntonationReport {
            strength: 0.0,
            detected_scale: "Bypass".to_string(),
            scale_confidence: 0.0,
            used_scale_snap: false,
            voiced_frames: 0,
            corrected_frames: 0,
            in_tune_before_pct: 100.0,
            in_tune_after_pct: 100.0,
            mean_abs_correction_cents: 0.0,
            max_abs_correction_cents: 0.0,
            locked_to_backing: false,
            reference_a4_hz,
        };
    }

    let sr = vocal.sample_rate.max(8_000);
    let mut mono = vec![0.0_f32; frames];
    if vocal.num_channels() >= 2 {
        let l = &vocal.channels[0];
        let r = &vocal.channels[1];
        for i in 0..frames {
            let s = 0.5 * (l[i] + r[i]);
            mono[i] = if s.is_finite() { s } else { 0.0 };
        }
    } else {
        for (dst, &s) in mono.iter_mut().zip(vocal.channels[0].iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
    }

    let hop = ((sr as f32 * 0.020).round() as usize).clamp(160, 1024);
    let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
    drop(mono);

    let (scale, locked_to_backing) = if let Some(backing_scale) =
        scale_override.filter(|s| s.confidence >= 0.22)
    {
        (backing_scale.clone(), true)
    } else {
        (detect_musical_scale(&track.f0_hz), false)
    };
    let used_scale_snap = scale.confidence >= 0.18;
    let detected_scale = if used_scale_snap {
        scale.label.clone()
    } else {
        "Chromatic".to_string()
    };

    let n_hops = track.f0_hz.len();
    let mut midi_frames: Vec<Option<f32>> = Vec::with_capacity(n_hops);
    let mut voiced_frames: usize = 0;
    for (&f0, &conf) in track.f0_hz.iter().zip(track.confidence.iter()) {
        if f0.is_finite() && f0 > 55.0 && f0 < 1500.0 && conf >= 0.35 {
            midi_frames.push(Some(69.0 + 12.0 * (f0 / 440.0).log2()));
            voiced_frames += 1;
        } else {
            midi_frames.push(None);
        }
    }
    drop(track);

    if voiced_frames == 0 {
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
        }
        return VocalIntonationReport {
            strength,
            detected_scale,
            scale_confidence: scale.confidence,
            used_scale_snap,
            voiced_frames: 0,
            corrected_frames: 0,
            in_tune_before_pct: 100.0,
            in_tune_after_pct: 100.0,
            mean_abs_correction_cents: 0.0,
            max_abs_correction_cents: 0.0,
            locked_to_backing,
            reference_a4_hz,
        };
    }

    let dt = hop as f32 / sr as f32;
    let alpha_retune = 1.0 - (-dt / 0.040).exp();
    let mut smoothed_semi = 0.0_f32;
    let mut frame_ratios: Vec<f32> = Vec::with_capacity(n_hops);
    let mut corrected_frames: usize = 0;
    let mut in_tune_before: usize = 0;
    let mut in_tune_after: usize = 0;
    let mut sum_abs_corr_cents: f64 = 0.0;
    let mut max_abs_corr_cents: f32 = 0.0;

    // Normalize & sort valid finite consonant protection spans once so frame lookup is O(N + M).
    let sorted_mask: Vec<(f64, f64)> = consonant_mask
        .map(|spans| {
            let mut v: Vec<(f64, f64)> = spans
                .iter()
                .filter_map(|&(s, e)| {
                    if s.is_finite() && e.is_finite() {
                        Some((s.min(e), s.max(e)))
                    } else {
                        None
                    }
                })
                .collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            v
        })
        .unwrap_or_default();
    let mut mask_cursor = 0usize;

    for i in 0..n_hops {
        let frame_sec = (i as f64) * (dt as f64);
        while mask_cursor < sorted_mask.len() && sorted_mask[mask_cursor].1 < frame_sec {
            mask_cursor += 1;
        }
        let in_consonant_mask =
            mask_cursor < sorted_mask.len() && frame_sec >= sorted_mask[mask_cursor].0;
        if in_consonant_mask {
            // Protect unvoiced consonants / plosive attacks from pitch-shift smearing.
            smoothed_semi += alpha_retune * (0.0 - smoothed_semi);
            frame_ratios.push(2.0_f32.powf(smoothed_semi / 12.0));
        } else if let Some(m_i) = midi_frames[i] {
            // Vibrato-preserving note-center estimate: average nearby voiced frames belonging
            // to the same note (±1.2 semitones) over ~180 ms (~1 full vibrato cycle).
            let lo = i.saturating_sub(4);
            let hi = (i + 4).min(n_hops - 1);
            let mut sum_m = 0.0_f64;
            let mut cnt_m = 0usize;
            for &opt_m in &midi_frames[lo..=hi] {
                if let Some(m_j) = opt_m {
                    if (m_j - m_i).abs() <= 1.2 {
                        sum_m += m_j as f64;
                        cnt_m += 1;
                    }
                }
            }
            let center_midi = if cnt_m > 0 {
                (sum_m / cnt_m as f64) as f32
            } else {
                m_i
            };
            let tuning_semi = clean_tuning_cents / 100.0;
            let ref_center = center_midi - tuning_semi;
            let snapped_midi = if used_scale_snap {
                scale.nearest_scale_midi(ref_center)
            } else {
                ref_center.round()
            };
            let target_midi = snapped_midi + tuning_semi;
            let drift_semi = target_midi - center_midi;
            if drift_semi.abs() * 100.0 <= 15.0 {
                in_tune_before += 1;
            }
            let desired_semi = if drift_semi.abs() <= 0.08 {
                0.0
            } else {
                drift_semi.clamp(-0.55, 0.55) * strength
            };
            smoothed_semi += alpha_retune * (desired_semi - smoothed_semi);

            let residual_cents = (drift_semi - smoothed_semi).abs() * 100.0;
            if residual_cents <= 15.0 {
                in_tune_after += 1;
            }
            let corr_cents = smoothed_semi.abs() * 100.0;
            if corr_cents > 2.0 {
                corrected_frames += 1;
                sum_abs_corr_cents += corr_cents as f64;
                if corr_cents > max_abs_corr_cents {
                    max_abs_corr_cents = corr_cents;
                }
            }
            frame_ratios.push(2.0_f32.powf(smoothed_semi / 12.0));
        } else {
            // Decay smoothly back to unity on unvoiced consonants / breaths.
            smoothed_semi += alpha_retune * (0.0 - smoothed_semi);
            frame_ratios.push(2.0_f32.powf(smoothed_semi / 12.0));
        }
    }

    if corrected_frames > 0 {
        for ch_buf in &mut vocal.channels {
            let mut shifter = LivePitchShifter::new(sr);
            for (idx, sample) in ch_buf.iter_mut().enumerate() {
                let s = if sample.is_finite() { *sample } else { 0.0 };
                let ratio = frame_ratios.get(idx / hop).copied().unwrap_or(1.0);
                *sample = shifter.process_sample(s, ratio);
            }
        }
    } else {
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
        }
    }

    VocalIntonationReport {
        strength,
        detected_scale,
        scale_confidence: scale.confidence,
        used_scale_snap,
        voiced_frames,
        corrected_frames,
        in_tune_before_pct: (in_tune_before as f32 / voiced_frames as f32) * 100.0,
        in_tune_after_pct: (in_tune_after as f32 / voiced_frames as f32) * 100.0,
        mean_abs_correction_cents: if corrected_frames > 0 {
            (sum_abs_corr_cents / corrected_frames as f64) as f32
        } else {
            0.0
        },
        max_abs_correction_cents: max_abs_corr_cents,
        locked_to_backing,
        reference_a4_hz,
    }
}

/// Recommend a natural vocal-tract formant compensation shift (in semitones, clamped to
/// `-2.5..=+2.5`) for cross-gender or wide-interval pitch transposition (`|transpose| >= 5`).
///
/// Small transpositions (`|transpose| < 5`) return `0.0` to avoid unrequested coloration;
/// wide upward shifts (`+12 st`) receive negative formant compensation (`-1.92 st`) to eliminate
/// chipmunk shrillness, while wide downward shifts (`-12 st`) receive positive formant lift
/// (`+1.92 st`) to eliminate muffled/giant boominess.
pub fn recommend_formant_shift_semitones(transpose_semitones: f32) -> f32 {
    if !transpose_semitones.is_finite() {
        return 0.0;
    }
    let abs_t = transpose_semitones.abs();
    if abs_t < 5.0 {
        return 0.0;
    }
    let excess = (abs_t - 4.0).min(12.0);
    let mag = (excess * 0.24).clamp(0.0, 2.5);
    if transpose_semitones > 0.0 {
        -mag
    } else {
        mag
    }
}

/// Studio real-cepstrum vocal formant & register protection telemetry returned by
/// [`apply_vocal_formant_shift_in_place`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalFormantReport {
    /// Applied vocal-tract formant shift in semitones (`-4.0..=+4.0`).
    pub formant_shift_semitones: f32,
    /// Whether the shift was auto-recommended from a wide pitch transposition (`|Δst| >= 5`).
    pub auto_recommended: bool,
    /// Source pitch transposition in semitones used for auto-recommendation (`0.0` if manual).
    pub source_transpose_semitones: f32,
    /// Number of active STFT vocal frames whose spectral envelope was reshaped.
    pub warped_frames: usize,
    /// Mean absolute spectral-envelope reshaping depth across 300 Hz–5 kHz formant region (dB).
    pub avg_envelope_delta_db: f32,
    /// RMS-neutral auto-makeup gain applied after formant warping (dB).
    pub auto_makeup_db: f32,
}

/// Pure-Rust, O(1)-memory streaming zero-phase real-cepstrum vocal formant shifter.
///
/// Extracts the smooth vocal-tract spectral envelope via a 2048-pt STFT (75% Hann OLA) and a
/// raised-cosine low-time cepstral lifter (~1.5 ms quefrency), warps the formant envelope by
/// `2^(formant_shift_semitones / 12)` across `80 Hz–10.5 kHz` with smooth band tapers and a
/// `±12 dB` safety clamp, and applies the zero-phase envelope ratio back to the complex spectrum
/// so F0 pitch harmonics, natural vibrato, and phase coherence remain bit-accurate.
/// `|formant_shift_semitones| < 0.05` performs a zero-allocation bit-exact bypass.
pub fn apply_vocal_formant_shift_in_place(
    vocal: &mut AudioBuffer,
    formant_shift_semitones: f32,
    auto_recommended: bool,
    source_transpose_semitones: f32,
) -> VocalFormantReport {
    let shift_st = if formant_shift_semitones.is_finite() {
        formant_shift_semitones.clamp(-4.0, 4.0)
    } else {
        0.0
    };
    let src_t = if source_transpose_semitones.is_finite() {
        source_transpose_semitones
    } else {
        0.0
    };
    let frames = vocal.num_frames();
    if shift_st.abs() < 0.05 || frames == 0 || vocal.num_channels() == 0 {
        return VocalFormantReport {
            formant_shift_semitones: 0.0,
            auto_recommended: false,
            source_transpose_semitones: src_t,
            warped_frames: 0,
            avg_envelope_delta_db: 0.0,
            auto_makeup_db: 0.0,
        };
    }

    const FFT_SIZE: usize = 2048;
    const HOP: usize = FFT_SIZE / 4; // 512 samples (75% Hann OLA -> exact COLA sum = 1.5)
    const HALF: usize = FFT_SIZE / 2 + 1;
    const OLA_NORM: f32 = 1.5;

    let sr = vocal.sample_rate.max(8_000) as f32;
    let alpha = 2.0_f32.powf(shift_st / 12.0);
    let bin_hz = sr / FFT_SIZE as f32;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let ifft = planner.plan_fft_inverse(FFT_SIZE);

    let hann: Vec<f32> = (0..FFT_SIZE)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32).cos()))
        .collect();

    // Raised-cosine low-time cepstral lifter (~1.5 ms quefrency) separating vocal tract from F0.
    let q_cut = ((sr * 0.0015).round() as usize).clamp(16, 128);
    let q_taper = 8usize;
    let mut lifter = vec![0.0_f32; FFT_SIZE];
    lifter[0] = 1.0 / FFT_SIZE as f32;
    for q in 1..FFT_SIZE / 2 {
        let w = if q + q_taper <= q_cut {
            1.0
        } else if q >= q_cut + q_taper {
            0.0
        } else {
            let t = (q + q_taper - q_cut) as f32 / (2 * q_taper) as f32;
            0.5 * (1.0 + (std::f32::consts::PI * t).cos())
        };
        let scaled = w / FFT_SIZE as f32;
        lifter[q] = scaled;
        lifter[FFT_SIZE - q] = scaled;
    }

    // Smooth formant-band taper: 80..220 Hz fade-in, 220..6500 Hz full, 6500..10500 Hz fade-out.
    let band_w: Vec<f32> = (0..HALF)
        .map(|k| {
            let f = k as f32 * bin_hz;
            if f <= 80.0 || f >= 10_500.0 {
                0.0
            } else if f < 220.0 {
                (f - 80.0) / 140.0
            } else if f > 6_500.0 {
                (10_500.0 - f) / 4_000.0
            } else {
                1.0
            }
        })
        .collect();

    let stat_lo_bin = ((300.0 / bin_hz).ceil() as usize).clamp(1, HALF - 1);
    let stat_hi_bin = ((5_000.0 / bin_hz).floor() as usize).clamp(stat_lo_bin, HALF - 1);

    let mut dry_sum_sq = 0.0_f64;
    let mut out_sum_sq = 0.0_f64;
    let mut warped_frames: usize = 0;
    let mut sum_env_delta_db = 0.0_f64;

    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut cep_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut env = vec![0.0_f32; HALF];
    let mut in_ring = vec![0.0_f32; FFT_SIZE];
    let mut ola_acc = vec![0.0_f32; FFT_SIZE];

    let total_hops = frames.div_ceil(HOP) + 3;
    let inv_fft = 1.0 / FFT_SIZE as f32;
    let ln_to_db = 20.0 / std::f32::consts::LN_10;

    for ch_buf in &mut vocal.channels {
        in_ring.fill(0.0);
        ola_acc.fill(0.0);
        let mut read_cursor: usize = 0;

        for h in 0..total_hops {
            // Shift sliding unmodified input window left by HOP and load next HOP samples.
            in_ring.copy_within(HOP..FFT_SIZE, 0);
            for slot in &mut in_ring[FFT_SIZE - HOP..FFT_SIZE] {
                if read_cursor < frames {
                    let raw = ch_buf[read_cursor];
                    let s = if raw.is_finite() { raw } else { 0.0 };
                    dry_sum_sq += (s as f64) * (s as f64);
                    *slot = s;
                    read_cursor += 1;
                } else {
                    *slot = 0.0;
                }
            }

            // Compute frame energy to skip pure silence frames.
            let mut frame_sq = 0.0_f32;
            for i in 0..FFT_SIZE {
                let ws = in_ring[i] * hann[i];
                frame_sq += ws * ws;
                fft_buf[i] = Complex::new(ws, 0.0);
            }

            if frame_sq > 1.0e-9 {
                fft.process(&mut fft_buf);

                // Exploit conjugate symmetry of real-input FFT: half the log/norm ops and zero sqrt.
                cep_buf[0] =
                    Complex::new(0.5 * (fft_buf[0].norm_sqr() + 1.0e-14_f32).ln(), 0.0);
                for k in 1..HALF - 1 {
                    let log_mag = 0.5 * (fft_buf[k].norm_sqr() + 1.0e-14_f32).ln();
                    let c = Complex::new(log_mag, 0.0);
                    cep_buf[k] = c;
                    cep_buf[FFT_SIZE - k] = c;
                }
                cep_buf[HALF - 1] =
                    Complex::new(0.5 * (fft_buf[HALF - 1].norm_sqr() + 1.0e-14_f32).ln(), 0.0);
                ifft.process(&mut cep_buf);
                for q in 0..FFT_SIZE {
                    cep_buf[q] *= lifter[q];
                }
                fft.process(&mut cep_buf);
                for k in 0..HALF {
                    env[k] = cep_buf[k].re;
                }

                let mut frame_delta_db = 0.0_f64;
                let mut stat_bins = 0usize;
                for k in 1..HALF - 1 {
                    let bw = band_w[k];
                    if bw <= 0.0 {
                        continue;
                    }
                    let src_k = (k as f32 / alpha).clamp(0.0, (HALF - 1) as f32);
                    let k0 = src_k.floor() as usize;
                    let k1 = (k0 + 1).min(HALF - 1);
                    let frac = src_k - k0 as f32;
                    let env_warped = env[k0] + (env[k1] - env[k0]) * frac;
                    let delta_ln = ((env_warped - env[k]) * bw).clamp(-1.38, 1.38);
                    if k >= stat_lo_bin && k <= stat_hi_bin {
                        frame_delta_db += (delta_ln.abs() * ln_to_db) as f64;
                        stat_bins += 1;
                    }
                    let gain = delta_ln.exp();
                    fft_buf[k] *= gain;
                    fft_buf[FFT_SIZE - k] *= gain;
                }
                if stat_bins > 0 {
                    warped_frames += 1;
                    sum_env_delta_db += frame_delta_db / stat_bins as f64;
                }

                ifft.process(&mut fft_buf);
                for i in 0..FFT_SIZE {
                    ola_acc[i] += fft_buf[i].re * inv_fft * hann[i];
                }
            } else {
                // Silent frame: pass through windowed samples directly.
                for i in 0..FFT_SIZE {
                    ola_acc[i] += in_ring[i] * hann[i] * hann[i];
                }
            }

            // Once 3 pre-roll hops have accumulated, emit completed HOP samples in-place.
            if h >= 3 {
                let out_start = (h - 3) * HOP;
                let out_end = (out_start + HOP).min(ch_buf.len());
                for i in 0..(out_end - out_start) {
                    let y = (ola_acc[i] / OLA_NORM).clamp(-1.5, 1.5);
                    out_sum_sq += (y as f64) * (y as f64);
                    ch_buf[out_start + i] = y;
                }
            }
            ola_acc.copy_within(HOP..FFT_SIZE, 0);
            ola_acc[FFT_SIZE - HOP..FFT_SIZE].fill(0.0);
        }
    }

    let n_total = (frames * vocal.num_channels()).max(1) as f64;
    let dry_rms = (dry_sum_sq / n_total).sqrt();
    let out_rms = (out_sum_sq / n_total).sqrt();
    let makeup_lin = if dry_rms > 1.0e-5 && out_rms > 1.0e-5 {
        (dry_rms / out_rms).clamp(0.70, 1.45)
    } else {
        1.0
    };
    let raw_makeup_db = (20.0 * makeup_lin.log10()) as f32;
    let auto_makeup_db = if raw_makeup_db.abs() > 0.05 {
        let g = makeup_lin as f32;
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                *sample = (*sample * g).clamp(-1.5, 1.5);
            }
        }
        raw_makeup_db
    } else {
        0.0
    };

    VocalFormantReport {
        formant_shift_semitones: shift_st,
        auto_recommended,
        source_transpose_semitones: src_t,
        warped_frames,
        avg_envelope_delta_db: if warped_frames > 0 {
            (sum_env_delta_db / warped_frames as f64) as f32
        } else {
            0.0
        },
        auto_makeup_db,
    }
}

/// Telemetry from Soothe-style zero-phase dynamic spectral vocal resonance suppression
/// ([`apply_vocal_deharsh_in_place`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalDeharshReport {
    pub applied: bool,
    pub amount: f32,
    pub tamed_frames: usize,
    pub avg_reduction_db: f32,
    pub max_reduction_db: f32,
    pub peak_resonance_hz: f32,
    pub auto_makeup_db: f32,
}

/// Soothe-style zero-phase dynamic spectral resonance & vocoder de-harshness suppressor.
///
/// Targets narrowband metallic/nasal resonances in 1.0–9.5 kHz (typical RVC v2 / NSF-HiFiGAN
/// vocoder ringing and high-belt harshness) without dulling broadband vocal tone or air:
/// - Streams in-place via 2048-pt 75% Hann OLA with 3 pre-roll hops (exact COLA = 1.5, O(1) RAM).
/// - Computes an O(N) prefix-sum ERB-proportional local spectral envelope excluding the ±1-bin
///   center peak, detects narrowband prominence above threshold, applies 3-tap frequency smoothing
///   and 18 ms attack / 75 ms release per-bin temporal damping (up to -10 dB), and scales conjugate-
///   symmetric FFT bins with zero phase distortion.
/// - Bit-exact zero-allocation bypass when `amount < 1e-3`; sanitizes NaN/Inf when active.
pub fn apply_vocal_deharsh_in_place(vocal: &mut AudioBuffer, amount: f32) -> VocalDeharshReport {
    let amount = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let frames = vocal.num_frames();
    if amount < 1.0e-3 || frames == 0 || vocal.num_channels() == 0 {
        return VocalDeharshReport {
            applied: false,
            amount: 0.0,
            tamed_frames: 0,
            avg_reduction_db: 0.0,
            max_reduction_db: 0.0,
            peak_resonance_hz: 0.0,
            auto_makeup_db: 0.0,
        };
    }

    const FFT_SIZE: usize = 2048;
    const HOP: usize = 512; // 75% overlap -> Hann^2 COLA = 1.5
    const HALF: usize = FFT_SIZE / 2 + 1;
    const OLA_NORM: f32 = 1.5;

    let sr = vocal.sample_rate.max(8_000) as f32;
    let bin_hz = sr / FFT_SIZE as f32;
    let nyq_guard = sr * 0.45;
    let hi_taper_end = 9_600.0_f32.min(nyq_guard);
    let hi_taper_start = 8_200.0_f32.min((hi_taper_end - 400.0).max(1_400.0));

    let mut hann = [0.0_f32; FFT_SIZE];
    for (i, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32).cos());
    }

    // Smooth raised-cosine active band mask covering 0.9–9.6 kHz vocal harshness / ringing zone.
    let mut band_w = [0.0_f32; HALF];
    let mut first_active_bin = HALF;
    let mut last_active_bin = 0usize;
    for (k, w) in band_w.iter_mut().enumerate().skip(1).take(HALF - 2) {
        let f = k as f32 * bin_hz;
        let weight = if f <= 900.0 || f >= hi_taper_end {
            0.0
        } else if f < 1_300.0 {
            let t = (f - 900.0) / 400.0;
            0.5 * (1.0 - (std::f32::consts::PI * t).cos())
        } else if f <= hi_taper_start {
            1.0
        } else {
            let denom = (hi_taper_end - hi_taper_start).max(1.0);
            let t = (f - hi_taper_start) / denom;
            0.5 * (1.0 + (std::f32::consts::PI * t).cos())
        };
        *w = weight;
        if weight > 0.0 {
            if first_active_bin == HALF {
                first_active_bin = k;
            }
            last_active_bin = k;
        }
    }

    if first_active_bin >= last_active_bin {
        sanitize_non_finite_in_place(vocal);
        return VocalDeharshReport {
            applied: false,
            amount,
            tamed_frames: 0,
            avg_reduction_db: 0.0,
            max_reduction_db: 0.0,
            peak_resonance_hz: 0.0,
            auto_makeup_db: 0.0,
        };
    }

    let thresh_db = 5.0 - 2.6 * amount;
    let ratio = 0.35 + 0.55 * amount;
    let max_cut_db = 10.0 * amount;
    let hop_sec = HOP as f32 / sr;
    let atk_coeff = 1.0 - (-hop_sec / 0.018).exp();
    let rel_coeff = 1.0 - (-hop_sec / 0.075).exp();
    let rel_decay = 1.0 - rel_coeff;
    let inv_fft = 1.0_f32 / FFT_SIZE as f32;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let ifft = planner.plan_fft_inverse(FFT_SIZE);

    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut log_db = [0.0_f32; HALF];
    let mut prefix = [0.0_f32; HALF + 1];
    let mut raw_cut_db = [0.0_f32; HALF];
    let mut env_cut_db = [0.0_f32; HALF];
    let mut bin_cut_energy = [0.0_f64; HALF];
    let mut in_ring = [0.0_f32; FFT_SIZE];
    let mut ola_acc = [0.0_f32; FFT_SIZE];

    let mut dry_sum_sq = 0.0_f64;
    let mut out_sum_sq = 0.0_f64;
    let mut tamed_frames = 0usize;
    let mut sum_frame_cut_db = 0.0_f64;
    let mut deepest_cut_db = 0.0_f32;

    let total_hops = frames.div_ceil(HOP) + 3;

    for ch_buf in &mut vocal.channels {
        in_ring.fill(0.0);
        ola_acc.fill(0.0);
        env_cut_db.fill(0.0);
        let mut read_cursor = 0usize;

        for h in 0..total_hops {
            in_ring.copy_within(HOP..FFT_SIZE, 0);
            for slot in &mut in_ring[FFT_SIZE - HOP..FFT_SIZE] {
                if read_cursor < frames {
                    let s = ch_buf[read_cursor];
                    let clean = if s.is_finite() { s } else { 0.0 };
                    dry_sum_sq += (clean as f64) * (clean as f64);
                    *slot = clean;
                    read_cursor += 1;
                } else {
                    *slot = 0.0;
                }
            }

            let mut frame_sq = 0.0_f32;
            for i in 0..FFT_SIZE {
                let ws = in_ring[i] * hann[i];
                frame_sq += ws * ws;
                fft_buf[i] = Complex::new(ws, 0.0);
            }

            if frame_sq > 1.0e-9 {
                fft.process(&mut fft_buf);

                prefix[0] = 0.0;
                for k in 0..HALF {
                    let db = 10.0 * (fft_buf[k].norm_sqr() + 1.0e-14_f32).log10();
                    log_db[k] = db;
                    prefix[k + 1] = prefix[k] + db;
                }

                raw_cut_db.fill(0.0);
                for k in first_active_bin..=last_active_bin {
                    let bw = band_w[k];
                    if bw <= 0.0 {
                        continue;
                    }
                    let rad = (k / 7).clamp(4, 28);
                    let lo = k.saturating_sub(rad).max(1);
                    let hi = (k + rad).min(HALF - 2);
                    let ex_lo = k.saturating_sub(1).max(lo);
                    let ex_hi = (k + 1).min(hi);
                    let outer_cnt = ((hi + 1 - lo).saturating_sub(ex_hi + 1 - ex_lo)).max(1);
                    let outer_sum =
                        (prefix[hi + 1] - prefix[lo]) - (prefix[ex_hi + 1] - prefix[ex_lo]);
                    let baseline_db = outer_sum / outer_cnt as f32;
                    let prominence_db = (log_db[k] - baseline_db).max(0.0);
                    if prominence_db > thresh_db {
                        raw_cut_db[k] =
                            ((prominence_db - thresh_db) * ratio * bw).min(max_cut_db);
                    }
                }

                let mut frame_cut_sum = 0.0_f64;
                let mut frame_cut_bins = 0usize;
                for k in first_active_bin..=last_active_bin {
                    let smooth_cut =
                        0.25 * raw_cut_db[k - 1] + 0.5 * raw_cut_db[k] + 0.25 * raw_cut_db[k + 1];
                    let prev = env_cut_db[k];
                    let coeff = if smooth_cut > prev {
                        atk_coeff
                    } else {
                        rel_coeff
                    };
                    let cut = (prev + coeff * (smooth_cut - prev)).clamp(0.0, max_cut_db);
                    env_cut_db[k] = cut;
                    if cut > 0.05 {
                        let gain = 10.0_f32.powf(-cut * 0.05);
                        fft_buf[k] *= gain;
                        fft_buf[FFT_SIZE - k] *= gain;
                        frame_cut_sum += cut as f64;
                        frame_cut_bins += 1;
                        bin_cut_energy[k] += cut as f64;
                        if cut > deepest_cut_db {
                            deepest_cut_db = cut;
                        }
                    }
                }
                if frame_cut_bins > 0 {
                    tamed_frames += 1;
                    sum_frame_cut_db += frame_cut_sum / frame_cut_bins as f64;
                }

                ifft.process(&mut fft_buf);
                for i in 0..FFT_SIZE {
                    ola_acc[i] += fft_buf[i].re * inv_fft * hann[i];
                }
            } else {
                for cut in &mut env_cut_db[first_active_bin..=last_active_bin] {
                    *cut *= rel_decay;
                }
                for i in 0..FFT_SIZE {
                    ola_acc[i] += in_ring[i] * hann[i] * hann[i];
                }
            }

            if h >= 3 {
                let out_start = (h - 3) * HOP;
                let out_end = (out_start + HOP).min(ch_buf.len());
                for i in 0..(out_end - out_start) {
                    let y = (ola_acc[i] / OLA_NORM).clamp(-1.5, 1.5);
                    out_sum_sq += (y as f64) * (y as f64);
                    ch_buf[out_start + i] = y;
                }
            }
            ola_acc.copy_within(HOP..FFT_SIZE, 0);
            ola_acc[FFT_SIZE - HOP..FFT_SIZE].fill(0.0);
        }
    }

    let mut peak_bin = 0usize;
    let mut peak_energy = 0.0_f64;
    for (k, &e) in bin_cut_energy
        .iter()
        .enumerate()
        .take(last_active_bin + 1)
        .skip(first_active_bin)
    {
        if e > peak_energy {
            peak_energy = e;
            peak_bin = k;
        }
    }

    let n_total = (frames * vocal.num_channels()).max(1) as f64;
    let dry_rms = (dry_sum_sq / n_total).sqrt();
    let out_rms = (out_sum_sq / n_total).sqrt();
    let makeup_lin = if deepest_cut_db > 0.1 && dry_rms > 1.0e-5 && out_rms > 1.0e-5 {
        (dry_rms / out_rms).clamp(0.85, 1.35)
    } else {
        1.0
    };
    let raw_makeup_db = (20.0 * makeup_lin.log10()) as f32;
    let auto_makeup_db = if raw_makeup_db.abs() > 0.05 {
        let g = makeup_lin as f32;
        for ch_buf in &mut vocal.channels {
            for sample in ch_buf.iter_mut() {
                *sample = (*sample * g).clamp(-1.5, 1.5);
            }
        }
        raw_makeup_db
    } else {
        0.0
    };

    VocalDeharshReport {
        applied: true,
        amount,
        tamed_frames,
        avg_reduction_db: if tamed_frames > 0 {
            -((sum_frame_cut_db / tamed_frames as f64) as f32)
        } else {
            0.0
        },
        max_reduction_db: if deepest_cut_db > 0.0 {
            -deepest_cut_db
        } else {
            0.0
        },
        peak_resonance_hz: if peak_bin > 0 {
            peak_bin as f32 * bin_hz
        } else {
            0.0
        },
        auto_makeup_db,
    }
}

/// Curated one-click studio mixing archetype for Mode 1 Remix & Mode 3 Autonomous Cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioMixProfile {
    /// Manual per-knob control (default; preserves all explicit user slider values).
    #[default]
    Custom,
    /// Transparent audiophile studio vocal chain (gentle leveling, subtle tube warmth, clean M/S pocket).
    CleanStudio,
    /// Polished commercial pop / streaming radio vocal (balanced rider, analog warmth, dotted-1/8 ducking delay).
    PopRadio,
    /// Crisp, airy, forward high-energy anime / J-Pop cover chain (bright presence, 1/8 synced delay, wide doubler).
    AnimeJpop,
    /// Warm, lush acoustic / piano ballad chain (rich tube warmth, intimate breath preserved, 1/4 delay, lush reverb).
    BalladIntimate,
    /// Punchy, saturated vocal cutting through dense distorted guitars (strong rider, heavy tube drive, deep M/S pocket).
    RockArena,
}

/// Complete studio mixing chain recipe resolved from a non-`Custom` [`StudioMixProfile`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StudioMixProfileSpec {
    pub reverb_wet: f32,
    pub breath_control: f32,
    pub comp_amount: f32,
    pub presence_db: f32,
    pub plosive_guard: f32,
    pub deesser_amount: f32,
    pub vocal_rider: f32,
    pub vocal_warmth: f32,
    pub vocal_deharsh: f32,
    pub vocal_tuner: f32,
    pub stereo_doubler: f32,
    pub delay_throw: f32,
    pub delay_sync_mode: DelaySyncMode,
    pub delay_feedback: f32,
    pub mid_side_pocket: bool,
    pub pocket_depth_db: f32,
}

impl StudioMixProfile {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "custom" | "manual" => Ok(Self::Custom),
            "clean" | "clean_studio" | "studio" => Ok(Self::CleanStudio),
            "pop" | "pop_radio" | "radio" => Ok(Self::PopRadio),
            "anime" | "jpop" | "anime_jpop" | "anisong" => Ok(Self::AnimeJpop),
            "ballad" | "ballad_intimate" | "intimate" | "acoustic" => Ok(Self::BalladIntimate),
            "rock" | "rock_arena" | "arena" => Ok(Self::RockArena),
            other => Err(format!(
                "unsupported mix profile '{other}' (expected custom|clean|pop|anime|ballad|rock)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::CleanStudio => "clean_studio",
            Self::PopRadio => "pop_radio",
            Self::AnimeJpop => "anime_jpop",
            Self::BalladIntimate => "ballad_intimate",
            Self::RockArena => "rock_arena",
        }
    }

    /// Resolve curated studio parameters for preset archetypes; returns `None` for `Custom`.
    pub fn spec(self) -> Option<StudioMixProfileSpec> {
        match self {
            Self::Custom => None,
            Self::CleanStudio => Some(StudioMixProfileSpec {
                reverb_wet: 0.12,
                breath_control: 0.30,
                comp_amount: 0.35,
                presence_db: 0.5,
                plosive_guard: 0.45,
                deesser_amount: 0.35,
                vocal_rider: 0.35,
                vocal_warmth: 0.20,
                vocal_deharsh: 0.20,
                vocal_tuner: 0.0,
                stereo_doubler: 0.10,
                delay_throw: 0.0,
                delay_sync_mode: DelaySyncMode::FreeMs,
                delay_feedback: 0.30,
                mid_side_pocket: true,
                pocket_depth_db: 2.0,
            }),
            Self::PopRadio => Some(StudioMixProfileSpec {
                reverb_wet: 0.16,
                breath_control: 0.50,
                comp_amount: 0.60,
                presence_db: 1.8,
                plosive_guard: 0.55,
                deesser_amount: 0.45,
                vocal_rider: 0.70,
                vocal_warmth: 0.45,
                vocal_deharsh: 0.35,
                vocal_tuner: 0.45,
                stereo_doubler: 0.35,
                delay_throw: 0.24,
                delay_sync_mode: DelaySyncMode::DottedEighth,
                delay_feedback: 0.34,
                mid_side_pocket: true,
                pocket_depth_db: 3.0,
            }),
            Self::AnimeJpop => Some(StudioMixProfileSpec {
                reverb_wet: 0.14,
                breath_control: 0.40,
                comp_amount: 0.65,
                presence_db: 2.5,
                plosive_guard: 0.50,
                deesser_amount: 0.50,
                vocal_rider: 0.75,
                vocal_warmth: 0.35,
                vocal_deharsh: 0.45,
                vocal_tuner: 0.55,
                stereo_doubler: 0.45,
                delay_throw: 0.28,
                delay_sync_mode: DelaySyncMode::Eighth,
                delay_feedback: 0.32,
                mid_side_pocket: true,
                pocket_depth_db: 3.4,
            }),
            Self::BalladIntimate => Some(StudioMixProfileSpec {
                reverb_wet: 0.26,
                breath_control: 0.15,
                comp_amount: 0.30,
                presence_db: 0.6,
                plosive_guard: 0.50,
                deesser_amount: 0.30,
                vocal_rider: 0.45,
                vocal_warmth: 0.60,
                vocal_deharsh: 0.25,
                vocal_tuner: 0.25,
                stereo_doubler: 0.15,
                delay_throw: 0.22,
                delay_sync_mode: DelaySyncMode::Quarter,
                delay_feedback: 0.36,
                mid_side_pocket: true,
                pocket_depth_db: 1.8,
            }),
            Self::RockArena => Some(StudioMixProfileSpec {
                reverb_wet: 0.20,
                breath_control: 0.60,
                comp_amount: 0.75,
                presence_db: 2.2,
                plosive_guard: 0.60,
                deesser_amount: 0.40,
                vocal_rider: 0.85,
                vocal_warmth: 0.70,
                vocal_deharsh: 0.30,
                vocal_tuner: 0.35,
                stereo_doubler: 0.50,
                delay_throw: 0.30,
                delay_sync_mode: DelaySyncMode::DottedEighth,
                delay_feedback: 0.38,
                mid_side_pocket: true,
                pocket_depth_db: 4.0,
            }),
        }
    }
}

/// Request to remix a surgically patched vocal stem with its original backing track and export a
/// loudness-verified lossless studio master (WAV24 / WAV32f / FLAC24).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalBackingRemixRequest {
    pub vocal_path: String,
    pub backing_path: String,
    pub output_path: String,
    /// Vocal level trim in dB (clamped `-18.0..=18.0`, default `0.0`).
    #[serde(default)]
    pub vocal_gain_db: f32,
    /// Backing level trim in dB (clamped `-24.0..=12.0`, default `0.0`).
    #[serde(default)]
    pub backing_gain_db: f32,
    /// Vocal FDN space reverb wet mix (clamped `0.0..=0.45`, default `0.12`).
    #[serde(default = "default_remix_reverb_wet")]
    pub reverb_wet: f32,
    /// Optional automatic studio harmony stem generator mode (default `Off`).
    #[serde(default)]
    pub harmony_mode: StudioHarmonyMode,
    /// Independent harmony stem level in dB (clamped `-30.0..=6.0`, default `-9.0`).
    #[serde(default = "default_remix_harmony_gain_db")]
    pub harmony_gain_db: f32,
    /// Harmony stereo spread width (`0.0..=1.0`, default `0.65`).
    #[serde(default = "default_remix_harmony_width")]
    pub harmony_width: f32,
    /// Smart breath/air expression control (`-1.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub breath_control: f32,
    /// Soft-knee vocal compressor intensity (`0.0..=1.0`, default `0.35`).
    #[serde(default = "default_vocal_comp_amount")]
    pub comp_amount: f32,
    /// Vocal presence trim around 3.2 kHz (`-4.0..=6.0` dB, default `0.0`).
    #[serde(default)]
    pub presence_db: f32,
    /// Dynamic 40–110 Hz sub-bass plosive/pop guard (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub plosive_guard: f32,
    /// Adaptive split-band de-esser intensity (`0.0..=1.0`, default `0.35`).
    #[serde(default = "default_vocal_deesser_amount")]
    pub deesser_amount: f32,
    #[serde(default = "default_remix_format")]
    pub format: ExportBitDepth,
    #[serde(default)]
    pub preset: LoudnessPreset,
    #[serde(default)]
    pub target_lufs_override: Option<f32>,
    #[serde(default)]
    pub true_peak_ceiling_override: Option<f32>,
    #[serde(default)]
    pub target_sample_rate: Option<u32>,
    /// Optional reference audio track for 1/3-octave smoothed mastering spectral balance matching (±4 dB clamp).
    #[serde(default)]
    pub reference_match_path: Option<String>,
    /// Spectral balance match strength (`0.0..=1.0`, default `0.65`, ignored when `reference_match_path` is `None`).
    #[serde(default = "default_spectral_match_strength")]
    pub reference_match_strength: f32,
    /// Optional original dry vocal track for phrase-level GCC-PHAT micro-alignment (±40 ms safety clamp).
    #[serde(default)]
    pub timing_reference_vocal_path: Option<String>,
    /// Maximum per-phrase timing shift in ms (`0.0..=40.0`, default `40.0`).
    #[serde(default = "default_timing_align_max_ms")]
    pub timing_max_shift_ms: f32,
    /// Band-limited Haas + LFO micro-chorus stereo doubler intensity (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub stereo_doubler: f32,
    /// Sidechain-ducked warm ping-pong delay throw intensity (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub delay_throw: f32,
    /// Ping-pong delay primary tap time in ms (`80.0..=800.0`, default `260.0`).
    #[serde(default = "default_space_delay_time_ms")]
    pub delay_time_ms: f32,
    /// Ping-pong delay feedback ratio (`0.0..=0.72`, default `0.35`).
    #[serde(default = "default_space_delay_feedback")]
    pub delay_feedback: f32,
    /// Optional musical tempo-sync mode for ping-pong delay (`FreeMs` default; auto-detects BPM from backing track when enabled).
    #[serde(default)]
    pub delay_sync_mode: DelaySyncMode,
    /// When true (default), carve backing vocal pocket on Mid channel only so stereo Side stays untouched.
    #[serde(default = "default_pocket_mid_only")]
    pub mid_side_pocket: bool,
    /// Dynamic backing vocal-pocket carving depth in dB (`0.0..=6.0`, default `2.4`).
    #[serde(default = "default_pocket_depth_db")]
    pub pocket_depth_db: f32,
    /// Automatic vocal-to-backing dynamic fader rider strength (`0.0..=1.0`, default `0.0` = Off).
    #[serde(default)]
    pub vocal_rider: f32,
    /// 2x-oversampled analog vocal warmth & harmonic exciter amount (`0.0..=1.0`, default `0.0` = Off).
    #[serde(default)]
    pub vocal_warmth: f32,
    /// Soothe-style zero-phase dynamic spectral vocal resonance / de-harshness suppressor (`0.0..=1.0`, default `0.0` = Off).
    #[serde(default)]
    pub vocal_deharsh: f32,
    /// Vibrato-preserving studio vocal intonation & pitch-drift tuner strength (`0.0..=1.0`, default `0.0` = Off).
    #[serde(default)]
    pub vocal_tuner: f32,
    /// Optional unvoiced consonant protection spans `(start_sec, end_sec)` from CTC forced alignment;
    /// when non-empty, intonation tuning holds these spans at unity pitch ratio.
    #[serde(default)]
    pub consonant_protection_spans: Vec<(f64, f64)>,
    /// Zero-phase real-cepstrum vocal formant shift in semitones (`-4.0..=+4.0`, default `0.0` = Off).
    #[serde(default)]
    pub vocal_formant_shift: f32,
    /// Optional one-click studio mix archetype (`Custom` preserves explicit per-knob values).
    #[serde(default)]
    pub mix_profile: StudioMixProfile,
    /// When true (default), lock intonation tuner & diatonic harmony to the backing track's
    /// polyphonic key and exact A4 concert pitch (e.g. A4 = 442 Hz J-Pop/orchestral masters).
    #[serde(default = "default_lock_key_to_backing")]
    pub lock_key_to_backing: bool,
}

/// Verified outcome of [`remix_vocal_with_backing_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalBackingRemixResult {
    pub output_path: String,
    pub format: ExportBitDepth,
    pub preset: LoudnessPreset,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_sec: f32,
    pub file_size_bytes: u64,
    pub vocal_gain_db: f32,
    pub backing_gain_db: f32,
    pub reverb_wet: f32,
    #[serde(default)]
    pub harmony_mode: StudioHarmonyMode,
    #[serde(default = "default_remix_harmony_gain_db")]
    pub harmony_gain_db: f32,
    #[serde(default)]
    pub harmony_report: Option<StudioHarmonyReport>,
    #[serde(default)]
    pub expression_report: Option<VocalExpressionReport>,
    #[serde(default)]
    pub spectral_match: Option<SpectralMatchReport>,
    #[serde(default)]
    pub timing_alignment: Option<PhraseAlignmentReport>,
    #[serde(default)]
    pub space_fx_report: Option<VocalSpaceFxReport>,
    #[serde(default = "default_pocket_mid_only")]
    pub mid_side_pocket: bool,
    #[serde(default = "default_pocket_depth_db")]
    pub pocket_depth_db: f32,
    #[serde(default)]
    pub vocal_rider_report: Option<VocalRiderReport>,
    #[serde(default)]
    pub vocal_warmth_report: Option<VocalWarmthReport>,
    #[serde(default)]
    pub vocal_deharsh_report: Option<VocalDeharshReport>,
    #[serde(default)]
    pub intonation_report: Option<VocalIntonationReport>,
    #[serde(default)]
    pub formant_report: Option<VocalFormantReport>,
    #[serde(default)]
    pub mix_profile: StudioMixProfile,
    /// Polyphonic harmonic key and A4 concert-pitch analysis of the backing track.
    #[serde(default)]
    pub backing_key: Option<BackingKeyAnalysis>,
    pub qc: MasteringQcReport,
}

/// Decode a patched vocal track and its companion backing track, align sample rate and stereo frame
/// length, bounce through the studio `MasteringMixer` (vocal EQ/de-esser/compressor/FDN reverb +
/// vocal-pocket backing ducking), enforce BS.1770-4 integrated LUFS & 4x True-Peak ceiling, and
/// atomically export 24-bit WAV / 32-bit float WAV / 24-bit FLAC.
pub fn remix_vocal_with_backing_file(
    req: &VocalBackingRemixRequest,
) -> Result<VocalBackingRemixResult, DspError> {
    if req.vocal_path.trim().is_empty()
        || req.backing_path.trim().is_empty()
        || req.output_path.trim().is_empty()
    {
        return Err(DspError::Encode(
            "vocal_path, backing_path, and output_path must not be empty".to_string(),
        ));
    }

    let mut vocal = decode_audio_file(Path::new(req.vocal_path.trim()))?;
    let mut backing = decode_audio_file(Path::new(req.backing_path.trim()))?;
    if vocal.num_frames() == 0 || vocal.num_channels() == 0 {
        return Err(DspError::EmptyBuffer);
    }
    if backing.num_frames() == 0 || backing.num_channels() == 0 {
        return Err(DspError::EmptyBuffer);
    }

    let target_sr = req.target_sample_rate.unwrap_or(crate::INTERNAL_SAMPLE_RATE);
    if !(8_000..=192_000).contains(&target_sr) {
        return Err(DspError::InvalidSampleRate(target_sr));
    }

    sanitize_non_finite_in_place(&mut vocal);
    sanitize_non_finite_in_place(&mut backing);

    if vocal.sample_rate != target_sr {
        vocal = resample_buffer(&vocal, target_sr)?;
    }
    if backing.sample_rate != target_sr {
        backing = resample_buffer(&backing, target_sr)?;
    }

    let mut vocal_stereo = if vocal.num_channels() == 2 {
        vocal
    } else {
        vocal.to_stereo()
    };
    let mut backing_stereo = if backing.num_channels() == 2 {
        backing
    } else {
        backing.to_stereo()
    };
    let frames = vocal_stereo.num_frames().max(backing_stereo.num_frames());
    vocal_stereo.resize_frames(frames);
    backing_stereo.resize_frames(frames);

    // Optional phrase-level timing micro-alignment against original dry vocal (±40 ms clamp).
    let timing_alignment = if let Some(ref_path) = req
        .timing_reference_vocal_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if req.timing_max_shift_ms.is_finite() && req.timing_max_shift_ms >= 0.35 {
            let mut ref_vocal = decode_audio_file(Path::new(ref_path))?;
            if ref_vocal.sample_rate != target_sr {
                ref_vocal = resample_buffer(&ref_vocal, target_sr)?;
            }
            let rep = micro_align_vocal_phrases_in_place(
                &ref_vocal,
                &mut vocal_stereo,
                req.timing_max_shift_ms,
            );
            drop(ref_vocal);
            Some(rep)
        } else {
            None
        }
    } else {
        None
    };

    let vocal_gain_db = if req.vocal_gain_db.is_finite() {
        req.vocal_gain_db.clamp(-18.0, 18.0)
    } else {
        0.0
    };
    let backing_gain_db = if req.backing_gain_db.is_finite() {
        req.backing_gain_db.clamp(-24.0, 12.0)
    } else {
        0.0
    };

    let (preset_lufs, preset_ceiling) = req.preset.target_lufs_and_ceiling();
    let target_lufs = req
        .target_lufs_override
        .filter(|v| v.is_finite())
        .unwrap_or(preset_lufs)
        .clamp(-30.0, -5.0);
    let ceiling_dbtp = req
        .true_peak_ceiling_override
        .filter(|v| v.is_finite())
        .unwrap_or(preset_ceiling)
        .clamp(-6.0, -0.1);

    let harmony_gain_db = if req.harmony_gain_db.is_finite() {
        req.harmony_gain_db.clamp(-30.0, 6.0)
    } else {
        default_remix_harmony_gain_db()
    };
    let harmony_width = if req.harmony_width.is_finite() {
        req.harmony_width.clamp(0.0, 1.0)
    } else {
        default_remix_harmony_width()
    };

    let prof_spec = req.mix_profile.spec();
    let eff_reverb_wet = prof_spec.map_or(req.reverb_wet, |s| s.reverb_wet);
    let eff_breath_control = prof_spec.map_or(req.breath_control, |s| s.breath_control);
    let eff_comp_amount = prof_spec.map_or(req.comp_amount, |s| s.comp_amount);
    let eff_presence_db = prof_spec.map_or(req.presence_db, |s| s.presence_db);
    let eff_plosive_guard = prof_spec.map_or(req.plosive_guard, |s| s.plosive_guard);
    let eff_deesser_amount = prof_spec.map_or(req.deesser_amount, |s| s.deesser_amount);
    let eff_vocal_rider = prof_spec.map_or(req.vocal_rider, |s| s.vocal_rider);
    let eff_vocal_warmth = prof_spec.map_or(req.vocal_warmth, |s| s.vocal_warmth);
    let eff_vocal_deharsh = prof_spec.map_or(req.vocal_deharsh, |s| s.vocal_deharsh);
    let eff_vocal_tuner = prof_spec.map_or(req.vocal_tuner, |s| s.vocal_tuner);
    let eff_stereo_doubler = prof_spec.map_or(req.stereo_doubler, |s| s.stereo_doubler);
    let eff_delay_throw = prof_spec.map_or(req.delay_throw, |s| s.delay_throw);
    let eff_delay_sync_mode = prof_spec.map_or(req.delay_sync_mode, |s| s.delay_sync_mode);
    let eff_delay_feedback = prof_spec.map_or(req.delay_feedback, |s| s.delay_feedback);
    let eff_mid_side_pocket = prof_spec.map_or(req.mid_side_pocket, |s| s.mid_side_pocket);
    let eff_pocket_depth_db = prof_spec.map_or(req.pocket_depth_db, |s| s.pocket_depth_db);

    let reverb_wet = if eff_reverb_wet.is_finite() {
        eff_reverb_wet.clamp(0.0, 0.5)
    } else {
        0.12
    };
    let mut params = MixRackParams {
        vocal_gain_db,
        backing_gain_db,
        harmony_gain_db,
        dry_wet: 1.0,
        auto_lufs_match: false,
        master_target_lufs: target_lufs,
        true_peak_ceiling_dbtp: ceiling_dbtp,
        ..Default::default()
    };
    params.reverb.enabled = reverb_wet > 1e-4;
    params.reverb.mix = reverb_wet;
    let pocket_depth_db = if eff_pocket_depth_db.is_finite() {
        eff_pocket_depth_db.clamp(0.0, 6.0)
    } else {
        default_pocket_depth_db()
    };
    params.pocket_ducker.enabled = pocket_depth_db > 0.05;
    params.pocket_ducker.depth_db = pocket_depth_db;
    params.pocket_ducker.mid_only = eff_mid_side_pocket;

    // Analyze backing track's polyphonic harmonic key and A4 concert pitch in O(1) streaming RAM.
    let backing_key_analysis = detect_backing_key_and_tuning(&backing_stereo);
    let backing_key = if backing_key_analysis.analyzed_frames > 0 {
        Some(backing_key_analysis)
    } else {
        None
    };
    let backing_scale_override = if req.lock_key_to_backing {
        backing_key
            .as_ref()
            .filter(|bk| bk.scale.confidence >= 0.22)
            .map(|bk| &bk.scale)
    } else {
        None
    };
    let backing_tuning_cents = if req.lock_key_to_backing {
        backing_key
            .as_ref()
            .filter(|bk| bk.tuning_confidence >= 0.25)
            .map_or(0.0, |bk| bk.tuning_offset_cents)
    } else {
        0.0
    };

    // Optional vibrato-preserving studio vocal intonation tuner on clean dry vocal
    // before expression/harmony/warmth/space FX so harmony & effects track the tuned pitch.
    let vocal_tuner_strength = if eff_vocal_tuner.is_finite() {
        eff_vocal_tuner.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let intonation_report = if vocal_tuner_strength >= 1e-3 {
        let mask_opt = if req.consonant_protection_spans.is_empty() {
            None
        } else {
            Some(req.consonant_protection_spans.as_slice())
        };
        Some(apply_vocal_intonation_tuner_with_guide_in_place(
            &mut vocal_stereo,
            vocal_tuner_strength,
            mask_opt,
            backing_scale_override,
            backing_tuning_cents,
        ))
    } else {
        None
    };

    // Optional zero-phase real-cepstrum vocal formant protection / register shaping
    // on clean dry vocal before expression/harmony/warmth/space FX.
    let vocal_formant_st = if req.vocal_formant_shift.is_finite() {
        req.vocal_formant_shift.clamp(-4.0, 4.0)
    } else {
        0.0
    };
    let formant_report = if vocal_formant_st.abs() >= 0.05 {
        Some(apply_vocal_formant_shift_in_place(
            &mut vocal_stereo,
            vocal_formant_st,
            false,
            0.0,
        ))
    } else {
        None
    };

    let expr_params = VocalExpressionParams {
        breath_control: eff_breath_control,
        comp_amount: eff_comp_amount,
        presence_db: eff_presence_db,
        plosive_guard: eff_plosive_guard,
        deesser_amount: eff_deesser_amount,
    }
    .sanitized();
    let comp_info = configure_mix_rack_expression(&mut params, expr_params);
    let expression_report = apply_vocal_expression_in_place(&mut vocal_stereo, expr_params, Some(comp_info));

    // Optional studio automatic vocal-to-backing loudness rider (before harmony/space FX/comp)
    // so verse vs. chorus vocal balance stays steady without boosting breaths or silence.
    let vocal_rider_strength = if eff_vocal_rider.is_finite() {
        eff_vocal_rider.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vocal_rider_report = if vocal_rider_strength >= 1e-3 {
        Some(apply_auto_vocal_rider_in_place(
            &mut vocal_stereo,
            &backing_stereo,
            vocal_rider_strength,
        ))
    } else {
        None
    };

    // Optional Soothe-style zero-phase dynamic spectral vocal resonance suppressor (before warmth
    // exciter so metallic vocoder peaks are tamed before harmonic saturation).
    let vocal_deharsh_amount = if eff_vocal_deharsh.is_finite() {
        eff_vocal_deharsh.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vocal_deharsh_report = if vocal_deharsh_amount >= 1e-3 {
        Some(apply_vocal_deharsh_in_place(
            &mut vocal_stereo,
            vocal_deharsh_amount,
        ))
    } else {
        None
    };

    // Optional 2x-oversampled analog vocal warmth & harmonic exciter (after rider leveling,
    // before harmony/space FX/comp) for studio tube-tape harmonic density without loudness jump.
    let vocal_warmth_strength = if eff_vocal_warmth.is_finite() {
        eff_vocal_warmth.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vocal_warmth_report = if vocal_warmth_strength >= 1e-3 {
        Some(apply_vocal_warmth_exciter_in_place(
            &mut vocal_stereo,
            vocal_warmth_strength,
        ))
    } else {
        None
    };

    // Generate optional studio harmony stem (or zero-allocation empty buffer when Off)
    // before vocal space FX so YIN-FFT pitch tracking operates on the clean dry vocal.
    let (harmony_buf, harmony_report) = if req.harmony_mode.is_enabled() {
        let (buf, report) = generate_studio_harmony_stem_with_scale(
            &vocal_stereo,
            req.harmony_mode,
            harmony_gain_db,
            harmony_width,
            backing_scale_override,
        )?;
        (buf, Some(report))
    } else {
        (
            AudioBuffer {
                sample_rate: target_sr,
                channels: vec![Vec::new(), Vec::new()],
            },
            None,
        )
    };
    let mut space_params = VocalSpaceFxParams {
        stereo_doubler: eff_stereo_doubler,
        delay_throw: eff_delay_throw,
        delay_time_ms: req.delay_time_ms,
        delay_feedback: eff_delay_feedback,
        delay_sync_mode: eff_delay_sync_mode,
    }
    .sanitized();
    let space_fx_report = if space_params.is_active() {
        let detected_bpm = if space_params.delay_throw >= 1e-3
            && space_params.delay_sync_mode != DelaySyncMode::FreeMs
        {
            let est = estimate_tempo_bpm(&backing_stereo);
            if est.bpm > 0.0 && est.confidence >= 0.12 {
                space_params.delay_time_ms = space_params
                    .delay_sync_mode
                    .resolve_delay_ms(Some(est.bpm), space_params.delay_time_ms);
                Some(est.bpm)
            } else {
                None
            }
        } else {
            None
        };
        let mut rep = apply_vocal_space_fx_in_place(&mut vocal_stereo, space_params);
        rep.detected_bpm = detected_bpm;
        Some(rep)
    } else {
        None
    };
    let (mut mixed, _) = render_master_offline(
        &backing_stereo,
        &vocal_stereo,
        &vocal_stereo,
        &backing_stereo,
        &harmony_buf,
        &params,
    )?;
    drop(harmony_buf);
    drop(vocal_stereo);
    drop(backing_stereo);

    let spectral_match = apply_optional_reference_spectral_match(
        &mut mixed,
        req.reference_match_path.as_deref(),
        req.reference_match_strength,
    )?;

    let qc = normalize_master_lufs_true_peak(&mut mixed, target_lufs, ceiling_dbtp)?;

    let out_path = Path::new(req.output_path.trim());
    match req.format {
        ExportBitDepth::Wav24 => export_wav(&mixed, out_path, WavBitDepth::Int24, target_sr)?,
        ExportBitDepth::Wav32f => export_wav(&mixed, out_path, WavBitDepth::Float32, target_sr)?,
        ExportBitDepth::Flac24 => export_flac_24bit(&mixed, out_path, target_sr)?,
    }

    let file_size_bytes = std::fs::metadata(out_path)?.len();
    let duration_sec = mixed.num_frames() as f32 / target_sr as f32;

    Ok(VocalBackingRemixResult {
        output_path: out_path.to_string_lossy().to_string(),
        format: req.format,
        preset: req.preset,
        sample_rate: target_sr,
        channels: mixed.num_channels(),
        duration_sec,
        file_size_bytes,
        vocal_gain_db,
        backing_gain_db,
        reverb_wet,
        harmony_mode: req.harmony_mode,
        harmony_gain_db,
        harmony_report,
        expression_report: Some(expression_report),
        spectral_match,
        timing_alignment,
        space_fx_report,
        mid_side_pocket: eff_mid_side_pocket && params.pocket_ducker.enabled,
        pocket_depth_db,
        vocal_rider_report,
        vocal_warmth_report,
        vocal_deharsh_report,
        intonation_report,
        formant_report,
        mix_profile: req.mix_profile,
        backing_key,
        qc,
    })
}

/// Verified ITU-R BS.1770-4 integrated loudness & 4x oversampled True-Peak mastering QC report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteringQcReport {
    pub before_lufs: f32,
    pub after_lufs: f32,
    pub before_true_peak_dbtp: f32,
    pub after_true_peak_dbtp: f32,
    pub target_lufs: f32,
    pub true_peak_ceiling_dbtp: f32,
    pub applied_gain_db: f32,
    pub compliant: bool,
}

fn sanitize_non_finite_in_place(buffer: &mut AudioBuffer) {
    for ch in &mut buffer.channels {
        for s in ch.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
    }
}

/// Zero-allocation in-place 4x oversampled True-Peak limiter with PDC latency compensation.
///
/// Safe in-place because write index `i - latency` strictly lags behind read index `i`
/// (with `latency == 0` writing back to `i` immediately after reading `i`).
fn apply_true_peak_limiter_in_place(buffer: &mut AudioBuffer, ceiling_dbtp: f32) {
    let frames = buffer.num_frames();
    if frames == 0 || buffer.num_channels() == 0 {
        return;
    }
    let sr = buffer.sample_rate.max(1);
    let mut limiter = TruePeakLimiter::new(sr, ceiling_dbtp);
    let latency = limiter.latency_samples();
    let stereo = buffer.num_channels() >= 2;

    if stereo {
        let (left_slice, right_rest) = buffer.channels.split_at_mut(1);
        let ch_l = &mut left_slice[0];
        let ch_r = &mut right_rest[0];
        for i in 0..(frames + latency) {
            let mut il = if i < frames {
                let s = ch_l[i];
                if s.is_finite() { s } else { 0.0 }
            } else {
                0.0
            };
            let mut ir = if i < frames {
                let s = ch_r[i];
                if s.is_finite() { s } else { 0.0 }
            } else {
                0.0
            };
            limiter.process_stereo(&mut il, &mut ir);
            if i >= latency {
                let dst = i - latency;
                ch_l[dst] = il;
                ch_r[dst] = ir;
            }
        }
    } else {
        let ch_l = &mut buffer.channels[0];
        for i in 0..(frames + latency) {
            let mut il = if i < frames {
                let s = ch_l[i];
                if s.is_finite() { s } else { 0.0 }
            } else {
                0.0
            };
            let mut ir = il;
            limiter.process_stereo(&mut il, &mut ir);
            if i >= latency {
                ch_l[i - latency] = il;
            }
        }
    }

    // Final safety ceiling trim in case an ultra-sharp intersample transient exceeded ceiling by >0.05 dB.
    let tp = measure_true_peak_dbtp(buffer);
    if tp.is_finite() && tp > ceiling_dbtp + 0.05 {
        let trim_lin = db_to_linear(ceiling_dbtp - tp);
        for ch in &mut buffer.channels {
            for s in ch.iter_mut() {
                *s *= trim_lin;
            }
        }
    }
}

/// Normalize an audio buffer in-place to ITU-R BS.1770-4 `target_lufs` (e.g. `-14.0 LUFS`)
/// with a strict 4x oversampled True-Peak ceiling (e.g. `-1.0 dBTP`), returning a verified
/// [`MasteringQcReport`].
pub fn normalize_master_lufs_true_peak(
    buffer: &mut AudioBuffer,
    target_lufs: f32,
    true_peak_ceiling_dbtp: f32,
) -> Result<MasteringQcReport, DspError> {
    let target = if target_lufs.is_finite() {
        target_lufs.clamp(-30.0, -5.0)
    } else {
        -14.0
    };
    let ceiling = if true_peak_ceiling_dbtp.is_finite() {
        true_peak_ceiling_dbtp.clamp(-6.0, -0.1)
    } else {
        -1.0
    };

    sanitize_non_finite_in_place(buffer);
    let before_lufs = measure_loudness(buffer)?.integrated_lufs;
    let before_true_peak_dbtp = measure_true_peak_dbtp(buffer);

    let gain_db = if before_lufs.is_finite() && before_lufs > -60.0 {
        (target - before_lufs).clamp(-24.0, 18.0)
    } else {
        0.0
    };
    if gain_db.abs() > 0.05 {
        let lin = db_to_linear(gain_db);
        for ch in &mut buffer.channels {
            for s in ch.iter_mut() {
                *s *= lin;
            }
        }
    }

    if measure_true_peak_dbtp(buffer) > ceiling {
        apply_true_peak_limiter_in_place(buffer, ceiling);
    }

    // Second pass if limiting pulled loudness off target by > 0.5 LU and headroom remains.
    let mid_lufs = measure_loudness(buffer)?.integrated_lufs;
    let mut total_gain_db = gain_db;
    if mid_lufs.is_finite() && mid_lufs > -60.0 && (mid_lufs - target).abs() > 0.5 {
        let delta = (target - mid_lufs).clamp(-12.0, 12.0);
        let lin = db_to_linear(delta);
        for ch in &mut buffer.channels {
            for s in ch.iter_mut() {
                *s *= lin;
            }
        }
        total_gain_db += delta;
        if measure_true_peak_dbtp(buffer) > ceiling {
            apply_true_peak_limiter_in_place(buffer, ceiling);
        }
    }

    let after_lufs = measure_loudness(buffer)?.integrated_lufs;
    let after_true_peak_dbtp = measure_true_peak_dbtp(buffer);
    let compliant = after_true_peak_dbtp <= ceiling + 0.15
        && (after_lufs <= -60.0 || (after_lufs - target).abs() <= 1.2);

    Ok(MasteringQcReport {
        before_lufs,
        after_lufs,
        before_true_peak_dbtp,
        after_true_peak_dbtp,
        target_lufs: target,
        true_peak_ceiling_dbtp: ceiling,
        applied_gain_db: total_gain_db,
        compliant,
    })
}

/// Calibrate a locally re-synthesized surgical patch slice so its perceived loudness matches the
/// surrounding vocal context (eliminating splice volume jumps) while strictly enforcing a 4x
/// oversampled True-Peak ceiling (`<= true_peak_ceiling_dbtp`). Returns the applied gain in dB.
pub fn match_patch_loudness_and_true_peak(
    reference_ctx: &AudioBuffer,
    patched_sub: &mut AudioBuffer,
    true_peak_ceiling_dbtp: f32,
) -> Result<f32, DspError> {
    if patched_sub.num_frames() == 0 || reference_ctx.num_frames() == 0 {
        return Ok(0.0);
    }
    let ceiling = if true_peak_ceiling_dbtp.is_finite() {
        true_peak_ceiling_dbtp.clamp(-6.0, -0.1)
    } else {
        -1.0
    };

    sanitize_non_finite_in_place(patched_sub);
    let ref_lufs = measure_loudness(reference_ctx)?.integrated_lufs;
    let sub_lufs = measure_loudness(patched_sub)?.integrated_lufs;

    let gain_db = if ref_lufs.is_finite()
        && sub_lufs.is_finite()
        && ref_lufs > -55.0
        && sub_lufs > -55.0
    {
        (ref_lufs - sub_lufs).clamp(-18.0, 18.0)
    } else {
        // Ultra-short slice fallback: match RMS energy cleanly.
        let rms = |b: &AudioBuffer| -> f32 {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for ch in &b.channels {
                for &s in ch {
                    if s.is_finite() {
                        sum += (s as f64) * (s as f64);
                        cnt += 1;
                    }
                }
            }
            if cnt == 0 { 0.0 } else { (sum / cnt as f64).sqrt() as f32 }
        };
        let r_ref = rms(reference_ctx);
        let r_sub = rms(patched_sub);
        if r_ref > 1e-4 && r_sub > 1e-4 {
            (20.0 * (r_ref / r_sub).log10()).clamp(-18.0, 18.0)
        } else {
            0.0
        }
    };

    if gain_db.abs() > 0.05 {
        let lin = db_to_linear(gain_db);
        for ch in &mut patched_sub.channels {
            for s in ch.iter_mut() {
                if s.is_finite() {
                    *s *= lin;
                } else {
                    *s = 0.0;
                }
            }
        }
    }

    if measure_true_peak_dbtp(patched_sub) > ceiling {
        apply_true_peak_limiter_in_place(patched_sub, ceiling);
    }
    Ok(gain_db)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn make_stereo_sine(sr: u32, secs: f32, freq: f32, amp: f32) -> AudioBuffer {
        let n = (sr as f32 * secs) as usize;
        let ch: Vec<f32> = (0..n)
            .map(|i| amp * (2.0 * PI * freq * (i as f32 / sr as f32)).sin())
            .collect();
        AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap()
    }

    #[test]
    fn normalize_master_lufs_and_true_peak_enforces_streaming_spec() {
        // Case 1: Quiet -26 LUFS track -> should rise to -14.0 LUFS with true peak <= -1.0 dBTP
        let mut quiet = make_stereo_sine(48_000, 1.5, 440.0, 0.08);
        let rep1 = normalize_master_lufs_true_peak(&mut quiet, -14.0, -1.0).unwrap();
        assert!(rep1.compliant, "quiet master report not compliant: {rep1:?}");
        assert!((rep1.after_lufs - (-14.0)).abs() <= 0.8, "after_lufs={}", rep1.after_lufs);
        assert!(
            rep1.after_true_peak_dbtp <= -0.95,
            "after_tp={}",
            rep1.after_true_peak_dbtp
        );

        // Case 2: Hot clipped track (+3 dBFS peak) -> must clamp <= -1.0 dBTP and hit -14.0 LUFS
        let mut hot = make_stereo_sine(48_000, 1.5, 1000.0, 1.4);
        let rep2 = normalize_master_lufs_true_peak(&mut hot, -14.0, -1.0).unwrap();
        assert!(rep2.compliant, "hot master report not compliant: {rep2:?}");
        assert!(
            rep2.after_true_peak_dbtp <= -0.95,
            "hot track true peak leaked: {}",
            rep2.after_true_peak_dbtp
        );
        assert!((rep2.after_lufs - (-14.0)).abs() <= 0.8, "after_lufs={}", rep2.after_lufs);
    }

    #[test]
    fn match_patch_loudness_eliminates_volume_jump_and_caps_true_peak() {
        let ctx = make_stereo_sine(48_000, 1.2, 330.0, 0.22);
        let mut hot_patch = make_stereo_sine(48_000, 0.8, 330.0, 1.25);

        let ref_lufs = measure_loudness(&ctx).unwrap().integrated_lufs;
        let applied = match_patch_loudness_and_true_peak(&ctx, &mut hot_patch, -1.0).unwrap();
        assert!(applied < -6.0, "expected strong attenuation, got {applied}");

        let after_lufs = measure_loudness(&hot_patch).unwrap().integrated_lufs;
        let after_tp = measure_true_peak_dbtp(&hot_patch);
        assert!(
            (after_lufs - ref_lufs).abs() <= 1.0,
            "patched loudness mismatch: ref={ref_lufs}, after={after_lufs}"
        );
        assert!(after_tp <= -0.95, "patched true peak exceeded ceiling: {after_tp}");
    }

    #[test]
    fn red_team_mastering_qc_sanitizes_nan_inf_and_runs_zero_alloc_in_place() {
        // Poison a near-target track (where gain_db could be ~0.0) with NaN/Inf + hot peak.
        let mut buf = make_stereo_sine(48_000, 1.0, 440.0, 1.35);
        buf.channels[0][100] = f32::NAN;
        buf.channels[1][200] = f32::INFINITY;
        buf.channels[0][300] = f32::NEG_INFINITY;

        let ptr_l_before = buf.channels[0].as_ptr();
        let ptr_r_before = buf.channels[1].as_ptr();

        let rep = normalize_master_lufs_true_peak(&mut buf, -14.0, -1.0).unwrap();
        assert!(rep.after_lufs.is_finite());
        assert!(rep.after_true_peak_dbtp.is_finite());
        assert!(rep.after_true_peak_dbtp <= -0.95);
        assert!(buf.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
        assert_eq!(
            buf.channels[0].as_ptr(),
            ptr_l_before,
            "in-place true-peak limiter must not reallocate channel 0"
        );
        assert_eq!(
            buf.channels[1].as_ptr(),
            ptr_r_before,
            "in-place true-peak limiter must not reallocate channel 1"
        );
    }

    #[test]
    fn loudness_preset_specs_and_parser_cover_all_streaming_targets() {
        assert_eq!(LoudnessPreset::Spotify.target_lufs_and_ceiling(), (-14.0, -1.0));
        assert_eq!(LoudnessPreset::AppleMusic.target_lufs_and_ceiling(), (-16.0, -1.0));
        assert_eq!(LoudnessPreset::Bilibili.target_lufs_and_ceiling(), (-14.0, -1.0));
        assert_eq!(LoudnessPreset::Club.target_lufs_and_ceiling(), (-11.0, -0.8));
        assert_eq!(LoudnessPreset::from_name("apple_music"), Some(LoudnessPreset::AppleMusic));
        assert_eq!(LoudnessPreset::from_name("bili"), Some(LoudnessPreset::Bilibili));
        assert_eq!(LoudnessPreset::from_name("club"), Some(LoudnessPreset::Club));
        assert_eq!(LoudnessPreset::from_name("unknown"), None);
    }

    #[test]
    fn export_master_audio_file_writes_verified_24bit_wav_and_flac_presets() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_master_export_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let src_path = tmp_dir.join("input.wav");
        let flac_out = tmp_dir.join("master_apple.flac");
        let wav_out = tmp_dir.join("master_club.wav");

        let src = make_stereo_sine(48_000, 1.2, 440.0, 0.12);
        export_wav(&src, &src_path, WavBitDepth::Float32, 48_000).unwrap();

        let flac_res = export_master_audio_file(&MasterExportRequest {
            input_path: src_path.to_string_lossy().to_string(),
            output_path: flac_out.to_string_lossy().to_string(),
            format: ExportBitDepth::Flac24,
            preset: LoudnessPreset::AppleMusic,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(48_000),
            reference_match_path: None,
            reference_match_strength: 0.65,
        })
        .unwrap();
        assert!(flac_res.qc.compliant, "Apple Music FLAC QC failed: {:?}", flac_res.qc);
        assert!((flac_res.qc.after_lufs - (-16.0)).abs() <= 0.8);
        assert!(flac_res.qc.after_true_peak_dbtp <= -0.95);
        assert!(flac_res.file_size_bytes > 100);
        let decoded_flac = decode_audio_file(&flac_out).unwrap();
        assert_eq!(decoded_flac.sample_rate, 48_000);
        assert_eq!(decoded_flac.num_channels(), 2);

        let wav_res = export_master_audio_file(&MasterExportRequest {
            input_path: src_path.to_string_lossy().to_string(),
            output_path: wav_out.to_string_lossy().to_string(),
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Club,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(44_100),
            reference_match_path: None,
            reference_match_strength: 0.65,
        })
        .unwrap();
        assert!(wav_res.qc.compliant, "Club WAV24 QC failed: {:?}", wav_res.qc);
        assert!((wav_res.qc.after_lufs - (-11.0)).abs() <= 0.8);
        assert!(wav_res.qc.after_true_peak_dbtp <= -0.75);
        assert_eq!(wav_res.sample_rate, 44_100);
        let decoded_wav = decode_audio_file(&wav_out).unwrap();
        assert_eq!(decoded_wav.sample_rate, 44_100);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn red_team_master_export_handles_nan_poisoned_and_non_finite_overrides_safely() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_master_red_team_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let src_path = tmp_dir.join("poison.wav");
        let out_flac = tmp_dir.join("clean.flac");

        let mut src = make_stereo_sine(48_000, 1.0, 440.0, 1.3);
        src.channels[0][50] = f32::NAN;
        src.channels[1][90] = f32::INFINITY;
        export_wav(&src, &src_path, WavBitDepth::Float32, 48_000).unwrap();

        let res = export_master_audio_file(&MasterExportRequest {
            input_path: src_path.to_string_lossy().to_string(),
            output_path: out_flac.to_string_lossy().to_string(),
            format: ExportBitDepth::Flac24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: Some(f32::NAN),
            true_peak_ceiling_override: Some(f32::INFINITY),
            target_sample_rate: None,
            reference_match_path: None,
            reference_match_strength: f32::NAN,
        })
        .unwrap();
        assert!(res.qc.after_lufs.is_finite());
        assert!(res.qc.after_true_peak_dbtp.is_finite());
        assert!(res.qc.after_true_peak_dbtp <= -0.95);
        assert!(res.qc.compliant);

        let dec = decode_audio_file(&out_flac).unwrap();
        assert!(dec.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn remix_vocal_with_backing_file_mixes_normalizes_and_exports_wav24_and_flac24() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_remix_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let vocal_path = tmp_dir.join("patched_vocal.wav");
        let backing_path = tmp_dir.join("backing.wav");
        let out_flac = tmp_dir.join("remixed_master.flac");

        let vocal = make_stereo_sine(48_000, 1.2, 440.0, 0.25);
        let backing = make_stereo_sine(48_000, 1.5, 220.0, 0.18);
        export_wav(&vocal, &vocal_path, WavBitDepth::Int24, 48_000).unwrap();
        export_wav(&backing, &backing_path, WavBitDepth::Int24, 48_000).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            output_path: out_flac.to_string_lossy().to_string(),
            vocal_gain_db: 1.5,
            backing_gain_db: -2.0,
            reverb_wet: 0.15,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            harmony_width: 0.65,
            breath_control: 0.0,
            comp_amount: 0.35,
            presence_db: 0.0,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            format: ExportBitDepth::Flac24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(48_000),
            reference_match_path: None,
            reference_match_strength: 0.65,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: 40.0,
            stereo_doubler: 0.0,
            delay_throw: 0.0,
            delay_time_ms: 260.0,
            delay_feedback: 0.35,
            delay_sync_mode: DelaySyncMode::FreeMs,
            mid_side_pocket: true,
            pocket_depth_db: 2.4,
            vocal_rider: 0.0,
            vocal_warmth: 0.0,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: 0.0,
            mix_profile: StudioMixProfile::Custom,
            lock_key_to_backing: true,
        })
        .unwrap();

        assert!(res.qc.compliant, "remixed master QC failed: {:?}", res.qc);
        assert!((res.qc.after_lufs - (-14.0)).abs() <= 0.8);
        assert!(res.qc.after_true_peak_dbtp <= -0.95);
        assert!((res.duration_sec - 1.5).abs() < 0.05);
        assert_eq!(res.channels, 2);
        assert!(res.file_size_bytes > 100);
        assert!(out_flac.is_file());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn remix_vocal_with_backing_file_sanitizes_non_finite_params_and_mismatched_rates() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_remix_nan_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let vocal_path = tmp_dir.join("vocal_44k.wav");
        let backing_path = tmp_dir.join("backing_48k.wav");
        let out_wav = tmp_dir.join("remixed.wav");

        let mut vocal = make_stereo_sine(44_100, 1.0, 330.0, 0.30);
        vocal.channels[0][10] = f32::NAN;
        let backing = make_stereo_sine(48_000, 1.0, 165.0, 0.20);
        export_wav(&vocal, &vocal_path, WavBitDepth::Float32, 44_100).unwrap();
        export_wav(&backing, &backing_path, WavBitDepth::Int24, 48_000).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            output_path: out_wav.to_string_lossy().to_string(),
            vocal_gain_db: f32::NAN,
            backing_gain_db: f32::INFINITY,
            reverb_wet: f32::NEG_INFINITY,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: f32::NAN,
            harmony_width: f32::INFINITY,
            breath_control: f32::NAN,
            comp_amount: f32::INFINITY,
            presence_db: f32::NEG_INFINITY,
            plosive_guard: f32::NAN,
            deesser_amount: f32::INFINITY,
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Bilibili,
            target_lufs_override: Some(f32::NAN),
            true_peak_ceiling_override: None,
            target_sample_rate: Some(48_000),
            reference_match_path: None,
            reference_match_strength: f32::INFINITY,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: f32::NAN,
            stereo_doubler: f32::NAN,
            delay_throw: f32::INFINITY,
            delay_time_ms: f32::NEG_INFINITY,
            delay_feedback: f32::NAN,
            delay_sync_mode: DelaySyncMode::FreeMs,
            mid_side_pocket: true,
            pocket_depth_db: f32::NAN,
            vocal_rider: f32::NAN,
            vocal_warmth: f32::INFINITY,
            vocal_deharsh: f32::NAN,
            vocal_tuner: f32::NAN,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: f32::NAN,
            mix_profile: StudioMixProfile::Custom,
            lock_key_to_backing: true,
        })
        .unwrap();

        assert_eq!(res.vocal_gain_db, 0.0);
        assert_eq!(res.backing_gain_db, 0.0);
        assert!(res.reverb_wet.is_finite());
        assert!(res.harmony_gain_db.is_finite());
        assert!(res.harmony_report.is_none());
        assert!(res.qc.compliant);
        assert!(res.qc.after_true_peak_dbtp <= -0.95);
        let decoded = decode_audio_file(&out_wav).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        assert!(decoded.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn generate_studio_harmony_stem_handles_off_diatonic_third_and_octave_modes() {
        // Synthesize a C Major triad melody (C4 -> E4 -> G4 -> C5) at 48 kHz.
        let sr = 48_000u32;
        let note_freqs = [261.63_f32, 329.63, 392.00, 523.25];
        let seg_len = (sr as usize) / 4;
        let mut mono = Vec::with_capacity(seg_len * note_freqs.len());
        for &hz in &note_freqs {
            for i in 0..seg_len {
                let t = i as f32 / sr as f32;
                mono.push(0.32 * (2.0 * std::f32::consts::PI * hz * t).sin());
            }
        }
        let vocal = AudioBuffer {
            sample_rate: sr,
            channels: vec![mono.clone(), mono],
        };

        // Off mode must return a zero-allocation empty stereo buffer.
        let (off_buf, off_rep) =
            generate_studio_harmony_stem(&vocal, StudioHarmonyMode::Off, -9.0, 0.65).unwrap();
        assert_eq!(off_buf.num_frames(), 0);
        assert_eq!(off_rep.mode, StudioHarmonyMode::Off);

        // Diatonic 3rd above should produce finite non-silent stereo harmony with Haas decorrelation.
        let (third_buf, third_rep) = generate_studio_harmony_stem(
            &vocal,
            StudioHarmonyMode::DiatonicThirdAbove,
            -8.0,
            0.8,
        )
        .unwrap();
        assert_eq!(third_buf.num_frames(), vocal.num_frames());
        assert_eq!(third_buf.num_channels(), 2);
        assert_eq!(third_rep.mode, StudioHarmonyMode::DiatonicThirdAbove);
        assert!(third_rep.scale_confidence > 0.0);
        assert!(third_buf.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
        let rms_l = (third_buf.channels[0].iter().map(|s| s * s).sum::<f32>()
            / third_buf.num_frames() as f32)
            .sqrt();
        assert!(rms_l > 0.02, "expected non-silent harmony stem, got rms={rms_l}");
        let lr_diff: f32 = third_buf.channels[0]
            .iter()
            .zip(third_buf.channels[1].iter())
            .map(|(l, r)| (l - r).abs())
            .sum::<f32>()
            / third_buf.num_frames() as f32;
        assert!(lr_diff > 1e-4, "expected stereo spread between L and R, diff={lr_diff}");

        // OctaveDouble & ThirdAndOctave must also succeed cleanly.
        let (oct_buf, oct_rep) =
            generate_studio_harmony_stem(&vocal, StudioHarmonyMode::OctaveDouble, -10.0, 0.5)
                .unwrap();
        assert_eq!(oct_buf.num_frames(), vocal.num_frames());
        assert_eq!(oct_rep.detected_scale, "Fixed Octave");
    }

    #[test]
    fn remix_vocal_with_backing_file_with_studio_harmony_exports_compliant_master() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_remix_harmony_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let vocal_path = tmp_dir.join("lead_vocal.wav");
        let backing_path = tmp_dir.join("backing.wav");
        let out_wav = tmp_dir.join("harmony_master.wav");

        let vocal = make_stereo_sine(48_000, 1.0, 392.0, 0.28);
        let backing = make_stereo_sine(48_000, 1.0, 196.0, 0.16);
        export_wav(&vocal, &vocal_path, WavBitDepth::Int24, 48_000).unwrap();
        export_wav(&backing, &backing_path, WavBitDepth::Int24, 48_000).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            output_path: out_wav.to_string_lossy().to_string(),
            vocal_gain_db: 0.0,
            backing_gain_db: -1.5,
            reverb_wet: 0.12,
            harmony_mode: StudioHarmonyMode::ThirdAndOctave,
            harmony_gain_db: -8.0,
            harmony_width: 0.7,
            breath_control: 0.0,
            comp_amount: 0.35,
            presence_db: 0.0,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(48_000),
            reference_match_path: None,
            reference_match_strength: 0.65,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: 40.0,
            stereo_doubler: 0.0,
            delay_throw: 0.0,
            delay_time_ms: 260.0,
            delay_feedback: 0.35,
            delay_sync_mode: DelaySyncMode::FreeMs,
            mid_side_pocket: true,
            pocket_depth_db: 2.4,
            vocal_rider: 0.0,
            vocal_warmth: 0.0,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: 0.0,
            mix_profile: StudioMixProfile::Custom,
            lock_key_to_backing: true,
        })
        .unwrap();

        assert_eq!(res.harmony_mode, StudioHarmonyMode::ThirdAndOctave);
        assert!((res.harmony_gain_db - (-8.0)).abs() < 1e-4);
        let hrep = res.harmony_report.expect("harmony report should be present");
        assert_eq!(hrep.mode, StudioHarmonyMode::ThirdAndOctave);
        assert!(res.qc.compliant, "harmony master QC failed: {:?}", res.qc);
        assert!(res.qc.after_true_peak_dbtp <= -0.95);
        assert!(out_wav.is_file());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn vocal_expression_attenuates_unvoiced_breath_preserves_singing_and_boosts_air_safely() {
        let sr = 48_000u32;
        let half = sr as usize / 2;
        let total = half * 2;
        let mut l = vec![0.0_f32; total];
        // First 0.5s: quiet high-frequency breath (~5.5 kHz, -30 dBFS)
        for (i, s) in l.iter_mut().take(half).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.03 * (2.0 * std::f32::consts::PI * 5500.0 * t).sin();
        }
        // Second 0.5s: voiced singing fundamental (440 Hz, -12 dBFS)
        for (i, s) in l.iter_mut().skip(half).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        let orig_breath_energy: f32 = l[half / 4..half].iter().map(|v| v * v).sum();
        let orig_sing_energy: f32 = l[half + half / 4..].iter().map(|v| v * v).sum();

        let mut buf_duck = AudioBuffer::from_planar(sr, vec![l.clone(), l.clone()]).unwrap();
        let rep_duck = apply_vocal_expression_in_place(
            &mut buf_duck,
            VocalExpressionParams {
                breath_control: -0.9,
                comp_amount: 0.5,
                presence_db: 1.5,
                plosive_guard: 0.0,
                deesser_amount: 0.35,
            },
            None,
        );
        let new_breath_energy: f32 = buf_duck.channels[0][half / 4..half]
            .iter()
            .map(|v| v * v)
            .sum();
        let new_sing_energy: f32 = buf_duck.channels[0][half + half / 4..]
            .iter()
            .map(|v| v * v)
            .sum();
        assert!(
            rep_duck.breath_frames_attenuated_pct > 25.0,
            "expected breath frames detected, got {:.1}%",
            rep_duck.breath_frames_attenuated_pct
        );
        assert!(
            new_breath_energy < orig_breath_energy * 0.25,
            "expected strong breath attenuation"
        );
        assert!(
            (new_sing_energy / orig_sing_energy) > 0.92,
            "voiced singing fundamental must stay intact"
        );

        // Positive breath_control boosts 8-12 kHz air without clipping or NaN.
        let mut buf_air = AudioBuffer::from_planar(sr, vec![l.clone(), l]).unwrap();
        let rep_air = apply_vocal_expression_in_place(
            &mut buf_air,
            VocalExpressionParams {
                breath_control: 0.8,
                comp_amount: 0.0,
                presence_db: 0.0,
                plosive_guard: 0.0,
                deesser_amount: 0.35,
            },
            None,
        );
        assert!(rep_air.air_shelf_boost_db > 3.0);
        assert!(buf_air.channels[0].iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let air_energy: f32 = buf_air.channels[0][half / 4..half]
            .iter()
            .map(|v| v * v)
            .sum();
        assert!(air_energy > orig_breath_energy * 1.15);
    }

    #[test]
    fn remix_vocal_with_backing_file_applies_expression_breath_comp_and_presence() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_remix_expr_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let vocal_path = tmp_dir.join("vocal.wav");
        let backing_path = tmp_dir.join("backing.wav");
        let out_wav = tmp_dir.join("expr_master.wav");

        let vocal = make_stereo_sine(48_000, 1.0, 440.0, 0.28);
        let backing = make_stereo_sine(48_000, 1.0, 220.0, 0.16);
        export_wav(&vocal, &vocal_path, WavBitDepth::Int24, 48_000).unwrap();
        export_wav(&backing, &backing_path, WavBitDepth::Int24, 48_000).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            output_path: out_wav.to_string_lossy().to_string(),
            vocal_gain_db: 0.0,
            backing_gain_db: 0.0,
            reverb_wet: 0.1,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            harmony_width: 0.65,
            breath_control: 0.6,
            comp_amount: 0.75,
            presence_db: 2.0,
            plosive_guard: 0.6,
            deesser_amount: 0.7,
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(48_000),
            reference_match_path: None,
            reference_match_strength: 0.65,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: 40.0,
            stereo_doubler: 0.0,
            delay_throw: 0.0,
            delay_time_ms: 260.0,
            delay_feedback: 0.35,
            delay_sync_mode: DelaySyncMode::FreeMs,
            mid_side_pocket: true,
            pocket_depth_db: 2.4,
            vocal_rider: 0.0,
            vocal_warmth: 0.0,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: 0.0,
            mix_profile: StudioMixProfile::Custom,
            lock_key_to_backing: true,
        })
        .unwrap();

        let erep = res.expression_report.expect("expression report should exist");
        assert!((erep.breath_control - 0.6).abs() < 1e-4);
        assert!((erep.comp_amount - 0.75).abs() < 1e-4);
        assert!((erep.presence_db - 2.0).abs() < 1e-4);
        assert!((erep.plosive_guard - 0.6).abs() < 1e-4);
        assert!((erep.deesser_amount - 0.7).abs() < 1e-4);
        assert!(erep.deesser_max_reduction_db > 7.0);
        assert!(erep.comp_ratio > 3.5);
        assert!(res.qc.compliant);
        assert!(out_wav.is_file());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn plosive_guard_suppresses_low_freq_pop_without_harming_mid_vocal() {
        let sr = 48_000u32;
        let half = sr as usize / 2;
        let total = half * 2;
        let mut l = vec![0.0_f32; total];
        // First 0.5s: strong 70 Hz close-mic plosive pop burst (-6 dBFS)
        for (i, s) in l.iter_mut().take(half).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.50 * (2.0 * std::f32::consts::PI * 70.0 * t).sin();
        }
        // Second 0.5s: clean 440 Hz vocal tone (-12 dBFS)
        for (i, s) in l.iter_mut().skip(half).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        let orig_pop_energy: f32 = l[half / 4..half].iter().map(|v| v * v).sum();
        let orig_mid_energy: f32 = l[half + half / 4..].iter().map(|v| v * v).sum();

        let mut buf = AudioBuffer::from_planar(sr, vec![l.clone(), l]).unwrap();
        let rep = apply_vocal_expression_in_place(
            &mut buf,
            VocalExpressionParams {
                plosive_guard: 0.9,
                deesser_amount: 0.5,
                ..Default::default()
            },
            None,
        );
        let new_pop_energy: f32 = buf.channels[0][half / 4..half]
            .iter()
            .map(|v| v * v)
            .sum();
        let new_mid_energy: f32 = buf.channels[0][half + half / 4..]
            .iter()
            .map(|v| v * v)
            .sum();

        assert!(
            rep.plosive_frames_attenuated_pct > 25.0,
            "expected plosive burst detection, got {:.1}%",
            rep.plosive_frames_attenuated_pct
        );
        assert!(
            new_pop_energy < orig_pop_energy * 0.25,
            "expected >6 dB sub-bass pop suppression, ratio={:.3}",
            new_pop_energy / orig_pop_energy
        );
        assert!(
            (new_mid_energy / orig_mid_energy) > 0.92,
            "440 Hz mid-band vocal clarity must stay intact, ratio={:.3}",
            new_mid_energy / orig_mid_energy
        );
    }

    #[test]
    fn red_team_plosive_guard_and_deesser_sanitize_nan_and_configure_rack() {
        let mut rack = MixRackParams::default();
        configure_mix_rack_expression(
            &mut rack,
            VocalExpressionParams {
                deesser_amount: 0.0,
                ..Default::default()
            },
        );
        assert!(!rack.deesser.enabled);
        assert_eq!(rack.deesser.max_reduction_db, 0.0);

        configure_mix_rack_expression(
            &mut rack,
            VocalExpressionParams {
                deesser_amount: 1.0,
                ..Default::default()
            },
        );
        assert!(rack.deesser.enabled);
        assert!((rack.deesser.max_reduction_db - 10.0).abs() < 1e-4);

        let mut buf = make_stereo_sine(48_000, 0.5, 70.0, 0.45);
        buf.channels[0][42] = f32::NAN;
        buf.channels[1][99] = f32::INFINITY;
        let rep = apply_vocal_expression_in_place(
            &mut buf,
            VocalExpressionParams {
                plosive_guard: f32::NAN,
                deesser_amount: f32::INFINITY,
                ..Default::default()
            },
            None,
        );
        assert_eq!(rep.plosive_guard, 0.0);
        assert!((rep.deesser_amount - 0.35).abs() < 1e-4);

        let rep_active = apply_vocal_expression_in_place(
            &mut buf,
            VocalExpressionParams {
                plosive_guard: 1.5,
                deesser_amount: 0.8,
                ..Default::default()
            },
            None,
        );
        assert_eq!(rep_active.plosive_guard, 1.0);
        assert!(buf.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
    }

    #[test]
    fn spectral_balance_matcher_lifts_high_bands_for_bright_ref_within_4db_clamp() {
        let sr = 48_000u32;
        let frames = sr as usize;
        // Dark target: strong 125 Hz low band, weak 4 kHz & 8 kHz highs
        let mut dark_samples = Vec::with_capacity(frames);
        // Bright reference: moderate 125 Hz, strong 4 kHz & 8 kHz highs
        let mut bright_samples = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let lo = (2.0 * std::f32::consts::PI * 125.0 * t).sin();
            let mid = (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
            let hi1 = (2.0 * std::f32::consts::PI * 4000.0 * t).sin();
            let hi2 = (2.0 * std::f32::consts::PI * 8000.0 * t).sin();
            dark_samples.push(0.32 * lo + 0.14 * mid + 0.02 * hi1 + 0.01 * hi2);
            bright_samples.push(0.08 * lo + 0.14 * mid + 0.25 * hi1 + 0.22 * hi2);
        }

        let mut target = AudioBuffer {
            sample_rate: sr,
            channels: vec![dark_samples.clone(), dark_samples],
        };
        let reference = AudioBuffer {
            sample_rate: sr,
            channels: vec![bright_samples.clone(), bright_samples],
        };

        let before_prof = compute_smoothed_band_profile_db(&target).unwrap();
        let report = match_spectral_balance_in_place(&mut target, &reference, 0.85);
        let after_prof = compute_smoothed_band_profile_db(&target).unwrap();

        assert_eq!(report.bands.len(), 9);
        for b in &report.bands {
            assert!(
                b.applied_gain_db.is_finite()
                    && b.applied_gain_db.abs() <= SPECTRAL_MATCH_MAX_GAIN_DB + 1e-4,
                "band {} Hz exceeded ±4 dB clamp: {}",
                b.center_hz,
                b.applied_gain_db
            );
        }
        assert!(report.max_boost_db > 1.5, "expected high-band boost: {:?}", report);
        assert!(report.max_cut_db < -1.5, "expected low-band cut: {:?}", report);
        // 4 kHz (idx 6) and 8 kHz (idx 7) should rise relative to 125 Hz (idx 1)
        let before_tilt = before_prof[6] - before_prof[1];
        let after_tilt = after_prof[6] - after_prof[1];
        assert!(
            after_tilt > before_tilt + 2.5,
            "expected spectral tilt shift > 2.5 dB: before={before_tilt:.2}, after={after_tilt:.2}"
        );
        assert!(target.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));

        // Verify end-to-end file mastering with reference tone match remains BS.1770-4 compliant
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_spectral_match_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let target_path = tmp_dir.join("target.wav");
        let ref_path = tmp_dir.join("ref.wav");
        let out_path = tmp_dir.join("matched.wav");
        export_wav(&target, &target_path, WavBitDepth::Int24, sr).unwrap();
        export_wav(&reference, &ref_path, WavBitDepth::Int24, sr).unwrap();

        let master_res = export_master_audio_file(&MasterExportRequest {
            input_path: target_path.to_string_lossy().to_string(),
            output_path: out_path.to_string_lossy().to_string(),
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(sr),
            reference_match_path: Some(ref_path.to_string_lossy().to_string()),
            reference_match_strength: 0.75,
        })
        .unwrap();
        assert!(master_res.spectral_match.is_some());
        assert!(master_res.qc.compliant);
        assert!(master_res.qc.after_true_peak_dbtp <= -0.95);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn red_team_spectral_balance_matcher_handles_nan_silent_and_zero_strength_safely() {
        let mut target = make_stereo_sine(48_000, 0.5, 440.0, 0.25);
        target.channels[0][12] = f32::NAN;
        target.channels[1][34] = f32::INFINITY;
        let silent_ref = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.0; 24_000], vec![0.0; 24_000]],
        };

        let rep_silent = match_spectral_balance_in_place(&mut target, &silent_ref, 0.8);
        assert_eq!(rep_silent.max_boost_db, 0.0);
        assert_eq!(rep_silent.max_cut_db, 0.0);
        assert!(target.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));

        let bright_ref = make_stereo_sine(48_000, 0.5, 4000.0, 0.25);
        let rep_zero = match_spectral_balance_in_place(&mut target, &bright_ref, 0.0);
        assert_eq!(rep_zero.strength, 0.0);
        assert_eq!(rep_zero.max_boost_db, 0.0);

        let rep_nan = match_spectral_balance_in_place(&mut target, &bright_ref, f32::NAN);
        assert_eq!(rep_nan.strength, 0.0);
        assert_eq!(rep_nan.max_boost_db, 0.0);
        assert!(target.channels.iter().all(|c| c.iter().all(|s| s.is_finite())));
    }

    #[test]
    fn vocal_space_fx_creates_stereo_doubler_width_and_ducks_ping_pong_delay_tail() {
        let sr = 48_000u32;
        let frames = (sr as usize) * 2; // 2.0s: 0.0-0.6s vocal phrase, 0.6-2.0s silence for delay tail bloom
        let phrase_end = (sr as usize * 6) / 10;
        let mut mono = vec![0.0_f32; frames];
        for (i, s) in mono.iter_mut().take(phrase_end).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.35 * (2.0 * std::f32::consts::PI * 520.0 * t).sin();
        }

        // 1) Bit-exact zero-allocation bypass when both effects are 0.0
        let mut bypass_buf = AudioBuffer::from_planar(sr, vec![mono.clone(), mono.clone()]).unwrap();
        let rep_off = apply_vocal_space_fx_in_place(&mut bypass_buf, VocalSpaceFxParams::default());
        assert_eq!(rep_off.stereo_doubler, 0.0);
        assert_eq!(rep_off.delay_throw, 0.0);
        assert_eq!(bypass_buf.channels[0], mono);
        assert_eq!(bypass_buf.channels[1], mono);

        // 2) Active micro-doubler + ducked ping-pong delay throw
        let mut fx_buf = AudioBuffer::from_planar(sr, vec![mono.clone(), mono.clone()]).unwrap();
        let rep = apply_vocal_space_fx_in_place(
            &mut fx_buf,
            VocalSpaceFxParams {
                stereo_doubler: 0.75,
                delay_throw: 0.85,
                delay_time_ms: 240.0,
                delay_feedback: 0.45,
                delay_sync_mode: DelaySyncMode::FreeMs,
            },
        );
        assert!(fx_buf.channels.iter().all(|c| c.iter().all(|s| s.is_finite() && s.abs() <= 1.0)));
        assert!(rep.side_rms_db > -45.0, "expected audible stereo width, got {} dB", rep.side_rms_db);
        assert!(
            rep.delay_ducked_frames_pct > 20.0 && rep.max_delay_duck_db < -4.0,
            "expected vocal sidechain ducking, got {:?}",
            rep
        );

        // Delay tail must bloom into the silent region after 0.6s with distinct L/R ping-pong energy.
        let tail_start = (sr as usize * 7) / 10;
        let tail_end = (sr as usize * 15) / 10;
        let tail_l_energy: f32 = fx_buf.channels[0][tail_start..tail_end].iter().map(|s| s * s).sum();
        let tail_r_energy: f32 = fx_buf.channels[1][tail_start..tail_end].iter().map(|s| s * s).sum();
        let tail_lr_diff: f32 = fx_buf.channels[0][tail_start..tail_end]
            .iter()
            .zip(fx_buf.channels[1][tail_start..tail_end].iter())
            .map(|(l, r)| (l - r).abs())
            .sum();
        assert!(tail_l_energy > 1e-2 && tail_r_energy > 1e-2, "expected audible L/R ping-pong tail");
        assert!(tail_lr_diff > 1.0, "expected distinct L/R ping-pong stereo bounces");
    }

    #[test]
    fn red_team_vocal_space_fx_sanitizes_nan_inf_feedback_and_mono_input() {
        let sr = 48_000u32;
        let mut mono_buf = AudioBuffer::from_planar(sr, vec![vec![0.3_f32; 24_000]]).unwrap();
        mono_buf.channels[0][100] = f32::NAN;
        mono_buf.channels[0][200] = f32::INFINITY;
        mono_buf.channels[0][300] = f32::NEG_INFINITY;

        // Extreme / non-finite feedback & delay time must stay strictly bounded and finite.
        let rep = apply_vocal_space_fx_in_place(
            &mut mono_buf,
            VocalSpaceFxParams {
                stereo_doubler: 99.0,
                delay_throw: 5.0,
                delay_time_ms: f32::NAN,
                delay_feedback: 9.9,
                delay_sync_mode: DelaySyncMode::DottedEighth,
            },
        );
        assert_eq!(mono_buf.num_channels(), 2, "mono input should promote cleanly to stereo");
        assert!((rep.stereo_doubler - 1.0).abs() < 1e-5);
        assert!((rep.delay_throw - 1.0).abs() < 1e-5);
        assert!((rep.delay_time_ms - 260.0).abs() < 1e-5);
        assert!((rep.delay_feedback - 0.72).abs() < 1e-5);
        assert!(mono_buf.channels.iter().all(|c| c.iter().all(|s| s.is_finite() && s.abs() <= 1.0)));
    }

    #[test]
    fn remix_tempo_synced_delay_locks_to_backing_bpm_and_exports_compliant_master() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_remix_bpm_sync_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let sr = 48_000u32;
        let frames = (sr as usize) * 5;
        let beat_frames = (sr as usize) / 2; // exact 120 BPM
        let mut backing_l = vec![0.0_f32; frames];
        let click_len = sr as usize / 25;
        let mut pos = 0usize;
        while pos < frames {
            for i in 0..click_len.min(frames - pos) {
                let env = (-12.0 * i as f32 / click_len as f32).exp();
                let t = i as f32 / sr as f32;
                backing_l[pos + i] += 0.45 * env * (2.0 * std::f32::consts::PI * 95.0 * t).sin();
            }
            pos += beat_frames;
        }
        let backing = AudioBuffer::from_planar(sr, vec![backing_l.clone(), backing_l]).unwrap();
        let vocal = make_stereo_sine(sr, 5.0, 440.0, 0.25);

        let vocal_path = tmp_dir.join("vocal.wav");
        let backing_path = tmp_dir.join("backing_120bpm.wav");
        let out_wav = tmp_dir.join("bpm_synced_master.wav");
        export_wav(&vocal, &vocal_path, WavBitDepth::Int24, sr).unwrap();
        export_wav(&backing, &backing_path, WavBitDepth::Int24, sr).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: vocal_path.to_string_lossy().to_string(),
            backing_path: backing_path.to_string_lossy().to_string(),
            output_path: out_wav.to_string_lossy().to_string(),
            vocal_gain_db: 0.0,
            backing_gain_db: 0.0,
            reverb_wet: 0.1,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            harmony_width: 0.65,
            breath_control: 0.0,
            comp_amount: 0.35,
            presence_db: 0.0,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: Some(sr),
            reference_match_path: None,
            reference_match_strength: 0.65,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: 40.0,
            stereo_doubler: 0.35,
            delay_throw: 0.5,
            delay_time_ms: 260.0,
            delay_feedback: 0.35,
            delay_sync_mode: DelaySyncMode::DottedEighth,
            mid_side_pocket: true,
            pocket_depth_db: 2.4,
            vocal_rider: 0.0,
            vocal_warmth: 0.0,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: 0.0,
            mix_profile: StudioMixProfile::Custom,
            lock_key_to_backing: true,
        })
        .unwrap();

        let srep = res.space_fx_report.expect("space_fx_report should be present");
        let bpm = srep.detected_bpm.expect("detected_bpm should be populated for 120 BPM backing");
        assert!((bpm - 120.0).abs() < 2.5, "expected ~120 BPM, got {bpm}");
        // Dotted 1/8 at 120 BPM = 45_000 / 120 = 375 ms
        assert!(
            (srep.delay_time_ms - 375.0).abs() < 12.0,
            "expected dotted 1/8 delay ~375 ms, got {:.1} ms",
            srep.delay_time_ms
        );
        assert_eq!(srep.delay_sync_mode, DelaySyncMode::DottedEighth);
        assert!(res.qc.compliant);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn auto_vocal_rider_levels_verse_chorus_balance_and_preserves_silence() {
        let sr = 48_000_usize;
        // 3.6 seconds:
        // [0.0..1.2s] quiet verse backing + steady vocal -> positive vocal-to-backing ratio
        // [1.2..2.0s] silent vocal gap (-66 dBFS) + loud backing -> must NOT boost noise floor
        // [2.0..3.6s] loud chorus backing + steady vocal -> buried vocal that rider boosts
        let total = sr * 36 / 10;
        let mut vocal_ch = vec![0.0_f32; total];
        let mut backing_ch = vec![0.0_f32; total];
        for i in 0..total {
            let t = i as f32 / sr as f32;
            let v_sig = (2.0 * std::f32::consts::PI * 330.0 * t).sin();
            let b_sig = (2.0 * std::f32::consts::PI * 110.0 * t).sin();
            if t < 1.2 {
                vocal_ch[i] = 0.22 * v_sig;
                backing_ch[i] = 0.09 * b_sig;
            } else if t < 2.0 {
                vocal_ch[i] = 0.0005 * v_sig;
                backing_ch[i] = 0.45 * b_sig;
            } else {
                vocal_ch[i] = 0.22 * v_sig;
                backing_ch[i] = 0.55 * b_sig;
            }
        }

        let mut vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![vocal_ch.clone(), vocal_ch],
        };
        let backing = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![backing_ch.clone(), backing_ch],
        };

        let rms_range = |buf: &AudioBuffer, a: usize, b: usize| -> f32 {
            let sum: f64 = buf.channels[0][a..b].iter().map(|&s| (s as f64) * (s as f64)).sum();
            ((sum / (b - a) as f64).sqrt()).max(1e-9) as f32
        };

        let verse_before = rms_range(&vocal, sr * 3 / 10, sr * 10 / 10);
        let gap_before = rms_range(&vocal, sr * 14 / 10, sr * 18 / 10);
        let chorus_before = rms_range(&vocal, sr * 24 / 10, sr * 34 / 10);

        let rep = apply_auto_vocal_rider_in_place(&mut vocal, &backing, 1.0);

        let verse_after = rms_range(&vocal, sr * 3 / 10, sr * 10 / 10);
        let gap_after = rms_range(&vocal, sr * 14 / 10, sr * 18 / 10);
        let chorus_after = rms_range(&vocal, sr * 24 / 10, sr * 34 / 10);

        assert!(rep.max_boost_db > 1.5, "chorus should be boosted, got {:?}", rep);
        assert!(rep.max_cut_db < -1.5, "sparse verse should be gently trimmed, got {:?}", rep);
        assert!(rep.max_boost_db <= 4.01 && rep.max_cut_db >= -4.01);
        assert!(chorus_after > chorus_before * 1.25, "chorus vocal should rise: {chorus_before} -> {chorus_after}");
        assert!(verse_after < verse_before * 0.85, "verse vocal should ease: {verse_before} -> {verse_after}");
        assert!(
            gap_after <= gap_before * 1.15,
            "silent gap must not be boosted: {gap_before} -> {gap_after}"
        );
        assert!(vocal.channels[0].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn auto_vocal_rider_bypass_is_bit_exact_and_nan_inf_safe() {
        let sr = 48_000_usize;
        let n = sr / 2;
        let orig: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![orig.clone(), orig.clone()],
        };
        let mut backing = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![orig.clone(), orig.clone()],
        };

        // 0.0 and NaN strength must be bit-exact bypass
        let rep0 = apply_auto_vocal_rider_in_place(&mut vocal, &backing, 0.0);
        assert_eq!(rep0.strength, 0.0);
        assert_eq!(vocal.channels[0], orig);
        let rep_nan = apply_auto_vocal_rider_in_place(&mut vocal, &backing, f32::NAN);
        assert_eq!(rep_nan.strength, 0.0);
        assert_eq!(vocal.channels[0], orig);

        // NaN/Inf samples in both vocal & backing must be sanitized cleanly
        vocal.channels[0][100] = f32::NAN;
        vocal.channels[1][200] = f32::INFINITY;
        backing.channels[0][150] = f32::NEG_INFINITY;
        let rep_active = apply_auto_vocal_rider_in_place(&mut vocal, &backing, 0.75);
        assert!(rep_active.target_offset_db.is_finite());
        assert!(rep_active.avg_abs_ride_db.is_finite());
        assert!(vocal.channels[0].iter().all(|s| s.is_finite()));
        assert!(vocal.channels[1].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn vocal_warmth_exciter_generates_2nd_3rd_harmonics_without_dc_or_loudness_jump() {
        let sr = 48_000_usize;
        let n = sr; // 1.0 second
        let f0 = 500.0_f64;
        let orig: Vec<f32> = (0..n)
            .map(|i| (0.35 * (2.0 * std::f64::consts::PI * f0 * i as f64 / sr as f64).sin()) as f32)
            .collect();
        let mut vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![orig.clone(), orig.clone()],
        };

        let rms_of = |s: &[f32]| -> f64 {
            let sum: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
            (sum / s.len() as f64).sqrt()
        };
        let dft_mag = |s: &[f32], freq_hz: f64| -> f64 {
            let start = sr / 4;
            let len = sr / 2; // exact integer cycles for 500/1000/1500 Hz
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (k, &v) in s[start..start + len].iter().enumerate() {
                let ph = 2.0 * std::f64::consts::PI * freq_hz * k as f64 / sr as f64;
                re += (v as f64) * ph.cos();
                im -= (v as f64) * ph.sin();
            }
            (re * re + im * im).sqrt() * 2.0 / len as f64
        };

        let rms_before = rms_of(&vocal.channels[0]);
        let rep = apply_vocal_warmth_exciter_in_place(&mut vocal, 0.8);
        let rms_after = rms_of(&vocal.channels[0]);

        let mag_f1 = dft_mag(&vocal.channels[0], 500.0);
        let mag_f2 = dft_mag(&vocal.channels[0], 1000.0);
        let mag_f3 = dft_mag(&vocal.channels[0], 1500.0);
        let h2_db = 20.0 * (mag_f2 / mag_f1.max(1e-9)).log10();
        let h3_db = 20.0 * (mag_f3 / mag_f1.max(1e-9)).log10();

        let tail = &vocal.channels[0][sr / 2..];
        let dc_offset = (tail.iter().map(|&v| v as f64).sum::<f64>() / tail.len() as f64).abs();
        let loudness_diff_db = (20.0 * (rms_after / rms_before.max(1e-9)).log10()).abs();

        assert!(h2_db > -45.0, "expected audible 2nd harmonic warmth, got {h2_db:.1} dB");
        assert!(h3_db > -45.0, "expected audible 3rd harmonic presence, got {h3_db:.1} dB");
        assert!(dc_offset < 1.0e-3, "DC blocker should remove rectification offset, got {dc_offset}");
        assert!(
            loudness_diff_db < 0.5,
            "auto-makeup should keep loudness neutral, diff={loudness_diff_db:.2} dB"
        );
        assert!(rep.harmonic_level_db > -40.0 && rep.harmonic_level_db < 0.0);
        assert!(vocal.channels[0].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn vocal_warmth_exciter_bypass_is_bit_exact_and_nan_inf_safe() {
        let sr = 48_000_usize;
        let n = sr / 4;
        let orig: Vec<f32> = (0..n)
            .map(|i| 0.28 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![orig.clone(), orig.clone()],
        };

        let rep0 = apply_vocal_warmth_exciter_in_place(&mut vocal, 0.0);
        assert_eq!(rep0.warmth, 0.0);
        assert_eq!(vocal.channels[0], orig);

        let rep_nan = apply_vocal_warmth_exciter_in_place(&mut vocal, f32::NAN);
        assert_eq!(rep_nan.warmth, 0.0);
        assert_eq!(vocal.channels[0], orig);

        vocal.channels[0][42] = f32::NAN;
        vocal.channels[1][84] = f32::NEG_INFINITY;
        let rep_active = apply_vocal_warmth_exciter_in_place(&mut vocal, 0.65);
        assert!(rep_active.harmonic_level_db.is_finite());
        assert!(rep_active.auto_makeup_db.is_finite());
        assert!(vocal.channels[0].iter().all(|s| s.is_finite()));
        assert!(vocal.channels[1].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn studio_mix_profile_parser_and_remix_end_to_end_apply_full_chain() {
        assert_eq!(StudioMixProfile::parse_str("pop").unwrap(), StudioMixProfile::PopRadio);
        assert_eq!(StudioMixProfile::parse_str("anime_jpop").unwrap(), StudioMixProfile::AnimeJpop);
        assert_eq!(StudioMixProfile::parse_str("ballad").unwrap(), StudioMixProfile::BalladIntimate);
        assert_eq!(StudioMixProfile::parse_str("rock").unwrap(), StudioMixProfile::RockArena);
        assert_eq!(StudioMixProfile::parse_str("clean").unwrap(), StudioMixProfile::CleanStudio);
        assert!(StudioMixProfile::Custom.spec().is_none());
        assert!(StudioMixProfile::parse_str("invalid_genre").is_err());

        let sr = 48_000_usize;
        let n = sr * 2;
        let vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![
                (0..n).map(|i| 0.28 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin()).collect(),
                (0..n).map(|i| 0.28 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin()).collect(),
            ],
        };
        let backing = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![
                (0..n).map(|i| 0.22 * (2.0 * std::f32::consts::PI * 110.0 * i as f32 / sr as f32).sin()).collect(),
                (0..n).map(|i| 0.22 * (2.0 * std::f32::consts::PI * 110.0 * i as f32 / sr as f32).sin()).collect(),
            ],
        };
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_mix_profile_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let v_path = tmp_dir.join("vocal.wav");
        let b_path = tmp_dir.join("backing.wav");
        let out_path = tmp_dir.join("pop_master.wav");
        export_wav(&vocal, &v_path, WavBitDepth::Int24, sr as u32).unwrap();
        export_wav(&backing, &b_path, WavBitDepth::Int24, sr as u32).unwrap();

        let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
            vocal_path: v_path.to_string_lossy().into_owned(),
            backing_path: b_path.to_string_lossy().into_owned(),
            output_path: out_path.to_string_lossy().into_owned(),
            vocal_gain_db: 0.0,
            backing_gain_db: 0.0,
            reverb_wet: 0.0,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            harmony_width: 0.65,
            breath_control: 0.0,
            comp_amount: 0.0,
            presence_db: 0.0,
            plosive_guard: 0.0,
            deesser_amount: 0.0,
            format: ExportBitDepth::Wav24,
            preset: LoudnessPreset::Spotify,
            target_lufs_override: None,
            true_peak_ceiling_override: None,
            target_sample_rate: None,
            reference_match_path: None,
            reference_match_strength: 0.65,
            timing_reference_vocal_path: None,
            timing_max_shift_ms: 40.0,
            stereo_doubler: 0.0,
            delay_throw: 0.0,
            delay_time_ms: 260.0,
            delay_feedback: 0.35,
            delay_sync_mode: DelaySyncMode::FreeMs,
            mid_side_pocket: false,
            pocket_depth_db: 0.0,
            vocal_rider: 0.0,
            vocal_warmth: 0.0,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            consonant_protection_spans: Vec::new(),
            vocal_formant_shift: 0.0,
            mix_profile: StudioMixProfile::PopRadio,
            lock_key_to_backing: true,
        })
        .unwrap();

        assert_eq!(res.mix_profile, StudioMixProfile::PopRadio);
        assert!(res.vocal_rider_report.is_some(), "PopRadio should activate vocal rider");
        assert!(res.vocal_warmth_report.is_some(), "PopRadio should activate analog warmth");
        assert!(res.intonation_report.is_some(), "PopRadio should activate studio vocal tuner");
        assert!(res.space_fx_report.is_some(), "PopRadio should activate doubler + delay");
        assert!(res.mid_side_pocket, "PopRadio should activate M/S pocket carving");
        assert!((res.pocket_depth_db - 3.0).abs() < 1e-4);
        assert!(res.qc.compliant);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn red_team_vocal_rider_and_warmth_boundary_safety() {
        // 1. Tiny buffer (< 32 frames) must not panic in hop clamping.
        let mut tiny_v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.25_f32; 12], vec![0.25_f32; 12]],
        };
        let tiny_b = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.20_f32; 12], vec![0.20_f32; 12]],
        };
        let tiny_rep = apply_auto_vocal_rider_in_place(&mut tiny_v, &tiny_b, 0.8);
        assert!(tiny_rep.strength > 0.0);
        assert!(tiny_v.channels.iter().flatten().all(|s| s.is_finite()));

        // 2. Unvoiced / silent vocal with NaN/Inf spikes must still be sanitized on early return.
        let mut nan_v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.0_f32; 2048]],
        };
        nan_v.channels[0][100] = f32::NAN;
        nan_v.channels[0][500] = f32::INFINITY;
        let quiet_b = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![0.0_f32; 2048]],
        };
        let _ = apply_auto_vocal_rider_in_place(&mut nan_v, &quiet_b, 0.7);
        assert!(nan_v.channels[0].iter().all(|s| s.is_finite()));

        // 3. Vocal longer than backing must sanitize tail and smoothly ramp to unity.
        let sr = 48_000usize;
        let mut long_v = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![
                (0..sr * 2)
                    .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
                    .collect(),
            ],
        };
        long_v.channels[0][sr + 1000] = f32::NEG_INFINITY;
        let short_b = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![
                (0..sr)
                    .map(|i| 0.20 * (2.0 * std::f32::consts::PI * 110.0 * i as f32 / sr as f32).sin())
                    .collect(),
            ],
        };
        let _ = apply_auto_vocal_rider_in_place(&mut long_v, &short_b, 0.8);
        assert!(long_v.channels[0].iter().all(|s| s.is_finite()));

        // 4. Warmth exciter post-makeup samples stay strictly within [-1.5, 1.5].
        let mut hot_v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![vec![1.45_f32; 4096]],
        };
        let wrep = apply_vocal_warmth_exciter_in_place(&mut hot_v, 1.0);
        assert!(wrep.warmth > 0.99);
        assert!(hot_v.channels[0].iter().all(|&s| s.is_finite() && (-1.5..=1.5).contains(&s)));
    }

    #[test]
    fn vocal_intonation_tuner_corrects_drift_preserves_vibrato_and_respects_deadzone() {
        let sr = 48_000usize;
        let n = sr * 3 / 2; // 1.5s
        // 1. +32 cents sharp A4 (448.2 Hz) with 5.5 Hz ±16 cents natural vibrato
        let mut phase = 0.0_f64;
        let mut sharp_vib = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let vib_cents = 16.0 * (2.0 * std::f64::consts::PI * 5.5 * t).sin();
            let freq = 440.0 * 2.0_f64.powf((32.0 + vib_cents) / 1200.0);
            phase += 2.0 * std::f64::consts::PI * freq / sr as f64;
            sharp_vib.push((0.35 * phase.sin()) as f32);
        }
        let mut vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![sharp_vib.clone(), sharp_vib],
        };
        let rep = apply_vocal_intonation_tuner_in_place(&mut vocal, 0.85);
        assert!(rep.voiced_frames >= 40, "expected voiced frames, got {}", rep.voiced_frames);
        assert!(rep.corrected_frames >= 30, "expected drift correction, got {}", rep.corrected_frames);
        assert!(
            rep.in_tune_after_pct > rep.in_tune_before_pct,
            "expected intonation improvement: before={:.1}% after={:.1}%",
            rep.in_tune_before_pct,
            rep.in_tune_after_pct
        );
        assert!(rep.mean_abs_correction_cents >= 15.0 && rep.mean_abs_correction_cents <= 45.0);
        assert!(vocal.channels.iter().flatten().all(|s| s.is_finite()));

        // Verify actual output pitch moved closer to 440 Hz A4
        let post_track = extract_f0_yin_fft(&vocal.channels[0], sr as u32, 960, 65.0, 1100.0);
        let mut post_f0s: Vec<f32> = post_track
            .f0_hz
            .iter()
            .zip(post_track.confidence.iter())
            .filter(|(&f, &c)| f.is_finite() && f > 200.0 && c >= 0.4)
            .map(|(&f, _)| f)
            .collect();
        assert!(!post_f0s.is_empty());
        post_f0s.sort_by(|a, b| a.total_cmp(b));
        let med_f0 = post_f0s[post_f0s.len() / 2];
        let post_cents_from_a4 = 1200.0 * (med_f0 / 440.0).log2();
        assert!(
            post_cents_from_a4.abs() < 15.0,
            "expected median tuned pitch within ±15 cents of A4, got {post_cents_from_a4:.1} cents ({med_f0:.1} Hz)"
        );

        // 2. Already in-tune 440 Hz sine stays inside ±8 cent deadzone with zero correction
        let pure_a4: Vec<f32> = (0..sr)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut clean_vocal = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![pure_a4.clone()],
        };
        let clean_rep = apply_vocal_intonation_tuner_in_place(&mut clean_vocal, 0.9);
        assert_eq!(clean_rep.corrected_frames, 0, "in-tune note should not be altered");
        assert_eq!(clean_vocal.channels[0], pure_a4);
    }

    #[test]
    fn vocal_intonation_tuner_bypass_is_bit_exact_and_nan_inf_safe() {
        let orig: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.017).sin() * 0.3).collect();
        let mut v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![orig.clone()],
        };
        let rep0 = apply_vocal_intonation_tuner_in_place(&mut v, 0.0);
        assert_eq!(rep0.strength, 0.0);
        assert_eq!(v.channels[0], orig);

        let rep_nan = apply_vocal_intonation_tuner_in_place(&mut v, f32::NAN);
        assert_eq!(rep_nan.strength, 0.0);
        assert_eq!(v.channels[0], orig);

        // Non-finite samples sanitized when active
        v.channels[0][50] = f32::NAN;
        v.channels[0][100] = f32::INFINITY;
        let _ = apply_vocal_intonation_tuner_in_place(&mut v, 0.7);
        assert!(v.channels[0].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn vocal_formant_auto_recommender_and_cepstral_warper_preserve_f0_and_reshape_envelope() {
        // 1. Auto-recommender deadzone & cross-gender compensation direction
        assert_eq!(recommend_formant_shift_semitones(0.0), 0.0);
        assert_eq!(recommend_formant_shift_semitones(4.0), 0.0);
        assert_eq!(recommend_formant_shift_semitones(-4.5), 0.0);
        assert_eq!(recommend_formant_shift_semitones(f32::NAN), 0.0);
        let up_comp = recommend_formant_shift_semitones(12.0);
        let down_comp = recommend_formant_shift_semitones(-12.0);
        assert!((-2.5..-1.5).contains(&up_comp), "expected negative chipmunk guard, got {up_comp}");
        assert!(down_comp > 1.5 && down_comp <= 2.5, "expected positive muffled guard, got {down_comp}");
        assert!((up_comp + down_comp).abs() < 1e-5);

        // 2. Synthetic vowel harmonic stack (F0 = 220 Hz, formant resonance centered at 900 Hz)
        let sr = 48_000usize;
        let n = sr; // 1.0 s
        let mut vowel = vec![0.0_f32; n];
        for h in 1..=16 {
            let f = 220.0 * h as f32;
            let env = (-0.5 * ((f - 900.0) / 320.0).powi(2)).exp() + 0.08;
            for (i, sample) in vowel.iter_mut().enumerate() {
                *sample += 0.06 * env * (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin();
            }
        }
        let rms_before: f32 = (vowel.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / n as f64).sqrt() as f32;
        let mut buf = AudioBuffer {
            sample_rate: sr as u32,
            channels: vec![vowel.clone(), vowel],
        };
        let rep = apply_vocal_formant_shift_in_place(&mut buf, 2.5, true, -12.0);
        assert!((rep.formant_shift_semitones - 2.5).abs() < 1e-4);
        assert!(rep.auto_recommended);
        assert!(rep.warped_frames > 50);
        assert!(rep.avg_envelope_delta_db > 0.3, "expected measurable envelope reshape, got {}", rep.avg_envelope_delta_db);
        assert!(buf.channels.iter().flatten().all(|&s| s.is_finite() && (-1.5..=1.5).contains(&s)));

        // Verify F0 pitch stays locked at 220 Hz (zero-phase formant warp does NOT shift pitch)
        let track = extract_f0_yin_fft(&buf.channels[0], sr as u32, 960, 65.0, 1100.0);
        let mut f0s: Vec<f32> = track
            .f0_hz
            .iter()
            .zip(track.confidence.iter())
            .filter(|(&f, &c)| f.is_finite() && f > 120.0 && c >= 0.4)
            .map(|(&f, _)| f)
            .collect();
        assert!(!f0s.is_empty());
        f0s.sort_by(|a, b| a.total_cmp(b));
        let med_f0 = f0s[f0s.len() / 2];
        assert!((med_f0 - 220.0).abs() < 4.0, "F0 must stay at 220 Hz, got {med_f0:.2}");

        // Verify RMS stays near original via auto-makeup
        let rms_after: f32 = (buf.channels[0].iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / n as f64).sqrt() as f32;
        let db_diff = 20.0 * (rms_after / rms_before.max(1e-6)).log10();
        assert!(db_diff.abs() < 1.5, "expected RMS-neutral formant shift, got {db_diff:+.2} dB");
    }

    #[test]
    fn vocal_formant_shift_bypass_is_bit_exact_and_nan_inf_safe() {
        let orig: Vec<f32> = (0..4096).map(|i| ((i as f32) * 0.023).sin() * 0.3).collect();
        let mut v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![orig.clone()],
        };
        let r0 = apply_vocal_formant_shift_in_place(&mut v, 0.0, false, 0.0);
        assert_eq!(r0.warped_frames, 0);
        assert_eq!(v.channels[0], orig);

        let r_nan = apply_vocal_formant_shift_in_place(&mut v, f32::NAN, false, f32::INFINITY);
        assert_eq!(r_nan.warped_frames, 0);
        assert_eq!(v.channels[0], orig);

        v.channels[0][100] = f32::NAN;
        v.channels[0][200] = f32::NEG_INFINITY;
        let _ = apply_vocal_formant_shift_in_place(&mut v, -1.8, false, 0.0);
        assert!(v.channels[0].iter().all(|&s| s.is_finite() && (-1.5..=1.5).contains(&s)));
    }

    #[test]
    fn vocal_intonation_tuner_consonant_mask_protects_masked_region_from_retune() {
        let sr = 48_000u32;
        let frames = sr as usize; // 1.0 s slightly flat A4 (432 Hz, ~-31 cents)
        let samples: Vec<f32> = (0..frames)
            .map(|i| (2.0 * std::f32::consts::PI * 432.0 * i as f32 / sr as f32).sin() * 0.35)
            .collect();
        let mut unmasked = AudioBuffer {
            sample_rate: sr,
            channels: vec![samples.clone()],
        };
        let mut fully_masked = AudioBuffer {
            sample_rate: sr,
            channels: vec![samples.clone()],
        };
        let r_open = apply_vocal_intonation_tuner_with_mask_in_place(&mut unmasked, 0.85, None);
        let r_mask = apply_vocal_intonation_tuner_with_mask_in_place(
            &mut fully_masked,
            0.85,
            Some(&[(0.0, 1.5)]),
        );
        assert!(r_open.corrected_frames > 0, "unmasked drift should be corrected");
        assert_eq!(
            r_mask.corrected_frames, 0,
            "fully consonant-masked region must skip pitch correction"
        );
        assert_eq!(fully_masked.channels[0], samples);
    }

    #[test]
    fn red_team_intonation_tuner_mask_handles_inverted_nan_spans_and_sanitizes_nan_audio() {
        let sr = 48_000u32;
        let frames = sr as usize;
        let mut samples: Vec<f32> = (0..frames)
            .map(|i| (2.0 * std::f32::consts::PI * 432.0 * i as f32 / sr as f32).sin() * 0.35)
            .collect();
        samples[123] = f32::NAN;
        let mut buf = AudioBuffer {
            sample_rate: sr,
            channels: vec![samples],
        };
        // Inverted span (1.5, 0.0) + NaN span must still normalize cleanly and mask the region.
        let rep = apply_vocal_intonation_tuner_with_mask_in_place(
            &mut buf,
            0.9,
            Some(&[(f64::NAN, 0.5), (1.5, 0.0)]),
        );
        assert_eq!(rep.corrected_frames, 0);
        assert!(buf.channels[0].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn vocal_deharsh_tames_narrowband_metallic_resonance_while_preserving_broadband_body() {
        let sr = 48_000u32;
        let frames = sr as usize; // 1.0 s
        let mut dry = Vec::with_capacity(frames);
        // Synthetic vocal: broadband warm body (220/440/660/880 Hz + light pink-ish harmonics)
        // plus a piercing narrowband 3800 Hz metallic vocoder resonance.
        let mut lcg = 0x1234_5678_u64;
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((lcg >> 33) as f32 / (u32::MAX as f32)) - 0.5) * 0.06;
            let body = 0.24 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.14 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.08 * (2.0 * std::f32::consts::PI * 660.0 * t).sin();
            let harsh_ring = 0.26 * (2.0 * std::f32::consts::PI * 3800.0 * t).sin();
            dry.push(body + harsh_ring + noise);
        }

        let measure_tone_rms = |sig: &[f32], freq_hz: f32| -> f32 {
            let start = frames / 4;
            let end = (frames * 3) / 4;
            let n = (end - start) as f32;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (idx, &s) in sig[start..end].iter().enumerate() {
                let phase = 2.0 * std::f64::consts::PI * freq_hz as f64 * (start + idx) as f64
                    / sr as f64;
                re += s as f64 * phase.cos();
                im += s as f64 * phase.sin();
            }
            ((re * re + im * im).sqrt() / n as f64) as f32
        };

        let before_220 = measure_tone_rms(&dry, 220.0);
        let before_3800 = measure_tone_rms(&dry, 3800.0);

        let mut buf = AudioBuffer {
            sample_rate: sr,
            channels: vec![dry],
        };
        let rep = apply_vocal_deharsh_in_place(&mut buf, 0.85);
        assert!(rep.applied);
        assert!(rep.tamed_frames > 10, "expected tamed frames, got {}", rep.tamed_frames);
        assert!(
            rep.max_reduction_db <= -2.5,
            "expected >= 2.5 dB cut on 3.8 kHz resonance, got {} dB",
            rep.max_reduction_db
        );
        assert!(
            (3_400.0..=4_200.0).contains(&rep.peak_resonance_hz),
            "expected peak_resonance_hz near 3800 Hz, got {} Hz",
            rep.peak_resonance_hz
        );

        let after_220 = measure_tone_rms(&buf.channels[0], 220.0);
        let after_3800 = measure_tone_rms(&buf.channels[0], 3800.0);
        // 3800 Hz metallic peak must drop noticeably relative to 220 Hz vocal body.
        let ratio_before = before_3800 / before_220.max(1e-6);
        let ratio_after = after_3800 / after_220.max(1e-6);
        assert!(
            ratio_after < ratio_before * 0.65,
            "expected 3.8kHz/220Hz ratio to drop sharply: before={ratio_before:.3}, after={ratio_after:.3}"
        );
    }

    #[test]
    fn vocal_deharsh_bypass_is_bit_exact_and_nan_inf_safe() {
        let orig = vec![0.1, -0.2, 0.35, -0.15, 0.05, 0.25];
        let mut v = AudioBuffer {
            sample_rate: 48_000,
            channels: vec![orig.clone()],
        };
        let r0 = apply_vocal_deharsh_in_place(&mut v, 0.0);
        assert!(!r0.applied);
        assert_eq!(v.channels[0], orig);

        let r_nan = apply_vocal_deharsh_in_place(&mut v, f32::NAN);
        assert!(!r_nan.applied);
        assert_eq!(v.channels[0], orig);

        v.channels[0][1] = f32::NAN;
        v.channels[0][3] = f32::INFINITY;
        let r_active = apply_vocal_deharsh_in_place(&mut v, 0.6);
        assert!(r_active.applied);
        assert!(v.channels[0].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn intonation_tuner_and_harmony_lock_to_backing_scale_and_a442_concert_pitch() {
        let sr = 48_000u32;
        let frames = sr as usize * 2;
        // Vocal sung slightly flat at 434.0 Hz (~-23.8 cents below 440 Hz, ~-33.6 cents below 442.5 Hz).
        let mut samples = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            samples.push(0.45 * (2.0 * std::f32::consts::PI * 434.0 * t).sin());
        }
        let mut vocal = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        let backing_scale = DetectedScale {
            tonic: 2, // D
            mode: crate::phrase::MusicalMode::Major,
            confidence: 0.92,
            label: "D Major".to_string(),
        };
        let rep = apply_vocal_intonation_tuner_with_guide_in_place(
            &mut vocal,
            1.0,
            None,
            Some(&backing_scale),
            9.8, // A4 = 442.5 Hz
        );
        assert!(rep.locked_to_backing);
        assert_eq!(rep.detected_scale, "D Major");
        assert!((rep.reference_a4_hz - 442.5).abs() < 0.2, "got {:?}", rep);
        assert!(rep.corrected_frames > 20, "got {:?}", rep);

        // Verify harmony generator also locks strictly to the backing scale override.
        let (_hbuf, hrep) = generate_studio_harmony_stem_with_scale(
            &vocal,
            StudioHarmonyMode::DiatonicThirdAbove,
            -9.0,
            0.65,
            Some(&backing_scale),
        )
        .unwrap();
        assert!(hrep.locked_to_backing);
        assert_eq!(hrep.detected_scale, "D Major");
    }
}
