use serde::{Deserialize, Serialize};

use crate::dynamics::{
    DeEsserParams, PocketDuckerParams, SidechainPocketDucker, SplitBandDeEsser, VocalCompressor,
    VocalCompressorParams,
};
use crate::eq::{default_vocal_eq_bands, EqBandParams, ParametricEq4Band};
use crate::fft_meter::{SpectrumAnalyzer, StereoCorrelationMeter, SPECTRUM_BANDS};
use crate::limiter::TruePeakLimiter;
use crate::loudness::{measure_loudness, RealtimeLoudnessTracker};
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
        trim_db = (trim_db + (params.master_target_lufs - lufs2)).clamp(-24.0, 14.0);
        pass2_params.master_trim_db = trim_db;
        final_buf = run_pass(&pass2_params, true);
    }
    Ok((final_buf, trim_db))
}
