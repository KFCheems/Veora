//! Surgical vocal crack inspection and localized window re-render / DSP patch orchestration.
//!
//! Enables users to inspect any converted vocal stem for localized cracks (octave jumps,
//! hard clipping, sibilance spikes, voicing dropouts) and surgically patch only the affected
//! `[start_sec, end_sec]` window — either via pure DSP repair or via localized `±1.5 s`
//! neural HNM re-synthesis spliced back with a seamless Hann crossfade.

use serde::{Deserialize, Serialize};
use veora_dsp::{
    apply_local_dsp_patch_in_place, extract_f0_yin_fft, inspect_vocal_quality,
    splice_patched_window_in_place, AudioBuffer, ExpressionParams, SurgicalPatchParams,
    VocalQualityReport, F0_HOP_SAMPLES,
};
use veora_nn::{synthesize_hnm_phrase, HnmSynthParams, VoiceDnaCapsule};

use crate::CoreError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalPatchRequest {
    pub start_sec: f32,
    pub end_sec: f32,
    pub crossfade_ms: f32,
    pub pitch_shift_semitones: f32,
    pub deess_amount: f32,
    pub declip_strength: f32,
    pub gain_db: f32,
    /// When `true` and a `.vvoice` capsule is supplied, re-synthesize a `±1.5 s` context
    /// window around `[start_sec, end_sec]` before applying fine DSP cleanup.
    pub resynth_with_voice: bool,
    pub protect: f32,
    pub formant_shift: f32,
}

impl Default for SurgicalPatchRequest {
    fn default() -> Self {
        Self {
            start_sec: 0.0,
            end_sec: 0.0,
            crossfade_ms: 80.0,
            pitch_shift_semitones: 0.0,
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
            resynth_with_voice: false,
            protect: 0.42,
            formant_shift: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalPatchResult {
    pub patched_start_sec: f32,
    pub patched_end_sec: f32,
    pub used_voice_resynth: bool,
    pub before: VocalQualityReport,
    pub after: VocalQualityReport,
    pub warnings: Vec<String>,
}

/// Inspect a vocal buffer and apply a surgical localized patch, returning both the
/// seamlessly patched buffer and before/after quality telemetry.
pub fn surgical_patch_vocal_buffer(
    vocal: &AudioBuffer,
    req: &SurgicalPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
) -> Result<(AudioBuffer, SurgicalPatchResult), CoreError> {
    let before = inspect_vocal_quality(vocal);
    let total = vocal.num_frames();
    let sr = vocal.sample_rate.max(1);
    let duration = total as f32 / sr as f32;
    let start_sec = req.start_sec.clamp(0.0, duration);
    let end_sec = req.end_sec.clamp(start_sec, duration);

    let mut working = vocal.clone();
    let mut used_voice_resynth = false;
    let mut warnings = Vec::new();
    let mut remaining_pitch = req.pitch_shift_semitones;

    if req.resynth_with_voice {
        if let Some(cap) = capsule {
            let ctx_pad = 1.5_f32;
            let ctx_start_sec = (start_sec - ctx_pad).max(0.0);
            let ctx_end_sec = (end_sec + ctx_pad).min(duration);
            let ctx_start = (ctx_start_sec * sr as f32).floor() as usize;
            let ctx_end = ((ctx_end_sec * sr as f32).ceil() as usize).min(total);

            if ctx_end > ctx_start + 256 {
                let slice_channels: Vec<Vec<f32>> = working
                    .channels
                    .iter()
                    .map(|ch| ch[ctx_start..ctx_end].to_vec())
                    .collect();
                let ctx_buf = AudioBuffer::from_planar(sr, slice_channels)?;
                let mono = ctx_buf.to_mono_vec();
                let hop = ((sr as usize * F0_HOP_SAMPLES) / 48_000).max(120);
                let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
                let pitch_scale = 2.0_f32.powf(req.pitch_shift_semitones.clamp(-12.0, 12.0) / 12.0);
                let target_f0: Vec<f32> = track
                    .f0_hz
                    .iter()
                    .map(|&f| if f > 40.0 { f * pitch_scale } else { 0.0 })
                    .collect();

                let hnm_params = HnmSynthParams {
                    protect: req.protect.clamp(0.0, 0.5),
                    formant_shift: req.formant_shift.clamp(0.75, 1.35),
                    vibrato_depth: 0.12,
                    expression: ExpressionParams::default(),
                    f0_hop_samples: hop,
                };

                let resynthed = synthesize_hnm_phrase(
                    &ctx_buf,
                    &[(cap, 1.0)],
                    &track.f0_hz,
                    &target_f0,
                    None,
                    None,
                    &hnm_params,
                )?;

                // Splice ONLY the requested [start_sec - xf, end_sec + xf] sub-window out of the
                // context-padded re-synthesis so surrounding audio remains bit-exact.
                let xf_frames =
                    ((req.crossfade_ms.clamp(10.0, 300.0) * 0.001) * sr as f32).round() as usize;
                let patch_start = ((start_sec * sr as f32).floor() as usize)
                    .saturating_sub(xf_frames)
                    .max(ctx_start);
                let patch_end = (((end_sec * sr as f32).ceil() as usize) + xf_frames).min(ctx_end);
                let rel_start = patch_start - ctx_start;
                let rel_end = patch_end - ctx_start;
                let sub_channels: Vec<Vec<f32>> = resynthed
                    .channels
                    .iter()
                    .map(|ch| ch[rel_start..rel_end].to_vec())
                    .collect();
                let sub_buf = AudioBuffer::from_planar(sr, sub_channels)?;

                splice_patched_window_in_place(&mut working, &sub_buf, patch_start, xf_frames)?;
                used_voice_resynth = true;
                remaining_pitch = 0.0;
                warnings.push(
                    "Local window re-synthesized with pure-Rust HNM VoiceDnaNet preview engine (not RVC v2 studio vocoder)."
                        .to_string(),
                );
            }
        } else {
            warnings.push(
                "resynth_with_voice requested without a .vvoice capsule; applied pure DSP local patch only."
                    .to_string(),
            );
        }
    }

    let dsp_params = SurgicalPatchParams {
        start_sec,
        end_sec,
        crossfade_ms: req.crossfade_ms,
        pitch_shift_semitones: remaining_pitch,
        deess_amount: req.deess_amount,
        declip_strength: req.declip_strength,
        gain_db: req.gain_db,
    };
    apply_local_dsp_patch_in_place(&mut working, &dsp_params)?;

    let after = inspect_vocal_quality(&working);
    Ok((
        working,
        SurgicalPatchResult {
            patched_start_sec: start_sec,
            patched_end_sec: end_sec,
            used_voice_resynth,
            before,
            after,
            warnings,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn surgical_patch_improves_clipped_vocal_health_score() {
        let sr = 48_000u32;
        let n = (2.0 * sr as f32) as usize;
        let mut samples: Vec<f32> = (0..n)
            .map(|i| 0.32 * (2.0 * PI * 293.66 * i as f32 / sr as f32).sin())
            .collect();
        for x in &mut samples[40_000..47_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();

        let (patched, result) = surgical_patch_vocal_buffer(
            &buf,
            &SurgicalPatchRequest {
                start_sec: 0.80,
                end_sec: 1.00,
                crossfade_ms: 50.0,
                declip_strength: 1.0,
                gain_db: -4.0,
                ..Default::default()
            },
            None,
        )
        .unwrap();

        assert!(result.before.defect_counts.hard_clips >= 1);
        assert_eq!(result.after.defect_counts.hard_clips, 0);
        assert!(result.after.health_score > result.before.health_score);
        assert_eq!(patched.num_frames(), buf.num_frames());
    }
}
