//! Surgical vocal crack inspection and localized window re-render / DSP patch orchestration.
//!
//! Enables users to inspect any converted vocal stem for localized cracks (octave jumps,
//! hard clipping, sibilance spikes, voicing dropouts) and surgically patch only the affected
//! `[start_sec, end_sec]` window — either via pure DSP repair or via localized `±1.5 s`
//! neural HNM re-synthesis spliced back with a seamless Hann crossfade.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;
use veora_dsp::{
    align_sub_sample_gcc_phat, apply_fractional_shift, apply_local_dsp_patch_in_place,
    decode_audio_file, export_wav, extract_f0_yin_fft, inspect_vocal_quality,
    match_patch_loudness_and_true_peak, resample_buffer, splice_patched_window_in_place,
    AudioBuffer, DefectKind, ExpressionParams, SurgicalPatchParams, VocalQualityReport,
    WavBitDepth, F0_HOP_SAMPLES,
};
use veora_nn::{synthesize_hnm_phrase, HnmSynthParams, VoiceDnaCapsule};

use crate::local_onnx::{
    convert_vocal_rvc_local_onnx, extract_f0_rmvpe_local_onnx, probe_local_onnx, LocalOnnxConfig,
    LocalOnnxRvcRequest,
};
use crate::neural_bridge::{
    probe_neural_node, request_neural_convert, FallbackPolicy, NeuralConvertRequest,
    NeuralEngineKind, NeuralNodeConfig,
};
use crate::CoreError;

struct PatchTempDirGuard(PathBuf);

impl Drop for PatchTempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalPatchRequest {
    pub start_sec: f32,
    pub end_sec: f32,
    pub crossfade_ms: f32,
    pub pitch_shift_semitones: f32,
    pub deess_amount: f32,
    pub declip_strength: f32,
    pub gain_db: f32,
    /// When `true`, re-synthesize a `±1.5 s` context window around `[start_sec, end_sec]`
    /// via the studio neural node (`RVC v2 48k` / `Seed-VC`) when available, or fall back
    /// transparently to the local `.vvoice` HNM preview capsule before fine DSP cleanup.
    pub resynth_with_voice: bool,
    pub protect: f32,
    pub formant_shift: f32,
    /// Optional studio RVC v2 `.pth` model path for localized neural re-synthesis.
    #[serde(default)]
    pub neural_model_path: Option<String>,
    /// Optional studio RVC v2 `.index` FAISS retrieval path.
    #[serde(default)]
    pub neural_index_path: Option<String>,
    /// Optional clean 15-30s reference clip for localized Seed-VC zero-shot re-synthesis.
    #[serde(default)]
    pub neural_reference_clip_path: Option<String>,
    /// Optional per-segment Pitch-Brush semitone offsets evenly mapped across `[start_sec, end_sec]`
    /// (`-12.0..=12.0` st per control point). Drives per-frame F0 sculpting in local ONNX RVC v2
    /// and `.vvoice` HNM resynthesis, or averages into scalar transpose for remote `/v1/convert`.
    #[serde(default)]
    pub pitch_brush_semitones: Vec<f32>,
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
            neural_model_path: None,
            neural_index_path: None,
            neural_reference_clip_path: None,
            pitch_brush_semitones: Vec::new(),
        }
    }
}

/// Compute the effective scalar semitone shift combining `base_shift_semitones` with the mean
/// finite value of `pitch_brush_semitones` (clamped to `[-24.0, 24.0]`).
pub fn effective_pitch_shift_semitones(
    base_shift_semitones: f32,
    brush_semitones: &[f32],
) -> f32 {
    let base = if base_shift_semitones.is_finite() {
        base_shift_semitones
    } else {
        0.0
    };
    let mut sum = 0.0_f32;
    let mut count = 0usize;
    for &v in brush_semitones {
        if v.is_finite() {
            sum += v.clamp(-12.0, 12.0);
            count += 1;
        }
    }
    let brush_mean = if count > 0 { sum / count as f32 } else { 0.0 };
    (base + brush_mean).clamp(-24.0, 24.0)
}

fn has_non_uniform_pitch_brush(brush_semitones: &[f32]) -> bool {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in brush_semitones {
        if v.is_finite() {
            let c = v.clamp(-12.0, 12.0);
            if c < mn {
                mn = c;
            }
            if c > mx {
                mx = c;
            }
        }
    }
    mn.is_finite() && mx.is_finite() && (mx - mn) > 0.25
}

/// Sculpt an F0 track (Hz) using a uniform `base_shift_semitones` plus a per-segment
/// `pitch_brush_semitones` curve evenly mapped over `[patch_start_sec, patch_end_sec]`.
///
/// Unvoiced frames (`f0 <= 40 Hz` or non-finite) remain strictly `0.0`. Outside the patch window,
/// brush offsets smoothly cosine-taper over 30 ms to avoid F0 discontinuities at splice seams.
pub fn apply_pitch_brush_to_f0_track(
    f0_hz: &[f32],
    frame_hop_sec: f32,
    ctx_start_sec: f32,
    patch_start_sec: f32,
    patch_end_sec: f32,
    base_shift_semitones: f32,
    brush_semitones: &[f32],
) -> Vec<f32> {
    let base = if base_shift_semitones.is_finite() {
        base_shift_semitones
    } else {
        0.0
    };
    let hop = if frame_hop_sec.is_finite() && frame_hop_sec > 0.0 {
        frame_hop_sec
    } else {
        0.01
    };
    let clean_brush: Vec<f32> = brush_semitones
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(-12.0, 12.0) } else { 0.0 })
        .collect();
    let span = (patch_end_sec - patch_start_sec).max(1e-4);
    let taper_sec = 0.03_f32;

    f0_hz
        .iter()
        .enumerate()
        .map(|(i, &hz)| {
            if !hz.is_finite() || hz <= 40.0 {
                return 0.0;
            }
            let t = ctx_start_sec + i as f32 * hop;
            let brush_delta = if clean_brush.is_empty() {
                0.0
            } else if t >= patch_start_sec && t <= patch_end_sec {
                if clean_brush.len() == 1 {
                    clean_brush[0]
                } else {
                    let u = ((t - patch_start_sec) / span).clamp(0.0, 1.0);
                    let pos = u * (clean_brush.len() - 1) as f32;
                    let idx0 = (pos.floor() as usize).min(clean_brush.len() - 1);
                    let idx1 = (idx0 + 1).min(clean_brush.len() - 1);
                    let frac = pos - idx0 as f32;
                    clean_brush[idx0] * (1.0 - frac) + clean_brush[idx1] * frac
                }
            } else if t < patch_start_sec && (patch_start_sec - t) < taper_sec {
                let linear = 1.0 - (patch_start_sec - t) / taper_sec;
                let w = 0.5 - 0.5 * (std::f32::consts::PI * linear).cos();
                clean_brush[0] * w
            } else if t > patch_end_sec && (t - patch_end_sec) < taper_sec {
                let linear = 1.0 - (t - patch_end_sec) / taper_sec;
                let w = 0.5 - 0.5 * (std::f32::consts::PI * linear).cos();
                *clean_brush.last().unwrap_or(&0.0) * w
            } else {
                0.0
            };

            let total_st = (base + brush_delta).clamp(-24.0, 24.0);
            (hz * 2.0_f32.powf(total_st / 12.0)).clamp(50.0, 1400.0)
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalPatchResult {
    pub patched_start_sec: f32,
    pub patched_end_sec: f32,
    pub used_voice_resynth: bool,
    #[serde(default)]
    pub backend_used: String,
    pub before: VocalQualityReport,
    pub after: VocalQualityReport,
    pub warnings: Vec<String>,
}

/// Inspect a vocal buffer and apply a surgical localized patch (local DSP / `.vvoice` preview).
pub fn surgical_patch_vocal_buffer(
    vocal: &AudioBuffer,
    req: &SurgicalPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
) -> Result<(AudioBuffer, SurgicalPatchResult), CoreError> {
    surgical_patch_vocal_buffer_with_node(vocal, req, capsule, None)
}

/// Inspect a vocal buffer and apply a surgical localized patch, optionally dispatching the `±1.5 s`
/// crack context window to the configured studio neural node (`RVC v2 48k` / `Seed-VC`) with
/// GCC-PHAT sub-sample alignment and seamless Hann crossfade splicing (bit-exact outside window).
fn apply_surgical_patch_in_place(
    working: &mut AudioBuffer,
    req: &SurgicalPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
    data_dir: Option<&Path>,
) -> Result<(f32, f32, bool, String, Vec<String>), CoreError> {
    let total = working.num_frames();
    let sr = working.sample_rate.max(1);
    let duration = total as f32 / sr as f32;
    let safe_start = if req.start_sec.is_finite() { req.start_sec } else { 0.0 };
    let safe_end = if req.end_sec.is_finite() { req.end_sec } else { safe_start };
    let start_sec = safe_start.clamp(0.0, duration);
    let end_sec = safe_end.clamp(start_sec, duration);
    let safe_crossfade_ms = if req.crossfade_ms.is_finite() { req.crossfade_ms } else { 40.0 };
    let safe_pitch = if req.pitch_shift_semitones.is_finite() { req.pitch_shift_semitones } else { 0.0 };
    let safe_protect = if req.protect.is_finite() { req.protect } else { 0.35 };
    let safe_formant = if req.formant_shift.is_finite() { req.formant_shift } else { 1.0 };

    let mut used_voice_resynth = false;
    let mut backend_used = "pure-dsp".to_string();
    let mut warnings = Vec::new();
    let effective_pitch = effective_pitch_shift_semitones(safe_pitch, &req.pitch_brush_semitones);
    let mut remaining_pitch = effective_pitch;

    if req.resynth_with_voice {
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
            let xf_frames =
                ((safe_crossfade_ms.clamp(10.0, 300.0) * 0.001) * sr as f32).round() as usize;
            let patch_start = ((start_sec * sr as f32).floor() as usize)
                .saturating_sub(xf_frames)
                .max(ctx_start);
            let patch_end = (((end_sec * sr as f32).ceil() as usize) + xf_frames).min(ctx_end);
            let rel_start = patch_start - ctx_start;
            let rel_end = patch_end - ctx_start;

            let mut resynthed_ctx: Option<AudioBuffer> = None;

            if let Some(dir) = data_dir {
                let node_cfg = NeuralNodeConfig::load(dir).unwrap_or_default();
                let mut onnx_cfg = LocalOnnxConfig::load(dir).unwrap_or_default();
                let explicit_onnx_model = req
                    .neural_model_path
                    .as_deref()
                    .filter(|p| p.to_ascii_lowercase().ends_with(".onnx") && Path::new(p).is_file());
                if let Some(p) = explicit_onnx_model {
                    onnx_cfg.rvc_model_path = Some(p.to_string());
                }
                let onnx_status = probe_local_onnx(&onnx_cfg);
                let prefer_local_onnx = onnx_status.can_run_rvc()
                    && (explicit_onnx_model.is_some()
                        || has_non_uniform_pitch_brush(&req.pitch_brush_semitones));

                let try_local_onnx_patch =
                    |backend_used: &mut String,
                     patch_warnings: &mut Vec<String>|
                     -> Result<Option<AudioBuffer>, CoreError> {
                    if !onnx_status.can_run_rvc() {
                        return Ok(None);
                    }
                    let hop_10ms = ((sr as usize) / 100).max(80);
                    let mono = ctx_buf.to_mono_vec();
                    let base_f0 = if onnx_status.can_run_rmvpe() {
                        match extract_f0_rmvpe_local_onnx(&mono, sr, hop_10ms, &onnx_cfg) {
                            Ok(res) => res.f0_hz,
                            Err(e) => {
                                if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                                    return Err(CoreError::Other(format!(
                                        "StrictStudio blocked silent YIN-FFT fallback after local RMVPE ONNX failure: {e}"
                                    )));
                                }
                                patch_warnings.push(format!(
                                    "Local RMVPE ONNX F0 extraction failed ({e}); degraded to pure-Rust DSP YIN-FFT F0 for surgical pitch brush."
                                ));
                                extract_f0_yin_fft(&mono, sr, hop_10ms, 65.0, 1100.0).f0_hz
                            }
                        }
                    } else {
                        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                            return Err(CoreError::Other(
                                "StrictStudio requires local RMVPE ONNX for local ONNX surgical patch; refusing silent DSP YIN-FFT F0 fallback."
                                    .to_string(),
                            ));
                        }
                        patch_warnings.push(
                            "Local RMVPE ONNX not configured; degraded to pure-Rust DSP YIN-FFT F0 for surgical pitch brush."
                                .to_string(),
                        );
                        extract_f0_yin_fft(&mono, sr, hop_10ms, 65.0, 1100.0).f0_hz
                    };
                    let sculpted_f0 = apply_pitch_brush_to_f0_track(
                        &base_f0,
                        hop_10ms as f32 / sr as f32,
                        ctx_start_sec,
                        start_sec,
                        end_sec,
                        safe_pitch,
                        &req.pitch_brush_semitones,
                    );
                    let mut conv = convert_vocal_rvc_local_onnx(
                        &ctx_buf,
                        &LocalOnnxRvcRequest {
                            rvc_model_path: None,
                            semitone_shift: 0.0,
                            speaker_id: None,
                            f0_override_10ms: Some(&sculpted_f0),
                        },
                        &onnx_cfg,
                    )?;
                    if working.num_channels() == 2 && conv.audio.num_channels() == 1 {
                        conv.audio = conv.audio.to_stereo();
                    } else if working.num_channels() == 1 && conv.audio.num_channels() > 1 {
                        let mono_out = conv.audio.to_mono_vec();
                        conv.audio = AudioBuffer::from_planar(conv.audio.sample_rate, vec![mono_out])?;
                    }
                    conv.audio.sanitize_and_remove_dc();
                    if conv.audio.sample_rate != sr {
                        conv.audio = resample_buffer(&conv.audio, sr)?;
                    }
                    conv.audio.resize_frames(ctx_buf.num_frames());
                    let align = align_sub_sample_gcc_phat(&ctx_buf, &conv.audio, 2400);
                    if align.confidence > 0.35
                        && align.lag_samples.abs() > 0.05
                        && align.lag_samples.abs() < 1500.0
                    {
                        conv.audio = apply_fractional_shift(&conv.audio, -align.lag_samples);
                        conv.audio.resize_frames(ctx_buf.num_frames());
                    }
                    *backend_used = conv.backend;
                    Ok(Some(conv.audio))
                };

                if prefer_local_onnx {
                    match try_local_onnx_patch(&mut backend_used, &mut warnings) {
                        Ok(Some(conv)) => resynthed_ctx = Some(conv),
                        Ok(None) => {}
                        Err(e) => warnings.push(format!(
                            "Local ONNX RVC v2 surgical patch failed ({e}); checking remote studio node."
                        )),
                    }
                }

                let wants_studio = resynthed_ctx.is_none()
                    && (req.neural_model_path.is_some()
                        || req.neural_reference_clip_path.is_some()
                        || capsule.is_none()
                        || node_cfg.fallback_policy == FallbackPolicy::StrictStudio);

                if wants_studio {
                    let status = probe_neural_node(&node_cfg);
                    let engine_opt = status.health.as_ref().and_then(|h| {
                        if req.neural_model_path.is_some() && h.capabilities.rvc_v2_48k {
                            Some(NeuralEngineKind::RvcV2)
                        } else if req.neural_reference_clip_path.is_some() && h.capabilities.seed_vc
                        {
                            Some(NeuralEngineKind::SeedVc)
                        } else if h.capabilities.rvc_v2_48k {
                            Some(NeuralEngineKind::RvcV2)
                        } else if h.capabilities.seed_vc {
                            Some(NeuralEngineKind::SeedVc)
                        } else {
                            None
                        }
                    });

                    if status.reachable {
                        if let Some(engine) = engine_opt {
                            let tmp_dir = dir.join("tmp_neural").join(Uuid::new_v4().to_string());
                            std::fs::create_dir_all(&tmp_dir)?;
                            let _guard = PatchTempDirGuard(tmp_dir.clone());
                            let in_wav = tmp_dir.join("patch_ctx.wav");
                            let out_wav = tmp_dir.join("patch_resynth.wav");
                            export_wav(&ctx_buf, &in_wav, WavBitDepth::Float32, sr)?;

                            if has_non_uniform_pitch_brush(&req.pitch_brush_semitones) {
                                warnings.push(format!(
                                    "Remote /v1/convert uses scalar transpose ({:.1} st mean applied from pitch brush); enable local ONNX RVC v2 for full per-frame pitch-brush curves.",
                                    effective_pitch
                                ));
                            }

                            match request_neural_convert(
                                &node_cfg,
                                &NeuralConvertRequest {
                                    vocal_wav_path: in_wav.to_string_lossy().into_owned(),
                                    output_wav_path: out_wav.to_string_lossy().into_owned(),
                                    engine,
                                    model_path: req.neural_model_path.clone(),
                                    index_path: req.neural_index_path.clone(),
                                    reference_clip_path: req.neural_reference_clip_path.clone(),
                                    f0_method: "rmvpe".to_string(),
                                    transpose: effective_pitch.round() as i32,
                                    index_rate: 0.75,
                                    protect: safe_protect.clamp(0.0, 0.5),
                                    formant_shift: safe_formant.clamp(0.75, 1.35),
                                },
                            ) {
                                Ok(resp) => {
                                    let mut conv = decode_audio_file(Path::new(&resp.output_wav_path))?;
                                    if working.num_channels() == 2 && conv.num_channels() == 1 {
                                        conv = conv.to_stereo();
                                    } else if working.num_channels() == 1 && conv.num_channels() > 1 {
                                        let mono = conv.to_mono_vec();
                                        conv = AudioBuffer::from_planar(conv.sample_rate, vec![mono])?;
                                    }
                                    conv.sanitize_and_remove_dc();
                                    if conv.sample_rate != sr {
                                        conv = resample_buffer(&conv, sr)?;
                                    }
                                    conv.resize_frames(ctx_buf.num_frames());

                                    let align = align_sub_sample_gcc_phat(&ctx_buf, &conv, 2400);
                                    if align.confidence > 0.35
                                        && align.lag_samples.abs() > 0.05
                                        && align.lag_samples.abs() < 1500.0
                                    {
                                        conv = apply_fractional_shift(&conv, -align.lag_samples);
                                        conv.resize_frames(ctx_buf.num_frames());
                                    }
                                    backend_used = resp.engine_used;
                                    warnings.extend(resp.warnings);
                                    resynthed_ctx = Some(conv);
                                }
                                Err(e) => {
                                    if !prefer_local_onnx && onnx_status.can_run_rvc() {
                                        if let Ok(Some(conv)) =
                                            try_local_onnx_patch(&mut backend_used, &mut warnings)
                                        {
                                            resynthed_ctx = Some(conv);
                                        }
                                    }
                                    if resynthed_ctx.is_none() {
                                        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio
                                        {
                                            return Err(CoreError::Other(format!(
                                                "StrictStudio blocked preview fallback after surgical neural patch failed: {e}"
                                            )));
                                        }
                                        warnings.push(format!(
                                            "Studio neural patch failed ({e}); falling back transparently."
                                        ));
                                    }
                                }
                            }
                        } else {
                            if !prefer_local_onnx && onnx_status.can_run_rvc() {
                                if let Ok(Some(conv)) = try_local_onnx_patch(&mut backend_used, &mut warnings) {
                                    resynthed_ctx = Some(conv);
                                }
                            }
                            if resynthed_ctx.is_none()
                                && node_cfg.fallback_policy == FallbackPolicy::StrictStudio
                            {
                                return Err(CoreError::Other(format!(
                                    "StrictStudio blocked surgical preview fallback: node {} lacks RVC v2 48k / Seed-VC.",
                                    node_cfg.endpoint_url
                                )));
                            }
                        }
                    } else {
                        if !prefer_local_onnx && onnx_status.can_run_rvc() {
                            if let Ok(Some(conv)) = try_local_onnx_patch(&mut backend_used, &mut warnings) {
                                resynthed_ctx = Some(conv);
                            }
                        }
                        if resynthed_ctx.is_none()
                            && node_cfg.fallback_policy == FallbackPolicy::StrictStudio
                        {
                            return Err(CoreError::Other(format!(
                                "StrictStudio blocked surgical preview fallback: studio neural node {} is unreachable.",
                                node_cfg.endpoint_url
                            )));
                        }
                    }
                }
            }

            if resynthed_ctx.is_none() {
                if let Some(cap) = capsule {
                    let mono = ctx_buf.to_mono_vec();
                    let hop = ((sr as usize * F0_HOP_SAMPLES) / 48_000).max(120);
                    let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
                    let target_f0 = apply_pitch_brush_to_f0_track(
                        &track.f0_hz,
                        hop as f32 / sr as f32,
                        ctx_start_sec,
                        start_sec,
                        end_sec,
                        safe_pitch,
                        &req.pitch_brush_semitones,
                    );

                    let hnm_params = HnmSynthParams {
                        protect: safe_protect.clamp(0.0, 0.5),
                        formant_shift: safe_formant.clamp(0.75, 1.35),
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
                    backend_used = "veora-nn-hnm".to_string();
                    warnings.push(
                        "Local window re-synthesized with pure-Rust HNM VoiceDnaNet preview engine (not RVC v2 studio vocoder)."
                            .to_string(),
                    );
                    resynthed_ctx = Some(resynthed);
                } else {
                    warnings.push(
                        "resynth_with_voice requested without an online studio neural node or .vvoice capsule; applied pure DSP local patch only."
                            .to_string(),
                    );
                }
            }

            if let Some(resynthed) = resynthed_ctx {
                let sub_channels: Vec<Vec<f32>> = resynthed
                    .channels
                    .iter()
                    .map(|ch| ch[rel_start..rel_end].to_vec())
                    .collect();
                let mut sub_buf = AudioBuffer::from_planar(sr, sub_channels)?;
                // Calibrate patched slice loudness to surrounding vocal context & enforce <= -1.0 dBTP ceiling
                // so neural/HNM local repair never introduces volume jumps or intersample clipping.
                let _ = match_patch_loudness_and_true_peak(&ctx_buf, &mut sub_buf, -1.0);
                splice_patched_window_in_place(working, &sub_buf, patch_start, xf_frames)?;
                used_voice_resynth = true;
                remaining_pitch = 0.0;
            }
        }
    }

    let dsp_params = SurgicalPatchParams {
        start_sec,
        end_sec,
        crossfade_ms: safe_crossfade_ms,
        pitch_shift_semitones: remaining_pitch,
        deess_amount: req.deess_amount,
        declip_strength: req.declip_strength,
        gain_db: req.gain_db,
    };
    apply_local_dsp_patch_in_place(working, &dsp_params)?;

    Ok((
        start_sec,
        end_sec,
        used_voice_resynth,
        backend_used,
        warnings,
    ))
}

pub fn surgical_patch_vocal_buffer_with_node(
    vocal: &AudioBuffer,
    req: &SurgicalPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
    data_dir: Option<&Path>,
) -> Result<(AudioBuffer, SurgicalPatchResult), CoreError> {
    let before = inspect_vocal_quality(vocal);
    let mut working = vocal.clone();
    let (patched_start_sec, patched_end_sec, used_voice_resynth, backend_used, warnings) =
        apply_surgical_patch_in_place(&mut working, req, capsule, data_dir)?;
    let after = inspect_vocal_quality(&working);
    Ok((
        working,
        SurgicalPatchResult {
            patched_start_sec,
            patched_end_sec,
            used_voice_resynth,
            backend_used,
            before,
            after,
            warnings,
        },
    ))
}


fn default_min_severity() -> f32 {
    0.35
}

fn default_max_defects() -> usize {
    8
}

fn default_batch_crossfade_ms() -> f32 {
    60.0
}

fn default_batch_protect() -> f32 {
    0.42
}

fn default_batch_formant() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAutoPatchRequest {
    /// Minimum defect severity (`0.0..=1.0`, default `0.35`) to include in the auto-repair queue.
    #[serde(default = "default_min_severity")]
    pub min_severity: f32,
    /// Hard cap on defects repaired in one pass (clamped `1..=24`, default `8`).
    #[serde(default = "default_max_defects")]
    pub max_defects: usize,
    /// Hann crossfade length in milliseconds (`10..=300`, default `60.0`).
    #[serde(default = "default_batch_crossfade_ms")]
    pub crossfade_ms: f32,
    /// Dispatch each targeted crack window to the studio neural node (`RVC v2 48k` / `Seed-VC`).
    #[serde(default)]
    pub resynth_with_voice: bool,
    #[serde(default = "default_batch_protect")]
    pub protect: f32,
    #[serde(default = "default_batch_formant")]
    pub formant_shift: f32,
    #[serde(default)]
    pub neural_model_path: Option<String>,
    #[serde(default)]
    pub neural_index_path: Option<String>,
    #[serde(default)]
    pub neural_reference_clip_path: Option<String>,
}

impl Default for BatchAutoPatchRequest {
    fn default() -> Self {
        Self {
            min_severity: default_min_severity(),
            max_defects: default_max_defects(),
            crossfade_ms: default_batch_crossfade_ms(),
            resynth_with_voice: false,
            protect: default_batch_protect(),
            formant_shift: default_batch_formant(),
            neural_model_path: None,
            neural_index_path: None,
            neural_reference_clip_path: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchPatchItemSummary {
    pub defect_id: usize,
    pub kind: String,
    pub severity: f32,
    pub start_sec: f32,
    pub end_sec: f32,
    pub backend_used: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAutoPatchResult {
    pub defects_targeted: usize,
    pub defects_patched: usize,
    pub items: Vec<BatchPatchItemSummary>,
    pub before: VocalQualityReport,
    pub after: VocalQualityReport,
    pub warnings: Vec<String>,
}

/// Inspect a vocal stem and sequentially apply surgical localized repairs to the top qualifying
/// defects (sorted by severity descending, skipping overlapping spans so repairs never fight each
/// other). Every untouched sample outside the targeted windows stays bit-exact.
pub fn batch_auto_patch_vocal_buffer_with_node(
    vocal: &AudioBuffer,
    req: &BatchAutoPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
    data_dir: Option<&Path>,
) -> Result<(AudioBuffer, BatchAutoPatchResult), CoreError> {
    let before = inspect_vocal_quality(vocal);
    let min_sev = if req.min_severity.is_finite() {
        req.min_severity.clamp(0.0, 1.0)
    } else {
        default_min_severity()
    };
    let max_defects = req.max_defects.clamp(1, 24);
    let xf_ms = if req.crossfade_ms.is_finite() {
        req.crossfade_ms.clamp(10.0, 300.0)
    } else {
        default_batch_crossfade_ms()
    };
    let guard_pad_sec = (xf_ms * 0.001).max(0.05);

    let mut candidates = before
        .defects
        .iter()
        .filter(|d| d.severity >= min_sev && d.end_sec > d.start_sec)
        .cloned()
        .collect::<Vec<_>>();
    candidates.sort_by(|a, b| {
        b.severity
            .total_cmp(&a.severity)
            .then_with(|| a.start_sec.total_cmp(&b.start_sec))
    });

    // Greedily select non-overlapping windows up to `max_defects` so patches never overwrite each other.
    let mut selected = Vec::new();
    for d in candidates {
        if selected.len() >= max_defects {
            break;
        }
        let overlaps = selected.iter().any(|prev: &veora_dsp::VocalDefect| {
            d.start_sec < prev.end_sec + guard_pad_sec && d.end_sec + guard_pad_sec > prev.start_sec
        });
        if !overlaps {
            selected.push(d);
        }
    }

    let defects_targeted = selected.len();
    let mut working = vocal.clone();
    let mut items = Vec::with_capacity(defects_targeted);
    let mut warnings: Vec<String> = Vec::new();

    for defect in selected {
        let (declip_strength, deess_amount, gain_db, resynth) = match defect.kind {
            DefectKind::HardClip => (1.0, 0.0, -3.5, req.resynth_with_voice),
            DefectKind::SibilanceSpike => (0.0, 0.78, -0.5, false),
            DefectKind::OctaveJump | DefectKind::VoicingDropout => {
                (0.35, 0.15, 0.0, req.resynth_with_voice)
            }
        };
        let single_req = SurgicalPatchRequest {
            start_sec: defect.start_sec,
            end_sec: defect.end_sec,
            crossfade_ms: xf_ms,
            pitch_shift_semitones: 0.0,
            deess_amount,
            declip_strength,
            gain_db,
            resynth_with_voice: resynth,
            protect: req.protect,
            formant_shift: req.formant_shift,
            neural_model_path: req.neural_model_path.clone(),
            neural_index_path: req.neural_index_path.clone(),
            neural_reference_clip_path: req.neural_reference_clip_path.clone(),
            pitch_brush_semitones: Vec::new(),
        };
        let (patched_start_sec, patched_end_sec, _used_resynth, backend_used, item_warnings) =
            apply_surgical_patch_in_place(&mut working, &single_req, capsule, data_dir)?;
        for w in item_warnings {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
        items.push(BatchPatchItemSummary {
            defect_id: defect.id,
            kind: format!("{:?}", defect.kind),
            severity: defect.severity,
            start_sec: patched_start_sec,
            end_sec: patched_end_sec,
            backend_used,
        });
    }

    let after = if items.is_empty() {
        before.clone()
    } else {
        inspect_vocal_quality(&working)
    };

    Ok((
        working,
        BatchAutoPatchResult {
            defects_targeted,
            defects_patched: items.len(),
            items,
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

    #[test]
    fn surgical_neural_patch_dispatches_window_and_preserves_outside_bit_exact() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let sr = 48_000u32;
        let n = (2.5 * sr as f32) as usize;
        let clean: Vec<f32> = (0..n)
            .map(|i| 0.30 * (2.0 * PI * 329.63 * i as f32 / sr as f32).sin())
            .collect();
        let mut clipped = clean.clone();
        for x in &mut clipped[48_000..55_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        let dirty_buf = AudioBuffer::from_planar(sr, vec![clipped.clone(), clipped]).unwrap();
        let clean_buf = AudioBuffer::from_planar(sr, vec![clean.clone(), clean]).unwrap();

        let dir = std::env::temp_dir().join(format!("veora_patch_nn_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let node_out = dir.join("studio_resynth.wav");
        export_wav(&clean_buf, &node_out, WavBitDepth::Float32, sr).unwrap();
        let out_str = node_out.to_string_lossy().into_owned();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let cl = hdr
                                .lines()
                                .find_map(|l| {
                                    l.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            expected = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(tot) = expected {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw);
                let body = if req.starts_with("GET /health ") {
                    serde_json::json!({
                        "status": "ok",
                        "device": "RTX 4090",
                        "vram_gb": 24.0,
                        "version": "studio-0.2",
                        "capabilities": {
                            "bs_roformer": true,
                            "rmvpe": true,
                            "rvc_v2_48k": true,
                            "seed_vc": true,
                            "uvr_dereverb": true
                        }
                    })
                    .to_string()
                } else {
                    serde_json::json!({
                        "output_wav_path": out_str,
                        "engine_used": "rvc-v2-titan-48k",
                        "f0_method_used": "rmvpe",
                        "elapsed_ms": 140,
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
                let _ = stream.flush();
            }
        });

        NeuralNodeConfig {
            endpoint_url: format!("http://{addr}"),
            api_token: None,
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&dir)
        .unwrap();

        let (patched, result) = surgical_patch_vocal_buffer_with_node(
            &dirty_buf,
            &SurgicalPatchRequest {
                start_sec: 0.95,
                end_sec: 1.20,
                crossfade_ms: 50.0,
                resynth_with_voice: true,
                neural_model_path: Some("/models/kokoro_48k.pth".into()),
                ..Default::default()
            },
            None,
            Some(&dir),
        )
        .unwrap();

        assert!(result.used_voice_resynth);
        assert_eq!(result.backend_used, "rvc-v2-titan-48k");
        assert!(result.warnings.is_empty());
        assert_eq!(result.after.defect_counts.hard_clips, 0);
        // Verify outside [0.95 - 0.05, 1.20 + 0.05] is 100% bit-exact!
        for i in 0..40_000 {
            assert_eq!(patched.channels[0][i].to_bits(), dirty_buf.channels[0][i].to_bits());
        }
        for i in 65_000..n {
            assert_eq!(patched.channels[0][i].to_bits(), dirty_buf.channels[0][i].to_bits());
        }

        handle.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn surgical_neural_patch_strict_studio_blocks_offline_fallback() {
        let dir = std::env::temp_dir().join(format!("veora_patch_strict_{}", Uuid::new_v4()));
        NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".into(),
            api_token: None,
            timeout_secs: 5,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&dir)
        .unwrap();
        let buf = AudioBuffer::zeros(48_000, 2, 48_000).unwrap();
        let err = surgical_patch_vocal_buffer_with_node(
            &buf,
            &SurgicalPatchRequest {
                start_sec: 0.2,
                end_sec: 0.5,
                resynth_with_voice: true,
                neural_model_path: Some("/models/kokoro_48k.pth".into()),
                ..Default::default()
            },
            None,
            Some(&dir),
        )
        .unwrap_err();
        assert!(err.to_string().contains("StrictStudio"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_team_nan_inf_bounds_and_gcc_phat_latency_alignment() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let sr = 48_000_u32;
        let frames = sr as usize * 4;
        // Multi-harmonic vocal signal so GCC-PHAT has a sharp unambiguous peak
        let mut ch = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let fm = 220.0 + 35.0 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
            let s = 0.25 * (2.0 * std::f32::consts::PI * fm * t).sin()
                + 0.12 * (2.0 * std::f32::consts::PI * (fm * 2.0) * t).sin()
                + 0.06 * (2.0 * std::f32::consts::PI * (fm * 3.0) * t).sin();
            ch.push(s);
        }
        let vocal = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();

        // 1. NaN/Inf bounds must never panic
        let nan_req = SurgicalPatchRequest {
            start_sec: f32::NAN,
            end_sec: f32::INFINITY,
            crossfade_ms: f32::NAN,
            pitch_shift_semitones: f32::NAN,
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
            resynth_with_voice: false,
            protect: f32::NAN,
            formant_shift: f32::INFINITY,
            neural_model_path: None,
            neural_index_path: None,
            neural_reference_clip_path: None,
            pitch_brush_semitones: Vec::new(),
        };
        let (safe_out, _) = surgical_patch_vocal_buffer_with_node(&vocal, &nan_req, None, None).unwrap();
        assert_eq!(safe_out.num_frames(), vocal.num_frames());

        // 2. Mock neural node introduces +37 samples latency; GCC-PHAT must realign < 2 samples
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buf = vec![0u8; 32768];
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let first = raw.lines().next().unwrap_or("");
                let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").trim();
                let json = if first.starts_with("GET /health") {
                    serde_json::json!({
                        "status": "ok",
                        "device": "Mock-GPU",
                        "vram_gb": 16.0,
                        "version": "1.0",
                        "capabilities": {
                            "bs_roformer": true, "rmvpe": true, "rvc_v2_48k": true,
                            "seed_vc": true, "uvr_dereverb": true, "rvc_v2_train": false
                        }
                    }).to_string()
                } else {
                    let req: serde_json::Value = serde_json::from_str(body).unwrap();
                    let in_wav = Path::new(req["vocal_wav_path"].as_str().unwrap());
                    let out_wav = Path::new(req["output_wav_path"].as_str().unwrap());
                    let src = decode_audio_file(in_wav).unwrap();
                    // Introduce +37 samples latency shift
                    let shifted = apply_fractional_shift(&src, 37.0);
                    export_wav(&shifted, out_wav, WavBitDepth::Float32, src.sample_rate).unwrap();
                    serde_json::json!({
                        "output_wav_path": out_wav.to_string_lossy(),
                        "engine_used": "rvc-v2-48k-mock-delayed",
                        "f0_method_used": "rmvpe",
                        "elapsed_ms": 5,
                        "warnings": []
                    }).to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    json.len(), json
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let tmp = std::env::temp_dir().join(format!("veora_patch_rt_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        NeuralNodeConfig {
            endpoint_url: format!("http://127.0.0.1:{}", addr.port()),
            api_token: None,
            timeout_secs: 10,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&tmp)
        .unwrap();

        let patch_req = SurgicalPatchRequest {
            start_sec: 1.5,
            end_sec: 2.5,
            crossfade_ms: 40.0,
            pitch_shift_semitones: 0.0,
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
            resynth_with_voice: true,
            protect: 0.35,
            formant_shift: 1.0,
            neural_model_path: Some("/models/studio.pth".to_string()),
            neural_index_path: None,
            neural_reference_clip_path: None,
            pitch_brush_semitones: Vec::new(),
        };
        let (patched, res) =
            surgical_patch_vocal_buffer_with_node(&vocal, &patch_req, None, Some(&tmp)).unwrap();
        assert_eq!(res.backend_used, "rvc-v2-48k-mock-delayed");
        // Outside window must remain bit-exact
        assert_eq!(patched.channels[0][..24_000], vocal.channels[0][..24_000]);
        // Inside window, residual lag after GCC-PHAT alignment must be < 2 samples
        let orig_win = AudioBuffer::from_planar(
            sr,
            vec![vocal.channels[0][76_000..116_000].to_vec()],
        )
        .unwrap();
        let patched_win = AudioBuffer::from_planar(
            sr,
            vec![patched.channels[0][76_000..116_000].to_vec()],
        )
        .unwrap();
        let residual = align_sub_sample_gcc_phat(&orig_win, &patched_win, 128);
        assert!(
            residual.lag_samples.abs() < 2.0,
            "expected GCC-PHAT residual lag < 2 samples, got {}",
            residual.lag_samples
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_auto_patch_repairs_multiple_defects_and_preserves_untouched_regions_bit_exact() {
        let sr = 48_000u32;
        let n = (3.2 * sr as f32) as usize;
        let mut samples: Vec<f32> = (0..n)
            .map(|i| 0.30 * (2.0 * PI * 293.66 * i as f32 / sr as f32).sin())
            .collect();
        // Inject two separated hard-clip bursts at [0.55s..0.72s] and [2.25s..2.42s]
        for x in &mut samples[26_400..34_560] {
            *x = (*x * 6.5).clamp(-1.0, 1.0);
        }
        for x in &mut samples[108_000..116_160] {
            *x = (*x * 6.5).clamp(-1.0, 1.0);
        }
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();

        let (patched, res) = batch_auto_patch_vocal_buffer_with_node(
            &buf,
            &BatchAutoPatchRequest {
                min_severity: 0.25,
                max_defects: 6,
                crossfade_ms: 40.0,
                resynth_with_voice: false,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();

        assert!(res.before.defect_counts.hard_clips >= 2);
        assert!(res.defects_patched >= 2);
        assert_eq!(res.after.defect_counts.hard_clips, 0);
        assert!(res.after.health_score > res.before.health_score);

        // Verify clean middle segment [1.20s..1.80s] is 100% bit-exact untouched
        let mid_start = (1.20 * sr as f32) as usize;
        let mid_end = (1.80 * sr as f32) as usize;
        for ch in 0..2 {
            for i in mid_start..mid_end {
                assert_eq!(
                    patched.channels[ch][i].to_bits(),
                    buf.channels[ch][i].to_bits(),
                    "untouched middle sample {i} must stay bit-exact"
                );
            }
        }
    }

    #[test]
    fn batch_auto_patch_respects_max_defects_and_min_severity_filter() {
        let sr = 48_000u32;
        let n = (3.0 * sr as f32) as usize;
        let mut samples: Vec<f32> = (0..n)
            .map(|i| 0.30 * (2.0 * PI * 261.63 * i as f32 / sr as f32).sin())
            .collect();
        for x in &mut samples[24_000..31_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        for x in &mut samples[96_000..103_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();

        let (_patched1, res1) = batch_auto_patch_vocal_buffer_with_node(
            &buf,
            &BatchAutoPatchRequest {
                min_severity: 0.1,
                max_defects: 1,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(res1.defects_targeted, 1);
        assert_eq!(res1.defects_patched, 1);

        let (patched_none, res_none) = batch_auto_patch_vocal_buffer_with_node(
            &buf,
            &BatchAutoPatchRequest {
                min_severity: 1.0,
                max_defects: 8,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(res_none.defects_patched, 0);
        assert_eq!(patched_none.channels[0][0].to_bits(), buf.channels[0][0].to_bits());
    }

    #[test]
    fn red_team_batch_auto_patch_handles_nan_poisoned_and_non_finite_request_in_place() {
        let sr = 48_000u32;
        let n = (2.0 * sr as f32) as usize;
        let mut samples: Vec<f32> = (0..n)
            .map(|i| 0.30 * (2.0 * PI * 261.63 * i as f32 / sr as f32).sin())
            .collect();
        // Inject two hard-clip zones plus NaN/Inf poison
        for x in &mut samples[18_000..24_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        for x in &mut samples[60_000..66_000] {
            *x = (*x * 6.0).clamp(-1.0, 1.0);
        }
        samples[20_000] = f32::NAN;
        samples[62_000] = f32::INFINITY;

        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        let (patched, res) = batch_auto_patch_vocal_buffer_with_node(
            &buf,
            &BatchAutoPatchRequest {
                min_severity: f32::NAN,
                max_defects: 0, // clamped to 1
                crossfade_ms: f32::INFINITY,
                resynth_with_voice: false,
                protect: f32::NAN,
                formant_shift: f32::NEG_INFINITY,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();

        assert!(res.defects_targeted <= 1);
        assert!(res.after.health_score.is_finite());
        // Patched windows must have no NaN/Inf remaining
        for item in &res.items {
            let s = ((item.start_sec * sr as f32) as usize).min(patched.num_frames());
            let e = ((item.end_sec * sr as f32) as usize).min(patched.num_frames());
            for ch in &patched.channels {
                assert!(ch[s..e].iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn pitch_brush_sculpts_f0_track_linearly_and_preserves_unvoiced_frames() {
        // 100 frames at 10 ms hop (1.0 s total), constant 220 Hz except unvoiced frame 25.
        let mut f0 = vec![220.0_f32; 100];
        f0[25] = 0.0;
        f0[26] = f32::NAN;

        // Brush from 0.20s to 0.60s ramping linearly from 0 st to +12 st (1 octave up -> 440 Hz).
        let brush = vec![0.0_f32, 6.0, 12.0];
        let sculpted = apply_pitch_brush_to_f0_track(&f0, 0.01, 0.0, 0.20, 0.60, 0.0, &brush);
        assert_eq!(sculpted.len(), f0.len());
        // Far before window (0.05s): unchanged
        assert!((sculpted[5] - 220.0).abs() < 1e-3);
        // Unvoiced / NaN frames remain strictly 0.0
        assert_eq!(sculpted[25], 0.0);
        assert_eq!(sculpted[26], 0.0);
        // Midpoint of brush (0.40s = frame 40): +6 st -> 220 * sqrt(2) ≈ 311.127 Hz
        assert!((sculpted[40] - 220.0 * 2.0_f32.powf(0.5)).abs() < 0.5);
        // End of brush (0.60s = frame 60): +12 st -> 440.0 Hz
        assert!((sculpted[60] - 440.0).abs() < 0.5);
        // Far after window (0.80s): unchanged
        assert!((sculpted[80] - 220.0).abs() < 1e-3);

        // Effective scalar shift sanitizes NaN/Inf and averages finite points.
        let eff = effective_pitch_shift_semitones(2.0, &[0.0, f32::NAN, 4.0, f32::INFINITY]);
        assert!((eff - 4.0).abs() < 1e-5);
    }

    #[test]
    fn surgical_patch_with_pitch_brush_preserves_outside_window_bit_exact() {
        let sr = 48_000u32;
        let n = (2.0 * sr as f32) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * PI * 261.63 * i as f32 / sr as f32).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();

        let req = SurgicalPatchRequest {
            start_sec: 0.60,
            end_sec: 1.10,
            crossfade_ms: 40.0,
            pitch_shift_semitones: 0.0,
            pitch_brush_semitones: vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            deess_amount: 0.0,
            declip_strength: 0.0,
            gain_db: 0.0,
            resynth_with_voice: false,
            ..Default::default()
        };

        let (patched, res) = surgical_patch_vocal_buffer(&buf, &req, None).unwrap();
        assert_eq!(patched.num_frames(), buf.num_frames());
        assert!(res.after.health_score.is_finite());

        // Outside [0.60 - 0.04, 1.10 + 0.04] must be bit-exact untouched.
        let guard_lo = (0.50 * sr as f32) as usize;
        let guard_hi = (1.20 * sr as f32) as usize;
        for ch in 0..2 {
            for i in 0..guard_lo {
                assert_eq!(patched.channels[ch][i].to_bits(), buf.channels[ch][i].to_bits());
            }
            for i in guard_hi..n {
                assert_eq!(patched.channels[ch][i].to_bits(), buf.channels[ch][i].to_bits());
            }
        }
    }
}
