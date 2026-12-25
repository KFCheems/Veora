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
    decode_audio_file, export_wav, extract_f0_yin_fft, inspect_vocal_quality, resample_buffer,
    splice_patched_window_in_place, AudioBuffer, ExpressionParams, SurgicalPatchParams,
    VocalQualityReport, WavBitDepth, F0_HOP_SAMPLES,
};
use veora_nn::{synthesize_hnm_phrase, HnmSynthParams, VoiceDnaCapsule};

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
        }
    }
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
pub fn surgical_patch_vocal_buffer_with_node(
    vocal: &AudioBuffer,
    req: &SurgicalPatchRequest,
    capsule: Option<&VoiceDnaCapsule>,
    data_dir: Option<&Path>,
) -> Result<(AudioBuffer, SurgicalPatchResult), CoreError> {
    let before = inspect_vocal_quality(vocal);
    let total = vocal.num_frames();
    let sr = vocal.sample_rate.max(1);
    let duration = total as f32 / sr as f32;
    let safe_start = if req.start_sec.is_finite() { req.start_sec } else { 0.0 };
    let safe_end = if req.end_sec.is_finite() { req.end_sec } else { safe_start };
    let start_sec = safe_start.clamp(0.0, duration);
    let end_sec = safe_end.clamp(start_sec, duration);
    let safe_crossfade_ms = if req.crossfade_ms.is_finite() { req.crossfade_ms } else { 40.0 };
    let safe_pitch = if req.pitch_shift_semitones.is_finite() { req.pitch_shift_semitones } else { 0.0 };
    let safe_protect = if req.protect.is_finite() { req.protect } else { 0.35 };
    let safe_formant = if req.formant_shift.is_finite() { req.formant_shift } else { 1.0 };

    let mut working = vocal.clone();
    let mut used_voice_resynth = false;
    let mut backend_used = "pure-dsp".to_string();
    let mut warnings = Vec::new();
    let mut remaining_pitch = safe_pitch;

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
                let wants_studio = req.neural_model_path.is_some()
                    || req.neural_reference_clip_path.is_some()
                    || capsule.is_none()
                    || node_cfg.fallback_policy == FallbackPolicy::StrictStudio;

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
                                    transpose: safe_pitch.round() as i32,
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
                                    if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                                        return Err(CoreError::Other(format!(
                                            "StrictStudio blocked preview fallback after surgical neural patch failed: {e}"
                                        )));
                                    }
                                    warnings.push(format!(
                                        "Studio neural patch failed ({e}); falling back transparently."
                                    ));
                                }
                            }
                        } else if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                            return Err(CoreError::Other(format!(
                                "StrictStudio blocked surgical preview fallback: node {} lacks RVC v2 48k / Seed-VC.",
                                node_cfg.endpoint_url
                            )));
                        }
                    } else if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                        return Err(CoreError::Other(format!(
                            "StrictStudio blocked surgical preview fallback: studio neural node {} is unreachable.",
                            node_cfg.endpoint_url
                        )));
                    }
                }
            }

            if resynthed_ctx.is_none() {
                if let Some(cap) = capsule {
                    let mono = ctx_buf.to_mono_vec();
                    let hop = ((sr as usize * F0_HOP_SAMPLES) / 48_000).max(120);
                    let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
                    let pitch_scale =
                        2.0_f32.powf(safe_pitch.clamp(-12.0, 12.0) / 12.0);
                    let target_f0: Vec<f32> = track
                        .f0_hz
                        .iter()
                        .map(|&f| if f > 40.0 { f * pitch_scale } else { 0.0 })
                        .collect();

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
                let sub_buf = AudioBuffer::from_planar(sr, sub_channels)?;
                splice_patched_window_in_place(&mut working, &sub_buf, patch_start, xf_frames)?;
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
    apply_local_dsp_patch_in_place(&mut working, &dsp_params)?;

    let after = inspect_vocal_quality(&working);
    Ok((
        working,
        SurgicalPatchResult {
            patched_start_sec: start_sec,
            patched_end_sec: end_sec,
            used_voice_resynth,
            backend_used,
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
}
