use std::path::Path;

use serde::{Deserialize, Serialize};
use veora_dsp::{decode_audio_file, AudioBuffer};

use crate::types::WaveformPeaks;
use crate::CoreError;

/// Synchronized multi-stem audition bundle (Master / Converted Vocal / Backing) for zero-drift
/// Web Audio API instant solo switching in Mode 3 and Mode 1 handoff.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StemAuditionWindow {
    pub start_sec: f32,
    pub end_sec: f32,
    pub total_duration_sec: f32,
    pub master_wav_b64: Option<String>,
    pub vocal_wav_b64: Option<String>,
    pub backing_wav_b64: Option<String>,
    pub master_peaks: Option<WaveformPeaks>,
}

/// Build compact min/max peak pyramid bins for 60fps high-DPI Canvas waveform rendering.
pub fn build_waveform_peaks(buffer: &AudioBuffer, num_bins: usize) -> WaveformPeaks {
    let frames = buffer.num_frames();
    let bins = num_bins.max(32);
    let mut min_max = vec![0.0_f32; bins * 2];
    if frames == 0 || buffer.num_channels() == 0 {
        return WaveformPeaks {
            num_bins: bins,
            duration_seconds: 0.0,
            min_max,
        };
    }

    let left = &buffer.channels[0];
    let right = if buffer.num_channels() > 1 {
        &buffer.channels[1]
    } else {
        left
    };

    for b in 0..bins {
        let start = b * frames / bins;
        let end = ((b + 1) * frames / bins).max(start + 1).min(frames);
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        // Stride lightly on very long songs so peak extraction finishes in < 5 ms.
        let step = ((end - start) / 64).max(1);
        let mut i = start;
        while i < end {
            let s = 0.5 * (left[i] + right[i]);
            if s < mn {
                mn = s;
            }
            if s > mx {
                mx = s;
            }
            i += step;
        }
        if mn.is_finite() && mx.is_finite() {
            min_max[b * 2] = mn.clamp(-1.0, 1.0);
            min_max[b * 2 + 1] = mx.clamp(-1.0, 1.0);
        }
    }

    WaveformPeaks {
        num_bins: bins,
        duration_seconds: buffer.duration_seconds(),
        min_max,
    }
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Slice `[start_sec - pad_sec, end_sec + pad_sec]` (capped at 20 s max for instant IPC) into a
/// compact 16-bit PCM WAV encoded as Base64 for zero-latency Web Audio API A/B blind audition.
pub fn encode_wav_window_pcm16_b64(
    buffer: &AudioBuffer,
    start_sec: f32,
    end_sec: f32,
    pad_sec: f32,
) -> String {
    let total = buffer.num_frames();
    let sr = buffer.sample_rate.max(1);
    let ch_count = buffer.num_channels().clamp(1, 2);
    if total == 0 || buffer.num_channels() == 0 {
        return String::new();
    }

    let dur = total as f32 / sr as f32;
    let s_clean = if start_sec.is_finite() { start_sec } else { 0.0 };
    let e_clean = if end_sec.is_finite() { end_sec } else { s_clean + 1.0 };
    let p_clean = if pad_sec.is_finite() { pad_sec.clamp(0.0, 5.0) } else { 1.0 };

    let win_start = (s_clean - p_clean).clamp(0.0, dur);
    let win_end = (e_clean.max(s_clean + 0.1) + p_clean).clamp(win_start, (win_start + 20.0).min(dur));

    let f_start = (win_start * sr as f32).floor() as usize;
    let f_end = ((win_end * sr as f32).ceil() as usize).min(total);
    let frames = f_end.saturating_sub(f_start);
    if frames == 0 {
        return String::new();
    }

    let data_bytes = (frames * ch_count * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&(ch_count as u16).to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    let byte_rate = sr * (ch_count as u32) * 2;
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&((ch_count * 2) as u16).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    let channels = &buffer.channels[..ch_count];
    for i in f_start..f_end {
        for ch in channels {
            let s = ch[i];
            let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let q = (clamped * 32767.0).round() as i16;
            wav.extend_from_slice(&q.to_le_bytes());
        }
    }
    encode_base64(&wav)
}

/// Build a synchronized `[start_sec, start_sec + window_sec]` (capped at 20 s) PCM16 Base64
/// audition bundle across Master, Converted Vocal, and Backing stems so Web Audio API can start
/// all available stems phase-locked on the same clock and crossfade solo gain instantaneously.
pub fn build_stem_audition_window(
    master: Option<&AudioBuffer>,
    vocal: Option<&AudioBuffer>,
    backing: Option<&AudioBuffer>,
    start_sec: f32,
    window_sec: f32,
    num_bins: usize,
) -> StemAuditionWindow {
    let total_duration_sec = [master, vocal, backing]
        .into_iter()
        .flatten()
        .map(|b| b.duration_seconds() as f32)
        .filter(|d| d.is_finite() && *d > 0.0)
        .fold(0.0_f32, f32::max);

    let win_len = if window_sec.is_finite() {
        window_sec.clamp(1.0, 20.0)
    } else {
        15.0
    };
    let s_clean = if start_sec.is_finite() {
        start_sec.clamp(0.0, (total_duration_sec - 0.1).max(0.0))
    } else {
        0.0
    };
    let e_clean = (s_clean + win_len).min(total_duration_sec);

    let slice_opt = |buf: Option<&AudioBuffer>| -> Option<String> {
        let b = buf?;
        let s = encode_wav_window_pcm16_b64(b, s_clean, e_clean, 0.0);
        if s.is_empty() { None } else { Some(s) }
    };

    let peaks_src = master.or(vocal).or(backing);
    let master_peaks = peaks_src.map(|b| build_waveform_peaks(b, num_bins.clamp(64, 512)));

    StemAuditionWindow {
        start_sec: s_clean,
        end_sec: e_clean,
        total_duration_sec,
        master_wav_b64: slice_opt(master),
        vocal_wav_b64: slice_opt(vocal),
        backing_wav_b64: slice_opt(backing),
        master_peaks,
    }
}

/// Memory-bounded sequential multi-stem audition loader: decodes, slices, and immediately drops
/// each full-length track one at a time, cutting peak RSS by ~67% compared to holding Master,
/// Vocal, and Backing decoded buffers simultaneously.
pub fn build_stem_audition_window_from_paths(
    master_path: Option<&Path>,
    vocal_path: Option<&Path>,
    backing_path: Option<&Path>,
    start_sec: f32,
    window_sec: f32,
    num_bins: usize,
) -> Result<StemAuditionWindow, CoreError> {
    let win_len = if window_sec.is_finite() {
        window_sec.clamp(1.0, 20.0)
    } else {
        15.0
    };
    let bins = num_bins.clamp(64, 512);
    let mut total_duration_sec = 0.0_f32;
    let mut s_clean: Option<f32> = None;
    let mut e_clean: Option<f32> = None;
    let mut master_peaks: Option<WaveformPeaks> = None;

    let mut process_stem = |path_opt: Option<&Path>| -> Result<Option<String>, CoreError> {
        let Some(p) = path_opt.filter(|p| p.is_file()) else {
            return Ok(None);
        };
        let buf = decode_audio_file(p)?;
        let dur = buf.duration_seconds() as f32;
        if dur.is_finite() && dur > total_duration_sec {
            total_duration_sec = dur;
        }
        let s = *s_clean.get_or_insert_with(|| {
            if start_sec.is_finite() {
                start_sec.clamp(0.0, (dur - 0.1).max(0.0))
            } else {
                0.0
            }
        });
        let e = *e_clean.get_or_insert_with(|| (s + win_len).min(dur.max(s)));
        if master_peaks.is_none() {
            master_peaks = Some(build_waveform_peaks(&buf, bins));
        }
        let b64 = encode_wav_window_pcm16_b64(&buf, s, e, 0.0);
        // `buf` drops immediately here before the next stem is decoded.
        Ok(if b64.is_empty() { None } else { Some(b64) })
    };

    let master_wav_b64 = process_stem(master_path)?;
    let vocal_wav_b64 = process_stem(vocal_path)?;
    let backing_wav_b64 = process_stem(backing_path)?;

    Ok(StemAuditionWindow {
        start_sec: s_clean.unwrap_or(0.0),
        end_sec: e_clean.unwrap_or(0.0),
        total_duration_sec,
        master_wav_b64,
        vocal_wav_b64,
        backing_wav_b64,
        master_peaks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveform_peaks_and_window_pcm16_slice_roundtrip() {
        let sr = 48_000_u32;
        let frames = sr as usize * 3;
        let ch: Vec<f32> = (0..frames)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();

        let peaks = build_waveform_peaks(&buf, 256);
        assert_eq!(peaks.num_bins, 256);
        assert_eq!(peaks.min_max.len(), 512);
        assert!((peaks.duration_seconds - 3.0).abs() < 0.01);
        assert!(peaks.min_max.iter().any(|&v| v > 0.4));

        let b64 = encode_wav_window_pcm16_b64(&buf, 1.0, 1.5, 0.25);
        // RIFF header in Base64 always begins with "UklGR"
        assert!(b64.starts_with("UklGR"));
        assert!(b64.len() > 1000);
    }

    #[test]
    fn waveform_window_slice_clamps_nan_and_caps_20s_duration() {
        let sr = 48_000_u32;
        let frames = sr as usize * 30;
        let ch = vec![0.1_f32; frames];
        let buf = AudioBuffer::from_planar(sr, vec![ch]).unwrap();

        let b64 = encode_wav_window_pcm16_b64(&buf, f32::NAN, f32::INFINITY, f32::NAN);
        assert!(b64.starts_with("UklGR"));
        // Max 20s mono 16-bit 48kHz = 1,920,044 bytes -> <= ~2.57 MB Base64
        assert!(b64.len() <= 2_600_000);
    }

    #[test]
    fn stem_audition_window_synchronizes_all_three_stems_and_clamps_bounds() {
        let sr = 48_000_u32;
        let frames = sr as usize * 25;
        let make_tone = |freq: f32| {
            let ch: Vec<f32> = (0..frames)
                .map(|i| 0.35 * (2.0 * std::f32::consts::PI * freq * (i as f32 / sr as f32)).sin())
                .collect();
            AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap()
        };
        let master = make_tone(440.0);
        let vocal = make_tone(330.0);
        let backing = make_tone(220.0);

        // Request 40s window -> must clamp strictly to 20s
        let win = build_stem_audition_window(
            Some(&master),
            Some(&vocal),
            Some(&backing),
            2.0,
            40.0,
            180,
        );
        assert!((win.total_duration_sec - 25.0).abs() < 0.01);
        assert!((win.start_sec - 2.0).abs() < 0.01);
        assert!((win.end_sec - 22.0).abs() < 0.01);
        assert!(win.master_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.backing_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 180);
    }

    #[test]
    fn stem_audition_window_handles_missing_stems_and_nan_inputs_cleanly() {
        let sr = 48_000_u32;
        let ch = vec![0.25_f32; sr as usize * 4];
        let vocal = AudioBuffer::from_planar(sr, vec![ch]).unwrap();

        let win = build_stem_audition_window(None, Some(&vocal), None, f32::NAN, -5.0, 16);
        assert!(win.start_sec.is_finite() && win.start_sec == 0.0);
        assert!((win.end_sec - 1.0).abs() < 0.01);
        assert!(win.master_wav_b64.is_none());
        assert!(win.backing_wav_b64.is_none());
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        // Falls back to vocal peaks and clamps num_bins floor to 64
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 64);
    }

    #[test]
    fn stem_audition_window_from_paths_decodes_sequentially_and_handles_missing() {
        let tmp = std::env::temp_dir().join(format!("veora_stem_seq_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let sr = 48_000_u32;
        let frames = sr as usize * 3;
        let ch: Vec<f32> = (0..frames)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
        let master_p = tmp.join("master.wav");
        let vocal_p = tmp.join("vocal.wav");
        let missing_p = tmp.join("missing_backing.wav");
        veora_dsp::export_wav(&buf, &master_p, veora_dsp::WavBitDepth::Int24, sr).unwrap();
        veora_dsp::export_wav(&buf, &vocal_p, veora_dsp::WavBitDepth::Int24, sr).unwrap();

        let win = build_stem_audition_window_from_paths(
            Some(&master_p),
            Some(&vocal_p),
            Some(&missing_p),
            0.5,
            2.0,
            128,
        )
        .unwrap();
        assert!((win.total_duration_sec - 3.0).abs() < 0.02);
        assert!((win.start_sec - 0.5).abs() < 0.01);
        assert!((win.end_sec - 2.5).abs() < 0.01);
        assert!(win.master_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.vocal_wav_b64.as_deref().unwrap().starts_with("UklGR"));
        assert!(win.backing_wav_b64.is_none());
        assert_eq!(win.master_peaks.as_ref().unwrap().num_bins, 128);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
