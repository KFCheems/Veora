use veora_dsp::AudioBuffer;

use crate::types::WaveformPeaks;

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
}
