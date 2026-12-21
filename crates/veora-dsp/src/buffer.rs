use serde::{Deserialize, Serialize};

use crate::{linear_to_db, DspError};

/// Planar 32-bit floating-point audio buffer (`channels[ch][frame]`).
/// Planar layout optimizes SIMD vectorization and zero-copy interop with `/dev/shm` and Python NumPy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

/// Front-end audio hygiene diagnostics recorded during Stage 0 Ingest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HygieneReport {
    pub original_sample_rate: u32,
    pub internal_sample_rate: u32,
    pub channels: usize,
    pub duration_seconds: f64,
    pub peak_dbfs: f32,
    pub dc_offset_before: f32,
    pub dc_offset_after: f32,
    pub sanitized_non_finite_count: usize,
    pub clipped_sample_count: usize,
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
}

impl AudioBuffer {
    /// Allocate a zero-filled planar audio buffer.
    pub fn zeros(sample_rate: u32, num_channels: usize, num_frames: usize) -> Result<Self, DspError> {
        if sample_rate == 0 {
            return Err(DspError::InvalidSampleRate(sample_rate));
        }
        if num_channels == 0 {
            return Err(DspError::InvalidDimensions {
                channels: num_channels,
                frames: num_frames,
            });
        }
        Ok(Self {
            sample_rate,
            channels: vec![vec![0.0_f32; num_frames]; num_channels],
        })
    }

    /// Construct from validated planar channels.
    pub fn from_planar(sample_rate: u32, channels: Vec<Vec<f32>>) -> Result<Self, DspError> {
        if sample_rate == 0 {
            return Err(DspError::InvalidSampleRate(sample_rate));
        }
        if channels.is_empty() {
            return Err(DspError::InvalidDimensions {
                channels: 0,
                frames: 0,
            });
        }
        let frames = channels[0].len();
        if channels.iter().any(|c| c.len() != frames) {
            return Err(DspError::InvalidDimensions {
                channels: channels.len(),
                frames,
            });
        }
        Ok(Self {
            sample_rate,
            channels,
        })
    }

    /// Construct from interleaved samples (`[L0, R0, L1, R1, ...]`).
    pub fn from_interleaved(
        sample_rate: u32,
        num_channels: usize,
        interleaved: &[f32],
    ) -> Result<Self, DspError> {
        if sample_rate == 0 {
            return Err(DspError::InvalidSampleRate(sample_rate));
        }
        if num_channels == 0 || !interleaved.len().is_multiple_of(num_channels) {
            return Err(DspError::InvalidDimensions {
                channels: num_channels,
                frames: interleaved.len() / num_channels.max(1),
            });
        }
        let frames = interleaved.len() / num_channels;
        let mut channels = vec![vec![0.0_f32; frames]; num_channels];
        for (frame_idx, frame) in interleaved.chunks_exact(num_channels).enumerate() {
            for ch in 0..num_channels {
                channels[ch][frame_idx] = frame[ch];
            }
        }
        Ok(Self {
            sample_rate,
            channels,
        })
    }

    /// Convert to interleaved sample vector.
    pub fn to_interleaved(&self) -> Vec<f32> {
        let ch_count = self.num_channels();
        let frames = self.num_frames();
        let mut out = vec![0.0_f32; ch_count * frames];
        for i in 0..frames {
            for ch in 0..ch_count {
                out[i * ch_count + ch] = self.channels[ch][i];
            }
        }
        out
    }

    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    #[inline]
    pub fn num_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    #[inline]
    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    /// Convert any channel count to stereo (`2` channels).
    pub fn to_stereo(&self) -> Self {
        let frames = self.num_frames();
        let (left, right) = match self.num_channels() {
            0 => (vec![0.0; frames], vec![0.0; frames]),
            1 => (self.channels[0].clone(), self.channels[0].clone()),
            _ => (self.channels[0].clone(), self.channels[1].clone()),
        };
        Self {
            sample_rate: self.sample_rate,
            channels: vec![left, right],
        }
    }

    /// Convert any channel count to a mono signal (equal-weight channel average).
    pub fn to_mono_vec(&self) -> Vec<f32> {
        let ch_count = self.num_channels();
        let frames = self.num_frames();
        if ch_count == 0 || frames == 0 {
            return Vec::new();
        }
        if ch_count == 1 {
            return self.channels[0].clone();
        }
        let scale = 1.0_f32 / ch_count as f32;
        let mut mono = vec![0.0_f32; frames];
        for ch in &self.channels {
            for (dst, &s) in mono.iter_mut().zip(ch.iter()) {
                *dst += s * scale;
            }
        }
        mono
    }

    /// Sanitize NaN/Inf samples, count clipped samples (`|x| >= 0.999`),
    /// and remove DC offset using a 15 Hz 1st-order high-pass filter (`f64` state).
    /// Returns `(sanitized_non_finite, clipped_count, dc_before, dc_after)`.
    pub fn sanitize_and_remove_dc(&mut self) -> (usize, usize, f32, f32) {
        let sr = self.sample_rate.max(1) as f64;
        let frames = self.num_frames();
        if frames == 0 {
            return (0, 0, 0.0, 0.0);
        }

        let mut sanitized = 0usize;
        let mut clipped = 0usize;
        let mut max_dc_before = 0.0_f64;
        let mut max_dc_after = 0.0_f64;

        // 1st-order DC blocker pole: R = exp(-2 * pi * 15 / fs)
        let r = (-2.0 * std::f64::consts::PI * 15.0 / sr).exp();

        for ch in &mut self.channels {
            let mut sum_before = 0.0_f64;
            for s in ch.iter_mut() {
                if !s.is_finite() {
                    *s = 0.0;
                    sanitized += 1;
                } else {
                    if s.abs() >= 0.999 {
                        clipped += 1;
                    }
                    // Hard safety clamp against corrupted float files (e.g., 1e20)
                    if s.abs() > 8.0 {
                        *s = s.clamp(-8.0, 8.0);
                        sanitized += 1;
                    }
                }
                sum_before += *s as f64;
            }
            let mean_before = sum_before / frames as f64;
            if mean_before.abs() > max_dc_before {
                max_dc_before = mean_before.abs();
            }

            // Subtract static mean then run DC-blocking HPF to eliminate drifting DC as well.
            let mut x_prev = 0.0_f64;
            let mut y_prev = 0.0_f64;
            let mut sum_after = 0.0_f64;
            for s in ch.iter_mut() {
                let x = (*s as f64) - mean_before;
                let y = x - x_prev + r * y_prev;
                x_prev = x;
                y_prev = y;
                *s = y as f32;
                sum_after += y;
            }
            let mean_after = (sum_after / frames as f64).abs();
            if mean_after > max_dc_after {
                max_dc_after = mean_after;
            }
        }

        (sanitized, clipped, max_dc_before as f32, max_dc_after as f32)
    }

    /// Measure absolute linear sample peak across all channels.
    pub fn sample_peak(&self) -> f32 {
        let mut peak = 0.0_f32;
        for ch in &self.channels {
            for &s in ch {
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
            }
        }
        peak
    }

    /// Measure sample peak in dBFS.
    pub fn peak_dbfs(&self) -> f32 {
        linear_to_db(self.sample_peak())
    }

    /// Measure overall RMS amplitude across all channels.
    pub fn rms(&self) -> f32 {
        let total_samples = self.num_channels() * self.num_frames();
        if total_samples == 0 {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        for ch in &self.channels {
            for &s in ch {
                let d = s as f64;
                sum_sq += d * d;
            }
        }
        (sum_sq / total_samples as f64).sqrt() as f32
    }

    /// Scale all samples by a linear gain multiplier.
    pub fn apply_gain_linear(&mut self, gain: f32) {
        for ch in &mut self.channels {
            for s in ch.iter_mut() {
                *s *= gain;
            }
        }
    }

    /// Pad or truncate buffer to an exact frame length.
    pub fn resize_frames(&mut self, target_frames: usize) {
        for ch in &mut self.channels {
            ch.resize(target_frames, 0.0);
        }
    }

    /// Compute CRC32 checksum over all planar IEEE-754 little-endian sample bytes.
    pub fn crc32(&self) -> u32 {
        let mut hasher = crc32fast::Hasher::new();
        for ch in &self.channels {
            for &s in ch {
                hasher.update(&s.to_le_bytes());
            }
        }
        hasher.finalize()
    }
}
