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
