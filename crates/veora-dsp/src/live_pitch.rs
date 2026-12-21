//! Zero-allocation O(1) per-sample dual-grain pitch shifter for Layer 0 (0 ms) physical preview.
//!
//! When the user drags a pitch ribbon, summons a diatonic harmony twin, or auditions live edits
//! before the warm GPU neural tile finishes crystallizing, `LivePitchShifter` delivers smooth,
//! artifact-minimized real-time pitch shifting with zero heap allocations on the audio thread.

use std::f32::consts::PI;

const BUF_LEN: usize = 8192; // power of two (~170 ms @ 48 kHz)

#[inline]
fn hermite_read(buf: &[f32; BUF_LEN], write_pos: usize, delay_samples: f32) -> f32 {
    let clamped = delay_samples.clamp(2.0, (BUF_LEN - 4) as f32);
    let ip = clamped.floor() as usize;
    let frac = clamped - ip as f32;
    let mask = BUF_LEN - 1;
    let i0 = (write_pos + BUF_LEN - ip + 1) & mask;
    let i1 = (write_pos + BUF_LEN - ip) & mask;
    let i2 = (write_pos + BUF_LEN - ip - 1) & mask;
    let i3 = (write_pos + BUF_LEN - ip - 2) & mask;
    let y0 = buf[i0];
    let y1 = buf[i1];
    let y2 = buf[i2];
    let y3 = buf[i3];
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

pub struct LivePitchShifter {
    buf: Box<[f32; BUF_LEN]>,
    write_pos: usize,
    grain_len: f32,
    phase: f32,
    smooth_ratio: f32,
    smooth_coeff: f32,
}

impl LivePitchShifter {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f32;
        let grain_len = (sr * 0.040).clamp(512.0, 3072.0); // 40 ms grain @ 48 kHz = 1920 samples
        let smooth_coeff = 1.0 - (-1.0 / (sr * 0.012)).exp();
        Self {
            buf: Box::new([0.0; BUF_LEN]),
            write_pos: 0,
            grain_len,
            phase: 0.0,
            smooth_ratio: 1.0,
            smooth_coeff,
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
        self.phase = 0.0;
        self.smooth_ratio = 1.0;
    }

    /// Pitch-shift one mono sample by `target_ratio` (`0.5` octave down .. `2.0` octave up).
    #[inline]
    pub fn process_sample(&mut self, input: f32, target_ratio: f32) -> f32 {
        let clamped_ratio = target_ratio.clamp(0.45, 2.25);
        self.smooth_ratio += (clamped_ratio - self.smooth_ratio) * self.smooth_coeff;

        self.buf[self.write_pos] = input;
        if (self.smooth_ratio - 1.0).abs() < 0.003 {
            self.write_pos = (self.write_pos + 1) & (BUF_LEN - 1);
            return input;
        }

        // Advance phase in [0, 1) according to (1 - ratio) / grain_len.
        // Dual grains offset by 0.5 crossfade with complementary Hann windows summing to unity.
        let p0 = self.phase;
        let p1 = (self.phase + 0.5).fract();
        let d0 = 4.0 + p0 * self.grain_len;
        let d1 = 4.0 + p1 * self.grain_len;

        let s0 = hermite_read(&self.buf, self.write_pos, d0);
        let s1 = hermite_read(&self.buf, self.write_pos, d1);

        let w0 = 0.5 - 0.5 * (2.0 * PI * p0).cos();
        let w1 = 0.5 - 0.5 * (2.0 * PI * p1).cos();

        let step = (1.0 - self.smooth_ratio) / self.grain_len;
        self.phase = (self.phase + step).rem_euclid(1.0);
        self.write_pos = (self.write_pos + 1) & (BUF_LEN - 1);

        s0 * w0 + s1 * w1
    }
}
