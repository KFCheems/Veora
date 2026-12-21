//! 3D Physical Acoustic Stage & Binaural Wavefield Spatializer.
//!
//! Models Woodworth-Schlosberg interaural time delay (ITD), contralateral head-shadow ILD & LPF,
//! inverse-distance attenuation with atmospheric air absorption, near-field proximity bass boost,
//! and 6-wall 1st-order image-source early reflections — all zero-allocation on the audio thread.

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

const DELAY_BUF_LEN: usize = 8192; // ~170 ms @ 48 kHz
const HEAD_RADIUS_M: f32 = 0.0875;
const SPEED_OF_SOUND_MPS: f32 = 343.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VenuePreset {
    IntimateBooth,
    #[default]
    MidnightStudio,
    ConcertHall,
    GlassCathedral,
    NeonArena,
    OpenVoid,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AcousticVenueParams {
    pub preset: VenuePreset,
    pub room_width_m: f32,
    pub room_depth_m: f32,
    pub room_height_m: f32,
    /// Mean wall energy absorption (`0.05..=0.98`).
    pub wall_absorption: f32,
    /// Late FDN RT60 decay time in seconds (`0.25..=6.0`).
    pub decay_seconds: f32,
    /// High-frequency damping for late FDN diffusion (`0.05..=0.85`).
    pub damping: f32,
    /// High-frequency air clarity (`0.0..=1.0`).
    pub air_openness: f32,
    /// Stereo spread of backing accompaniment (`0.0..=1.4`).
    pub backing_width: f32,
    /// Virtual distance of the accompaniment stage in meters (`0.5..=12.0`).
    pub backing_distance_m: f32,
}

impl Default for AcousticVenueParams {
    fn default() -> Self {
        Self::from_preset(VenuePreset::MidnightStudio)
    }
}

impl AcousticVenueParams {
    pub fn from_preset(preset: VenuePreset) -> Self {
        match preset {
            VenuePreset::IntimateBooth => Self {
                preset,
                room_width_m: 3.4,
                room_depth_m: 3.8,
                room_height_m: 2.6,
                wall_absorption: 0.72,
                decay_seconds: 0.42,
                damping: 0.52,
                air_openness: 0.85,
                backing_width: 0.92,
                backing_distance_m: 1.8,
            },
            VenuePreset::MidnightStudio => Self {
                preset,
                room_width_m: 7.5,
                room_depth_m: 9.0,
                room_height_m: 3.6,
                wall_absorption: 0.45,
                decay_seconds: 1.15,
                damping: 0.34,
                air_openness: 0.90,
                backing_width: 1.05,
                backing_distance_m: 2.6,
            },
            VenuePreset::ConcertHall => Self {
                preset,
                room_width_m: 19.0,
                room_depth_m: 26.0,
                room_height_m: 13.0,
                wall_absorption: 0.24,
                decay_seconds: 2.35,
                damping: 0.28,
                air_openness: 0.82,
                backing_width: 1.18,
                backing_distance_m: 5.5,
            },
            VenuePreset::GlassCathedral => Self {
                preset,
                room_width_m: 24.0,
                room_depth_m: 38.0,
                room_height_m: 21.0,
                wall_absorption: 0.14,
                decay_seconds: 4.10,
                damping: 0.16,
                air_openness: 0.96,
                backing_width: 1.25,
                backing_distance_m: 7.5,
            },
            VenuePreset::NeonArena => Self {
                preset,
                room_width_m: 32.0,
                room_depth_m: 44.0,
                room_height_m: 16.0,
                wall_absorption: 0.28,
                decay_seconds: 2.95,
                damping: 0.38,
                air_openness: 0.78,
                backing_width: 1.32,
                backing_distance_m: 8.5,
            },
            VenuePreset::OpenVoid => Self {
                preset,
                room_width_m: 40.0,
                room_depth_m: 40.0,
                room_height_m: 25.0,
                wall_absorption: 0.94,
                decay_seconds: 3.40,
                damping: 0.12,
                air_openness: 1.0,
                backing_width: 1.15,
                backing_distance_m: 4.5,
            },
        }
    }
}

/// Autonomous spatial motion choreography running zero-allocation on the real-time audio thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ChoreographyMode {
    #[default]
    Static,
    SlowOrbit,
    BreathingSway,
    ChorusSurge,
}

impl ChoreographyMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::SlowOrbit => "Orbit",
            Self::BreathingSway => "Sway",
            Self::ChorusSurge => "Surge",
        }
    }
}

/// 3D stage coordinates in meters relative to listener head at `(0.0, 0.0, 0.0)`.
/// `x`: left (`-`) / right (`+`); `y`: behind (`-`) / forward (`+`); `z`: height (`-` down / `+` up).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StagePosition {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Default for StagePosition {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 1.1,
            z: 0.0,
        }
    }
}

impl StagePosition {
    pub fn distance(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z)
            .sqrt()
            .max(0.25)
    }

    pub fn clamped(self) -> Self {
        Self {
            x: self.x.clamp(-6.5, 6.5),
            y: self.y.clamp(0.35, 9.0),
            z: self.z.clamp(-1.5, 4.0),
        }
    }

    /// Apply autonomous zero-allocation stage choreography relative to anchor position.
    #[inline]
    pub fn animated(self, mode: ChoreographyMode, time_sec: f32, energy_rank: f32) -> Self {
        match mode {
            ChoreographyMode::Static => self.clamped(),
            ChoreographyMode::SlowOrbit => {
                let cx = 0.0_f32;
                let cy = 1.45_f32;
                let dx = self.x - cx;
                let dy = self.y - cy;
                let r = (dx * dx + dy * dy).sqrt().max(0.85);
                let base_ang = dy.atan2(dx);
                let ang = base_ang + 2.0 * PI * 0.14 * time_sec;
                Self {
                    x: cx + r * ang.cos(),
                    y: cy + r * ang.sin() * 0.72 + 0.35,
                    z: self.z + 0.12 * (2.0 * PI * 0.07 * time_sec).sin(),
                }
                .clamped()
            }
            ChoreographyMode::BreathingSway => Self {
                x: self.x + 0.55 * (2.0 * PI * 0.22 * time_sec).sin(),
                y: self.y + 0.25 * (2.0 * PI * 0.11 * time_sec).sin(),
                z: self.z + 0.08 * (2.0 * PI * 0.18 * time_sec).cos(),
            }
            .clamped(),
            ChoreographyMode::ChorusSurge => {
                let surge = ((energy_rank - 0.45) / 0.55).clamp(0.0, 1.0);
                let breathe = 0.14 * (2.0 * PI * 0.20 * time_sec).sin();
                Self {
                    x: self.x * (1.0 - 0.28 * surge) + breathe * 0.6,
                    y: (self.y - 0.65 * surge).max(0.55) + breathe * 0.4,
                    z: self.z + 0.12 * surge,
                }
                .clamped()
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EarlyReflectionRay {
    pub wall: &'static str,
    pub delay_ms: f32,
    pub gain: f32,
    /// Normalized stereo pan (`-1.0` hard left .. `+1.0` hard right).
    pub pan: f32,
}

/// Compute 6 first-order image-source wall reflections for a 3D source inside a rectangular venue.
pub fn compute_image_source_rays(
    pos: StagePosition,
    venue: &AcousticVenueParams,
) -> [EarlyReflectionRay; 6] {
    let p = pos.clamped();
    let hw = (venue.room_width_m * 0.5).max(1.2);
    let hd = (venue.room_depth_m * 0.5).max(1.5);
    let hh = (venue.room_height_m * 0.5).max(1.2);
    let refl = (1.0 - venue.wall_absorption.clamp(0.05, 0.98)).clamp(0.02, 0.95);
    let direct_d = p.distance();

    let make_ray = |wall: &'static str, ix: f32, iy: f32, iz: f32| -> EarlyReflectionRay {
        let d = (ix * ix + iy * iy + iz * iz).sqrt().max(direct_d + 0.1);
        let delay_ms = (((d - direct_d) / SPEED_OF_SOUND_MPS) * 1000.0).clamp(1.2, 160.0);
        let gain = (refl * (direct_d / d).clamp(0.06, 0.72) * 0.42).clamp(0.0, 0.55);
        let pan = (ix / (ix.abs() + iy.abs() + 0.5)).clamp(-1.0, 1.0);
        EarlyReflectionRay {
            wall,
            delay_ms,
            gain,
            pan,
        }
    };

    [
        make_ray("left", -2.0 * hw - p.x, p.y, p.z),
        make_ray("right", 2.0 * hw - p.x, p.y, p.z),
        make_ray("front", p.x, 2.0 * hd - p.y, p.z),
        make_ray("back", p.x, -2.0 * hd - p.y, p.z),
        make_ray("floor", p.x, p.y, -2.0 * hh - p.z),
        make_ray("ceiling", p.x, p.y, 2.0 * hh - p.z),
    ]
}

#[inline]
fn cubic_hermite_read(buf: &[f32; DELAY_BUF_LEN], write_pos: usize, delay_samples: f32) -> f32 {
    let clamped = delay_samples.clamp(1.0, (DELAY_BUF_LEN - 4) as f32);
    let int_part = clamped.floor() as usize;
    let frac = clamped - int_part as f32;
    let mask = DELAY_BUF_LEN - 1;
    let i0 = (write_pos + DELAY_BUF_LEN - int_part + 1) & mask;
    let i1 = (write_pos + DELAY_BUF_LEN - int_part) & mask;
    let i2 = (write_pos + DELAY_BUF_LEN - int_part - 1) & mask;
    let i3 = (write_pos + DELAY_BUF_LEN - int_part - 2) & mask;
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

/// Zero-allocation per-actor binaural wavefield spatializer with ITD, ILD, head shadow,
/// air absorption, near-field proximity effect, and 6-wall image-source early reflections.
pub struct BinauralActorSpatializer {
    sample_rate: f32,
    delay: Box<[f32; DELAY_BUF_LEN]>,
    write_pos: usize,
    smooth_coeff: f32,
    sx: f32,
    sy: f32,
    sz: f32,
    // 1-pole state filters for head shadow (L/R), air absorption, and proximity bass.
    air_lp: f32,
    shadow_l_lp: f32,
    shadow_r_lp: f32,
    prox_lp: f32,
    cached_rays: [EarlyReflectionRay; 6],
    ray_update_counter: u32,
    last_ray_x: f32,
    last_ray_y: f32,
    last_ray_z: f32,
    last_preset: VenuePreset,
}

impl BinauralActorSpatializer {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1) as f32;
        let smooth_coeff = 1.0 - (-1.0 / (sr * 0.010)).exp(); // 10 ms zipper-free motion
        let default_pos = StagePosition::default();
        let default_venue = AcousticVenueParams::default();
        Self {
            sample_rate: sr,
            delay: Box::new([0.0; DELAY_BUF_LEN]),
            write_pos: 0,
            smooth_coeff,
            sx: default_pos.x,
            sy: default_pos.y,
            sz: default_pos.z,
            air_lp: 0.0,
            shadow_l_lp: 0.0,
            shadow_r_lp: 0.0,
            prox_lp: 0.0,
            cached_rays: compute_image_source_rays(default_pos, &default_venue),
            ray_update_counter: 0,
            last_ray_x: default_pos.x,
            last_ray_y: default_pos.y,
            last_ray_z: default_pos.z,
            last_preset: default_venue.preset,
        }
    }

    pub fn reset(&mut self) {
        self.delay.fill(0.0);
        self.write_pos = 0;
        self.air_lp = 0.0;
        self.shadow_l_lp = 0.0;
        self.shadow_r_lp = 0.0;
        self.prox_lp = 0.0;
    }

    /// Spatialize one mono vocal sample at `target_pos` inside `venue`.
    /// Returns `(direct_plus_early_l, direct_plus_early_r, late_reverb_send)`.
    #[inline]
    pub fn process_sample(
        &mut self,
        mono_in: f32,
        target_pos: StagePosition,
        venue: &AcousticVenueParams,
    ) -> (f32, f32, f32) {
        let tp = target_pos.clamped();
        let c = self.smooth_coeff;
        self.sx += (tp.x - self.sx) * c;
        self.sy += (tp.y - self.sy) * c;
        self.sz += (tp.z - self.sz) * c;

        let dist = (self.sx * self.sx + self.sy * self.sy + self.sz * self.sz)
            .sqrt()
            .max(0.25);

        // Air absorption lowpass (distance + venue openness).
        let air_cutoff = (18_500.0 / (1.0 + 0.14 * (dist - 0.5).max(0.0)))
            * (0.65 + 0.35 * venue.air_openness.clamp(0.0, 1.0));
        let air_a = (1.0 - (-2.0 * PI * air_cutoff.clamp(1800.0, 20_000.0) / self.sample_rate).exp())
            .clamp(0.05, 1.0);
        self.air_lp += (mono_in - self.air_lp) * air_a;

        // Near-field proximity bass warmth when the vocalist stands close (< 0.85 m).
        let prox_a = 1.0 - (-2.0 * PI * 210.0 / self.sample_rate).exp();
        self.prox_lp += (self.air_lp - self.prox_lp) * prox_a;
        let prox_amount = ((0.85 - dist) / 0.60).clamp(0.0, 1.0) * 0.42;
        let conditioned = self.air_lp + self.prox_lp * prox_amount;

        // Write conditioned sample into shared fractional delay buffer.
        self.delay[self.write_pos] = conditioned;

        // Woodworth-Schlosberg ITD & azimuth angle (-pi/2 left .. +pi/2 right).
        let sin_az = (self.sx / dist).clamp(-1.0, 1.0);
        let theta = sin_az.asin();
        let itd_sec = (HEAD_RADIUS_M / SPEED_OF_SOUND_MPS) * (theta + theta.sin());
        let itd_samples = itd_sec * self.sample_rate;
        let base_delay = 36.0;
        let (delay_l, delay_r) = if itd_samples >= 0.0 {
            // Source is on the RIGHT: right ear receives first, left ear delayed.
            (base_delay + itd_samples.abs(), base_delay)
        } else {
            // Source is on the LEFT: left ear receives first, right ear delayed.
            (base_delay, base_delay + itd_samples.abs())
        };

        let raw_l = cubic_hermite_read(&self.delay, self.write_pos, delay_l);
        let raw_r = cubic_hermite_read(&self.delay, self.write_pos, delay_r);

        // Contralateral head-shadow lowpass (far ear loses high frequencies).
        let shadow_strength = sin_az.abs();
        let shadow_cut = 16_500.0 - shadow_strength * 11_800.0;
        let shadow_a = (1.0 - (-2.0 * PI * shadow_cut.clamp(2200.0, 18_000.0) / self.sample_rate).exp())
            .clamp(0.06, 1.0);
        self.shadow_l_lp += (raw_l - self.shadow_l_lp) * shadow_a;
        self.shadow_r_lp += (raw_r - self.shadow_r_lp) * shadow_a;

        let ear_l = if sin_az > 0.0 {
            raw_l * (1.0 - shadow_strength * 0.62) + self.shadow_l_lp * (shadow_strength * 0.62)
        } else {
            raw_l
        };
        let ear_r = if sin_az < 0.0 {
            raw_r * (1.0 - shadow_strength * 0.62) + self.shadow_r_lp * (shadow_strength * 0.62)
        } else {
            raw_r
        };

        // Smooth inverse-distance gain + elevation whisper attenuation + ILD.
        let dist_gain = (1.0 / (0.65 + 0.35 * dist)).clamp(0.28, 1.25);
        let elev_atten = 1.0 - (self.sz.abs() * 0.05).clamp(0.0, 0.16);
        let ild_l = (1.0 - sin_az * 0.34).clamp(0.45, 1.32);
        let ild_r = (1.0 + sin_az * 0.34).clamp(0.45, 1.32);

        let mut out_l = ear_l * dist_gain * elev_atten * ild_l;
        let mut out_r = ear_r * dist_gain * elev_atten * ild_r;

        // Refresh 6-wall image-source rays sparsely (every 64 samples or venue change).
        self.ray_update_counter = self.ray_update_counter.wrapping_add(1);
        if self.ray_update_counter & 63 == 0
            || self.last_preset != venue.preset
            || (self.sx - self.last_ray_x).abs()
                + (self.sy - self.last_ray_y).abs()
                + (self.sz - self.last_ray_z).abs()
                > 0.04
        {
            self.cached_rays = compute_image_source_rays(
                StagePosition {
                    x: self.sx,
                    y: self.sy,
                    z: self.sz,
                },
                venue,
            );
            self.last_ray_x = self.sx;
            self.last_ray_y = self.sy;
            self.last_ray_z = self.sz;
            self.last_preset = venue.preset;
        }

        // Sum 6-wall early reflection taps (zero allocations).
        let ms_to_samp = self.sample_rate * 0.001;
        for ray in &self.cached_rays {
            let tap = cubic_hermite_read(&self.delay, self.write_pos, ray.delay_ms * ms_to_samp);
            let angle = (ray.pan + 1.0) * 0.25 * PI;
            out_l += tap * ray.gain * angle.cos();
            out_r += tap * ray.gain * angle.sin();
        }

        self.write_pos = (self.write_pos + 1) & (DELAY_BUF_LEN - 1);

        // Late diffuse reverb send grows smoothly with stage distance and wall reflectivity.
        let refl = (1.0 - venue.wall_absorption.clamp(0.05, 0.98)).clamp(0.04, 0.96);
        let late_send = conditioned * ((0.14 + 0.16 * (dist - 0.5).clamp(0.0, 6.0)) * refl).clamp(0.04, 0.85);
        (out_l, out_r, late_send)
    }
}
