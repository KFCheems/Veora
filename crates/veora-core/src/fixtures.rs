use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use veora_dsp::{export_wav, AudioBuffer, WavBitDepth, INTERNAL_SAMPLE_RATE};

use crate::CoreError;

pub struct DemoFixtures {
    pub song_path: PathBuf,
    pub reference_vocal_path: PathBuf,
}

/// Generate realistic multi-harmonic stereo studio demo fixtures at 48 kHz:
/// - `veora_demo_song.wav`: 8-second stereo mix with warm chordal synth/piano backing and
///   centered sung vibrato melody spanning a musical phrase (D4–A4).
/// - `veora_demo_reference.wav`: 6-second dry vocal reference with brighter formant balance
///   and higher median pitch (F4–B4) for immediate end-to-end voice conversion auditioning.
pub fn generate_studio_demo_fixtures(out_dir: &Path) -> Result<DemoFixtures, CoreError> {
    std::fs::create_dir_all(out_dir)?;
    let song_path = out_dir.join("veora_demo_song.wav");
    let reference_vocal_path = out_dir.join("veora_demo_reference.wav");

    let sr = INTERNAL_SAMPLE_RATE as f32;

    // 1. Build 8-second stereo demo song.
    let song_frames = (INTERNAL_SAMPLE_RATE * 8) as usize;
    let mut mix_l = vec![0.0_f32; song_frames];
    let mut mix_r = vec![0.0_f32; song_frames];

    // Melody phrases: (start_sec, end_sec, freq_hz)
    let melody: &[(f32, f32, f32)] = &[
        (0.45, 1.35, 293.66), // D4
        (1.40, 2.25, 329.63), // E4
        (2.30, 3.30, 349.23), // F4
        (3.45, 4.40, 440.00), // A4
        (4.55, 5.45, 392.00), // G4
        (5.50, 6.40, 349.23), // F4
        (6.45, 7.55, 293.66), // D4
    ];

    // Chord backing (Dm7 - G7 - Cmaj7 - A7) panned wide in stereo.
    let chords: &[(f32, f32, [f32; 3])] = &[
        (0.0, 2.0, [146.83, 174.61, 220.00]),
        (2.0, 4.0, [196.00, 246.94, 293.66]),
        (4.0, 6.0, [130.81, 164.81, 246.94]),
        (6.0, 8.0, [110.00, 164.81, 220.00]),
    ];

    let mut phase_v = 0.0_f32;
    for i in 0..song_frames {
        let t = i as f32 / sr;

        // Stereo warm backing pad + soft pulsing bass.
        let mut bl = 0.0_f32;
        let mut br = 0.0_f32;
        for &(s, e, notes) in chords {
            if t >= s && t < e {
                let local = t - s;
                let env = ((local / 0.08).min(1.0)) * (((e - t) / 0.14).min(1.0));
                let lfo_l = 0.5 + 0.5 * (2.0 * PI * 0.4 * t).sin();
                let lfo_r = 0.5 + 0.5 * (2.0 * PI * 0.4 * t + 1.8).sin();
                bl += env
                    * (0.09 * (2.0 * PI * notes[0] * t).sin()
                        + 0.06 * lfo_l * (2.0 * PI * notes[1] * t).sin()
                        + 0.04 * (2.0 * PI * notes[2] * 2.0 * t).sin());
                br += env
                    * (0.09 * (2.0 * PI * notes[0] * 1.003 * t).sin()
                        + 0.06 * lfo_r * (2.0 * PI * notes[2] * t).sin()
                        + 0.04 * (2.0 * PI * notes[1] * 2.0 * t).sin());
            }
        }
        // Subtle rhythmic kick pulse every 0.5 s for realistic dynamic energy.
        let beat = t % 0.5;
        let kick = if beat < 0.16 {
            let k_f = 55.0 + 90.0 * (-beat * 32.0).exp();
            0.14 * (-beat * 22.0).exp() * (2.0 * PI * k_f * beat).sin()
        } else {
            0.0
        };

        // Centered harmonic vocal with gentle vibrato and formant-like spectral shaping.
        let mut vocal = 0.0_f32;
        for &(s, e, freq) in melody {
            if t >= s && t < e {
                let local = t - s;
                let env = ((local / 0.045).min(1.0)) * (((e - t) / 0.075).min(1.0));
                let vib = 1.0 + 0.008 * (2.0 * PI * 5.2 * t).sin();
                phase_v += 2.0 * PI * freq * vib / sr;
                // Formant-colored harmonics mimicking sung vowel "/a/".
                let h = 0.42 * phase_v.sin()
                    + 0.28 * (2.0 * phase_v).sin()
                    + 0.18 * (3.0 * phase_v).sin()
                    + 0.10 * (4.0 * phase_v).sin()
                    + 0.05 * (6.0 * phase_v).sin();
                vocal = env * 0.45 * h;
            }
        }

        mix_l[i] = vocal + bl + kick;
        mix_r[i] = vocal + br + kick * 0.96;
    }

    let song_buf = AudioBuffer::from_planar(INTERNAL_SAMPLE_RATE, vec![mix_l, mix_r])?;
    export_wav(&song_buf, &song_path, WavBitDepth::Float32, INTERNAL_SAMPLE_RATE)?;

    // 2. Build 6-second dry reference vocal with distinct brighter timbre & higher pitch center.
    let ref_frames = (INTERNAL_SAMPLE_RATE * 6) as usize;
    let mut ref_l = vec![0.0_f32; ref_frames];
    let ref_notes: &[(f32, f32, f32)] = &[
        (0.25, 1.4, 349.23), // F4
        (1.5, 2.7, 392.00),  // G4
        (2.8, 4.1, 440.00),  // A4
        (4.2, 5.6, 493.88),  // B4
    ];
    let mut phase_r = 0.0_f32;
    for (i, slot) in ref_l.iter_mut().enumerate().take(ref_frames) {
        let t = i as f32 / sr;
        let mut s_val = 0.0_f32;
        for &(s, e, freq) in ref_notes {
            if t >= s && t < e {
                let local = t - s;
                let env = ((local / 0.05).min(1.0)) * (((e - t) / 0.08).min(1.0));
                let vib = 1.0 + 0.006 * (2.0 * PI * 5.8 * t).sin();
                phase_r += 2.0 * PI * freq * vib / sr;
                // Brighter upper-harmonic reference voice ("/i/" & "/e/" brilliance).
                let h = 0.25 * phase_r.sin()
                    + 0.26 * (2.0 * phase_r).sin()
                    + 0.24 * (3.0 * phase_r).sin()
                    + 0.16 * (5.0 * phase_r).sin()
                    + 0.12 * (7.0 * phase_r).sin();
                s_val = env * 0.42 * h;
            }
        }
        *slot = s_val;
    }

    let ref_buf = AudioBuffer::from_planar(INTERNAL_SAMPLE_RATE, vec![ref_l.clone(), ref_l])?;
    export_wav(
        &ref_buf,
        &reference_vocal_path,
        WavBitDepth::Float32,
        INTERNAL_SAMPLE_RATE,
    )?;

    Ok(DemoFixtures {
        song_path,
        reference_vocal_path,
    })
}
