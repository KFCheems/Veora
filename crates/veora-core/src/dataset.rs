//! Batch raw-audio dataset curation & purified training-slice exporter.
//!
//! Accepts a list of audio files and/or directories, decodes and normalizes them to 48 kHz,
//! runs `veora_dsp::curate_speaker_slices` (VAD slicing + SNR/clipping hygiene + dominant-speaker
//! voiceprint clustering), writes clean 24-bit WAV slices ready for RVC v2 studio training,
//! emits `curation_manifest.json`, and optionally distills a quick `.vvoice` preview capsule.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use veora_dsp::{
    curate_speaker_slices, decode_audio_file, export_wav, resample_buffer, AudioBuffer,
    CurationConfig, CurationReport, WavBitDepth, INTERNAL_SAMPLE_RATE,
};
use veora_nn::{distill_voice_capsule, DistillationReport};

use crate::CoreError;

const AUDIO_EXTS: &[&str] = &["wav", "flac", "mp3", "ogg", "m4a", "aac"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetCurationOutcome {
    pub voice_name: String,
    pub output_dir: String,
    pub slices_dir: String,
    pub manifest_path: String,
    pub exported_slice_paths: Vec<String>,
    pub vvoice_capsule_path: Option<String>,
    pub vvoice_report: Option<DistillationReport>,
    pub curation: CurationReport,
}

fn collect_audio_files(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            if let Ok(entries) = fs::read_dir(p) {
                let mut sub: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|ent| ent.path()))
                    .filter(|path| {
                        path.is_file()
                            && path
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|ext| {
                                    AUDIO_EXTS.iter().any(|&ok| ok.eq_ignore_ascii_case(ext))
                                })
                    })
                    .collect();
                sub.sort();
                files.extend(sub);
            }
        }
    }
    files
}

fn concat_top_slices(slices: &[AudioBuffer], max_seconds: f32) -> Result<AudioBuffer, CoreError> {
    let max_frames = (max_seconds * INTERNAL_SAMPLE_RATE as f32).round() as usize;
    let total_frames: usize = slices.iter().map(|s| s.num_frames()).sum();
    let cap = max_frames.min(total_frames);
    let mut left = Vec::with_capacity(cap);
    let mut right = Vec::with_capacity(cap);
    for s in slices {
        let st = s.to_stereo();
        let remaining = max_frames.saturating_sub(left.len());
        if remaining == 0 {
            break;
        }
        let take = st.num_frames().min(remaining);
        left.extend_from_slice(&st.channels[0][..take]);
        right.extend_from_slice(&st.channels[1][..take]);
    }
    Ok(AudioBuffer::from_planar(
        INTERNAL_SAMPLE_RATE,
        vec![left, right],
    )?)
}

/// Batch-curate raw audio files/folders into purified 48 kHz 24-bit training slices + manifest.
pub fn curate_dataset_files(
    inputs: &[PathBuf],
    output_dir: &Path,
    voice_name: &str,
    cfg: &CurationConfig,
    forge_vvoice: bool,
) -> Result<DatasetCurationOutcome, CoreError> {
    let audio_files = collect_audio_files(inputs);
    if audio_files.is_empty() {
        return Err(CoreError::Other(
            "no supported audio files found in input paths".to_string(),
        ));
    }

    let mut decoded_sources = Vec::with_capacity(audio_files.len());
    for path in &audio_files {
        let raw = decode_audio_file(path)?;
        let normalized = if raw.sample_rate != INTERNAL_SAMPLE_RATE {
            resample_buffer(&raw, INTERNAL_SAMPLE_RATE)?
        } else {
            raw
        };
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audio")
            .to_string();
        decoded_sources.push((label, normalized));
    }

    let (accepted_pairs, mut curation) = curate_speaker_slices(&decoded_sources, cfg)?;

    let slices_dir = output_dir.join("slices");
    fs::create_dir_all(&slices_dir)?;

    let mut exported_slice_paths = Vec::with_capacity(accepted_pairs.len());
    let mut accepted_bufs = Vec::with_capacity(accepted_pairs.len());

    for (idx, (meta, buf)) in accepted_pairs.into_iter().enumerate() {
        let sim_pct = (meta.speaker_similarity * 100.0).round() as u32;
        let snr_int = meta.snr_db.round().max(0.0) as u32;
        let fname = format!("{:04}_sim{:03}_snr{:02}.wav", idx + 1, sim_pct, snr_int);
        let out_path = slices_dir.join(fname);
        export_wav(&buf, &out_path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
        exported_slice_paths.push(out_path.to_string_lossy().into_owned());
        accepted_bufs.push(buf);
    }

    let mut vvoice_capsule_path = None;
    let mut vvoice_report = None;
    if forge_vvoice && !accepted_bufs.is_empty() {
        let combined = concat_top_slices(&accepted_bufs, 30.0)?;
        let (capsule, report) = distill_voice_capsule(&combined, voice_name, false)?;
        let safe_name: String = voice_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let cap_path = output_dir.join(format!("{safe_name}.vvoice"));
        capsule.save_to_file(&cap_path)?;
        vvoice_capsule_path = Some(cap_path.to_string_lossy().into_owned());
        vvoice_report = Some(report);
        curation.warnings.push(
            "Distilled .vvoice is a lightweight pure-Rust preview capsule (~62 KB); feed the exported slices/ folder to RVC v2 TITAN-48k for studio-grade vocal cloning."
                .to_string(),
        );
    }

    let manifest_path = output_dir.join("curation_manifest.json");
    let outcome = DatasetCurationOutcome {
        voice_name: voice_name.to_string(),
        output_dir: output_dir.to_string_lossy().into_owned(),
        slices_dir: slices_dir.to_string_lossy().into_owned(),
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        exported_slice_paths,
        vvoice_capsule_path,
        vvoice_report,
        curation,
    };

    fs::write(&manifest_path, serde_json::to_string_pretty(&outcome)?)?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn curates_batch_directory_exports_wavs_manifest_and_vvoice() {
        let tmp = std::env::temp_dir().join(format!("veora_curate_test_{}", uuid::Uuid::new_v4()));
        let in_dir = tmp.join("raw");
        let out_dir = tmp.join("curated");
        fs::create_dir_all(&in_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        let write_tone = |name: &str, f0: f32, harmonics: &[(f32, f32)]| {
            let n = (sr as f32 * 2.1) as usize;
            let samples: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    let mut v = 0.0_f32;
                    for &(m, w) in harmonics {
                        v += w * (2.0 * PI * f0 * m * t).sin();
                    }
                    0.26 * v
                })
                .collect();
            let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
            export_wav(&buf, &in_dir.join(name), WavBitDepth::Int24, sr).unwrap();
        };

        let main_h = [(1.0, 0.55), (2.0, 0.40), (3.0, 0.25), (6.0, 0.18)];
        let other_h = [(1.0, 0.90), (2.0, 0.10)];
        write_tone("01_soprano.wav", 440.0, &main_h);
        write_tone("02_soprano.wav", 466.16, &main_h);
        write_tone("03_soprano.wav", 493.88, &main_h);
        write_tone("04_narrator.wav", 105.0, &other_h);

        let cfg = CurationConfig {
            min_speaker_similarity: 0.78,
            ..Default::default()
        };
        let outcome =
            curate_dataset_files(&[in_dir], &out_dir, "TestStar", &cfg, true).unwrap();

        assert_eq!(outcome.curation.accepted_slices, 3);
        assert_eq!(outcome.curation.rejection_breakdown.off_speaker_outlier, 1);
        assert_eq!(outcome.exported_slice_paths.len(), 3);
        assert!(Path::new(&outcome.manifest_path).is_file());
        let cap_path = outcome.vvoice_capsule_path.as_deref().unwrap();
        assert!(Path::new(cap_path).is_file());
        veora_nn::VoiceDnaCapsule::load_from_file(Path::new(cap_path)).unwrap();

        let _ = fs::remove_dir_all(&tmp);
    }
}
