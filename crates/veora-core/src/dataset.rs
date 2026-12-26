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

/// Manually prune user-rejected slices out of a curated dataset's `slices/` directory before
/// submitting to remote GPU `/v1/train`.
///
/// Security: every path in `excluded_slice_paths` must be an existing file strictly inside the
/// manifest's canonical `slices_dir` and registered in `exported_slice_paths` (blocks path
/// traversal). Excluded files are safely moved into `{output_dir}/slices_excluded/` rather than
/// permanently deleted, and `curation_manifest.json` is atomically rewritten with updated metrics.
pub fn prune_curated_dataset_slices(
    manifest_path: &Path,
    excluded_slice_paths: &[String],
) -> Result<DatasetCurationOutcome, CoreError> {
    let raw = fs::read_to_string(manifest_path)?;
    let mut outcome: DatasetCurationOutcome = serde_json::from_str(&raw)?;
    if excluded_slice_paths.is_empty() {
        return Ok(outcome);
    }

    let slices_dir = PathBuf::from(&outcome.slices_dir);
    let canon_slices_dir = fs::canonicalize(&slices_dir).map_err(|e| {
        CoreError::Other(format!(
            "curated slices directory '{}' not accessible: {e}",
            slices_dir.display()
        ))
    })?;
    let excluded_dir = PathBuf::from(&outcome.output_dir).join("slices_excluded");

    let mut exported_index: std::collections::HashMap<PathBuf, usize> =
        std::collections::HashMap::with_capacity(outcome.exported_slice_paths.len());
    for (idx, ep) in outcome.exported_slice_paths.iter().enumerate() {
        if let Ok(canon_ep) = fs::canonicalize(ep) {
            exported_index.insert(canon_ep, idx);
        }
    }

    let mut targets_to_remove: Vec<(usize, PathBuf)> = Vec::new();
    let mut seen_positions = std::collections::HashSet::with_capacity(excluded_slice_paths.len());
    for raw_target in excluded_slice_paths {
        let p = PathBuf::from(raw_target.trim());
        let canon = fs::canonicalize(&p).map_err(|e| {
            CoreError::Other(format!("invalid excluded slice path '{}': {e}", raw_target))
        })?;
        if !canon.starts_with(&canon_slices_dir) || canon == canon_slices_dir {
            return Err(CoreError::Other(format!(
                "refusing to prune path outside curated slices_dir: '{}'",
                raw_target
            )));
        }
        let Some(&pos) = exported_index.get(&canon) else {
            return Err(CoreError::Other(format!(
                "path '{}' is not registered in curated exported_slice_paths",
                raw_target
            )));
        };
        if seen_positions.insert(pos) {
            targets_to_remove.push((pos, canon));
        }
    }

    if targets_to_remove.is_empty() {
        return Ok(outcome);
    }
    if targets_to_remove.len() >= outcome.exported_slice_paths.len() {
        return Err(CoreError::Other(
            "cannot exclude all curated slices; at least 1 clean slice must remain for training"
                .to_string(),
        ));
    }

    fs::create_dir_all(&excluded_dir)?;
    let mut excluded_indices = std::collections::HashSet::with_capacity(targets_to_remove.len());
    for (idx, canon_src) in targets_to_remove {
        let fname = canon_src
            .file_name()
            .ok_or_else(|| CoreError::Other("slice path missing file name".to_string()))?;
        let dest = excluded_dir.join(fname);
        if fs::rename(&canon_src, &dest).is_err() {
            fs::copy(&canon_src, &dest)?;
            fs::remove_file(&canon_src)?;
        }
        excluded_indices.insert(idx);
    }

    // Update exported_slice_paths and corresponding accepted flags in curation.slices
    let mut new_exported = Vec::with_capacity(outcome.exported_slice_paths.len());
    for (i, path_str) in outcome.exported_slice_paths.iter().enumerate() {
        if !excluded_indices.contains(&i) {
            new_exported.push(path_str.clone());
        }
    }
    outcome.exported_slice_paths = new_exported;

    let mut accepted_cursor = 0usize;
    let mut kept_dur = 0.0_f32;
    let mut snr_sum = 0.0_f32;
    let mut sim_sum = 0.0_f32;
    let mut kept_count = 0usize;
    for slice in &mut outcome.curation.slices {
        if slice.accepted {
            if excluded_indices.contains(&accepted_cursor) {
                slice.accepted = false;
            } else {
                kept_dur += slice.duration_sec;
                snr_sum += slice.snr_db;
                sim_sum += slice.speaker_similarity;
                kept_count += 1;
            }
            accepted_cursor += 1;
        }
    }
    outcome.curation.accepted_slices = kept_count;
    outcome.curation.rejected_slices = outcome
        .curation
        .candidate_slices
        .saturating_sub(kept_count);
    outcome.curation.accepted_duration_sec = kept_dur;
    outcome.curation.mean_snr_db = if kept_count > 0 {
        snr_sum / kept_count as f32
    } else {
        0.0
    };
    outcome.curation.mean_speaker_similarity = if kept_count > 0 {
        sim_sum / kept_count as f32
    } else {
        0.0
    };

    let manifest_parent = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp_manifest = manifest_parent.join(format!(
        ".curation_manifest.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let serialized = serde_json::to_string_pretty(&outcome)?;
    if let Err(e) = fs::write(&tmp_manifest, serialized) {
        let _ = fs::remove_file(&tmp_manifest);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&tmp_manifest, manifest_path) {
        let _ = fs::remove_file(&tmp_manifest);
        return Err(e.into());
    }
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

        // Test manual slice pruning with duplicate input entries (idempotent, atomic manifest, zero .tmp leftovers)
        let to_prune = outcome.exported_slice_paths[0].clone();
        let pruned = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &[to_prune.clone(), to_prune.clone()],
        )
        .unwrap();
        assert_eq!(pruned.exported_slice_paths.len(), 2);
        assert_eq!(pruned.curation.accepted_slices, 2);
        let leftover_tmps: Vec<_> = fs::read_dir(&out_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "atomic manifest rewrite must leave zero .tmp files");
        assert!(!Path::new(&to_prune).exists(), "pruned slice must be moved out of slices/");
        let moved = out_dir
            .join("slices_excluded")
            .join(Path::new(&to_prune).file_name().unwrap());
        assert!(moved.is_file(), "pruned slice should be preserved in slices_excluded/");

        // Persisted manifest on disk must match
        let reloaded: DatasetCurationOutcome =
            serde_json::from_str(&fs::read_to_string(&outcome.manifest_path).unwrap()).unwrap();
        assert_eq!(reloaded.curation.accepted_slices, 2);
        assert_eq!(reloaded.exported_slice_paths.len(), 2);

        // Red-team: path traversal outside slices_dir must be rejected and leave external file intact
        let outside_file = tmp.join("secret_outside.wav");
        fs::write(&outside_file, b"do-not-touch").unwrap();
        let err = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &[outside_file.to_string_lossy().into_owned()],
        )
        .expect_err("path outside slices_dir must be rejected");
        assert!(err.to_string().contains("outside curated slices_dir"));
        assert!(outside_file.is_file());

        // Red-team: refusing to prune all remaining slices
        let err_all = prune_curated_dataset_slices(
            Path::new(&outcome.manifest_path),
            &pruned.exported_slice_paths,
        )
        .expect_err("pruning all slices must be rejected");
        assert!(err_all.to_string().contains("at least 1 clean slice"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
