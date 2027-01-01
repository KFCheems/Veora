//! Smart Cover Production Report & Stem Archive / ZIP Exporter.
//!
//! Packages a completed Mode 1 / Mode 3 vocal cover into a portable studio archive directory
//! (plus an optional RFC-compliant pure-Rust `.zip` file using Store + `crc32fast` streaming
//! with zero extra crate dependencies):
//! - `stems/`: copied master, converted vocal, backing, and optional harmony stems
//! - `cover_report.json`: machine-readable manifest with SHA-256 checksums, sizes, QC & mastering telemetry
//! - `COVER_REPORT.md`: human-readable studio production sheet for DAW remixing & sharing

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use chrono::Utc;
use crc32fast::Hasher as Crc32Hasher;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use veora_dsp::{MasteringQcReport, VocalQualityReport};

use crate::CoreError;

/// Hard cap on total archived bytes across all stems (2 GiB) to prevent disk exhaustion.
const MAX_ARCHIVE_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_LYRICS_ARCHIVE_BYTES: usize = 4 * 1024 * 1024;
const STREAM_BUF_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverArchiveRequest {
    pub title: String,
    #[serde(default)]
    pub character_name: Option<String>,
    pub output_dir: String,
    #[serde(default)]
    pub master_path: Option<String>,
    #[serde(default)]
    pub vocal_path: Option<String>,
    #[serde(default)]
    pub backing_path: Option<String>,
    #[serde(default)]
    pub harmony_path: Option<String>,
    #[serde(default)]
    pub backend_used: Option<String>,
    #[serde(default)]
    pub executed_tier: Option<String>,
    #[serde(default)]
    pub mastering_qc: Option<MasteringQcReport>,
    #[serde(default)]
    pub vocal_qc: Option<VocalQualityReport>,
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Optional LRC lyric text to bundle as `lyrics.lrc` inside the archive & ZIP.
    #[serde(default)]
    pub lyrics_lrc: Option<String>,
    /// Optional word-synced ASS karaoke subtitle text to bundle as `lyrics.ass` inside the archive & ZIP.
    #[serde(default)]
    pub lyrics_ass: Option<String>,
    /// When true, also emit a single-file `{output_dir}/{slug}.zip` archive alongside the folder.
    #[serde(default = "default_create_zip")]
    pub create_zip: bool,
}

fn default_create_zip() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedStemEntry {
    pub role: String,
    pub archive_rel_path: String,
    pub source_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverArchiveResult {
    pub slug: String,
    pub archive_dir: String,
    pub report_json_path: String,
    pub report_md_path: String,
    #[serde(default)]
    pub lyrics_lrc_path: Option<String>,
    #[serde(default)]
    pub lyrics_ass_path: Option<String>,
    pub zip_path: Option<String>,
    pub zip_size_bytes: Option<u64>,
    pub stems: Vec<ArchivedStemEntry>,
    pub total_stem_bytes: u64,
    pub created_at_utc: String,
    pub warnings: Vec<String>,
}

struct TempFileCleanup(Option<PathBuf>);

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Sanitize an arbitrary title into a safe ASCII/alphanumeric slug (max 64 chars, no traversal).
pub fn sanitize_archive_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    let mut last_sep = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !last_sep && !out.is_empty() {
            out.push('_');
            last_sep = true;
        }
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        format!("veora_cover_{}", Utc::now().format("%Y%m%d_%H%M%S"))
    } else {
        trimmed.to_string()
    }
}

/// Export a complete Mode 1 / Mode 3 studio cover archive folder (`stems/`, `cover_report.json`,
/// `COVER_REPORT.md`) and optional streaming `.zip` bundle.
pub fn export_cover_archive_bundle(
    request: &CoverArchiveRequest,
) -> Result<CoverArchiveResult, CoreError> {
    let out_root_str = request.output_dir.trim();
    if out_root_str.is_empty() || out_root_str.contains('\0') {
        return Err(CoreError::Other(
            "Invalid output_dir for cover archive export".to_string(),
        ));
    }
    let out_root = PathBuf::from(out_root_str);
    fs::create_dir_all(&out_root)?;

    let slug = sanitize_archive_slug(&request.title);
    let archive_dir = out_root.join(&slug);
    let stems_dir = archive_dir.join("stems");
    fs::create_dir_all(&stems_dir)?;

    let candidates: [(&str, Option<&str>); 4] = [
        ("master", request.master_path.as_deref()),
        ("vocal", request.vocal_path.as_deref()),
        ("backing", request.backing_path.as_deref()),
        ("harmony", request.harmony_path.as_deref()),
    ];

    let mut stems = Vec::new();
    let mut stem_crcs: Vec<u32> = Vec::new();
    let mut total_stem_bytes: u64 = 0;
    let mut warnings = request.warnings.clone();

    for (role, path_opt) in candidates {
        let Some(raw_p) = path_opt.map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        if raw_p.contains('\0') {
            warnings.push(format!("Skipped {role} stem: path contains NUL byte."));
            continue;
        }
        let src = Path::new(raw_p);
        if !src.is_file() {
            warnings.push(format!(
                "Skipped {role} stem: file not found at '{raw_p}'."
            ));
            continue;
        }
        let meta = fs::metadata(src)?;
        let len = meta.len();
        let remaining_budget = MAX_ARCHIVE_TOTAL_BYTES.saturating_sub(total_stem_bytes);
        if len > remaining_budget {
            return Err(CoreError::Other(format!(
                "Archive size cap exceeded (> {} MiB) while adding {role} stem",
                MAX_ARCHIVE_TOTAL_BYTES / (1024 * 1024)
            )));
        }

        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()) && e.len() <= 8)
            .unwrap_or_else(|| "wav".to_string());
        let file_name = format!("{role}.{ext}");
        let dst = stems_dir.join(&file_name);
        let (copied_bytes, sha256, crc32) =
            copy_and_hash_streaming(src, &dst, remaining_budget)?;
        total_stem_bytes = total_stem_bytes.saturating_add(copied_bytes);
        stem_crcs.push(crc32);
        stems.push(ArchivedStemEntry {
            role: role.to_string(),
            archive_rel_path: format!("stems/{file_name}"),
            source_path: raw_p.to_string(),
            size_bytes: copied_bytes,
            sha256,
        });
    }

    if stems.is_empty() {
        return Err(CoreError::Other(
            "No existing audio stems provided for cover archive export (need at least one of master/vocal/backing/harmony)."
                .to_string(),
        ));
    }

    let created_at_utc = Utc::now().to_rfc3339();
    let report_json_path = archive_dir.join("cover_report.json");
    let report_md_path = archive_dir.join("COVER_REPORT.md");

    let mut extra_text_entries: Vec<(String, PathBuf, u32, u64)> = Vec::new();
    let mut lyrics_lrc_path: Option<String> = None;
    if let Some(lrc) = request.lyrics_lrc.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if lrc.len() <= MAX_LYRICS_ARCHIVE_BYTES {
            let p = archive_dir.join("lyrics.lrc");
            write_bytes_atomic(&p, lrc.as_bytes())?;
            lyrics_lrc_path = Some(p.to_string_lossy().to_string());
            extra_text_entries.push((
                "lyrics.lrc".to_string(),
                p,
                crc32_of_bytes(lrc.as_bytes()),
                lrc.len() as u64,
            ));
        } else {
            warnings.push("lyrics_lrc exceeded 4 MiB archive cap and was skipped".to_string());
        }
    }
    let mut lyrics_ass_path: Option<String> = None;
    if let Some(ass) = request.lyrics_ass.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if ass.len() <= MAX_LYRICS_ARCHIVE_BYTES {
            let p = archive_dir.join("lyrics.ass");
            write_bytes_atomic(&p, ass.as_bytes())?;
            lyrics_ass_path = Some(p.to_string_lossy().to_string());
            extra_text_entries.push((
                "lyrics.ass".to_string(),
                p,
                crc32_of_bytes(ass.as_bytes()),
                ass.len() as u64,
            ));
        } else {
            warnings.push("lyrics_ass exceeded 4 MiB archive cap and was skipped".to_string());
        }
    }

    let md_content = render_markdown_report(request, &slug, &created_at_utc, &stems, &warnings);
    write_bytes_atomic(&report_md_path, md_content.as_bytes())?;

    let mut result = CoverArchiveResult {
        slug: slug.clone(),
        archive_dir: archive_dir.to_string_lossy().to_string(),
        report_json_path: report_json_path.to_string_lossy().to_string(),
        report_md_path: report_md_path.to_string_lossy().to_string(),
        lyrics_lrc_path,
        lyrics_ass_path,
        zip_path: None,
        zip_size_bytes: None,
        stems,
        total_stem_bytes,
        created_at_utc,
        warnings,
    };

    let json_bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "title": request.title,
        "slug": result.slug,
        "character_name": request.character_name,
        "backend_used": request.backend_used,
        "executed_tier": request.executed_tier,
        "created_at_utc": result.created_at_utc,
        "total_stem_bytes": result.total_stem_bytes,
        "stems": result.stems,
        "lyrics_lrc_path": result.lyrics_lrc_path,
        "lyrics_ass_path": result.lyrics_ass_path,
        "mastering_qc": request.mastering_qc,
        "vocal_qc": request.vocal_qc,
        "warnings": result.warnings,
    }))?;
    write_bytes_atomic(&report_json_path, &json_bytes)?;

    if request.create_zip {
        let zip_final = out_root.join(format!("{slug}.zip"));
        let md_crc = crc32_of_bytes(md_content.as_bytes());
        let json_crc = crc32_of_bytes(&json_bytes);
        let mut entries: Vec<ZipEntryInput> =
            Vec::with_capacity(result.stems.len() + extra_text_entries.len() + 2);
        entries.push(ZipEntryInput {
            name: format!("{slug}/COVER_REPORT.md"),
            path: report_md_path.clone(),
            precomputed: Some((md_crc, md_content.len() as u64)),
        });
        entries.push(ZipEntryInput {
            name: format!("{slug}/cover_report.json"),
            path: report_json_path.clone(),
            precomputed: Some((json_crc, json_bytes.len() as u64)),
        });
        for (rel, path, crc32, len) in &extra_text_entries {
            entries.push(ZipEntryInput {
                name: format!("{slug}/{rel}"),
                path: path.clone(),
                precomputed: Some((*crc32, *len)),
            });
        }
        for (st, &crc32) in result.stems.iter().zip(stem_crcs.iter()) {
            entries.push(ZipEntryInput {
                name: format!("{slug}/{}", st.archive_rel_path),
                path: archive_dir.join(&st.archive_rel_path),
                precomputed: Some((crc32, st.size_bytes)),
            });
        }
        let zip_bytes = write_store_zip_atomic(&zip_final, &entries)?;
        result.zip_path = Some(zip_final.to_string_lossy().to_string());
        result.zip_size_bytes = Some(zip_bytes);
    }

    Ok(result)
}

fn crc32_of_bytes(bytes: &[u8]) -> u32 {
    let mut h = Crc32Hasher::new();
    h.update(bytes);
    h.finalize()
}

fn copy_and_hash_streaming(
    src: &Path,
    dst: &Path,
    max_bytes: u64,
) -> Result<(u64, String, u32), CoreError> {
    let tmp = dst.with_extension(format!("tmp_{}", Uuid::new_v4()));
    let mut guard = TempFileCleanup(Some(tmp.clone()));
    let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, File::open(src)?);
    let mut writer = BufWriter::with_capacity(STREAM_BUF_BYTES, File::create(&tmp)?);
    let mut sha_hasher = Sha256::new();
    let mut crc_hasher = Crc32Hasher::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total = 0u64;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(CoreError::Other(format!(
                "Archive streaming copy exceeded remaining budget ({max_bytes} bytes)"
            )));
        }
        writer.write_all(&buf[..n])?;
        sha_hasher.update(&buf[..n]);
        crc_hasher.update(&buf[..n]);
    }
    writer.flush()?;
    drop(writer);
    fs::rename(&tmp, dst)?;
    guard.0 = None;

    let digest = sha_hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok((total, hex, crc_hasher.finalize()))
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), CoreError> {
    let tmp = path.with_extension(format!("tmp_{}", Uuid::new_v4()));
    let mut guard = TempFileCleanup(Some(tmp.clone()));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    guard.0 = None;
    Ok(())
}

fn render_markdown_report(
    req: &CoverArchiveRequest,
    slug: &str,
    created_at_utc: &str,
    stems: &[ArchivedStemEntry],
    warnings: &[String],
) -> String {
    let mut md = String::new();
    md.push_str(&format!("# Veora Studio Cover Report — {}\n\n", req.title));
    md.push_str(&format!("- **Archive Slug**: `{slug}`\n"));
    if let Some(ch) = req.character_name.as_deref().filter(|s| !s.trim().is_empty()) {
        md.push_str(&format!("- **Character / Voice**: {ch}\n"));
    }
    if let Some(tier) = req.executed_tier.as_deref().filter(|s| !s.trim().is_empty()) {
        md.push_str(&format!("- **Executed Tier**: `{tier}`\n"));
    }
    if let Some(backend) = req.backend_used.as_deref().filter(|s| !s.trim().is_empty()) {
        md.push_str(&format!("- **Inference Backend**: `{backend}`\n"));
    }
    md.push_str(&format!("- **Exported (UTC)**: `{created_at_utc}`\n\n"));

    md.push_str("## Archived Stems\n\n");
    md.push_str("| Role | Path | Size (KB) | SHA-256 (prefix) |\n");
    md.push_str("| --- | --- | ---: | --- |\n");
    for s in stems {
        md.push_str(&format!(
            "| `{}` | `{}` | {:.1} | `{}...` |\n",
            s.role,
            s.archive_rel_path,
            s.size_bytes as f64 / 1024.0,
            &s.sha256[..16.min(s.sha256.len())]
        ));
    }
    md.push('\n');

    if let Some(mqc) = &req.mastering_qc {
        let fmt_f = |v: f32| if v.is_finite() { format!("{v:.2}") } else { "N/A".to_string() };
        md.push_str("## Mastering QC (ITU-R BS.1770-4)\n\n");
        md.push_str(&format!(
            "- **Integrated Loudness**: {} → {} LUFS (target {} LUFS)\n",
            fmt_f(mqc.before_lufs),
            fmt_f(mqc.after_lufs),
            fmt_f(mqc.target_lufs)
        ));
        md.push_str(&format!(
            "- **True Peak (4x OS)**: {} → {} dBTP\n",
            fmt_f(mqc.before_true_peak_dbtp),
            fmt_f(mqc.after_true_peak_dbtp)
        ));
        md.push_str(&format!("- **Compliant**: `{}`\n\n", mqc.compliant));
    }

    if let Some(vqc) = &req.vocal_qc {
        let score_s = if vqc.health_score.is_finite() {
            format!("{:.1}", vqc.health_score)
        } else {
            "N/A".to_string()
        };
        let peak_s = if vqc.peak_dbfs.is_finite() {
            format!("{:.2}", vqc.peak_dbfs)
        } else {
            "N/A".to_string()
        };
        md.push_str("## Vocal QC Inspection\n\n");
        md.push_str(&format!("- **Health Score**: {score_s} / 100\n"));
        md.push_str(&format!("- **Peak Level**: {peak_s} dBFS\n"));
        md.push_str(&format!(
            "- **Detected Defects**: {}\n\n",
            vqc.defects.len()
        ));
    }

    if !warnings.is_empty() {
        md.push_str("## Transparency & Pipeline Warnings\n\n");
        for w in warnings {
            md.push_str(&format!("- {w}\n"));
        }
        md.push('\n');
    }

    md
}

struct ZipEntryInput {
    name: String,
    path: PathBuf,
    precomputed: Option<(u32, u64)>,
}

/// Write a standard ZIP32 archive (Store method 0 + single-pass precomputed CRC32) atomically.
fn write_store_zip_atomic(zip_path: &Path, entries: &[ZipEntryInput]) -> Result<u64, CoreError> {
    if entries.len() > u16::MAX as usize {
        return Err(CoreError::Other(
            "ZIP32 entry count limit (65535) exceeded".to_string(),
        ));
    }
    let tmp = zip_path.with_extension(format!("tmp_{}", Uuid::new_v4()));
    let mut guard = TempFileCleanup(Some(tmp.clone()));
    let file = File::create(&tmp)?;
    let mut w = BufWriter::with_capacity(STREAM_BUF_BYTES, file);

    struct CentralEntry {
        name: Vec<u8>,
        crc32: u32,
        size: u32,
        local_offset: u32,
    }

    let mut central = Vec::with_capacity(entries.len());
    let mut offset: u64 = 0;
    let mut buf = vec![0u8; STREAM_BUF_BYTES];

    for item in entries {
        let name_bytes = item.name.as_bytes().to_vec();
        if name_bytes.len() > u16::MAX as usize {
            return Err(CoreError::Other(
                "ZIP32 entry filename exceeds 65535 bytes".to_string(),
            ));
        }

        let (crc, measured_len) = if let Some((c, sz)) = item.precomputed {
            (c, sz)
        } else {
            let mut crc_hasher = Crc32Hasher::new();
            let mut r1 = BufReader::with_capacity(STREAM_BUF_BYTES, File::open(&item.path)?);
            let mut m = 0u64;
            loop {
                let n = r1.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                crc_hasher.update(&buf[..n]);
                m = m.saturating_add(n as u64);
            }
            (crc_hasher.finalize(), m)
        };

        let header_and_payload = 30u64
            .saturating_add(name_bytes.len() as u64)
            .saturating_add(measured_len);
        if measured_len > u32::MAX as u64
            || offset > u32::MAX as u64
            || offset.saturating_add(header_and_payload) > u32::MAX as u64
        {
            return Err(CoreError::Other(
                "ZIP32 4 GiB archive limit exceeded".to_string(),
            ));
        }

        let size32 = measured_len as u32;
        let local_offset = offset as u32;

        // Local File Header (30 bytes + filename)
        w.write_all(&0x0403_4b50_u32.to_le_bytes())?; // signature
        w.write_all(&20_u16.to_le_bytes())?; // version needed (2.0)
        w.write_all(&0x0800_u16.to_le_bytes())?; // UTF-8 filename flag
        w.write_all(&0_u16.to_le_bytes())?; // compression method: Store (0)
        w.write_all(&0_u16.to_le_bytes())?; // mod time
        w.write_all(&0_u16.to_le_bytes())?; // mod date
        w.write_all(&crc.to_le_bytes())?;
        w.write_all(&size32.to_le_bytes())?; // compressed size
        w.write_all(&size32.to_le_bytes())?; // uncompressed size
        w.write_all(&(name_bytes.len() as u16).to_le_bytes())?;
        w.write_all(&0_u16.to_le_bytes())?; // extra len
        w.write_all(&name_bytes)?;
        offset = offset.saturating_add(30 + name_bytes.len() as u64);

        // Single streaming payload pass with exact byte-count verification.
        let mut r2 = BufReader::with_capacity(STREAM_BUF_BYTES, File::open(&item.path)?);
        let mut written = 0u64;
        loop {
            let n = r2.read(&mut buf)?;
            if n == 0 {
                break;
            }
            written = written.saturating_add(n as u64);
            if written > measured_len {
                return Err(CoreError::Other(format!(
                    "ZIP entry '{}' grew concurrently during archival",
                    item.name
                )));
            }
            w.write_all(&buf[..n])?;
        }
        if written != measured_len {
            return Err(CoreError::Other(format!(
                "ZIP entry '{}' changed size during archival (expected {measured_len}, got {written})",
                item.name
            )));
        }
        offset = offset.saturating_add(written);

        central.push(CentralEntry {
            name: name_bytes,
            crc32: crc,
            size: size32,
            local_offset,
        });
    }

    if offset > u32::MAX as u64 {
        return Err(CoreError::Other(
            "ZIP32 central directory offset exceeded 4 GiB".to_string(),
        ));
    }
    let cd_offset = offset as u32;
    let mut cd_size: u64 = 0;
    for ce in &central {
        w.write_all(&0x0201_4b50_u32.to_le_bytes())?; // central dir signature
        w.write_all(&20_u16.to_le_bytes())?; // version made by
        w.write_all(&20_u16.to_le_bytes())?; // version needed
        w.write_all(&0x0800_u16.to_le_bytes())?; // UTF-8 flag
        w.write_all(&0_u16.to_le_bytes())?; // Store
        w.write_all(&0_u16.to_le_bytes())?; // mod time
        w.write_all(&0_u16.to_le_bytes())?; // mod date
        w.write_all(&ce.crc32.to_le_bytes())?;
        w.write_all(&ce.size.to_le_bytes())?;
        w.write_all(&ce.size.to_le_bytes())?;
        w.write_all(&(ce.name.len() as u16).to_le_bytes())?;
        w.write_all(&0_u16.to_le_bytes())?; // extra len
        w.write_all(&0_u16.to_le_bytes())?; // comment len
        w.write_all(&0_u16.to_le_bytes())?; // disk start
        w.write_all(&0_u16.to_le_bytes())?; // internal attrs
        w.write_all(&0_u32.to_le_bytes())?; // external attrs
        w.write_all(&ce.local_offset.to_le_bytes())?;
        w.write_all(&ce.name)?;
        cd_size = cd_size.saturating_add(46 + ce.name.len() as u64);
    }
    if cd_size > u32::MAX as u64 {
        return Err(CoreError::Other(
            "ZIP32 central directory size exceeded 4 GiB".to_string(),
        ));
    }

    // End of Central Directory (22 bytes)
    let count16 = central.len() as u16;
    w.write_all(&0x0605_4b50_u32.to_le_bytes())?;
    w.write_all(&0_u16.to_le_bytes())?;
    w.write_all(&0_u16.to_le_bytes())?;
    w.write_all(&count16.to_le_bytes())?;
    w.write_all(&count16.to_le_bytes())?;
    w.write_all(&(cd_size as u32).to_le_bytes())?;
    w.write_all(&cd_offset.to_le_bytes())?;
    w.write_all(&0_u16.to_le_bytes())?; // comment len
    w.flush()?;
    drop(w);

    let final_size = fs::metadata(&tmp)?.len();
    fs::rename(&tmp, zip_path)?;
    guard.0 = None;
    Ok(final_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_tmp(prefix: &str) -> PathBuf {
        std::env::temp_dir().join(format!("{prefix}_{}", Uuid::new_v4()))
    }

    #[test]
    fn export_cover_archive_writes_stems_reports_sha256_and_valid_zip_structure() {
        let tmp = unique_tmp("veora_bundle_ok");
        let src_dir = tmp.join("src");
        let out_dir = tmp.join("out");
        fs::create_dir_all(&src_dir).unwrap();

        let master = src_dir.join("master.flac");
        let vocal = src_dir.join("vocal.wav");
        let backing = src_dir.join("backing.wav");
        fs::write(&master, b"FLAC_MASTER_BYTES_1234567890").unwrap();
        fs::write(&vocal, b"WAV_VOCAL_BYTES_ABCDEF").unwrap();
        fs::write(&backing, b"WAV_BACKING_BYTES_XYZ").unwrap();

        let req = CoverArchiveRequest {
            title: "Kiana - Lemon Studio Cover".to_string(),
            character_name: Some("Kiana".to_string()),
            output_dir: out_dir.to_string_lossy().to_string(),
            master_path: Some(master.to_string_lossy().to_string()),
            vocal_path: Some(vocal.to_string_lossy().to_string()),
            backing_path: Some(backing.to_string_lossy().to_string()),
            harmony_path: None,
            backend_used: Some("local-onnx:rvc_v2".to_string()),
            executed_tier: Some("l1_local_studio".to_string()),
            mastering_qc: None,
            vocal_qc: None,
            warnings: Vec::new(),
            lyrics_lrc: Some("[00:01.00]Hello karaoke\n".to_string()),
            lyrics_ass: Some("[Script Info]\nTitle: Lemon\n".to_string()),
            create_zip: true,
        };

        let res = export_cover_archive_bundle(&req).unwrap();
        assert_eq!(res.slug, "kiana_lemon_studio_cover");
        assert_eq!(res.stems.len(), 3);
        assert!(Path::new(&res.report_json_path).is_file());
        assert!(Path::new(&res.report_md_path).is_file());
        assert!(Path::new(res.lyrics_lrc_path.as_deref().unwrap()).is_file());
        assert!(Path::new(res.lyrics_ass_path.as_deref().unwrap()).is_file());
        let md = fs::read_to_string(&res.report_md_path).unwrap();
        assert!(md.contains("Kiana - Lemon Studio Cover"));
        assert!(md.contains("stems/master.flac"));

        let zip_path = res.zip_path.expect("zip should be created");
        let zip_bytes = fs::read(&zip_path).unwrap();
        assert!(zip_bytes.starts_with(&[0x50, 0x4b, 0x03, 0x04])); // PK\x03\x04
        assert!(zip_bytes.windows(4).any(|w| w == [0x50, 0x4b, 0x01, 0x02])); // Central Dir
        assert!(zip_bytes.windows(4).any(|w| w == [0x50, 0x4b, 0x05, 0x06])); // EOCD
        assert!(zip_bytes
            .windows(b"FLAC_MASTER_BYTES_1234567890".len())
            .any(|w| w == b"FLAC_MASTER_BYTES_1234567890"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn export_cover_archive_sanitizes_traversal_slug_and_handles_missing_stems_gracefully() {
        let tmp = unique_tmp("veora_bundle_sec");
        let out_dir = tmp.join("out");
        let vocal = tmp.join("vocal.wav");
        fs::create_dir_all(&tmp).unwrap();
        fs::write(&vocal, b"RIFF_VOCAL_ONLY").unwrap();

        let req = CoverArchiveRequest {
            title: "../../../../etc/passwd\0evil".to_string(),
            character_name: None,
            output_dir: out_dir.to_string_lossy().to_string(),
            master_path: Some(tmp.join("missing.flac").to_string_lossy().to_string()),
            vocal_path: Some(vocal.to_string_lossy().to_string()),
            backing_path: None,
            harmony_path: None,
            backend_used: None,
            executed_tier: None,
            mastering_qc: None,
            vocal_qc: None,
            warnings: Vec::new(),
            lyrics_lrc: None,
            lyrics_ass: None,
            create_zip: false,
        };

        let res = export_cover_archive_bundle(&req).unwrap();
        assert!(!res.slug.contains(".."));
        assert!(!res.slug.contains('/'));
        assert!(!res.slug.contains('\0'));
        assert!(Path::new(&res.archive_dir).starts_with(&out_dir));
        assert_eq!(res.stems.len(), 1);
        assert!(res.zip_path.is_none());
        assert!(res.warnings.iter().any(|w| w.contains("missing.flac")));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_cover_archive_enforces_zip_crc_integrity_and_nan_safe_reports() {
        let tmp = unique_tmp("veora_bundle_rt");
        let out_dir = tmp.join("out");
        let master = tmp.join("master.wav");
        fs::create_dir_all(&tmp).unwrap();
        let payload = b"VEORA_STUDIO_MASTER_CRC32_CHECK_PAYLOAD";
        fs::write(&master, payload).unwrap();

        let req = CoverArchiveRequest {
            title: "RedTeam Float Check".to_string(),
            character_name: Some("Tester".to_string()),
            output_dir: out_dir.to_string_lossy().to_string(),
            master_path: Some(master.to_string_lossy().to_string()),
            vocal_path: Some("/bad\0path/vocal.wav".to_string()),
            backing_path: None,
            harmony_path: None,
            backend_used: Some("local-onnx:rvc_v2".to_string()),
            executed_tier: Some("l1_local_studio".to_string()),
            mastering_qc: Some(MasteringQcReport {
                before_lufs: f32::NAN,
                after_lufs: -14.0,
                target_lufs: -14.0,
                applied_gain_db: 0.0,
                before_true_peak_dbtp: f32::INFINITY,
                after_true_peak_dbtp: -1.0,
                true_peak_ceiling_dbtp: -1.0,
                compliant: true,
            }),
            vocal_qc: None,
            warnings: Vec::new(),
            lyrics_lrc: None,
            lyrics_ass: None,
            create_zip: true,
        };

        let res = export_cover_archive_bundle(&req).unwrap();
        assert!(res.warnings.iter().any(|w| w.contains("NUL")));
        let md = fs::read_to_string(&res.report_md_path).unwrap();
        assert!(!md.contains("NaN"));
        assert!(!md.contains("inf"));
        assert!(md.contains("N/A"));

        // Verify the precomputed CRC32 of the master stem appears verbatim in the ZIP32 header.
        let expected_crc = crc32_of_bytes(payload).to_le_bytes();
        let zip_bytes = fs::read(res.zip_path.unwrap()).unwrap();
        assert!(zip_bytes.windows(4).any(|w| w == expected_crc));

        let _ = fs::remove_dir_all(&tmp);
    }
}
