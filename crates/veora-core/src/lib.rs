//! Veora core orchestration plane:
//! - Content-addressed immutable `.vblob` mmap audio cache (atomic write + CRC32)
//! - SQLite WAL crash-recoverable state machine & checkpoint resumption
//! - Deterministic SHA-256 6-stage DAG orchestrator with partial invalidation
//! - Model registry & inspector + studio acoustic demo fixture generator

pub mod blob_store;
pub mod conductor;
pub mod dag;
pub mod db;
pub mod director;
pub mod fixtures;
pub mod models;
pub mod scene;
pub mod types;
pub mod video;
pub mod waveform;

use std::fs;
use std::path::{Path, PathBuf};

pub use blob_store::{BlobMeta, BlobStore};
pub use conductor::{apply_direction, sample_gesture_automation};
pub use dag::PipelineOrchestrator;
pub use db::StateDb;
pub use director::SceneDirector;
pub use fixtures::{generate_studio_demo_fixtures, DemoFixtures};
pub use models::ModelManager;
pub use scene::*;
pub use types::*;
pub use video::{render_music_video, VideoExportRequest, VideoExportResult};
pub use waveform::build_waveform_peaks;

/// Cross-platform default persistent data directory for Veora projects, cache blobs, and worker venv.
pub fn default_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.is_empty() {
                return PathBuf::from(local).join("Veora");
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.is_empty() {
                return PathBuf::from(appdata).join("Veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("Veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("veora");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home).join(".local/share/veora");
            }
        }
        std::env::temp_dir().join("veora-data")
    }
}

fn dir_is_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".veora_write_probe_{}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn copy_py_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__pycache__" || name_str == ".venv" {
            continue;
        }
        let path = entry.path();
        let target = dst.join(&name);
        if path.is_dir() {
            copy_py_tree(&path, &target)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

fn stage_worker_sources(src: &Path, data_dir: &Path) -> std::io::Result<PathBuf> {
    let dest = data_dir.join("worker");
    let version = env!("CARGO_PKG_VERSION");
    let stamp = dest.join(".veora-worker-version");
    let already_current = stamp
        .is_file()
        .then(|| fs::read_to_string(&stamp).ok())
        .flatten()
        .is_some_and(|s| s.trim() == version)
        && dest.join("veora_infer").is_dir();
    if already_current {
        return Ok(dest);
    }

    fs::create_dir_all(&dest)?;
    for meta_file in ["pyproject.toml", "uv.lock"] {
        let src_file = src.join(meta_file);
        if src_file.is_file() {
            fs::copy(&src_file, dest.join(meta_file))?;
        }
    }
    copy_py_tree(&src.join("veora_infer"), &dest.join("veora_infer"))?;
    fs::write(&stamp, version)?;
    Ok(dest)
}

/// Resolve the Python `veora_infer` worker directory across dev repos, portable CLI archives,
/// and read-only desktop app bundles (staging sources into `data_dir/worker` while preserving `.venv`).
pub fn resolve_worker_dir(
    resource_dir: Option<&Path>,
    dev_worker_dir: Option<&Path>,
    data_dir: &Path,
) -> PathBuf {
    if let Ok(explicit) = std::env::var("VEORA_WORKER_DIR") {
        let p = PathBuf::from(explicit.trim());
        if !p.as_os_str().is_empty() && p.is_dir() {
            return p;
        }
    }

    if let Some(dev) = dev_worker_dir {
        if dev.join("veora_infer").is_dir() {
            return dev.to_path_buf();
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let mut candidates = vec![exe_dir.join("worker")];
            if let Some(parent) = exe_dir.parent() {
                candidates.push(parent.join("worker"));
            }
            for cand in candidates {
                if cand.join("veora_infer").is_dir() {
                    if cand.join(".venv").is_dir() || dir_is_writable(&cand) {
                        return cand;
                    }
                    match stage_worker_sources(&cand, data_dir) {
                        Ok(staged) => return staged,
                        Err(e) => {
                            tracing::warn!(
                                "failed to stage worker sources from {}: {e}",
                                cand.display()
                            );
                            return cand;
                        }
                    }
                }
            }
        }
    }

    if let Some(res) = resource_dir {
        let bundled = res.join("worker");
        if bundled.join("veora_infer").is_dir() {
            match stage_worker_sources(&bundled, data_dir) {
                Ok(staged) => return staged,
                Err(e) => {
                    tracing::warn!(
                        "failed to stage bundled worker sources from {}: {e}",
                        bundled.display()
                    );
                    return bundled;
                }
            }
        }
    }

    let cwd_worker = PathBuf::from("worker");
    if cwd_worker.is_dir() {
        return cwd_worker;
    }

    data_dir.join("worker")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage_worker_sources_preserves_venv_and_skips_pycache() {
        let tmp = std::env::temp_dir().join(format!("veora_stage_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let src = tmp.join("bundle/worker");
        let data_dir = tmp.join("data");
        fs::create_dir_all(src.join("veora_infer/__pycache__")).unwrap();
        fs::create_dir_all(src.join("veora_infer/models")).unwrap();
        fs::write(src.join("pyproject.toml"), "[project]\nname='veora-infer'\n").unwrap();
        fs::write(src.join("uv.lock"), "version = 1\n").unwrap();
        fs::write(src.join("veora_infer/__init__.py"), "").unwrap();
        fs::write(src.join("veora_infer/models/rvc_v2.py"), "# model\n").unwrap();
        fs::write(src.join("veora_infer/__pycache__/junk.pyc"), b"junk").unwrap();

        let existing_venv = data_dir.join("worker/.venv/marker");
        fs::create_dir_all(existing_venv.parent().unwrap()).unwrap();
        fs::write(&existing_venv, "keep-me").unwrap();

        let staged = stage_worker_sources(&src, &data_dir).unwrap();
        assert!(staged.join("pyproject.toml").is_file());
        assert!(staged.join("uv.lock").is_file());
        assert!(staged.join("veora_infer/models/rvc_v2.py").is_file());
        assert!(!staged.join("veora_infer/__pycache__").exists());
        assert_eq!(fs::read_to_string(&existing_venv).unwrap(), "keep-me");
        assert_eq!(
            fs::read_to_string(staged.join(".veora-worker-version")).unwrap(),
            env!("CARGO_PKG_VERSION")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_default_data_dir_non_empty() {
        let dir = default_data_dir();
        assert!(!dir.as_os_str().is_empty());
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("project not found: {0}")]
    ProjectNotFound(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("pipeline cancelled")]
    Cancelled,
    #[error("blob integrity error: {0}")]
    Blob(String),
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("dsp error: {0}")]
    Dsp(#[from] veora_dsp::DspError),
    #[error("ipc error: {0}")]
    Ipc(#[from] veora_ipc::IpcError),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}
