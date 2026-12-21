use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use chrono::Utc;
use sha2::{Digest, Sha256};
use uuid::Uuid;
use veora_nn::{inspect_safetensors_file, VoiceDnaCapsule};

use crate::db::StateDb;
use crate::types::ModelRecord;
use crate::CoreError;

/// Pure-native model and `.vvoice` Neural Voice DNA Capsule vault.
pub struct ModelManager {
    models_dir: PathBuf,
}

impl ModelManager {
    pub fn open(models_dir: impl AsRef<Path>) -> Result<Self, CoreError> {
        let p = models_dir.as_ref().to_path_buf();
        fs::create_dir_all(&p)?;
        Ok(Self { models_dir: p })
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    fn sha256_file(path: &Path) -> Result<String, CoreError> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(format!("{:x}", hasher.finalize()))
    }

    /// Import a `.vvoice` capsule or `.safetensors` file using pure-Rust validation.
    pub fn import_native_model(
        &self,
        db: &StateDb,
        name: String,
        weight_src: &Path,
    ) -> Result<ModelRecord, CoreError> {
        if !weight_src.is_file() {
            return Err(CoreError::Other(format!(
                "file does not exist: {}",
                weight_src.display()
            )));
        }

        let sha256 = Self::sha256_file(weight_src)?;
        let ext = weight_src
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin")
            .to_ascii_lowercase();
        let model_id = Uuid::new_v4().to_string();
        let dest = self
            .models_dir
            .join(format!("{}_{}.{}", &sha256[..12], safe_stem(weight_src), ext));
        fs::copy(weight_src, &dest)?;

        let (kind, sr, version, valid, note) = if ext == "vvoice" {
            match VoiceDnaCapsule::load_from_file(&dest) {
                Ok(cap) => (
                    "vvoice".to_string(),
                    Some(veora_dsp::INTERNAL_SAMPLE_RATE),
                    Some("v1".to_string()),
                    true,
                    format!(
                        "Neural Voice DNA Capsule ({} params, loss {:.4}, vibrato {:.1} Hz)",
                        cap.net.param_count(),
                        cap.meta.training_loss_final,
                        cap.meta.natural_vibrato_hz
                    ),
                ),
                Err(e) => (
                    "vvoice".to_string(),
                    None,
                    None,
                    false,
                    format!("Invalid .vvoice capsule: {e}"),
                ),
            }
        } else if ext == "safetensors" {
            match inspect_safetensors_file(&dest) {
                Ok(info) => (
                    "safetensors".to_string(),
                    None,
                    Some("st".to_string()),
                    true,
                    format!(
                        "{} tensors · {} params ({})",
                        info.tensor_count,
                        info.total_parameters,
                        info.dtypes.join(",")
                    ),
                ),
                Err(e) => (
                    "safetensors".to_string(),
                    None,
                    None,
                    false,
                    format!("Invalid safetensors header: {e}"),
                ),
            }
        } else {
            (
                ext,
                None,
                None,
                false,
                "Stored locally (unsupported native neural format; import .vvoice or distill from audio)".to_string(),
            )
        };

        let rec = ModelRecord {
            model_id,
            name,
            kind,
            weight_path: dest.to_string_lossy().into_owned(),
            index_path: None,
            sha256,
            sample_rate: sr,
            version,
            valid,
            note,
            imported_at: Utc::now().to_rfc3339(),
        };
        db.upsert_model(&rec)?;
        Ok(rec)
    }

    pub fn capsule_stats(&self) -> (usize, u64) {
        let mut count = 0usize;
        let mut bytes = 0u64;
        if let Ok(entries) = fs::read_dir(&self.models_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("vvoice") {
                    count += 1;
                    bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
        }
        (count, bytes)
    }
}

fn safe_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("voice")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
