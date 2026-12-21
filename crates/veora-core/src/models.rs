use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use chrono::Utc;
use sha2::{Digest, Sha256};
use uuid::Uuid;
use veora_ipc::InferenceClient;

use crate::db::StateDb;
use crate::types::ModelRecord;
use crate::CoreError;

/// Manages imported RVC v2 (`.pth`/`.index`), ONNX separator, de-reverb, F0, and Seed-VC models.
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

    pub async fn import_model(
        &self,
        db: &StateDb,
        worker: &InferenceClient,
        name: String,
        kind: String,
        weight_src: &Path,
        index_src: Option<&Path>,
    ) -> Result<ModelRecord, CoreError> {
        if !weight_src.is_file() {
            return Err(CoreError::Other(format!(
                "model file does not exist: {}",
                weight_src.display()
            )));
        }

        let sha256 = Self::sha256_file(weight_src)?;
        let ext = weight_src
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin");
        let model_id = Uuid::new_v4().to_string();
        let dest_weight = self
            .models_dir
            .join(format!("{}_{}.{}", &sha256[..12], safe_stem(weight_src), ext));
        fs::copy(weight_src, &dest_weight)?;

        let dest_index = if let Some(idx_src) = index_src {
            if idx_src.is_file() {
                let di = self
                    .models_dir
                    .join(format!("{}_{}.index", &sha256[..12], safe_stem(idx_src)));
                fs::copy(idx_src, &di)?;
                Some(di.to_string_lossy().into_owned())
            } else {
                None
            }
        } else {
            None
        };

        let (sample_rate, version, valid, note) = match worker.inspect_model(&dest_weight).await {
            Ok(info) => (info.sample_rate, info.version, info.valid, info.note),
            Err(e) => (
                None,
                None,
                dest_weight.metadata().map(|m| m.len() > 16).unwrap_or(false),
                format!("Stored locally (worker inspection offline: {e})"),
            ),
        };

        let rec = ModelRecord {
            model_id,
            name,
            kind,
            weight_path: dest_weight.to_string_lossy().into_owned(),
            index_path: dest_index,
            sha256,
            sample_rate,
            version,
            valid,
            note,
            imported_at: Utc::now().to_rfc3339(),
        };
        db.upsert_model(&rec)?;
        Ok(rec)
    }
}

fn safe_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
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
