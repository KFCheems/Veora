//! Pure-Rust zero-dependency SafeTensors header & metadata inspector.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::NnError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetensorsSummary {
    pub tensor_count: usize,
    pub total_parameters: u64,
    pub dtypes: Vec<String>,
    pub tensor_names_preview: Vec<String>,
    pub file_bytes: u64,
}

/// Inspect a `.safetensors` file header without loading multi-GB weights into memory.
pub fn inspect_safetensors_file(path: &Path) -> Result<SafetensorsSummary, NnError> {
    let mut file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    if file_bytes < 8 {
        return Err(NnError::Format("safetensors file smaller than 8 bytes".into()));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 64 * 1024 * 1024 || header_len + 8 > file_bytes {
        return Err(NnError::Format(format!(
            "invalid safetensors header length {header_len}"
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let root: Value = serde_json::from_slice(&header_bytes)?;
    let Some(obj) = root.as_object() else {
        return Err(NnError::Format("safetensors header is not a JSON object".into()));
    };

    let mut tensor_count = 0usize;
    let mut total_parameters = 0u64;
    let mut dtypes = BTreeSet::new();
    let mut preview = Vec::new();

    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        tensor_count += 1;
        if preview.len() < 12 {
            preview.push(name.clone());
        }
        if let Some(dt) = val.get("dtype").and_then(|v| v.as_str()) {
            dtypes.insert(dt.to_string());
        }
        if let Some(shape) = val.get("shape").and_then(|v| v.as_array()) {
            let mut elems = 1u64;
            for dim in shape {
                if let Some(d) = dim.as_u64() {
                    elems = elems.saturating_mul(d);
                }
            }
            total_parameters = total_parameters.saturating_add(elems);
        }
    }

    Ok(SafetensorsSummary {
        tensor_count,
        total_parameters,
        dtypes: dtypes.into_iter().collect(),
        tensor_names_preview: preview,
        file_bytes,
    })
}
