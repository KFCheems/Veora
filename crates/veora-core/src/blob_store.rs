use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use veora_dsp::{measure_loudness, measure_true_peak_dbtp, AudioBuffer};

use crate::types::CacheStats;
use crate::CoreError;

const BLOB_MAGIC: [u8; 8] = *b"VEORABLB";
const BLOB_VERSION: u32 = 1;
const BLOB_HEADER_SIZE: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobMeta {
    pub hash: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub num_frames: u64,
    pub lufs_integrated: f32,
    pub true_peak_dbtp: f32,
    pub byte_size: u64,
}

/// Content-addressed immutable `.vblob` audio store with atomic write-to-temp + `fsync` + `rename`
/// and CRC32 integrity verification via memory-mapped reads.
pub struct BlobStore {
    root: PathBuf,
}

impl BlobStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, CoreError> {
        let p = root.as_ref().to_path_buf();
        fs::create_dir_all(&p)?;
        Ok(Self { root: p })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn path_for(&self, hash: &str) -> PathBuf {
        self.root.join(format!("{hash}.vblob"))
    }

    pub fn exists(&self, hash: &str) -> bool {
        self.path_for(hash).is_file()
    }

    /// Persist an `AudioBuffer` atomically and return its content-addressed `BlobMeta`.
    pub fn put_buffer(&self, buffer: &AudioBuffer) -> Result<BlobMeta, CoreError> {
        let channels = buffer.num_channels();
        let frames = buffer.num_frames();
        let mut hasher = Sha256::new();
        hasher.update(buffer.sample_rate.to_le_bytes());
        hasher.update((channels as u32).to_le_bytes());
        hasher.update((frames as u64).to_le_bytes());

        let mut crc_hasher = crc32fast::Hasher::new();
        for ch in &buffer.channels {
            let bytes = unsafe {
                std::slice::from_raw_parts(ch.as_ptr() as *const u8, ch.len() * 4)
            };
            hasher.update(bytes);
            crc_hasher.update(bytes);
        }
        let hash = format!("{:x}", hasher.finalize());
        let final_path = self.path_for(&hash);
        let payload_crc = crc_hasher.finalize();

        let lufs = measure_loudness(buffer)
            .map(|r| r.integrated_lufs)
            .unwrap_or(-120.0);
        let tp = measure_true_peak_dbtp(buffer);
        let total_bytes = (BLOB_HEADER_SIZE + channels * frames * 4) as u64;

        if final_path.is_file() {
            return Ok(BlobMeta {
                hash,
                sample_rate: buffer.sample_rate,
                channels: channels as u32,
                num_frames: frames as u64,
                lufs_integrated: lufs,
                true_peak_dbtp: tp,
                byte_size: total_bytes,
            });
        }

        let tmp_path = self
            .root
            .join(format!(".tmp_{}_{}.vblob", &hash[..12], Uuid::new_v4().simple()));

        let mut header = [0u8; BLOB_HEADER_SIZE];
        header[0..8].copy_from_slice(&BLOB_MAGIC);
        header[8..12].copy_from_slice(&BLOB_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&(channels as u32).to_le_bytes());
        header[16..20].copy_from_slice(&buffer.sample_rate.to_le_bytes());
        header[20..24].copy_from_slice(&payload_crc.to_le_bytes());
        header[24..32].copy_from_slice(&(frames as u64).to_le_bytes());
        header[32..36].copy_from_slice(&lufs.to_le_bytes());
        header[36..40].copy_from_slice(&tp.to_le_bytes());

        {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp_path)?;
            file.write_all(&header)?;
            for ch in &buffer.channels {
                let bytes = unsafe {
                    std::slice::from_raw_parts(ch.as_ptr() as *const u8, ch.len() * 4)
                };
                file.write_all(bytes)?;
            }
            file.sync_all()?;
        }

        // Atomic replace on POSIX filesystems guarantees crash consistency.
        // On Windows, rename fails if the destination already exists (e.g., concurrent write
        // of an identical content-addressed SHA-256 blob), so tolerate that race cleanly.
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            if !final_path.is_file() {
                return Err(err.into());
            }
        }

        Ok(BlobMeta {
            hash,
            sample_rate: buffer.sample_rate,
            channels: channels as u32,
            num_frames: frames as u64,
            lufs_integrated: lufs,
            true_peak_dbtp: tp,
            byte_size: total_bytes,
        })
    }

    /// Memory-map and decode a `.vblob`, verifying header magic and payload CRC32.
    pub fn get_buffer(&self, hash: &str) -> Result<AudioBuffer, CoreError> {
        let path = self.path_for(hash);
        if !path.is_file() {
            return Err(CoreError::Blob(format!("missing blob {hash}")));
        }
        let file = File::open(&path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < BLOB_HEADER_SIZE {
            return Err(CoreError::Blob(format!("truncated blob header {hash}")));
        }
        if mmap[0..8] != BLOB_MAGIC {
            return Err(CoreError::Blob(format!("bad magic in blob {hash}")));
        }
        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != BLOB_VERSION {
            return Err(CoreError::Blob(format!("unsupported blob version {version}")));
        }
        let channels = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let sample_rate = u32::from_le_bytes(mmap[16..20].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(mmap[20..24].try_into().unwrap());
        let frames = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;

        let payload_len = channels * frames * 4;
        if mmap.len() < BLOB_HEADER_SIZE + payload_len {
            return Err(CoreError::Blob(format!("truncated blob payload {hash}")));
        }
        let payload = &mmap[BLOB_HEADER_SIZE..BLOB_HEADER_SIZE + payload_len];
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != expected_crc {
            return Err(CoreError::Blob(format!(
                "CRC32 mismatch on blob {hash}: {actual_crc:#x} != {expected_crc:#x}"
            )));
        }

        let mut planar = Vec::with_capacity(channels);
        for ch in 0..channels {
            let start = ch * frames * 4;
            let mut vec = vec![0.0_f32; frames];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload[start..start + frames * 4].as_ptr(),
                    vec.as_mut_ptr() as *mut u8,
                    frames * 4,
                );
            }
            planar.push(vec);
        }

        Ok(AudioBuffer::from_planar(sample_rate, planar)?)
    }

    pub fn stats(&self) -> Result<CacheStats, CoreError> {
        let mut blob_count = 0usize;
        let mut total_bytes = 0u64;
        for entry in fs::read_dir(&self.root)? {
            let e = entry?;
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) == Some("vblob") {
                blob_count += 1;
                total_bytes += e.metadata()?.len();
            }
        }
        Ok(CacheStats {
            blob_count,
            total_bytes,
        })
    }

    /// Remove `.vblob` files (and stale `.tmp_*` files) not present in `keep_hashes`.
    pub fn gc_unreferenced(&self, keep_hashes: &HashSet<String>) -> Result<CacheStats, CoreError> {
        for entry in fs::read_dir(&self.root)? {
            let e = entry?;
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with(".tmp_") {
                let _ = fs::remove_file(&p);
                continue;
            }
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                if p.extension().and_then(|x| x.to_str()) == Some("vblob")
                    && !keep_hashes.contains(stem)
                {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        self.stats()
    }
}
