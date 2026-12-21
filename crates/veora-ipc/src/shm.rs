use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapMut};
use uuid::Uuid;
use veora_dsp::AudioBuffer;

use crate::IpcError;

pub const SHM_MAGIC: [u8; 8] = *b"VEORASHM";
pub const SHM_VERSION: u32 = 1;
pub const SHM_HEADER_SIZE: usize = 64;

/// Payload layout stored immediately at byte offset `64` of a shared-memory slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ShmLayout {
    /// Planar `f32` audio (`ch0[0..num_frames]`, `ch1[0..num_frames]`, ...).
    PlanarAudioF32 = 0,
    /// Single-channel `f32` pitch contour (`f0_hz[0..num_frames]`).
    F0CurveF32 = 1,
}

impl ShmLayout {
    pub fn from_u32(v: u32) -> Result<Self, IpcError> {
        match v {
            0 => Ok(Self::PlanarAudioF32),
            1 => Ok(Self::F0CurveF32),
            other => Err(IpcError::Shm(format!("unknown shm layout {other}"))),
        }
    }
}

/// Exact 64-byte AVX-512 aligned shared-memory header mirrored byte-for-byte
/// in Python (`struct.Struct("<8sIIIIQQII16s")`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShmHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub channels: u32,
    pub sample_rate: u32,
    pub layout: u32,
    pub num_frames: u64,
    pub payload_bytes: u64,
    pub crc32: u32,
    pub flags: u32, // bit 0 = sealed/ready
    pub reserved: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<ShmHeader>() == SHM_HEADER_SIZE);

impl ShmHeader {
    pub fn encode(&self) -> [u8; SHM_HEADER_SIZE] {
        let mut out = [0u8; SHM_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.channels.to_le_bytes());
        out[16..20].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[20..24].copy_from_slice(&self.layout.to_le_bytes());
        out[24..32].copy_from_slice(&self.num_frames.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.crc32.to_le_bytes());
        out[44..48].copy_from_slice(&self.flags.to_le_bytes());
        out[48..64].copy_from_slice(&self.reserved);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, IpcError> {
        if bytes.len() < SHM_HEADER_SIZE {
            return Err(IpcError::Shm("slab smaller than 64-byte header".to_string()));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != SHM_MAGIC {
            return Err(IpcError::Shm(format!("invalid magic bytes: {magic:?}")));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != SHM_VERSION {
            return Err(IpcError::Shm(format!("unsupported shm version {version}")));
        }
        let channels = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let sample_rate = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let layout = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let num_frames = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let payload_bytes = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let crc32 = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        let flags = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        let mut reserved = [0u8; 16];
        reserved.copy_from_slice(&bytes[48..64]);

        Ok(Self {
            magic,
            version,
            channels,
            sample_rate,
            layout,
            num_frames,
            payload_bytes,
            crc32,
            flags,
            reserved,
        })
    }
}

/// Select the fastest RAM-backed shared memory directory (`/dev/shm` preferred on Linux).
pub fn shm_base_dir() -> PathBuf {
    let dev_shm = Path::new("/dev/shm");
    if dev_shm.is_dir() {
        dev_shm.to_path_buf()
    } else if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let p = PathBuf::from(xdg);
        if p.is_dir() {
            return p;
        }
        std::env::temp_dir()
    } else {
        std::env::temp_dir()
    }
}

/// RAII wrapper around a POSIX `/dev/shm` memory-mapped slab.
/// Owned slabs are automatically unlinked on `Drop`.
pub struct ShmSlab {
    path: PathBuf,
    owned: bool,
    mmap_mut: Option<MmapMut>,
    mmap_ro: Option<Mmap>,
    header: ShmHeader,
}

impl ShmSlab {
    /// Allocate a new RAM-backed slab containing a planar `AudioBuffer` with zero JSON/disk copies.
    pub fn from_audio(buffer: &AudioBuffer, compute_crc: bool) -> Result<Self, IpcError> {
        let channels = buffer.num_channels();
        let num_frames = buffer.num_frames();
        let payload_bytes = channels
            .checked_mul(num_frames)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| IpcError::Shm("slab size overflow".to_string()))?;
        let total_size = SHM_HEADER_SIZE + payload_bytes;

        let path = shm_base_dir().join(format!("veora_{}.shm", Uuid::new_v4().simple()));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        file.set_len(total_size as u64)?;

        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        let payload = &mut mmap[SHM_HEADER_SIZE..total_size];

        let mut offset = 0usize;
        for ch in &buffer.channels {
            let byte_len = ch.len() * 4;
            let src_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(ch.as_ptr() as *const u8, byte_len) };
            payload[offset..offset + byte_len].copy_from_slice(src_bytes);
            offset += byte_len;
        }

        let crc32 = if compute_crc {
            crc32fast::hash(payload)
        } else {
            0
        };

        let header = ShmHeader {
            magic: SHM_MAGIC,
            version: SHM_VERSION,
            channels: channels as u32,
            sample_rate: buffer.sample_rate,
            layout: ShmLayout::PlanarAudioF32 as u32,
            num_frames: num_frames as u64,
            payload_bytes: payload_bytes as u64,
            crc32,
            flags: 1,
            reserved: [0u8; 16],
        };
        mmap[0..SHM_HEADER_SIZE].copy_from_slice(&header.encode());
        mmap.flush()?;

        Ok(Self {
            path,
            owned: true,
            mmap_mut: Some(mmap),
            mmap_ro: None,
            header,
        })
    }

    /// Allocate a new RAM-backed slab containing a 1D `f32` F0 curve.
    pub fn from_f0_curve(f0_hz: &[f32], sample_rate: u32) -> Result<Self, IpcError> {
        let payload_bytes = f0_hz.len() * 4;
        let total_size = SHM_HEADER_SIZE + payload_bytes;
        let path = shm_base_dir().join(format!("veora_f0_{}.shm", Uuid::new_v4().simple()));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        file.set_len(total_size as u64)?;
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        let payload = &mut mmap[SHM_HEADER_SIZE..total_size];
        let src_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(f0_hz.as_ptr() as *const u8, payload_bytes) };
        payload.copy_from_slice(src_bytes);
        let crc32 = crc32fast::hash(payload);

        let header = ShmHeader {
            magic: SHM_MAGIC,
            version: SHM_VERSION,
            channels: 1,
            sample_rate,
            layout: ShmLayout::F0CurveF32 as u32,
            num_frames: f0_hz.len() as u64,
            payload_bytes: payload_bytes as u64,
            crc32,
            flags: 1,
            reserved: [0u8; 16],
        };
        mmap[0..SHM_HEADER_SIZE].copy_from_slice(&header.encode());
        mmap.flush()?;

        Ok(Self {
            path,
            owned: true,
            mmap_mut: Some(mmap),
            mmap_ro: None,
            header,
        })
    }

    /// Open an existing slab produced by the worker process (unlink on drop if `take_ownership`).
    pub fn open_readonly(path: &Path, take_ownership: bool) -> Result<Self, IpcError> {
        let file = OpenOptions::new().read(true).open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let header = ShmHeader::decode(&mmap)?;
        let expected_size = SHM_HEADER_SIZE + header.payload_bytes as usize;
        if mmap.len() < expected_size {
            return Err(IpcError::Shm(format!(
                "truncated slab {}: len={} < expected={expected_size}",
                path.display(),
                mmap.len()
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            owned: take_ownership,
            mmap_mut: None,
            mmap_ro: Some(mmap),
            header,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &ShmHeader {
        &self.header
    }

    fn payload_slice(&self) -> &[u8] {
        let end = SHM_HEADER_SIZE + self.header.payload_bytes as usize;
        if let Some(m) = &self.mmap_ro {
            &m[SHM_HEADER_SIZE..end]
        } else if let Some(m) = &self.mmap_mut {
            &m[SHM_HEADER_SIZE..end]
        } else {
            &[]
        }
    }

    /// Read slab contents back into a planar `AudioBuffer` (verifies CRC32 if non-zero).
    pub fn read_audio(&self) -> Result<AudioBuffer, IpcError> {
        let layout = ShmLayout::from_u32(self.header.layout)?;
        if layout != ShmLayout::PlanarAudioF32 {
            return Err(IpcError::Shm("slab is not planar audio".to_string()));
        }
        let payload = self.payload_slice();
        if self.header.crc32 != 0 && crc32fast::hash(payload) != self.header.crc32 {
            return Err(IpcError::Shm(format!(
                "CRC32 mismatch on slab {}",
                self.path.display()
            )));
        }
        let ch_count = self.header.channels as usize;
        let frames = self.header.num_frames as usize;
        let expected_bytes = ch_count * frames * 4;
        if payload.len() != expected_bytes {
            return Err(IpcError::Shm(format!(
                "payload length mismatch: {} != {expected_bytes}",
                payload.len()
            )));
        }

        let mut channels = Vec::with_capacity(ch_count);
        for ch in 0..ch_count {
            let start = ch * frames * 4;
            let mut vec = vec![0.0_f32; frames];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload[start..start + frames * 4].as_ptr(),
                    vec.as_mut_ptr() as *mut u8,
                    frames * 4,
                );
            }
            channels.push(vec);
        }
        Ok(AudioBuffer::from_planar(self.header.sample_rate, channels)?)
    }

    /// Read slab contents back as a 1D `f32` vector (e.g., extracted F0 curve).
    pub fn read_f0_curve(&self) -> Result<Vec<f32>, IpcError> {
        let payload = self.payload_slice();
        if self.header.crc32 != 0 && crc32fast::hash(payload) != self.header.crc32 {
            return Err(IpcError::Shm(format!(
                "CRC32 mismatch on f0 slab {}",
                self.path.display()
            )));
        }
        let frames = self.header.num_frames as usize;
        if payload.len() != frames * 4 {
            return Err(IpcError::Shm("f0 payload length mismatch".to_string()));
        }
        let mut out = vec![0.0_f32; frames];
        unsafe {
            std::ptr::copy_nonoverlapping(
                payload.as_ptr(),
                out.as_mut_ptr() as *mut u8,
                frames * 4,
            );
        }
        Ok(out)
    }
}

impl Drop for ShmSlab {
    fn drop(&mut self) {
        self.mmap_mut.take();
        self.mmap_ro.take();
        if self.owned {
            let _ = fs::remove_file(&self.path);
        }
    }
}
