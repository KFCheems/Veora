use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn unique_tmp_path(target: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("veora");
    target.with_file_name(format!(".{stem}.tmp.{}.{seq}", std::process::id()))
}

use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use serde::{Deserialize, Serialize};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::{resample_buffer, AudioBuffer, DspError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WavBitDepth {
    Int24,
    Float32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportBitDepth {
    Wav24,
    Wav32f,
    Flac24,
}

/// Deterministic xorshift64 PRNG for repeatable TPDF triangular dither.
struct TpdfDither {
    state: u64,
}

impl TpdfDither {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Triangular PDF dither spanning `[-1.0, +1.0]` LSB.
    #[inline]
    fn next_tri(&mut self) -> f64 {
        self.next_u01() - self.next_u01()
    }
}

/// Decode WAV, FLAC, MP3, OGG, AAC/M4A files via pure-Rust Symphonia into planar `f32`.
pub fn decode_audio_file(path: &Path) -> Result<AudioBuffer, DspError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| DspError::Decode(format!("probe failed for {}: {e}", path.display())))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| DspError::Decode("no audio track found".to_string()))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let sample_rate = codec_params
        .sample_rate
        .ok_or_else(|| DspError::Decode("missing sample rate metadata".to_string()))?;
    let expected_channels = codec_params.channels.map_or(2, |c| c.count());

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| DspError::Decode(format!("decoder init failed: {e}")))?;

    let mut planar: Vec<Vec<f32>> = vec![Vec::new(); expected_channels];
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(DspError::Decode(format!("packet read error: {e}"))),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = *audio_buf.spec();
                let ch_count = spec.channels.count();
                if ch_count == 0 {
                    continue;
                }
                if planar.len() != ch_count {
                    planar = vec![Vec::new(); ch_count];
                }
                let sbuf = sample_buf.get_or_insert_with(|| {
                    SampleBuffer::<f32>::new(audio_buf.capacity() as u64, spec)
                });
                if sbuf.capacity() < audio_buf.frames() * ch_count {
                    *sbuf = SampleBuffer::<f32>::new(audio_buf.capacity() as u64, spec);
                }
                sbuf.copy_interleaved_ref(audio_buf);
                let interleaved = sbuf.samples();
                for frame in interleaved.chunks_exact(ch_count) {
                    for ch in 0..ch_count {
                        planar[ch].push(frame[ch]);
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => {
                // Skip isolated corrupt frames rather than aborting entire song import.
                continue;
            }
            Err(e) => return Err(DspError::Decode(format!("decode error: {e}"))),
        }
    }

    if planar.is_empty() || planar[0].is_empty() {
        return Err(DspError::EmptyBuffer);
    }

    AudioBuffer::from_planar(sample_rate, planar)
}

/// Atomically persist bytes to disk: write unique `.tmp` -> `sync_all()` -> `rename`,
/// with RAII temp cleanup on any failure.
fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), DspError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = unique_tmp_path(path);
    let mut guard = TempFileGuard::new(tmp_path.clone());
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    guard.disarm();
    Ok(())
}

/// Export WAV (24-bit integer with TPDF dither or 32-bit IEEE float), resampling if needed.
/// Zero-copy when `buffer.sample_rate == target_sr`.
pub fn export_wav(
    buffer: &AudioBuffer,
    path: &Path,
    bit_depth: WavBitDepth,
    target_sr: u32,
) -> Result<(), DspError> {
    let resampled;
    let buf: &AudioBuffer = if buffer.sample_rate != target_sr {
        resampled = resample_buffer(buffer, target_sr)?;
        &resampled
    } else {
        buffer
    };

    let ch_count = buf.num_channels();
    let frames = buf.num_frames();
    if ch_count == 0 || frames == 0 {
        return Err(DspError::EmptyBuffer);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = unique_tmp_path(path);
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let spec = match bit_depth {
        WavBitDepth::Int24 => hound::WavSpec {
            channels: ch_count as u16,
            sample_rate: buf.sample_rate,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        },
        WavBitDepth::Float32 => hound::WavSpec {
            channels: ch_count as u16,
            sample_rate: buf.sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    };

    {
        let mut writer = hound::WavWriter::create(&tmp_path, spec)
            .map_err(|e| DspError::Encode(format!("wav writer create failed: {e}")))?;
        let mut dither = TpdfDither::new(0x5645_4F52_4132_3400);
        const SCALE_24: f64 = 8_388_607.0; // 2^23 - 1

        #[allow(clippy::needless_range_loop)]
        for i in 0..frames {
            for ch in 0..ch_count {
                let raw = buf.channels[ch][i];
                let s = if raw.is_finite() { raw } else { 0.0 };
                match bit_depth {
                    WavBitDepth::Int24 => {
                        let d = (s as f64) * SCALE_24 + dither.next_tri();
                        let q = d.round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                        writer
                            .write_sample(q)
                            .map_err(|e| DspError::Encode(e.to_string()))?;
                    }
                    WavBitDepth::Float32 => {
                        writer
                            .write_sample(s)
                            .map_err(|e| DspError::Encode(e.to_string()))?;
                    }
                }
            }
        }
        writer
            .finalize()
            .map_err(|e| DspError::Encode(format!("wav finalize failed: {e}")))?;
    }

    // On Windows, FlushFileBuffers (used by sync_all) requires write access (GENERIC_WRITE);
    // File::open() is read-only and fails with ERROR_ACCESS_DENIED (os error 5).
    fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)?
        .sync_all()?;
    fs::rename(&tmp_path, path)?;
    guard.disarm();
    Ok(())
}

/// Export RFC 9639 lossless 24-bit FLAC via pure-Rust `flacenc` with TPDF dither.
/// Zero-copy when `buffer.sample_rate == target_sr`.
pub fn export_flac_24bit(buffer: &AudioBuffer, path: &Path, target_sr: u32) -> Result<(), DspError> {
    let resampled;
    let buf: &AudioBuffer = if buffer.sample_rate != target_sr {
        resampled = resample_buffer(buffer, target_sr)?;
        &resampled
    } else {
        buffer
    };

    let ch_count = buf.num_channels();
    let frames = buf.num_frames();
    if ch_count == 0 || frames == 0 {
        return Err(DspError::EmptyBuffer);
    }

    let mut dither = TpdfDither::new(0x464C_4143_3234_5450);
    const SCALE_24: f64 = 8_388_607.0;
    let mut interleaved_i32 = Vec::with_capacity(frames * ch_count);
    #[allow(clippy::needless_range_loop)]
    for i in 0..frames {
        for ch in 0..ch_count {
            let raw = buf.channels[ch][i];
            let s = if raw.is_finite() { raw } else { 0.0 };
            let d = (s as f64) * SCALE_24 + dither.next_tri();
            interleaved_i32.push(d.round().clamp(-8_388_608.0, 8_388_607.0) as i32);
        }
    }

    let mut config = flacenc::config::Encoder::default();
    if frames < config.block_size {
        config.block_size = frames.max(16);
    }
    // Use exact bit counting for fixed-LPC order selection so high-energy 24-bit streams
    // never fall through flacenc's ApproxEnt estimator into bloated 3x-WAV Rice residuals.
    config.subframe_coding.fixed.order_sel = flacenc::config::OrderSel::BitCount;
    config.subframe_coding.qlpc.lpc_order = 12;
    let config = config
        .into_verified()
        .map_err(|(_, e)| DspError::Encode(format!("flac config verify failed: {e:?}")))?;

    let source = flacenc::source::MemSource::from_samples(
        &interleaved_i32,
        ch_count,
        24,
        buf.sample_rate as usize,
    );

    let flac_stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| DspError::Encode(format!("flac encode failed: {e:?}")))?;

    let mut sink = ByteSink::new();
    flac_stream
        .write(&mut sink)
        .map_err(|e| DspError::Encode(format!("flac bitstream write failed: {e:?}")))?;

    let mut bytes = sink.as_slice().to_vec();
    // RFC 9639 strict fix: `flacenc::encode_with_fixed_block_size` emits fixed-strategy frames
    // (`blocking_strategy = 0`) while setting STREAMINFO.min_block_size to the trailing short frame.
    // Strict demuxers (including Symphonia) require `min_block_size == max_block_size` for fixed streams.
    if bytes.len() >= 12 && &bytes[0..4] == b"fLaC" && (bytes[4] & 0x7f) == 0 {
        bytes[8] = bytes[10];
        bytes[9] = bytes[11];
    }
    atomic_write_bytes(path, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_team_export_wav_and_flac_sanitize_nan_and_leave_zero_tmp_files() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_codec_red_team_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let sr = 48_000u32;
        let mut ch = vec![0.15_f32; 4_800];
        ch[10] = f32::NAN;
        ch[20] = f32::INFINITY;
        ch[30] = f32::NEG_INFINITY;
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();

        let wav32 = tmp_dir.join("out32.wav");
        let wav24 = tmp_dir.join("out24.wav");
        let flac24 = tmp_dir.join("out24.flac");

        export_wav(&buf, &wav32, WavBitDepth::Float32, sr).unwrap();
        export_wav(&buf, &wav24, WavBitDepth::Int24, sr).unwrap();
        export_flac_24bit(&buf, &flac24, sr).unwrap();

        for p in [&wav32, &wav24, &flac24] {
            let dec = decode_audio_file(p).unwrap();
            assert!(
                dec.channels.iter().all(|c| c.iter().all(|s| s.is_finite())),
                "decoded {} contained non-finite sample",
                p.display()
            );
        }

        let leftovers: Vec<_> = fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "leaked temp files: {leftovers:?}");

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
