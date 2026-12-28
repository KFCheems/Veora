use std::fs::{self, File};
use std::collections::VecDeque;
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

/// Configuration for bounded-memory streaming audio chunking and silence stripping.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StreamingChunkConfig {
    /// Maximum active chunk duration in seconds before forcing a clean chunk boundary (default `120.0`, clamped `5.0..=600.0`).
    pub max_chunk_sec: f32,
    /// RMS threshold in dBFS below which a 20 ms window counts as silence (default `-46.0`, clamped `-72.0..=-18.0`).
    pub silence_threshold_db: f32,
    /// Minimum contiguous silence duration in seconds before stripping dead air and splitting chunks (default `1.5`, clamped `0.25..=30.0`).
    pub min_silence_drop_sec: f32,
    /// Number of normalized temporal energy bins (`0.0..=1.0`) returned in [`StreamingChunkReport::energy_map`] (default `64`, clamped `8..=256`).
    pub energy_map_bins: usize,
}

impl Default for StreamingChunkConfig {
    fn default() -> Self {
        Self {
            max_chunk_sec: 120.0,
            silence_threshold_db: -46.0,
            min_silence_drop_sec: 1.5,
            energy_map_bins: 64,
        }
    }
}

impl StreamingChunkConfig {
    pub fn sanitized(self) -> Self {
        Self {
            max_chunk_sec: if self.max_chunk_sec.is_finite() {
                self.max_chunk_sec.clamp(5.0, 600.0)
            } else {
                120.0
            },
            silence_threshold_db: if self.silence_threshold_db.is_finite() {
                self.silence_threshold_db.clamp(-72.0, -18.0)
            } else {
                -46.0
            },
            min_silence_drop_sec: if self.min_silence_drop_sec.is_finite() {
                self.min_silence_drop_sec.clamp(0.25, 30.0)
            } else {
                1.5
            },
            energy_map_bins: self.energy_map_bins.clamp(8, 256),
        }
    }
}

/// One bounded active audio chunk emitted by [`decode_audio_file_streaming_chunks`].
#[derive(Debug, Clone)]
pub struct StreamingAudioChunk {
    pub chunk_index: usize,
    pub start_sec: f32,
    pub end_sec: f32,
    pub buffer: AudioBuffer,
}

/// Telemetry & normalized temporal energy activity map emitted by [`decode_audio_file_streaming_chunks`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingChunkReport {
    pub total_input_sec: f32,
    pub active_kept_sec: f32,
    pub silence_stripped_sec: f32,
    pub chunks_emitted: usize,
    pub peak_chunk_sec: f32,
    pub energy_map: Vec<f32>,
}

/// Stream-decode WAV/FLAC/MP3/OGG/AAC into bounded active chunks while stripping long silent gaps
/// and building a compact normalized temporal energy activity map.
///
/// Designed for long livestream / voice-acting recordings (10–60+ min) so Mode 2/3 dataset curation
/// never buffers dead air into RAM before resampling, dereverb, or speaker clustering.
pub fn decode_audio_file_streaming_chunks(
    path: &Path,
    cfg: &StreamingChunkConfig,
) -> Result<(Vec<StreamingAudioChunk>, StreamingChunkReport), DspError> {
    let clean = cfg.sanitized();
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
    let sr = sample_rate.max(1);
    let mut ch_count = codec_params.channels.map_or(2, |c| c.count()).max(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| DspError::Decode(format!("decoder init failed: {e}")))?;

    let win_frames = (sr as usize / 50).max(64); // 20 ms analysis window
    let pad_frames = ((0.15 * sr as f64).round() as usize).max(win_frames);
    let max_chunk_frames = ((clean.max_chunk_sec as f64) * sr as f64).round() as usize;
    let min_drop_frames = ((clean.min_silence_drop_sec as f64) * sr as f64).round() as usize;
    let thresh_lin = crate::db_to_linear(clean.silence_threshold_db) as f64;

    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut pending_win: Vec<Vec<f32>> = vec![Vec::with_capacity(win_frames); ch_count];
    let mut cur_planar: Vec<Vec<f32>> = vec![Vec::new(); ch_count];
    let mut cur_chunk_start_frame: usize = 0;
    let mut pre_roll: Vec<VecDeque<f32>> = vec![VecDeque::with_capacity(pad_frames); ch_count];
    let mut chunks: Vec<StreamingAudioChunk> = Vec::new();
    let mut win_rms_series: Vec<f32> = Vec::new();

    let mut total_frames: usize = 0;
    let mut active_kept_frames: usize = 0;
    let mut silence_stripped_frames: usize = 0;
    let mut consecutive_silent_frames: usize = 0;
    let mut peak_chunk_frames: usize = 0;

    let emit_chunk = |cur_planar: &mut Vec<Vec<f32>>,
                      start_frame: usize,
                      chunks: &mut Vec<StreamingAudioChunk>,
                      active_kept_frames: &mut usize,
                      peak_chunk_frames: &mut usize|
     -> Result<(), DspError> {
        let len = cur_planar.first().map_or(0, Vec::len);
        if len == 0 {
            return Ok(());
        }
        let chs = cur_planar.len();
        let mut taken = std::mem::replace(cur_planar, vec![Vec::new(); chs]);
        // Prune excess Vec doubling slack (up to ~50% RAM on long 120s chunks).
        for ch in &mut taken {
            if ch.capacity() > ch.len().saturating_add(sr as usize) {
                ch.shrink_to_fit();
            }
        }
        let buf = AudioBuffer::from_planar(sr, taken)?;
        *active_kept_frames += len;
        *peak_chunk_frames = (*peak_chunk_frames).max(len);
        let idx = chunks.len();
        chunks.push(StreamingAudioChunk {
            chunk_index: idx,
            start_sec: start_frame as f32 / sr as f32,
            end_sec: (start_frame + len) as f32 / sr as f32,
            buffer: buf,
        });
        Ok(())
    };

    let process_window = |win: &mut Vec<Vec<f32>>,
                          win_start_frame: usize,
                          cur_planar: &mut Vec<Vec<f32>>,
                          cur_chunk_start_frame: &mut usize,
                          pre_roll: &mut Vec<VecDeque<f32>>,
                          chunks: &mut Vec<StreamingAudioChunk>,
                          win_rms_series: &mut Vec<f32>,
                          active_kept_frames: &mut usize,
                          silence_stripped_frames: &mut usize,
                          consecutive_silent_frames: &mut usize,
                          peak_chunk_frames: &mut usize|
     -> Result<(), DspError> {
        let wlen = win.first().map_or(0, Vec::len);
        if wlen == 0 {
            return Ok(());
        }
        let nch = win.len();
        let mut sq = 0.0_f64;
        for i in 0..wlen {
            let mut m = 0.0_f64;
            for ch in win.iter_mut() {
                let v = ch[i];
                if v.is_finite() {
                    m += v as f64;
                } else {
                    ch[i] = 0.0;
                }
            }
            m /= nch.max(1) as f64;
            sq += m * m;
        }
        let rms = (sq / wlen as f64).sqrt();
        win_rms_series.push(rms as f32);

        if rms >= thresh_lin {
            if cur_planar[0].is_empty() {
                let pre_len = pre_roll[0].len();
                *cur_chunk_start_frame = win_start_frame.saturating_sub(pre_len);
                if pre_len > 0 {
                    for (dst, src) in cur_planar.iter_mut().zip(pre_roll.iter_mut()) {
                        let (a, b) = src.as_slices();
                        dst.extend_from_slice(a);
                        dst.extend_from_slice(b);
                        src.clear();
                    }
                    *silence_stripped_frames = silence_stripped_frames.saturating_sub(pre_len);
                }
            }
            for (dst, src) in cur_planar.iter_mut().zip(win.iter()) {
                dst.extend_from_slice(src);
            }
            *consecutive_silent_frames = 0;

            if cur_planar[0].len() >= max_chunk_frames {
                emit_chunk(
                    cur_planar,
                    *cur_chunk_start_frame,
                    chunks,
                    active_kept_frames,
                    peak_chunk_frames,
                )?;
            }
        } else {
            *consecutive_silent_frames += wlen;
            if !cur_planar[0].is_empty() {
                if *consecutive_silent_frames <= min_drop_frames {
                    for (dst, src) in cur_planar.iter_mut().zip(win.iter()) {
                        dst.extend_from_slice(src);
                    }
                    if cur_planar[0].len() >= max_chunk_frames {
                        emit_chunk(
                            cur_planar,
                            *cur_chunk_start_frame,
                            chunks,
                            active_kept_frames,
                            peak_chunk_frames,
                        )?;
                    }
                } else {
                    // Long silence threshold crossed: keep a 150 ms natural tail, trim excess dead air, emit chunk.
                    let excess = (*consecutive_silent_frames).saturating_sub(pad_frames);
                    let trim_from_chunk = excess.saturating_sub(wlen).min(cur_planar[0].len());
                    if trim_from_chunk > 0 {
                        let new_len = cur_planar[0].len() - trim_from_chunk;
                        for ch in cur_planar.iter_mut() {
                            ch.truncate(new_len);
                        }
                        *silence_stripped_frames += trim_from_chunk;
                    }
                    *silence_stripped_frames += wlen;
                    emit_chunk(
                        cur_planar,
                        *cur_chunk_start_frame,
                        chunks,
                        active_kept_frames,
                        peak_chunk_frames,
                    )?;
                    // Seed pre_roll with this window for smooth next-chunk onset.
                    for (pr, src) in pre_roll.iter_mut().zip(win.iter()) {
                        pr.clear();
                        let keep = src.len().min(pad_frames);
                        pr.extend(src[src.len() - keep..].iter().copied());
                    }
                }
            } else {
                *silence_stripped_frames += wlen;
                for (pr, src) in pre_roll.iter_mut().zip(win.iter()) {
                    pr.extend(src.iter().copied());
                    while pr.len() > pad_frames {
                        pr.pop_front();
                    }
                }
            }
        }

        for ch in win.iter_mut() {
            ch.clear();
        }
        Ok(())
    };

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
                let pkt_ch = spec.channels.count();
                if pkt_ch == 0 {
                    continue;
                }
                if pkt_ch != ch_count {
                    if !cur_planar[0].is_empty() {
                        emit_chunk(
                            &mut cur_planar,
                            cur_chunk_start_frame,
                            &mut chunks,
                            &mut active_kept_frames,
                            &mut peak_chunk_frames,
                        )?;
                    }
                    ch_count = pkt_ch;
                    pending_win = vec![Vec::with_capacity(win_frames); ch_count];
                    cur_planar = vec![Vec::new(); ch_count];
                    pre_roll = vec![VecDeque::with_capacity(pad_frames); ch_count];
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
                    for (ch_idx, &s) in frame.iter().enumerate() {
                        pending_win[ch_idx].push(s);
                    }
                    total_frames += 1;
                    if pending_win[0].len() >= win_frames {
                        let win_start = total_frames - pending_win[0].len();
                        process_window(
                            &mut pending_win,
                            win_start,
                            &mut cur_planar,
                            &mut cur_chunk_start_frame,
                            &mut pre_roll,
                            &mut chunks,
                            &mut win_rms_series,
                            &mut active_kept_frames,
                            &mut silence_stripped_frames,
                            &mut consecutive_silent_frames,
                            &mut peak_chunk_frames,
                        )?;
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(DspError::Decode(format!("decode error: {e}"))),
        }
    }

    if !pending_win[0].is_empty() {
        let win_start = total_frames.saturating_sub(pending_win[0].len());
        process_window(
            &mut pending_win,
            win_start,
            &mut cur_planar,
            &mut cur_chunk_start_frame,
            &mut pre_roll,
            &mut chunks,
            &mut win_rms_series,
            &mut active_kept_frames,
            &mut silence_stripped_frames,
            &mut consecutive_silent_frames,
            &mut peak_chunk_frames,
        )?;
    }

    // Flush any remaining active chunk at EOF (trimming trailing silence if it exceeded pad).
    if !cur_planar[0].is_empty() {
        if consecutive_silent_frames > pad_frames {
            let trim = (consecutive_silent_frames - pad_frames).min(cur_planar[0].len());
            let new_len = cur_planar[0].len() - trim;
            for ch in cur_planar.iter_mut() {
                ch.truncate(new_len);
            }
            silence_stripped_frames += trim;
        }
        emit_chunk(
            &mut cur_planar,
            cur_chunk_start_frame,
            &mut chunks,
            &mut active_kept_frames,
            &mut peak_chunk_frames,
        )?;
    }

    if total_frames == 0 {
        return Err(DspError::EmptyBuffer);
    }

    // Downsample window RMS series into normalized `energy_map_bins` (0.0..=1.0).
    let bins = clean.energy_map_bins.min(win_rms_series.len().max(1));
    let mut energy_map = vec![0.0_f32; bins];
    if !win_rms_series.is_empty() {
        let mut max_rms = 0.0_f32;
        for (b, slot) in energy_map.iter_mut().enumerate() {
            let s = (b * win_rms_series.len()) / bins;
            let e = (((b + 1) * win_rms_series.len()) / bins).max(s + 1).min(win_rms_series.len());
            let peak = win_rms_series[s..e]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            *slot = peak;
            if peak > max_rms {
                max_rms = peak;
            }
        }
        if max_rms > 1.0e-6 {
            for v in &mut energy_map {
                *v = ((*v / max_rms).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
            }
        }
    }

    let report = StreamingChunkReport {
        total_input_sec: total_frames as f32 / sr as f32,
        active_kept_sec: active_kept_frames as f32 / sr as f32,
        silence_stripped_sec: silence_stripped_frames as f32 / sr as f32,
        chunks_emitted: chunks.len(),
        peak_chunk_sec: peak_chunk_frames as f32 / sr as f32,
        energy_map,
    };
    Ok((chunks, report))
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

    #[test]
    fn streaming_chunker_strips_long_silence_and_builds_normalized_energy_map() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_stream_chunk_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let sr = 48_000u32;
        // Construct 7.0s audio: 1.5s active (440 Hz) + 3.5s dead silence + 2.0s active (330 Hz)
        let mut ch = vec![0.0_f32; sr as usize * 7];
        for (i, s) in ch.iter_mut().take(sr as usize * 3 / 2).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        for (i, s) in ch.iter_mut().skip(sr as usize * 5).enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.30 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
        }
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
        let wav_path = tmp_dir.join("livestream.wav");
        export_wav(&buf, &wav_path, WavBitDepth::Int24, sr).unwrap();

        let cfg = StreamingChunkConfig {
            max_chunk_sec: 120.0,
            silence_threshold_db: -46.0,
            min_silence_drop_sec: 1.2,
            energy_map_bins: 32,
        };
        let (chunks, rep) = decode_audio_file_streaming_chunks(&wav_path, &cfg).unwrap();
        assert_eq!(chunks.len(), 2, "expected 2 active chunks across 3.5s gap: {:?}", rep);
        assert!(
            rep.silence_stripped_sec >= 2.5,
            "expected >=2.5s silence stripped, got {:.2}s",
            rep.silence_stripped_sec
        );
        assert!(
            rep.active_kept_sec >= 3.2 && rep.active_kept_sec <= 4.3,
            "unexpected active_kept_sec: {:.2}s",
            rep.active_kept_sec
        );
        assert_eq!(rep.energy_map.len(), 32);
        // Middle silence bins should be near zero while start & end bins are active.
        assert!(rep.energy_map[2] > 0.5);
        assert!(rep.energy_map[15] < 0.05);
        assert!(rep.energy_map[28] > 0.7);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn red_team_streaming_chunker_enforces_max_chunk_cap_and_handles_all_silence() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_stream_chunk_red_team_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let sr = 48_000u32;
        // 1) Continuous 12s tone with max_chunk_sec=5.0 -> must split into 3 bounded chunks (<=5.05s each).
        let mut tone = vec![0.0_f32; sr as usize * 12];
        for (i, s) in tone.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.20 * (2.0 * std::f32::consts::PI * 261.63 * t).sin();
        }
        let tone_wav = tmp_dir.join("long_tone.wav");
        export_wav(&AudioBuffer::from_planar(sr, vec![tone]).unwrap(), &tone_wav, WavBitDepth::Int24, sr).unwrap();

        let (chunks, rep) = decode_audio_file_streaming_chunks(
            &tone_wav,
            &StreamingChunkConfig {
                max_chunk_sec: 5.0,
                silence_threshold_db: f32::NAN,
                min_silence_drop_sec: f32::INFINITY,
                energy_map_bins: 16,
            },
        )
        .unwrap();
        assert_eq!(chunks.len(), 3, "expected 3 bounded chunks for 12s @ 5s cap: {:?}", rep);
        assert!(rep.peak_chunk_sec <= 5.05);

        // 2) Pure silence -> 0 chunks, full duration reported as stripped without panic.
        let silent_wav = tmp_dir.join("silent.wav");
        export_wav(
            &AudioBuffer::from_planar(sr, vec![vec![0.0_f32; sr as usize * 2]]).unwrap(),
            &silent_wav,
            WavBitDepth::Int24,
            sr,
        )
        .unwrap();
        let (s_chunks, s_rep) =
            decode_audio_file_streaming_chunks(&silent_wav, &StreamingChunkConfig::default())
                .unwrap();
        assert!(s_chunks.is_empty());
        assert!(s_rep.silence_stripped_sec >= 1.9);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn red_team_streaming_chunker_prunes_excess_capacity_and_preserves_pre_roll_onset() {
        let sr = 48_000_u32;
        let tmp_dir = std::env::temp_dir().join(format!(
            "veora_stream_redteam_cap_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        // 2.5s dead-air intro + 3.0s active tone
        let mut mono = vec![0.0_f32; (sr as f32 * 5.5) as usize];
        let onset = (sr as f32 * 2.5) as usize;
        for (i, s) in mono[onset..].iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.28 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
        }
        let wav_path = tmp_dir.join("intro_silence.wav");
        export_wav(&AudioBuffer::from_planar(sr, vec![mono]).unwrap(), &wav_path, WavBitDepth::Int24, sr).unwrap();

        let (chunks, rep) =
            decode_audio_file_streaming_chunks(&wav_path, &StreamingChunkConfig::default())
                .unwrap();
        assert_eq!(chunks.len(), 1);
        // Pre-roll preserves ~150 ms before 2.5s onset -> start_sec around 2.35s
        assert!(
            chunks[0].start_sec >= 2.25 && chunks[0].start_sec <= 2.42,
            "expected ~2.35s pre-roll onset, got {}",
            chunks[0].start_sec
        );
        // Capacity slack must be pruned to <= len + sr
        let ch = &chunks[0].buffer.channels[0];
        assert!(
            ch.capacity() <= ch.len() + sr as usize,
            "excess heap slack not pruned: cap={} len={}",
            ch.capacity(),
            ch.len()
        );
        assert!(rep.silence_stripped_sec >= 2.2);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
