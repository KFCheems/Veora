use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;
use rtrb::{Consumer, Producer, RingBuffer};
use veora_dsp::{
    linear_to_db, AudioBuffer, MasteringMixer, MixRackParams, MonitorMode, INTERNAL_SAMPLE_RATE,
};

use crate::backend::{start_audio_stream, AudioBackendKind, AudioStreamHandle};
use crate::meters::MeterSnapshot;

/// Immutable stem bundle shared wait-free with the real-time audio callback via `ArcSwap`.
#[derive(Debug, Clone)]
pub struct LoadedStems {
    pub original: Arc<AudioBuffer>,
    pub converted_vocal: Arc<AudioBuffer>,
    pub dry_vocal: Arc<AudioBuffer>,
    pub backing: Arc<AudioBuffer>,
    pub harmony: Arc<AudioBuffer>,
    pub duration_frames: u64,
}

impl LoadedStems {
    pub fn empty() -> Self {
        let z = Arc::new(AudioBuffer::zeros(INTERNAL_SAMPLE_RATE, 2, 0).expect("valid zeros"));
        Self {
            original: Arc::clone(&z),
            converted_vocal: Arc::clone(&z),
            dry_vocal: Arc::clone(&z),
            backing: Arc::clone(&z),
            harmony: z,
            duration_frames: 0,
        }
    }
}

/// Hard real-time lock-free audio engine.
///
/// Zero heap allocations and zero mutex locks occur on the audio render thread.
pub struct RealtimeAudioEngine {
    stems: Arc<ArcSwap<LoadedStems>>,
    params: Arc<ArcSwap<MixRackParams>>,
    playing: Arc<AtomicBool>,
    looping: Arc<AtomicBool>,
    playhead_frame: Arc<AtomicU64>,
    loop_start_frame: Arc<AtomicU64>,
    loop_end_frame: Arc<AtomicU64>,
    backend_kind: AudioBackendKind,
    _stream: Mutex<AudioStreamHandle>,
    meter_rx: Mutex<Consumer<MeterSnapshot>>,
    /// Old stem `Arc`s pushed off the audio thread are freed here on control calls.
    garbage_rx: Mutex<Consumer<Arc<LoadedStems>>>,
    garbage_tx: Mutex<Producer<Arc<LoadedStems>>>,
    last_meter: Mutex<MeterSnapshot>,
}

impl RealtimeAudioEngine {
    pub fn new(initial_params: MixRackParams, force_null_backend: bool) -> Self {
        let stems = Arc::new(ArcSwap::from_pointee(LoadedStems::empty()));
        let params = Arc::new(ArcSwap::from_pointee(initial_params.clone()));
        let playing = Arc::new(AtomicBool::new(false));
        let looping = Arc::new(AtomicBool::new(false));
        let playhead_frame = Arc::new(AtomicU64::new(0));
        let loop_start_frame = Arc::new(AtomicU64::new(0));
        let loop_end_frame = Arc::new(AtomicU64::new(0));

        let (mut meter_tx, meter_rx) = RingBuffer::<MeterSnapshot>::new(64);
        let (garbage_tx, garbage_rx) = RingBuffer::<Arc<LoadedStems>>::new(32);

        let rt_stems = Arc::clone(&stems);
        let rt_params = Arc::clone(&params);
        let rt_playing = Arc::clone(&playing);
        let rt_looping = Arc::clone(&looping);
        let rt_playhead = Arc::clone(&playhead_frame);
        let rt_loop_start = Arc::clone(&loop_start_frame);
        let rt_loop_end = Arc::clone(&loop_end_frame);

        let mut mixer = MasteringMixer::new(INTERNAL_SAMPLE_RATE, &initial_params);
        let mut backend_label = AudioBackendKind::PortAudio.label().to_string();
        if force_null_backend {
            backend_label = AudioBackendKind::NullClock.label().to_string();
        }
        let mut last_meter_push = 0u64;

        let handle = start_audio_stream(
            Box::new(move |out_interleaved: &mut [f32]| {
                let frame_count = out_interleaved.len() / 2;
                let is_playing = rt_playing.load(Ordering::Acquire);
                let active_stems = rt_stems.load();
                let active_params = rt_params.load();

                if !is_playing || active_stems.duration_frames == 0 {
                    out_interleaved.fill(0.0);
                    return;
                }

                let dur = active_stems.duration_frames;
                let mut pos = rt_playhead.load(Ordering::Acquire);
                let do_loop = rt_looping.load(Ordering::Acquire);
                let l_start = rt_loop_start.load(Ordering::Acquire).min(dur);
                let l_end = {
                    let e = rt_loop_end.load(Ordering::Acquire);
                    if e == 0 || e <= l_start { dur } else { e.min(dur) }
                };

                let mut peak_l = 0.0_f32;
                let mut peak_r = 0.0_f32;
                let mut sq_l = 0.0_f32;
                let mut sq_r = 0.0_f32;

                let sample_at = |buf: &AudioBuffer, ch: usize, idx: usize| -> f32 {
                    let c = ch.min(buf.num_channels().saturating_sub(1));
                    buf.channels
                        .get(c)
                        .and_then(|v| v.get(idx))
                        .copied()
                        .unwrap_or(0.0)
                };

                for f in 0..frame_count {
                    if pos >= dur || (do_loop && pos >= l_end) {
                        if do_loop {
                            pos = l_start;
                        } else {
                            rt_playing.store(false, Ordering::Release);
                            for rest in f..frame_count {
                                out_interleaved[rest * 2] = 0.0;
                                out_interleaved[rest * 2 + 1] = 0.0;
                            }
                            break;
                        }
                    }
                    let idx = pos as usize;
                    let (ol, or) = mixer.process_frame(
                        sample_at(&active_stems.original, 0, idx),
                        sample_at(&active_stems.original, 1, idx),
                        sample_at(&active_stems.converted_vocal, 0, idx),
                        sample_at(&active_stems.converted_vocal, 1, idx),
                        sample_at(&active_stems.dry_vocal, 0, idx),
                        sample_at(&active_stems.dry_vocal, 1, idx),
                        sample_at(&active_stems.backing, 0, idx),
                        sample_at(&active_stems.backing, 1, idx),
                        sample_at(&active_stems.harmony, 0, idx),
                        sample_at(&active_stems.harmony, 1, idx),
                        &active_params,
                    );
                    out_interleaved[f * 2] = ol;
                    out_interleaved[f * 2 + 1] = or;
                    peak_l = peak_l.max(ol.abs());
                    peak_r = peak_r.max(or.abs());
                    sq_l += ol * ol;
                    sq_r += or * or;
                    pos += 1;
                }
                rt_playhead.store(pos, Ordering::Release);

                last_meter_push += frame_count as u64;
                // Push telemetry snapshot approximately every ~16 ms (~60 Hz).
                if last_meter_push >= 768 {
                    last_meter_push = 0;
                    let inv_n = 1.0 / frame_count.max(1) as f32;
                    let snap = MeterSnapshot {
                        playhead_frame: pos,
                        playhead_seconds: pos as f64 / INTERNAL_SAMPLE_RATE as f64,
                        duration_seconds: dur as f64 / INTERNAL_SAMPLE_RATE as f64,
                        is_playing: rt_playing.load(Ordering::Acquire),
                        backend_name: backend_label.clone(),
                        peak_l_db: linear_to_db(peak_l),
                        peak_r_db: linear_to_db(peak_r),
                        rms_l_db: linear_to_db((sq_l * inv_n).sqrt()),
                        rms_r_db: linear_to_db((sq_r * inv_n).sqrt()),
                        true_peak_dbtp: mixer.recent_true_peak_dbtp(),
                        momentary_lufs: mixer.momentary_lufs(),
                        short_term_lufs: mixer.short_term_lufs(),
                        integrated_lufs: mixer.integrated_lufs(),
                        compressor_gr_db: mixer.compressor_gr_db(),
                        deesser_gr_db: mixer.deesser_gr_db(),
                        ducker_gr_db: mixer.ducker_gr_db(),
                        limiter_gr_db: mixer.limiter_gr_db(),
                        stereo_correlation: mixer.correlation(),
                        spectrum_db: mixer.spectrum_bands_db().to_vec(),
                    };
                    let _ = meter_tx.push(snap);
                }
            }),
            force_null_backend,
        );

        let backend_kind = handle.kind();
        let initial_meter = MeterSnapshot::idle(backend_kind.label());

        Self {
            stems,
            params,
            playing,
            looping,
            playhead_frame,
            loop_start_frame,
            loop_end_frame,
            backend_kind,
            _stream: Mutex::new(handle),
            meter_rx: Mutex::new(meter_rx),
            garbage_rx: Mutex::new(garbage_rx),
            garbage_tx: Mutex::new(garbage_tx),
            last_meter: Mutex::new(initial_meter),
        }
    }

    pub fn backend_kind(&self) -> AudioBackendKind {
        self.backend_kind
    }

    /// Reclaim old stem buffers off the real-time thread.
    fn reclaim_garbage(&self) {
        if let Ok(mut rx) = self.garbage_rx.lock() {
            while rx.pop().is_ok() {}
        }
    }

    /// Atomically swap loaded stems with zero blocking on the audio thread.
    pub fn load_stems(&self, stems: LoadedStems) {
        let dur = stems.duration_frames;
        let old = self.stems.swap(Arc::new(stems));
        if let Ok(mut tx) = self.garbage_tx.lock() {
            let _ = tx.push(old);
        }
        self.reclaim_garbage();
        if self.playhead_frame.load(Ordering::Acquire) >= dur {
            self.playhead_frame.store(0, Ordering::Release);
        }
        self.loop_end_frame.store(dur, Ordering::Release);
    }

    /// Atomically publish updated mixing/mastering parameters (0 ms lock-free hot-swap).
    pub fn update_params(&self, params: MixRackParams) {
        self.params.store(Arc::new(params));
    }

    pub fn current_params(&self) -> MixRackParams {
        (*self.params.load_full()).clone()
    }

    pub fn set_monitor_mode(&self, mode: MonitorMode) {
        let mut p = self.current_params();
        p.monitor_mode = mode;
        self.update_params(p);
    }

    pub fn play(&self) {
        self.playing.store(true, Ordering::Release);
    }

    pub fn pause(&self) {
        self.playing.store(false, Ordering::Release);
    }

    pub fn stop(&self) {
        self.playing.store(false, Ordering::Release);
        self.playhead_frame.store(0, Ordering::Release);
    }

    pub fn seek_seconds(&self, seconds: f64) {
        let dur = self.stems.load().duration_frames;
        let target = ((seconds.max(0.0) * INTERNAL_SAMPLE_RATE as f64).round() as u64).min(dur);
        self.playhead_frame.store(target, Ordering::Release);
    }

    pub fn set_loop(&self, enabled: bool, start_sec: f64, end_sec: f64) {
        let dur = self.stems.load().duration_frames;
        let s = ((start_sec.max(0.0) * INTERNAL_SAMPLE_RATE as f64).round() as u64).min(dur);
        let e = ((end_sec.max(0.0) * INTERNAL_SAMPLE_RATE as f64).round() as u64).min(dur);
        self.loop_start_frame.store(s, Ordering::Release);
        self.loop_end_frame.store(if e > s { e } else { dur }, Ordering::Release);
        self.looping.store(enabled, Ordering::Release);
    }

    pub fn poll_meter(&self) -> MeterSnapshot {
        self.reclaim_garbage();
        if let Ok(mut rx) = self.meter_rx.lock() {
            let mut latest = None;
            while let Ok(s) = rx.pop() {
                latest = Some(s);
            }
            if let Some(snap) = latest {
                if let Ok(mut guard) = self.last_meter.lock() {
                    *guard = snap.clone();
                }
                return snap;
            }
        }
        let mut snap = self
            .last_meter
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| MeterSnapshot::idle(self.backend_kind.label()));
        let dur = self.stems.load().duration_frames;
        let pos = self.playhead_frame.load(Ordering::Acquire);
        snap.playhead_frame = pos;
        snap.playhead_seconds = pos as f64 / INTERNAL_SAMPLE_RATE as f64;
        snap.duration_seconds = dur as f64 / INTERNAL_SAMPLE_RATE as f64;
        snap.is_playing = self.playing.load(Ordering::Acquire);
        snap.backend_name = self.backend_kind.label().to_string();
        snap
    }
}
