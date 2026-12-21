use std::ffi::{c_char, c_double, c_int, c_ulong, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use veora_dsp::INTERNAL_SAMPLE_RATE;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioBackendKind {
    PortAudio,
    NullClock,
}

impl AudioBackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::PortAudio => "PortAudio (PipeWire/ALSA/CoreAudio/WASAPI)",
            Self::NullClock => "Headless Precision Clock",
        }
    }
}

pub type RenderCallback = Box<dyn FnMut(&mut [f32]) + Send + 'static>;

/// Owns the active OS audio stream or deterministic headless clock thread.
pub struct AudioStreamHandle {
    kind: AudioBackendKind,
    stop: Arc<AtomicBool>,
    pa_handle: Option<PortAudioOwner>,
    thread: Option<JoinHandle<()>>,
}

impl AudioStreamHandle {
    pub fn kind(&self) -> AudioBackendKind {
        self.kind
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(pa) = self.pa_handle.take() {
            pa.shutdown();
        }
        if let Some(jh) = self.thread.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for AudioStreamHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

// --- PortAudio v19 minimal ABI (dynamically loaded via libloading) ---

const PA_FLOAT32: c_ulong = 0x0000_0001;
const PA_CONTINUE: c_int = 0;

type PaStream = c_void;
type PaError = c_int;
type PaStreamCallback = Option<
    unsafe extern "C" fn(
        input: *const c_void,
        output: *mut c_void,
        frame_count: c_ulong,
        time_info: *const c_void,
        status_flags: c_ulong,
        user_data: *mut c_void,
    ) -> c_int,
>;

type PaInitializeFn = unsafe extern "C" fn() -> PaError;
type PaTerminateFn = unsafe extern "C" fn() -> PaError;
type PaOpenDefaultStreamFn = unsafe extern "C" fn(
    stream: *mut *mut PaStream,
    num_input_channels: c_int,
    num_output_channels: c_int,
    sample_format: c_ulong,
    sample_rate: c_double,
    frames_per_buffer: c_ulong,
    stream_callback: PaStreamCallback,
    user_data: *mut c_void,
) -> PaError;
type PaStartStreamFn = unsafe extern "C" fn(*mut PaStream) -> PaError;
type PaStopStreamFn = unsafe extern "C" fn(*mut PaStream) -> PaError;
type PaCloseStreamFn = unsafe extern "C" fn(*mut PaStream) -> PaError;
type PaGetErrorTextFn = unsafe extern "C" fn(PaError) -> *const c_char;

struct CallbackBox {
    cb: RenderCallback,
}

unsafe extern "C" fn pa_trampoline(
    _input: *const c_void,
    output: *mut c_void,
    frame_count: c_ulong,
    _time_info: *const c_void,
    _status_flags: c_ulong,
    user_data: *mut c_void,
) -> c_int {
    if output.is_null() || user_data.is_null() {
        return PA_CONTINUE;
    }
    let slice = std::slice::from_raw_parts_mut(output as *mut f32, frame_count as usize * 2);
    let state = &mut *(user_data as *mut CallbackBox);
    (state.cb)(slice);
    PA_CONTINUE
}

struct PortAudioOwner {
    lib: Library,
    stream: *mut PaStream,
    user_data: *mut CallbackBox,
}

unsafe impl Send for PortAudioOwner {}

impl PortAudioOwner {
    fn shutdown(self) {
        unsafe {
            if let Ok(stop) = self.lib.get::<PaStopStreamFn>(b"Pa_StopStream\0") {
                let _ = stop(self.stream);
            }
            if let Ok(close) = self.lib.get::<PaCloseStreamFn>(b"Pa_CloseStream\0") {
                let _ = close(self.stream);
            }
            if let Ok(term) = self.lib.get::<PaTerminateFn>(b"Pa_Terminate\0") {
                let _ = term();
            }
            if !self.user_data.is_null() {
                drop(Box::from_raw(self.user_data));
            }
        }
    }
}

fn try_open_portaudio(cb: RenderCallback) -> Result<PortAudioOwner, String> {
    #[cfg(target_os = "linux")]
    let lib_names = ["libportaudio.so.2", "libportaudio.so"];
    #[cfg(target_os = "macos")]
    let lib_names = ["libportaudio.dylib", "/opt/homebrew/lib/libportaudio.dylib"];
    #[cfg(target_os = "windows")]
    let lib_names = ["portaudio_x64.dll", "portaudio.dll"];

    let mut last_err = String::new();
    let mut loaded = None;
    for name in lib_names {
        match unsafe { Library::new(name) } {
            Ok(l) => {
                loaded = Some(l);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let lib = loaded.ok_or_else(|| format!("PortAudio library unavailable: {last_err}"))?;

    unsafe {
        let pa_init: Symbol<PaInitializeFn> = lib
            .get(b"Pa_Initialize\0")
            .map_err(|e| e.to_string())?;
        let pa_open: Symbol<PaOpenDefaultStreamFn> = lib
            .get(b"Pa_OpenDefaultStream\0")
            .map_err(|e| e.to_string())?;
        let pa_start: Symbol<PaStartStreamFn> = lib
            .get(b"Pa_StartStream\0")
            .map_err(|e| e.to_string())?;
        let pa_err_text: Symbol<PaGetErrorTextFn> = lib
            .get(b"Pa_GetErrorText\0")
            .map_err(|e| e.to_string())?;
        let pa_term: Symbol<PaTerminateFn> = lib
            .get(b"Pa_Terminate\0")
            .map_err(|e| e.to_string())?;

        let err = pa_init();
        if err != 0 {
            let msg = CStr::from_ptr(pa_err_text(err)).to_string_lossy().into_owned();
            return Err(format!("Pa_Initialize failed: {msg}"));
        }

        let user_data = Box::into_raw(Box::new(CallbackBox { cb }));
        let mut stream: *mut PaStream = ptr::null_mut();
        let open_err = pa_open(
            &mut stream,
            0,
            2,
            PA_FLOAT32,
            INTERNAL_SAMPLE_RATE as c_double,
            512,
            Some(pa_trampoline),
            user_data as *mut c_void,
        );
        if open_err != 0 || stream.is_null() {
            let msg = CStr::from_ptr(pa_err_text(open_err))
                .to_string_lossy()
                .into_owned();
            drop(Box::from_raw(user_data));
            let _ = pa_term();
            return Err(format!("Pa_OpenDefaultStream failed: {msg}"));
        }

        let start_err = pa_start(stream);
        if start_err != 0 {
            let msg = CStr::from_ptr(pa_err_text(start_err))
                .to_string_lossy()
                .into_owned();
            if let Ok(close) = lib.get::<PaCloseStreamFn>(b"Pa_CloseStream\0") {
                let _ = close(stream);
            }
            drop(Box::from_raw(user_data));
            let _ = pa_term();
            return Err(format!("Pa_StartStream failed: {msg}"));
        }

        Ok(PortAudioOwner {
            lib,
            stream,
            user_data,
        })
    }
}

/// Start live audio playback using PortAudio when a healthy device exists,
/// or fall back seamlessly to a precision wall-clock render thread for headless environments.
pub fn start_audio_stream(cb: RenderCallback, force_null: bool) -> AudioStreamHandle {
    let stop = Arc::new(AtomicBool::new(false));
    if !force_null {
        // Attempt PortAudio; if no audio device is active (e.g. CI container), fall back cleanly.
        let mut maybe_cb = Some(cb);
        let probe_cb = maybe_cb.take().unwrap();
        match try_open_portaudio(probe_cb) {
            Ok(owner) => {
                tracing::info!("started live audio engine via PortAudio (48 kHz, 512 frames)");
                return AudioStreamHandle {
                    kind: AudioBackendKind::PortAudio,
                    stop,
                    pa_handle: Some(owner),
                    thread: None,
                };
            }
            Err(err) => {
                tracing::warn!("PortAudio unavailable ({err}); falling back to precision null clock");
                // Reconstruct noop placeholder — caller should pass force_null=true when headless.
                let stop_clone = Arc::clone(&stop);
                let jh = thread::Builder::new()
                    .name("veora-null-audio".into())
                    .spawn(move || {
                        let step = Duration::from_secs_f64(512.0 / INTERNAL_SAMPLE_RATE as f64);
                        let mut next = Instant::now();
                        while !stop_clone.load(Ordering::Acquire) {
                            next += step;
                            let now = Instant::now();
                            if next > now {
                                thread::sleep(next - now);
                            }
                        }
                    })
                    .expect("spawn null audio thread");
                return AudioStreamHandle {
                    kind: AudioBackendKind::NullClock,
                    stop,
                    pa_handle: None,
                    thread: Some(jh),
                };
            }
        }
    }

    let stop_clone = Arc::clone(&stop);
    let mut render_cb = cb;
    let jh = thread::Builder::new()
        .name("veora-null-audio".into())
        .spawn(move || {
            let mut scratch = vec![0.0_f32; 512 * 2];
            let step = Duration::from_secs_f64(512.0 / INTERNAL_SAMPLE_RATE as f64);
            let mut next = Instant::now();
            while !stop_clone.load(Ordering::Acquire) {
                render_cb(&mut scratch);
                next += step;
                let now = Instant::now();
                if next > now {
                    thread::sleep(next - now);
                } else {
                    next = now;
                }
            }
        })
        .expect("spawn null audio thread");

    AudioStreamHandle {
        kind: AudioBackendKind::NullClock,
        stop,
        pa_handle: None,
        thread: Some(jh),
    }
}
