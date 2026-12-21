use serde::{Deserialize, Serialize};
use veora_dsp::fft_meter::SPECTRUM_BANDS;

/// Lightweight 60 Hz real-time metering snapshot pushed from the audio thread via `rtrb`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeterSnapshot {
    pub playhead_frame: u64,
    pub playhead_seconds: f64,
    pub duration_seconds: f64,
    pub is_playing: bool,
    pub backend_name: String,
    pub peak_l_db: f32,
    pub peak_r_db: f32,
    pub rms_l_db: f32,
    pub rms_r_db: f32,
    pub true_peak_dbtp: f32,
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
    pub compressor_gr_db: f32,
    pub deesser_gr_db: f32,
    pub ducker_gr_db: f32,
    pub limiter_gr_db: f32,
    pub stereo_correlation: f32,
    pub spectrum_db: Vec<f32>,
}

impl MeterSnapshot {
    pub fn idle(backend_name: &str) -> Self {
        Self {
            playhead_frame: 0,
            playhead_seconds: 0.0,
            duration_seconds: 0.0,
            is_playing: false,
            backend_name: backend_name.to_string(),
            peak_l_db: -120.0,
            peak_r_db: -120.0,
            rms_l_db: -120.0,
            rms_r_db: -120.0,
            true_peak_dbtp: -120.0,
            momentary_lufs: -120.0,
            short_term_lufs: -120.0,
            integrated_lufs: -120.0,
            compressor_gr_db: 0.0,
            deesser_gr_db: 0.0,
            ducker_gr_db: 0.0,
            limiter_gr_db: 0.0,
            stereo_correlation: 1.0,
            spectrum_db: vec![-90.0; SPECTRUM_BANDS],
        }
    }
}
