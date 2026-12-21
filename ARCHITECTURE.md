# Veora — Architecture Specification

Veora is a decoupled, studio-grade AI vocal cover desktop workstation combining:

`Ingest Hygiene -> Stem Separation -> De-Reverb / Harmony Isolation -> Pitch Extraction & Voice Conversion (RVC v2 / Seed-VC / Acoustic Morph) -> Real-Time Mastering & Lossless Export`

## Strict Three-Plane Decoupling

1. **Plane 1 — Blade-Sharp Interactive UI (`apps/desktop/src/`)**
   - Tauri v2 WebView + React 19 + TypeScript + High-DPI HTML5 Canvas.
   - Zero heavy audio or inference work in the JS thread; receives lightweight 60 Hz telemetry (`veora://meters`) and pipeline progress (`veora://pipeline-progress`).
   - Obsidian Slate & Warm Tungsten hardware console aesthetic with instant A/B stem switching (`Original | Cover | VocalOnly | BackingOnly`) and collapsible Pro Workstation drawer (Piano-Roll F0 editor, Parametric EQ + FFT + Dynamics + FDN Reverb + EBU R128 mastering console, Models/VRAM/WAL Inspector).

2. **Plane 2 — Rust Native Core & Wait-Free Audio Engine (`crates/`)**
   - `veora-dsp`: Pure, deterministic, zero-async DSP math and codecs.
     - Internal canonical format: **48,000 Hz, planar `f32` (`f64` filter accumulators)**.
     - 128-tap / 64-tap Kaiser-windowed polyphase Sinc resampler with explicit PDC delay reporting.
     - Exact ITU-R BS.1770-4 / EBU R128 loudness meter (bilinear-transformed K-weighting, 400 ms / 75% overlap, dual gating -70 LUFS / -10 LU, LRA).
     - 4× oversampled polyphase Kaiser-Sinc True Peak limiter with 5 ms monotonic-deque lookahead and program-dependent release (`<= -1.0 dBTP`).
     - GCC-PHAT sub-sample phase alignment + 4-point cubic Hermite fractional delay.
     - Dual-threshold hysteresis vocal gate with 15 ms lookahead and breath-band preservation (`120 Hz-4.5 kHz` vocal / `2.5-9 kHz` breath).
     - 4-band RBJ Parametric EQ with analytical magnitude response evaluation.
     - Linkwitz-Riley 4th-order split-band De-Esser, stereo-linked soft-knee Vocal Compressor, vocal-envelope 1.5–4.5 kHz Backing Pocket Sidechain Ducker.
     - 8-channel Walsh-Hadamard Feedback Delay Network (FDN) reverb with pre-delay, HPF/LPF input conditioning, and per-line high-frequency damping.
     - FFT-accelerated YIN-FFT pitch tracker (100 Hz / 480-sample hop) with parabolic interpolation and octave-jump median smoothing.
     - Built-in STFT Mid-Side + HPSS Wiener stem separator, spectral late-reverb suppression, and Levinson-Durbin / Cepstral Acoustic Voice Morpher.
     - Pure-Rust codecs: Symphonia decoding, Hound WAV (24-bit TPDF / 32-bit float), Flacenc 24-bit FLAC (TPDF), atomic temp-write + `fsync` + `rename`.
   - `veora-ipc`: 64-byte AVX-512 aligned POSIX `/dev/shm` `mmap` slab transport (`ShmHeader` verified at compile time to be 64 bytes) + length-prefixed Unix Domain Socket JSON-RPC 2.0 client with cancellation, heartbeat, and auto-restart.
   - `veora-audio`: Hard real-time lock-free engine using `ArcSwap` parameter/stem swapping, `rtrb` SPSC garbage disposal + 60 Hz meter ring buffer, and runtime `libloading` audio backends (`libportaudio.so.2` -> `libpulse-simple.so.0` -> headless clock-paced null backend).
   - `veora-core`: Content-addressed immutable `.vblob` mmap store (atomic write + CRC32), SQLite WAL crash-recoverable state machine (`projects`, `pipeline_jobs`, `stage_checkpoints`, `pitch_edits`, `models`, `app_settings`), SHA-256 DAG incremental cache with partial invalidation, model inspector/scanner, and deterministic studio demo fixture generator.

3. **Plane 3 — Isolated Python GPU Inference Worker (`worker/veora_infer/`)**
   - Runs as a separate OS process supervised by `veora-ipc` so driver panics or GPU OOM never crash the DAW UI or real-time audio engine.
   - Exact byte-compatible 64-byte `ShmHeader` (`<8sIIIIQQII16s`) zero-copy `mmap` <-> `numpy.frombuffer(..., dtype=np.float32)`.
   - `VramGovernor`: live ROCm (`rocm-smi`), CUDA (`torch.cuda` / `nvidia-smi`), or host RAM probing, strict budget ceiling, stage-by-stage eviction (`gc.collect()` + `empty_cache()`), adaptive chunk sizing, and 3-step halving OOM circuit breaker with clean CPU fallback.
   - Pluggable ONNX/PyTorch runners for BS-RoFormer/MDX-Net separation, UVR De-Reverb/Karaoke, RMVPE/FCPE pitch extraction, RVC v2 (ContentVec + optional FAISS + NSF-HiFiGAN), and Seed-VC zero-shot reference cloning, paired with production vectorized NumPy/SciPy DSP engines when neural checkpoints are absent.

## Crash Recovery & Cache Invalidation Rules

- Every stage persists its output blobs atomically (`.tmp.<uuid>` -> `sync_all()` -> `rename`) before committing its `stage_checkpoints` row in SQLite WAL (`PRAGMA synchronous=FULL`).
- Stage input fingerprint: `SHA-256(stage_id || upstream_hashes || canonical_params_json)`.
- Modifying F0 pitch edits, transpose semitones, index rate, protect, or voice target invalidates **only** `VoiceConvert` and `MixMaster`; `Ingest`, `Separate`, `DeReverb`, and `PitchExtract` hit cache instantaneously.
- Modifying EQ, De-Esser, Compressor, Reverb, Pocket Ducker, Auto-LUFS Match, or Monitor Mode updates `ArcSwap<MixRackParams>` on the live audio thread in **0 ms** with 8 ms parameter smoothing.
- On startup, any `pipeline_jobs` row left in `running` is marked `interrupted` and surfaced for one-click checkpoint resumption.
