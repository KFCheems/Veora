# Veora v2 — Living Acoustic Performance Engine

Veora v2 reinvents vocal creation from first principles: instead of 1990s DAW tracks, knob walls, and blocking progress bars, Veora is a **Living Acoustic Observatory** combining real-time physical vocal synthesis, playhead-prioritized streaming neural crystallization, a 3D binaural acoustic stage, a continuous Voice Constellation timbre field, and a natural-language Semantic Director.

## Five First-Principles Breakthroughs

1. **Breath-Bounded Phrase Atomization & Scale Intelligence (`veora-dsp/src/phrase.rs`)**
   - Splits vocals at real breath/silence valleys (`1.4–4.2 s`) into contiguous `PhraseSegment` atoms with normalized `energy_rank` (verse vs chorus).
   - Automatic Krumhansl-Schmuckler 24-key detection (`DetectedScale`) guarantees harmonic twins lock musically inside the song's key.

2. **Dual-Reality Live Engine (0 ms Physical DSP + Hot-Swapped Neural Tiles)**
   - **Layer 0 (0 ms, Lock-Free Rust)**: `LivePitchShifter` + `GlottalExpressionProcessor` + `BinauralActorSpatializer` respond instantaneously as you sculpt pitch, cry/tension, breath, timbre, or 3D space.
   - **Layer 1 (Warm Streaming Neural Crystallizer)**: `SceneDirector::crystallize_scene_streaming` orders breath-bounded phrase tiles starting at the edited phrase and live playhead, dispatches them to `WarmTileEngine` (LRU warm-residency RVC v2 GPU cache in `worker/veora_infer/tile_engine.py`), and hot-swaps them sample-accurately into `LivingSceneAudioEngine` via `ArcSwap` with **15 ms raised-cosine crossfading** while playback never pauses.

3. **3D Physical Acoustic Stage & Binaural Wavefield (`veora-dsp/src/spatial.rs` & `scene_mixer.rs`)**
   - Up to 8 simultaneous `VocalActor`s placed at 3D coordinates `(x, y, z)` inside 6 architectural venues (`IntimateBooth`, `MidnightStudio`, `ConcertHall`, `GlassCathedral`, `NeonArena`, `OpenVoid`).
   - Real Woodworth-Schlosberg ITD fractional cubic-Hermite delays, contralateral head-shadow ILD/LPF, inverse-distance attenuation + air absorption, near-field proximity bass warmth, 6-wall 1st-order image-source early reflections, and shared 8-channel Walsh-Hadamard FDN late diffusion.
   - Shared verbatim by real-time playback and offline two-pass EBU R128 lossless mastering (`<= -1.0 dBTP` 4× oversampled True Peak limiter).

4. **Voice Constellation Continuous Timbre Field (`veora-dsp/src/constellation.rs` & `tile_engine.py`)**
   - Voices (4 built-in physical vocal-tract archetypes, reference dry vocals, and RVC v2 `.pth` checkpoints) become Stars placed by real acoustic fingerprints `(brightness_x, register_y)`.
   - Dragging an actor's Identity Orb computes smooth Gaussian RBF gravitational weights, morphing cepstral envelopes in real time and fusing multi-star neural renders via FFT GCC-PHAT phase alignment in the worker.

5. **Living Acoustic Observatory UI & Semantic Director (`apps/desktop/src/` & `veora-core/src/conductor.rs`)**
   - Full-bleed 60 fps High-DPI Canvas observatory: 3D Acoustic Stage, Voice Constellation, 2D Glottal Sculpture Pad, Living Phrase Ribbon brush sculptor, Chinese/English Semantic Director command bar, live gesture automation recording (`REC GESTURE`), and slide-over Acoustics Lab drawer (64-band FFT, EBU R128, Warm VRAM governance, WAV/FLAC/Spatial Stems/MP4 export).

## Three-Plane Decoupling (Preserved)

- **Plane 1 (`apps/desktop/src/`)**: Tauri v2 + React 19 + TypeScript + High-DPI HTML5 Canvas. Zero DSP/ML work on the JS thread; consumes 60 Hz `veora://scene-meters` and live `veora://tile-update` events.
- **Plane 2 (`crates/`)**:
  - `veora-dsp`: Zero-allocation 48 kHz planar `f32` (`f64` accumulators) DSP math, codecs, phrase atomization, 3D binaural spatializer, glottal expression, live dual-grain pitch shifter, Voice Constellation, and `LivingSceneMixer`.
  - `veora-ipc`: 64-byte aligned `/dev/shm` mmap slabs + length-prefixed UDS/TCP JSON-RPC 2.0 (`synthesize_phrase_tile`, `analyze_voice_star`, plus legacy batch stage RPCs).
  - `veora-audio`: Lock-free `LivingSceneAudioEngine` (`ArcSwap` + `rtrb`, PortAudio dynamic loading with precision headless clock fallback) alongside legacy `RealtimeAudioEngine`.
  - `veora-core`: Content-addressed `.vblob` mmap store (GC-protected for all scene tiles & stars), SQLite WAL persistence (`living_scenes` + legacy `projects`), `SceneDirector`, Semantic Conductor, and FFmpeg MP4 renderer.
  - `veora-cli`: `veora direct`, `veora produce`, `veora train`, and `veora characters`.
- **Plane 3 (`worker/veora_infer/`)**: Isolated Python GPU/CPU worker daemon hosting `WarmTileEngine` (warm LRU RVC v2 cache + GCC-PHAT multi-star fusion + Voice Star analyzer), `VramGovernor`, BS-RoFormer/Karaoke/DeEcho, RMVPE, and RVC v2 48 kHz training.

## Durability & Cache Rules

- Every crystallized tile is content-addressed by `SHA-256(lead_dry_hash || actor_timbre_weights || expression || harmony || f0_slice || tension_slice || breath_slice)` and committed atomically to `.vblob` + SQLite WAL `living_scenes`.
- All scene audio stems, reference stars, and crystallized tiles are protected from `.vblob` garbage collection.
- Legacy `veora produce` 6-stage DAG checkpoints remain 100% supported and backwards compatible.
