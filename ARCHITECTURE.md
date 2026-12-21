# Veora v2 — 100% Pure-Native Living Acoustic Performance Engine

Veora v2 abolishes Python, PyTorch, `pip`/`uv`, IPC sidecar daemons, and multi-GB model environments. Every layer — from dual-resolution vocal isolation and on-device neural Voice DNA training to 3D binaural acoustics, orbital choreography, and real-time keyboard singing — runs inside **one pure-native Rust engine**.

## Core Architectural Breakthroughs

1. **Pure-Rust Neural Vocal Engine (`crates/veora-nn`)**
   - Scratch-built `f32` residual MLP runtime with exact reverse-mode backpropagation and mini-batch AdamW (`tensor.rs`, `voice_net.rs`).
   - **On-Device Instant Voice DNA Distillation (`distill.rs`)**: Converts any 5–30 s vocal or song clip into a CRC32-verified **~62 KB `.vvoice` Neural Voice DNA Capsule** (`VEORAVOX` header + metadata + `f32` weights) in under 1 second on CPU.
   - **Neural Harmonic-Plus-Noise (HNM) Synthesizer (`hnm_synth.rs`)**: Phase-continuous 56-harmonic glottal synthesis shaped directly in latent/output space by blended multi-star `VoiceDnaNet` predictions, combined with true aperiodic consonant/breath residual preservation.
   - **Sing From Void (`synthesize_from_void_phrase`)**: Pure zero-input singing synthesis driven by melody F0, 5-vowel formant trajectories (`Ah/Eh/Ee/Oh/Oo`), and glottal emotion curves.
   - **Zero-Dependency SafeTensors Inspector (`safetensors.rs`)**: Bounds-checked binary metadata reader.

2. **Dual-Resolution Separation, Autonomous Choreography & Live Gesture Playback (`crates/veora-dsp`)**
   - Dual-resolution STFT (`nfft = 4096`) Mid-Side + temporal harmonicity percussive-suppression Wiener separator preserving exact `vocal + backing == input` reconstruction.
   - Breath-bounded phrase atomization (`1.4–4.2 s`) and Krumhansl-Schmuckler 24-key scale locking.
   - Zero-allocation `ChoreographyMode` (`Static`, `SlowOrbit`, `BreathingSway`, `ChorusSurge`) and inline `GesturePointRuntime` playback directly inside `LivingSceneMixer::process_scene_frame`.
   - 3D binaural wavefield spatialization (Woodworth-Schlosberg ITD, head-shadow ILD/LPF, air absorption, near-field proximity bass, 6-wall 1st-order image-source reflections, shared 8-ch Walsh-Hadamard FDN diffusion).

3. **Zero-Latency Audio + Multi-Core Parallel Crystallizer (`crates/veora-audio` + `crates/veora-core`)**
   - Wait-free `ArcSwap` hot-swapping of crystallized phrase tiles mid-playback with 15 ms raised-cosine crossfading.
   - Built-in 0 ms lock-free formant vocal keyboard synth (`trigger_live_note`) routed through the active venue reverb.
   - Playhead-first multi-core parallel HNM crystallization via `std::thread::scope`.
   - Portable `.veora.json` scene capsules, immutable `.vblob` mmap cache (GC-protected for all scene stems & tiles), and SQLite WAL persistence.

4. **Observatory UI & Standalone Native CLI (`apps/desktop` + `crates/veora-cli`)**
   - Three entry portals: Obsidian Demo Stage, **Create From Void**, and Local Audio.
   - Voice DNA Forging, `.vvoice` Import/Export, Orbital Choreography cycling, Live `A–K` vocal keyboard synth, Semantic Director commands, and Pure-Native CPU/SIMD telemetry.
   - Standalone CLI commands: `veora direct`, `veora forge`, `veora inspect`, `veora produce`, `veora --version`.

## Workspace Layout

- `crates/veora-dsp` — Pure-Rust 48 kHz DSP, codecs, phrase atomization, 3D binaural spatializer, choreography, glottal expression, live pitch shifter, and `LivingSceneMixer`.
- `crates/veora-nn` — Pure-Rust neural runtime, AdamW Voice DNA distillation (`.vvoice`), HNM & Void singing synthesis, and SafeTensors inspector.
- `crates/veora-audio` — Lock-free `LivingSceneAudioEngine` with 0 ms live vocal keyboard synth and telemetry.
- `crates/veora-core` — `.vblob` mmap store, SQLite WAL state, `SceneDirector`, Semantic Conductor, pure-native 6-stage DAG, and FFmpeg MP4 renderer.
- `crates/veora-cli` — Standalone single-binary CLI (`direct`, `forge`, `inspect`, `produce`).
- `apps/desktop` — Tauri v2 + React 19 + High-DPI Canvas Living Acoustic Observatory.
