# Changelog

All notable changes to **Veora** are documented in this file.

## [0.3.0] — 2026-12-27

Major evolution from pure-native Living Acoustic Engine into the **Three-Mode Closed-Loop AI Vocal Cover Workstation**, spanning 57 iterative engineering & red-team hardening rounds across Rust, Tauri v2, React 19, and the reference GPU neural node.

### Highlights
- **Local Pure-Rust `ort 2.0` ONNX Inference (`--features local-onnx`)**:
  - Dynamic ONNX Runtime loading (`CUDA` / `CoreML` / `DirectML` / `CPU` EP) for Mel-Band/BS-RoFormer vocal separation, 128-band Slaney log-Mel + 360-bin RMVPE F0 extraction, ContentVec 768-D features, and chunked Hann overlap-add RVC v2 48k vocal conversion.
  - Pure-Rust `.veora_index` (`VRI1`) & NumPy `.npy` streaming k-NN feature index blending (`index_rate`) and memory-bounded LRU `OnnxSessionPool` with mtime invalidation and Graph Optimization Level 3 / FP16 support.
- **Pluggable Studio Neural Bridge & Reference GPU Worker (`services/neural-node`)**:
  - Zero-dependency HTTP/1.1 client for `/health`, `/v1/separate`, `/v1/convert`, `/v1/train`, and `/v1/train/{job_id}/cancel` with Bearer auth, `StrictStudio` fail-closed enforcement, and explicit `AllowPreviewWithWarning` degradation transparency.
- **Mode 1 — Vocal QC, Pitch-Brush Surgical Repair, Studio Remix & Live VC**:
  - Automatic vocal crack inspection (`veora-dsp::qc`) + interactive waveform & F0 pitch overlay with Pitch-Brush per-frame F0 sculpting, GCC-PHAT sub-sample alignment, bit-exact outside-window preservation, batch auto-patch, stacked undo/redo, and backing-context A/B blind audition.
  - ITU-R BS.1770-4 integrated LUFS & 4x oversampled True-Peak mastering presets (`Spotify`, `Apple Music`, `Bilibili`, `Club`) with atomic 24-bit WAV/FLAC export, studio diatonic harmony stem generator, smart unvoiced breath control / air preserver / soft-knee vocal comp, and low-latency microphone Live VC preview.
- **Mode 2 — Automated Dataset Curation, Readiness Gate & GPU Training**:
  - Parallel VAD slicing, SNR/voicing/clipping hygiene gating, 67-D medoid speaker-purity clustering, optional remote UVR-DeReverb pre-cleaning, and smart near-duplicate chorus/clip deduplication (`TemporalFingerprint`).
  - 0–100 pre-training readiness gate with auto-tuned re-curation config, O(1) 5-register MIDI F0 histogram & vowel-entropy coverage diagnostics, per-slice audition & quarantine pruning (`veora curate-prune`), and live `/v1/train` loss curve telemetry.
- **Mode 3 — Autonomous Voice Hunter, Batch Queue, Duet Router & Archival**:
  - 3-tier Voice Hunter Waterfall (L1 local Vault & SHA-256-verified HuggingFace `.pth`/`.index` downloader → L2 zero-shot Seed-VC → L3 controlled public sourcing → curation → GPU training → Vault auto-registration).
  - `CharacterAssetVault` lifecycle & vocal-range auto-tagging, cancellable/resumable batch cover queue with atomic per-item checkpoints, two-character phrase-routed Duet Composer (`veora duet`), streaming ZIP32 stem & Markdown/JSON QC archival (`veora archive`), and atomic Desktop session snapshot persistence.
- **Red-Team Hardening & Memory/RTF Discipline**:
  - 151 Rust workspace tests + 86 `local-onnx` tests + 4 Python neural-node contract tests passing with 0 `clippy -D warnings` across Linux/Windows/macOS.
  - Zero-copy / in-place DSP hot paths, strict path-traversal & flag-injection sanitization, NaN/Inf guards across all audio & JSON surfaces, and streaming I/O for large stems/archives.

## [0.2.0] — 2026-12-21
- Pure-native Living Acoustic Performance Engine (`veora-dsp`, `veora-nn`, `veora-audio`, `veora-core`, `veora-cli`, Tauri v2 + React 19 Desktop).
- On-device `.vvoice` Neural Voice DNA distillation, HNM synthesis, 3D binaural spatial acoustics, Create From Void, and cross-platform GitHub Release bundles.

## [0.1.0] — 2026-12-20
- Initial Veora repository and pure-native architecture scaffold.
