# Veora

Decoupled desktop AI vocal cover workstation built with **Rust + Tauri v2 + React 19 + PyTorch (ROCm/CUDA)**. Combines stem separation, harmony/de-reverb isolation, neural pitch extraction, 48 kHz singing voice conversion (RVC v2), built-in TITAN-48k GPU training, real-time mastering, lossless WAV/FLAC export, and music video rendering into one crash-recoverable pipeline.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full system blueprint and dataflow specification.

## Workspace Layout

- `crates/veora-dsp` — Pure-Rust, zero-allocation DSP & codecs (128-tap Kaiser polyphase Sinc resampling, ITU-R BS.1770-4 / EBU R128 loudness, 4x oversampled True Peak limiting `<= -1.0 dBTP`, GCC-PHAT sub-sample phase alignment, dual-threshold hysteresis vocal gate, 4-band RBJ EQ, phase-coherent 3-band LR4 De-Esser preserving air frequencies, soft-knee compressor, 8-ch Walsh-Hadamard FDN reverb, YIN-FFT pitch tracker, Symphonia/Hound/pure-Rust 24-bit FLAC codecs).
- `crates/veora-ipc` — 64-byte aligned `/dev/shm` shared-memory slab + length-prefixed UDS JSON-RPC 2.0 client with async pipe draining.
- `crates/veora-audio` — Lock-free real-time audio engine (`ArcSwap` + `rtrb`, PortAudio dynamic loading with headless fallback).
- `crates/veora-core` — Content-addressed atomic `.vblob` mmap store, SQLite WAL crash recovery, SHA-256 6-stage DAG orchestrator, FFmpeg H.264/AAC-320k 9:16 & 16:9 music video renderer.
- `crates/veora-cli` — End-to-end `veora` CLI (`produce`, `train`, `characters`).
- `apps/desktop` — Tauri v2 + React 19 + TypeScript hardware-console workstation UI.
- `worker/veora_infer` — Isolated Python inference & training daemon:
  - 3-stage vocal isolation: `BS-RoFormer` → `Mel-Band-RoFormer Karaoke` → `UVR-DeEcho-DeReverb`
  - Pure-PyTorch `RMVPE` F0 extractor
  - Pure-PyTorch `RVC v2` 48 kHz synthesizer (HuggingFace ContentVec, FAISS retrieval, duration-preserving formant shift, ROCm native conv fast path)
  - Built-in `RVC v2` 48 kHz GPU trainer (`veora_infer/trainer.py`, TITAN-48k compatible, BF16 autocast, 64-frame bucketing, automatic FAISS index build)

## Releases & Installers

Pre-built cross-platform desktop installers and portable CLI archives are published via GitHub Actions on [GitHub Releases](https://github.com/KFCheems/Veora/releases):

- **Linux (`x86_64`)**: `.deb`, `.rpm`, `.AppImage`, and `veora-*-linux-x86_64.tar.gz`
- **Windows (`x86_64`)**: `.exe` (NSIS), `.msi`, and `veora-*-windows-x86_64.zip`
- **macOS (`arm64` / `x86_64`)**: `.dmg`, `veora-*-macos-arm64.tar.gz`, and `veora-*-macos-x86_64.tar.gz` (if Gatekeeper blocks an unsigned build, run `xattr -cr /Applications/Veora.app`)
- **Checksums**: `SHA256SUMS.txt`

> **Python Worker & FFmpeg**: Release packages include the lightweight `worker/` source (no multi-GB `.venv`). Desktop builds automatically stage `worker/` into your user data dir (`~/.local/share/veora/worker` on Linux, `%LOCALAPPDATA%\Veora\worker` on Windows, `~/Library/Application Support/Veora/worker` on macOS). Run `uv sync --project <worker_dir>` (or point `VEORA_PYTHON` / `VEORA_WORKER_DIR` to an existing ROCm/CUDA venv), and install `ffmpeg` + `ffprobe` on `PATH` for MP4 rendering.

## Quickstart

### Build & Test

```bash
# Rust tests & lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Release CLI
cargo build --release -p veora-cli

# Python worker tests
uv run --project worker pytest -v

# Desktop frontend & Tauri app
pnpm --dir apps/desktop run build
cargo build --manifest-path apps/desktop/src-tauri/Cargo.toml
```

### Produce a Cover & Music Video

```bash
ROCR_VISIBLE_DEVICES=0 ./target/release/veora produce \
  --song "<local audio | URL | query>" \
  --character "<alias | hf://owner/repo/subdir | /path/to/model.pth>" \
  --transpose 0 \
  --index-rate 0.55 \
  --formant-shift 1.0 \
  --target-lufs -11.0 \
  --title "<Track Title>" \
  --cover "<cover.jpg>" \
  --aspect 9:16 \
  --output-dir "./outputs/cover"
```

### Train a Custom 48 kHz RVC v2 Model (TITAN-48k)

```bash
ROCR_VISIBLE_DEVICES=0 ./target/release/veora train \
  --input "<dry vocal or song directory>" \
  --name "<ModelName>" \
  --output-dir "./outputs/trained_models/<ModelName>" \
  --separate-vocals \
  --epochs 80 \
  --batch-size 16 \
  --save-epochs 40,60,80
```
