# Veora v2 — Living Acoustic Performance Engine

Veora v2 reinvents vocal creation from first principles as a **Living Acoustic Observatory** built with **Rust + Tauri v2 + React 19 + PyTorch (ROCm/CUDA)**. Instead of tracks, parameter walls, and blocking progress bars, Veora atomizes songs into breath-bounded phrases and lets you direct voices, emotion, harmony, timbre, and 3D binaural space live while neural synthesis crystallizes seamlessly mid-playback.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full system blueprint.

## What's New in v2 (`v2-next`)

- **Dual-Reality Live Engine**: 0 ms lock-free physical DSP (`LivePitchShifter` + `GlottalExpressionProcessor` + `BinauralActorSpatializer`) paired with playhead-prioritized streaming neural tile crystallization hot-swapped via `ArcSwap` with 15 ms raised-cosine crossfading.
- **3D Acoustic Stage & Binaural Wavefield**: Place up to 8 vocal actors inside 6 physical venues (`Booth`, `Studio`, `Hall`, `Cathedral`, `Arena`, `Void`) with Woodworth-Schlosberg ITD/ILD, air absorption, proximity bass, 6-wall image-source reflections, and shared 8-ch Walsh-Hadamard FDN diffusion.
- **Voice Constellation**: Position RVC v2 models, reference dry vocals, and 4 built-in physical archetypes in a continuous acoustic timbre starfield; drag an actor's Identity Orb to morph and phase-align multi-star hybrids.
- **Semantic Director & Gesture Automation**: Shape performances with natural Chinese/English commands (`"高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂"`) or record live stage/expression gestures directly.
- **Breath-Bounded Phrase Ribbon & Scale Lock**: Krumhansl-Schmuckler 24-key detection locks diatonic harmonies (`+3rd`, `-3rd`, `+5th`, `±8va`, `Whisper`) to the song's key.
- **Studio RVC v2 Fidelity & Multi-Register Pipeline**: Cross-gender ContentVec guide pre-shift (`>= +5 st`) with voiced log-F0 smoothing, Karaoke Lead-Preservation Rescue Guard (prevents `mel_band_roformer_karaoke` from stripping distorted/layered lead vocals), and Dual-Register Adaptive Octave Lock (`--transpose auto`) with breath-snapped switching and harmonic glitch folding.

## Workspace Layout

- `crates/veora-dsp` — Pure-Rust, zero-allocation 48 kHz DSP, codecs, phrase atomization, 3D binaural spatializer, glottal expression, live pitch shifter, Voice Constellation, and `LivingSceneMixer`.
- `crates/veora-ipc` — 64-byte aligned `/dev/shm` slab transport + UDS/TCP JSON-RPC 2.0 client.
- `crates/veora-audio` — Lock-free `LivingSceneAudioEngine` (and legacy `RealtimeAudioEngine`).
- `crates/veora-core` — `.vblob` mmap store, SQLite WAL state, `SceneDirector`, Semantic Conductor, 6-stage DAG orchestrator, and FFmpeg MP4 renderer.
- `crates/veora-cli` — `veora` CLI (`direct`, `produce`, `train`, `characters`).
- `apps/desktop` — Tauri v2 + React 19 + High-DPI Canvas Living Acoustic Observatory UI.
- `worker/veora_infer` — Isolated Python daemon with `WarmTileEngine`, `VramGovernor`, BS-RoFormer, RMVPE, RVC v2 synthesis & TITAN-48k training.

## Build & Verify

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
uv run --project worker pytest -v
pnpm --dir apps/desktop run build
cargo build --manifest-path apps/desktop/src-tauri/Cargo.toml
cargo build --release --locked -p veora-cli
```

## CLI Usage

### Direct a Living Acoustic Scene (`veora direct`)

```bash
./target/release/veora direct \
  --demo \
  --direction "高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂" \
  --dsp-only \
  --output-dir "./outputs/living_scene"
```

Pass `--song <path|url|query>` and repeatable `--character <alias|hf://...|model.pth>` (omitting `--dsp-only`) for full warm GPU RVC v2 crystallization and multi-star spatial mastering.

### Legacy Batch Cover (`veora produce`) & Training (`veora train`)

```bash
ROCR_VISIBLE_DEVICES=0 ./target/release/veora produce \
  --song "<local audio | URL | query>" \
  --character "<alias | hf://owner/repo/subdir | /path/to/model.pth>" \
  --transpose auto \
  --target-lufs -11.0 \
  --output-dir "./outputs/cover"

ROCR_VISIBLE_DEVICES=0 ./target/release/veora train \
  --input "<dry vocal or song directory>" \
  --name "<ModelName>" \
  --output-dir "./outputs/trained_models/<ModelName>" \
  --separate-vocals --epochs 80 --batch-size 16
```
