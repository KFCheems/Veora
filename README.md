# Veora v0.3.0 — Three-Mode Closed-Loop AI Vocal Cover Workstation

A pure-Rust single-binary **AI Vocal Cover & Living Acoustic Workstation** built with **Rust + Tauri v2 + React 19**. Supports zero-Python offline neural inference via optional `ort 2.0` (`local-onnx`: Mel-Band RoFormer + RMVPE + ContentVec + RVC v2) as well as pluggable remote GPU studio inference/training nodes (`services/neural-node`) with strict `StrictStudio` fail-closed integrity and explicit, transparent preview-mode warnings.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the system blueprint and [CHANGELOG.md](./CHANGELOG.md) for release notes.

## Three-Mode Closed-Loop Architecture

### Mode 1 — Existing Voice Model & Surgical Vocal Repair
- **Automatic Vocal Crack QC (`veora inspect-qc`)**: Detects hard clips, octave-jump cracks, and sibilance spikes across full tracks with high-DPI interactive waveform & F0 pitch-curve overlays.
- **Surgical Pitch-Brush & Batch Auto-Patch (`veora patch`)**: Localized ±1.5s neural window re-synthesis with per-frame F0 Pitch-Brush sculpting, GCC-PHAT sub-sample alignment, Hann crossfading, bit-exact outside-window preservation, stacked undo/redo, and backing-context A/B blind audition.
- **Studio Remix, Harmony & Vocal Expression (`veora remix`)**: Diatonic third/octave harmony stem generation, smart unvoiced breath attenuation, 7.5 kHz air preserver, soft-knee vocal compression, and verified ITU-R BS.1770-4 LUFS / 4x True-Peak mastering presets (`Spotify`, `Apple Music`, `Bilibili`, `Club`).
- **Low-Latency Live Microphone VC Preview (`veora live-preview`)**: Preallocated ring buffer + hysteresis VAD gate + Hann overlap-add block stitching backed by the warm ONNX session pool.

### Mode 2 — Manual Audio Feed, Purity Curation & Remote GPU Training
- **Parallel Dataset Curation & 67-D Speaker Clustering (`veora curate`)**: Energy-adaptive VAD slicing, SNR/voicing/clipping hygiene gating, medoid-seeded dominant-speaker cosine clustering, optional UVR-DeReverb / DSP pre-cleaning, and **smart near-duplicate chorus/clip deduplication**.
- **Pre-Training Readiness Gate & Coverage Diagnostics**: 0–100 weighted readiness score, O(1) 5-register MIDI F0 histogram & high-register scarcity alerts, vowel/formant entropy balance, per-slice audition & manual quarantine (`veora curate-prune`), and auto-tuned re-curation suggestions.
- **Remote GPU Training Bridge (`veora train`)**: Submits curated 48 kHz slices to `/v1/train`, streams Generator/Discriminator/Mel loss telemetry with safe cancellation, and auto-registers trained `.pth`/`.index` assets into `CharacterAssetVault`.

### Mode 3 — Fully Autonomous AI Voice Hunter & Duet Studio
- **3-Tier Voice Hunter Waterfall (`veora hunt`)**: Parses natural Chinese/English requests (`"让 XX 唱 YY"`) through **L1** (local Vault / controlled HuggingFace `.pth`+`.index` streaming download with SHA-256) → **L2** (zero-shot Seed-VC instant preview) → **L3** (controlled public audio sourcing → curation → GPU training → Vault caching → cover).
- **Character Asset Vault (`veora vault`)**: Integrity inspection, SHA-256 verification, alias management, and automatic vocal-range profiling (`veora vault tag-range`) for auto-recommended transposition.
- **Batch Cover Queue & Duet Phrase Router (`veora batch-cover`, `veora duet`)**: Cancellable/resumable multi-track cover queues with atomic checkpoints, two-character phrase-routed duets (`AlternatingPhrases`, `StrictAlternate`, `ChorusBoth`) with equal-power transitions and chorus stereo spread, plus streaming ZIP32 stem & QC report archival (`veora archive`).

### Local `ort 2.0` ONNX Backend & Living Acoustic Engine
- **Local ONNX (`--features local-onnx`, `veora onnx`)**: Dynamic ONNX Runtime (`CUDA` / `CoreML` / `DirectML` / `CPU` EP) with memory-bounded LRU session pooling, FP16/Graph Opt Level 3, chunked Hann overlap-add long-track RVC v2 conversion, and pure-Rust `.veora_index`/`.npy` k-NN feature blending (`index_rate`).
- **Living Acoustic Performance Engine (`veora forge`, `veora direct`)**: On-device ~62 KB `.vvoice` Neural Voice DNA capsules, 56-harmonic HNM synthesis, 3D binaural venues, and Create From Void.

## Build & Verify

```bash
pnpm --dir apps/desktop install --frozen-lockfile
pnpm --dir apps/desktop run build
cargo test --workspace
cargo test -p veora-core --features local-onnx
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --locked -p veora-cli
python3 -W error -m unittest discover -s services/neural-node/tests -v
```

## Quick CLI Examples

```bash
# Check version & SIMD profile
./target/release/veora --version

# Inspect vocal cracks & run surgical batch repair
./target/release/veora inspect-qc --input vocal.wav --json
./target/release/veora patch --input vocal.wav --output vocal_repaired.wav --auto-all

# Curate raw clips with speaker clustering, deduplication & readiness/coverage diagnostics
./target/release/veora curate --input ./raw_clips --name MyStar --output-dir ./outputs/curated_MyStar

# Autonomous Mode 3 cover, duet phrase routing & lossless master export
./target/release/veora hunt --query "让 MyStar 唱 demo" --song-audio song.wav --output-dir ./outputs/cover
./target/release/veora duet --vocal-a a.wav --vocal-b b.wav --backing backing.wav --output ./outputs/duet.flac --preset spotify
./target/release/veora master --input mix.wav --output master.flac --preset spotify --format flac24
./target/release/veora archive --title "MyCover" --output-dir ./outputs/archive --master master.flac --vocal vocal.wav --backing backing.wav
```
