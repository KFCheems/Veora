# Veora v2 — 100% Pure-Native Living Acoustic Engine

A zero-dependency, single-binary **Living Acoustic Performance Engine** built purely in **Rust + Tauri v2 + React 19**. No Python. No PyTorch. No `pip`/`uv`. No multi-GB model environments.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete pure-native system blueprint.

## Highlights

- **On-Device Voice DNA Forging (`crates/veora-nn`)**: Drop any 5–30 s vocal or song clip and distill a CRC32-verified **~62 KB `.vvoice` Neural Voice DNA Capsule** in under 1 second on CPU via pure-Rust AdamW backpropagation.
- **Neural Harmonic-Plus-Noise (HNM) Synthesis**: Phase-continuous 56-harmonic glottal synthesis blended directly in neural latent space across multiple Voice Stars, preserving crisp human consonants and breaths.
- **Create From Void & Live Keyboard Singing**: Open a zero-input sanctuary and sculpt melodies directly on the phrase ribbon — or play keys `A–K` live through the active 3D venue acoustics.
- **3D Binaural Stage & Autonomous Choreography**: Place up to 8 vocal actors across 6 physical venues (`Booth`, `Studio`, `Hall`, `Cathedral`, `Arena`, `Void`) with live `Static / Orbit / Sway / Surge` motion and inline gesture automation playback.
- **Semantic Director**: Direct performances with natural Chinese/English commands (`"高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂 + 环绕轨道"`).
- **Standalone Native Binaries**: Release packages contain only the native executable and installers — zero runtime setup required.

## Build & Verify

```bash
pnpm --dir apps/desktop run build
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --manifest-path apps/desktop/src-tauri/Cargo.toml
cargo build --release -p veora-cli
```

## CLI Usage

```bash
# Forge a portable ~62 KB .vvoice Neural Voice DNA Capsule
./target/release/veora forge --input vocal.wav --name MyStar --output mystar.vvoice

# Inspect a .vvoice capsule or .safetensors header
./target/release/veora inspect mystar.vvoice

# Direct a Living Acoustic Scene (demo / void / local song)
./target/release/veora direct --demo --direction "高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂 + 环绕轨道" --output-dir ./outputs/demo
./target/release/veora direct --void --venue cathedral --output-dir ./outputs/void
./target/release/veora direct --song song.wav --voice mystar.vvoice --output-dir ./outputs/song

# Legacy 6-stage pure-native cover pipeline
./target/release/veora produce --song song.wav --voice mystar.vvoice --output-dir ./outputs/cover
```
