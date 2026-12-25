# Veora Reference Studio GPU Neural Node

Zero-dependency HTTP/1.1 reference server implementing 100% of the `veora-core::neural_bridge` protocol for studio-grade **BS-RoFormer + RMVPE + RVC v2 48k / Seed-VC** inference and remote **`/v1/train`** GPU training.

## Design Guarantees
- **Zero fake neural audio**: If an engine (`audio-separator`, `rvc-cli`, `seed-vc`, or custom `VEORA_*_CMD`) is not installed on the GPU host, `/health` honestly reports `false` and calling the endpoint fails closed with HTTP `503`.
- **Zero shell injection**: Command templates are parsed via `shlex.split` and executed without `shell=True`.
- **Optional LAN / Tailscale Auth**: Set `VEORA_NODE_TOKEN` (or `--token`) and configure the matching token in `veora node configure`.

## Quick Start
```bash
# Example on a CUDA / ROCm GPU machine:
export VEORA_NODE_TOKEN="studio-secret"
export VEORA_SEP_CMD="audio-separator {input} --model_filename model_bs_roformer_ep_317_sdr_12.9755.ckpt --output_dir {output_dir} --output_format WAV"
export VEORA_RVC_CMD="rvc-cli --input {input} --output {output} --model {model} --index {index} --f0 {f0_method} --transpose {transpose} --index-rate {index_rate} --protect {protect}"
export VEORA_SEEDVC_CMD="seed-vc --source {input} --target {ref} --output {output} --semi-tone-shift {transpose}"
export VEORA_TRAIN_CMD="/path/to/train_rvc_v2_48k.sh --dataset {dataset_dir} --name {voice_name} --epochs {epochs} --out-pth {model_out} --out-index {index_out}"

python3 services/neural-node/server.py --host 0.0.0.0 --port 18480
```

Pair from the pure-Rust Veora client:
```bash
veora node configure --url http://<gpu-host>:18480 --token studio-secret --policy strict
veora node status
```

## Protocol Contract Tests
```bash
python3 -m unittest discover -s services/neural-node/tests -v
```
