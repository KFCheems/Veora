"""Built-in RVC v2 48 kHz GPU Trainer for Veora (TITAN-48k & standard v2 compatible).

Features:
- 3-stage vocal dataset hygiene (`BS-RoFormer -> Mel-Band-RoFormer Karaoke -> UVR-DeEcho-DeReverb`)
- Silence-guided slicing (2.5–3.7 s) + strict acoustic clarity gate (RMS, clipping, voicing, bandwidth)
- Full-band 0–24 kHz 128-bin mel loss (`sr=48000, n_fft=2048, hop=480`) + KL + FM + LSGAN losses
- Exact `SynthesizerTrnMs768NSFsid` + `MultiPeriodDiscriminatorV2` matching `G/D-f048k-TITAN-Medium.pth`
- Automatic milestone `.pth` exports (100% compatible with RVC WebUI / Applio / Veora) + FAISS `.index`
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, Dataset

from veora_infer.character_catalog import ensure_contentvec_dir, ensure_rmvpe_weight, veora_models_root
from veora_infer.models.rmvpe import RMVPEExtractor
from veora_infer.models.rvc_v2 import (
    LRELU_SLOPE,
    WN,
    GeneratorNSF,
    ResidualCouplingBlock,
    TextEncoder,
    _quantize_f0_to_rvc_mel,
    get_padding,
    sequence_mask,
)
from veora_infer.vram_governor import select_best_torch_device

RVC_V2_48K_CONFIG: list[Any] = [
    1025,
    32,
    192,
    192,
    768,
    2,
    6,
    3,
    0,
    "1",
    [3, 7, 11],
    [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    [12, 10, 2, 2],
    512,
    [24, 20, 4, 4],
    109,
    256,
    48000,
]
SR_TARGET = 48000
N_FFT = 2048
HOP_LEN = 480
WIN_LEN = 2048
SEG_FRAMES = 32
SEG_SAMPLES = SEG_FRAMES * HOP_LEN  # 15360 samples = 320 ms


def _default_pretrain_paths() -> tuple[Path, Path]:
    p_dir = veora_models_root() / "pretrain" / "titan_48k"
    return p_dir / "G-f048k-TITAN-Medium.pth", p_dir / "D-f048k-TITAN-Medium.pth"


def _separator_dir() -> Path:
    return veora_models_root() / "separator"


def _slice_rand_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 32) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        idx_s = int(ids_str[i].item())
        idx_e = idx_s + segment_size
        ret[i] = x[i, :, idx_s:idx_e]
    return ret


def _rand_slice_segments(
    x: torch.Tensor, x_lengths: torch.Tensor, segment_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    b, _, t = x.size()
    ids_str_max = torch.clamp(x_lengths - segment_size + 1, min=1)
    ids_str = (torch.rand([b], device=x.device) * ids_str_max.float()).to(dtype=torch.long)
    ret = _slice_rand_segments(x, ids_str, segment_size)
    return ret, ids_str


class PosteriorEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self, x: torch.Tensor, x_lengths: torch.Tensor, g: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class SynthesizerTrnMs768NSFsidTrain(nn.Module):
    """Exact RVC v2 48 kHz training graph matching `G-f048k-TITAN-Medium.pth` key-for-key."""

    def __init__(
        self,
        spec_channels: int = 1025,
        segment_size: int = 32,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.0,
        resblock: str = "1",
        resblock_kernel_sizes: list[int] | None = None,
        resblock_dilation_sizes: list[list[int]] | None = None,
        upsample_rates: list[int] | None = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: list[int] | None = None,
        spk_embed_dim: int = 109,
        gin_channels: int = 256,
        sr: int = 48000,
    ) -> None:
        super().__init__()
        resblock_kernel_sizes = resblock_kernel_sizes or [3, 7, 11]
        resblock_dilation_sizes = resblock_dilation_sizes or [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
        upsample_rates = upsample_rates or [12, 10, 2, 2]
        upsample_kernel_sizes = upsample_kernel_sizes or [24, 20, 4, 4]
        self.segment_size = segment_size
        self.enc_p = TextEncoder(768, inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True)
        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sr,
        )
        self.enc_q = PosteriorEncoder(spec_channels, inter_channels, hidden_channels, 5, 1, 16, gin_channels=gin_channels)
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        spec: torch.Tensor,
        spec_lengths: torch.Tensor,
        sid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(spec, spec_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)
        z_slice, ids_slice = _rand_slice_segments(z, spec_lengths, self.segment_size)
        pitchf_slice = _slice_rand_segments(pitchf.unsqueeze(1), ids_slice, self.segment_size).squeeze(1)
        o = self.dec(z_slice, pitchf_slice, g=g)
        return o, ids_slice, x_mask, (z, z_p, m_p, logs_p, m_q, logs_q, y_mask)

    def export_inference_weights(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().half().cpu() for k, v in self.state_dict().items() if not k.startswith("enc_q.")}


class DiscriminatorS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, 16, 15, 1, padding=7)),
                weight_norm(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                weight_norm(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                weight_norm(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        for layer in self.convs:
            x = F.leaky_relu(layer(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class DiscriminatorP(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3) -> None:
        super().__init__()
        self.period = period
        p = get_padding(kernel_size, 1)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(p, 0))),
                weight_norm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(p, 0))),
                weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(p, 0))),
                weight_norm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(p, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(p, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for layer in self.convs:
            x = F.leaky_relu(layer(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminatorV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        periods = [2, 3, 5, 7, 11, 17, 23, 37]
        self.discriminators = nn.ModuleList([DiscriminatorS()] + [DiscriminatorP(p) for p in periods])

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_d_rs: list[torch.Tensor] = []
        y_d_gs: list[torch.Tensor] = []
        fmap_rs: list[list[torch.Tensor]] = []
        fmap_gs: list[list[torch.Tensor]] = []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class Spectrogram48k(nn.Module):
    """Exact RVC v2 48 kHz linear spectrogram & full-band (0–24 kHz) 128-bin mel spectrogram."""

    def __init__(self, sr: int = SR_TARGET, n_fft: int = N_FFT, hop: int = HOP_LEN, n_mels: int = 128) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft))
        mel_np = librosa_mel_fn(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=None)
        self.register_buffer("mel_basis", torch.from_numpy(mel_np).float())

    def linear(self, wav: torch.Tensor) -> torch.Tensor:
        pad = (self.n_fft - self.hop) // 2
        w = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        stft = torch.stft(
            w.float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window.float(),
            center=False,
            return_complex=True,
        )
        return torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)

    def mel(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self.linear(wav)
        m = torch.matmul(self.mel_basis.float(), spec)
        return torch.log(torch.clamp(m, min=1e-5))


def _feature_loss(fmap_r: list[list[torch.Tensor]], fmap_g: list[list[torch.Tensor]]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2.0


def _discriminator_loss(
    disc_real_outputs: list[torch.Tensor], disc_generated_outputs: list[torch.Tensor]
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_real_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
    return loss


def _generator_loss(disc_outputs: list[torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss


def _kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()
    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    return kl / torch.sum(z_mask).clamp(min=1.0)


class CachedRvcDataset(Dataset):
    def __init__(self, item_paths: list[Path]) -> None:
        self.items = [torch.load(str(p), map_location="cpu", weights_only=False) for p in item_paths]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def _collate_rvc(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    lengths = [int(it["spec"].shape[1]) for it in batch]
    raw_max_t = max(lengths)
    # Pad up to fixed 64-frame buckets (clips of 2.4–3.6 s land on exact 384 frames)
    # so ROCm MIOpen reuses compiled conv kernels instead of re-selecting per batch.
    max_t = max(384, ((raw_max_t + 63) // 64) * 64)
    max_wav = max_t * HOP_LEN
    b = len(batch)

    phone = torch.zeros(b, max_t, 768, dtype=torch.float32)
    pitch = torch.zeros(b, max_t, dtype=torch.long)
    pitchf = torch.zeros(b, max_t, dtype=torch.float32)
    spec = torch.zeros(b, 1025, max_t, dtype=torch.float32)
    wav = torch.zeros(b, max_wav, dtype=torch.float32)
    t_lens = torch.tensor(lengths, dtype=torch.long)

    for i, it in enumerate(batch):
        t = lengths[i]
        phone[i, :t] = it["phone"][:t]
        pitch[i, :t] = it["pitch"][:t]
        pitchf[i, :t] = it["pitchf"][:t]
        spec[i, :, :t] = it["spec"][:, :t]
        wl = min(max_wav, it["wav"].shape[0])
        wav[i, :wl] = it["wav"][:wl]

    return {
        "phone": phone,
        "pitch": pitch,
        "pitchf": pitchf,
        "spec": spec,
        "wav": wav,
        "lengths": t_lens,
    }


def _pick_stem(files: list[Path], target: str) -> Path | None:
    """Select the output stem matching the trailing audio-separator tag (e.g. 'vocals', 'instrumental', 'no reverb')."""
    t = target.lower()
    for f in files:
        parts = f.name.lower().rsplit("_(", 1)
        if len(parts) == 2 and parts[1].startswith(t):
            return f
    return None


def _separate_3stage_dry_vocal(src_audio: Path, out_wav: Path, sep_dir: Path) -> None:
    """Clean studio singing vocal using BS-RoFormer -> MelBand Karaoke RoFormer -> UVR-DeEcho-DeReverb."""
    from audio_separator.separator import Separator

    def run_sep(inp: Path, model_name: str, td: Path) -> list[Path]:
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(sep_dir),
            output_dir=str(td),
            output_format="WAV",
            sample_rate=SR_TARGET,
            use_autocast=True,
        )
        sep.load_model(model_filename=model_name)
        outs = sep.separate(str(inp))
        del sep
        torch.cuda.empty_cache()
        return [Path(f) if Path(f).is_absolute() else td / f for f in outs]

    with tempfile.TemporaryDirectory(prefix="veora_prep_") as td_s:
        td = Path(td_s)
        data, sr = sf.read(str(src_audio), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.concatenate([data, data], axis=1)
        data = data[:, :2]
        if sr != SR_TARGET:
            data = resample_poly(data, SR_TARGET, sr, axis=0).astype(np.float32)
        in_wav = td / "in.wav"
        sf.write(str(in_wav), data, SR_TARGET, subtype="FLOAT")

        outs1 = run_sep(in_wav, "model_bs_roformer_ep_317_sdr_12.9755.ckpt", td)
        voc = _pick_stem(outs1, "vocals)") or outs1[0]

        kara_ckpt = sep_dir / "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
        if kara_ckpt.is_file():
            outs2 = run_sep(voc, kara_ckpt.name, td)
            lead = _pick_stem(outs2, "vocals)") or voc
        else:
            lead = voc

        outs3 = run_sep(lead, "UVR-DeEcho-DeReverb.pth", td)
        dry = _pick_stem(outs3, "no reverb)") or _pick_stem(outs3, "dry)") or outs3[0]

        dry_data, dry_sr = sf.read(str(dry), dtype="float32", always_2d=True)
        if dry_sr != SR_TARGET:
            dry_data = resample_poly(dry_data, SR_TARGET, dry_sr, axis=0).astype(np.float32)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), dry_data, SR_TARGET, subtype="PCM_24")


def _slice_clean_clips(mono: np.ndarray, sr: int, min_sec: float = 2.4, max_sec: float = 3.6) -> list[np.ndarray]:
    """Silence-guided slicing into clean 2.4–3.6 s training clips with soft boundary fades."""
    hp_sos = butter(5, 75.0, btype="high", fs=sr, output="sos")
    clean = sosfiltfilt(hp_sos, mono).astype(np.float32)

    hop = sr // 50  # 20 ms
    n_frames = len(clean) // hop
    if n_frames < int(min_sec * 50):
        return []
    rms = np.sqrt(np.mean(clean[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    thresh = max(0.008, float(np.percentile(rms, 30)) * 1.4)
    active = rms > thresh

    # Group contiguous active regions allowing small <= 320 ms pauses.
    segs: list[tuple[int, int]] = []
    i = 0
    bridge = 16  # 320 ms
    while i < n_frames:
        if not active[i]:
            i += 1
            continue
        start = i
        last_on = i
        while i < n_frames and (active[i] or i - last_on <= bridge):
            if active[i]:
                last_on = i
            i += 1
        end = min(n_frames, last_on + 2)
        if (end - start) >= int(min_sec * 50):
            segs.append((start * hop, end * hop))

    clips: list[np.ndarray] = []
    max_len = int(max_sec * sr)
    min_len = int(min_sec * sr)
    target_len = int(3.2 * sr)

    for s, e in segs:
        pos = s
        while pos + min_len <= e:
            if e - pos <= max_len:
                end = e
            else:
                # Choose quietest point within [pos + 2.4s, pos + 3.6s].
                search_lo = (pos + min_len) // hop
                search_hi = min(e // hop, (pos + max_len) // hop)
                if search_hi > search_lo + 4:
                    q_idx = search_lo + int(np.argmin(rms[search_lo:search_hi]))
                    end = q_idx * hop
                else:
                    end = min(e, pos + target_len)
            clip = clean[pos:end].copy()
            if clip.shape[0] >= min_len:
                # Quality gate: RMS, clipping, and high-frequency bandwidth (no muffled/dead slices).
                c_rms = float(np.sqrt(np.mean(clip * clip)))
                clip_ratio = float(np.mean(np.abs(clip) > 0.995))
                if c_rms >= 0.02 and clip_ratio < 0.003:
                    spec = np.abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
                    freqs = np.fft.rfftfreq(len(clip), 1.0 / sr)
                    cdf = np.cumsum(spec) / (spec.sum() + 1e-12)
                    bw95 = float(freqs[np.searchsorted(cdf, 0.95)])
                    if bw95 >= 3200.0:
                        peak = float(np.max(np.abs(clip)))
                        if peak > 1e-5:
                            clip *= 0.89 / peak  # -1.0 dBFS peak normalize
                        fade = min(240, clip.shape[0] // 20)
                        clip[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                        clips.append(clip)
            pos = end
    return clips


def prepare_dataset(
    inputs: list[Path],
    work_dir: Path,
    separate_vocals: bool,
    device: str,
    force_reprepare: bool = False,
) -> tuple[list[Path], list[np.ndarray], dict[str, Any]]:
    from transformers import HubertModel

    work_dir.mkdir(parents=True, exist_ok=True)
    dry_dir = work_dir / "dry_vocals"
    clip_dir = work_dir / "clips"
    feat_dir = work_dir / "features"
    dry_dir.mkdir(exist_ok=True)
    clip_dir.mkdir(exist_ok=True)
    feat_dir.mkdir(exist_ok=True)

    # Fast cache hit: reuse already-extracted .pt features when >= 16 clips exist.
    cached_pts = sorted(feat_dir.glob("*.pt"))
    if not force_reprepare and len(cached_pts) >= 16:
        print(f"[prepare] Reusing {len(cached_pts)} cached feature files from {feat_dir}", flush=True)
        faiss_chunks: list[np.ndarray] = []
        total_frames = 0
        for fp in cached_pts:
            item = torch.load(str(fp), map_location="cpu", weights_only=False)
            ph = item["phone"]
            total_frames += int(ph.shape[0])
            faiss_chunks.append(ph[::2].numpy().astype(np.float32))
        stats = {
            "source_files": len(inputs),
            "sliced_clips": len(cached_pts),
            "kept_clips": len(cached_pts),
            "total_duration_sec": round(total_frames * HOP_LEN / SR_TARGET, 2),
            "cache_reused": True,
        }
        print(f"[prepare] CACHE HIT: {json.dumps(stats, ensure_ascii=False)}", flush=True)
        return cached_pts, faiss_chunks, stats

    sep_dir = _separator_dir()
    audio_files: list[Path] = []
    for inp in inputs:
        if inp.is_dir():
            for ext in ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg"):
                audio_files.extend(sorted(inp.rglob(ext)))
        elif inp.is_file():
            audio_files.append(inp)
    if not audio_files:
        raise ValueError(f"No audio files found in {inputs}")

    # Stage 1: vocal cleaning (cached per file stem).
    dry_paths: list[Path] = []
    for i, src in enumerate(audio_files):
        out_dry = dry_dir / f"{src.stem}_dry.wav"
        if separate_vocals and "_lead_dry" not in src.stem and not out_dry.is_file():
            print(f"[prepare] ({i + 1}/{len(audio_files)}) 3-stage cleaning {src.name} ...", flush=True)
            _separate_3stage_dry_vocal(src, out_dry, sep_dir)
            dry_paths.append(out_dry)
        elif out_dry.is_file():
            dry_paths.append(out_dry)
        else:
            dry_paths.append(src)

    # Stage 2: slice & quality-gate into 48 kHz mono clips.
    all_clips: list[Path] = []
    bw95_vals: list[float] = []
    bw99_vals: list[float] = []
    total_sec = 0.0
    for dp in dry_paths:
        data, sr = sf.read(str(dp), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != SR_TARGET:
            mono = resample_poly(mono, SR_TARGET, sr).astype(np.float32)
        clips = _slice_clean_clips(mono, SR_TARGET)
        for ci, clip in enumerate(clips):
            cp = clip_dir / f"{dp.stem}_c{ci:03d}.wav"
            sf.write(str(cp), clip, SR_TARGET, subtype="PCM_24")
            all_clips.append(cp)
            total_sec += clip.shape[0] / SR_TARGET
            spec = np.abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
            freqs = np.fft.rfftfreq(len(clip), 1.0 / SR_TARGET)
            cdf = np.cumsum(spec) / (spec.sum() + 1e-12)
            bw95_vals.append(float(freqs[np.searchsorted(cdf, 0.95)]))
            bw99_vals.append(float(freqs[np.searchsorted(cdf, 0.99)]))

    if not all_clips:
        raise RuntimeError("No clips passed clarity quality gate!")

    # Stage 3: pre-extract RMVPE F0, ContentVec 768-dim features, and 48 kHz linear spectrogram.
    print(f"[prepare] Extracting RMVPE + ContentVec + 48k specs for {len(all_clips)} clips ({total_sec:.1f}s)...", flush=True)
    rmvpe = RMVPEExtractor(ensure_rmvpe_weight(), device=device)
    hubert = HubertModel.from_pretrained(str(ensure_contentvec_dir())).eval().to(device)
    spec_ext = Spectrogram48k().to(device)

    item_paths: list[Path] = []
    faiss_chunks: list[np.ndarray] = []
    kept = 0
    for cp in all_clips:
        fp = feat_dir / f"{cp.stem}.pt"
        wav_np, _ = sf.read(str(cp), dtype="float32")
        f0_np, _ = rmvpe.infer_audio(wav_np, SR_TARGET, target_hop_samples=HOP_LEN)
        voiced_ratio = float(np.mean(f0_np > 45.0))
        if voiced_ratio < 0.35:
            continue

        # ContentVec 50 Hz features -> repeat 2x to exact 100 Hz grid.
        wav_16k = resample_poly(wav_np, 16000, SR_TARGET).astype(np.float32)
        with torch.inference_mode():
            w16_t = torch.from_numpy(wav_16k).unsqueeze(0).to(device)
            feats_50 = hubert(w16_t, output_hidden_states=True).hidden_states[-1].squeeze(0).float().cpu().numpy()
            w48_t = torch.from_numpy(wav_np).unsqueeze(0).to(device)
            lin_spec = spec_ext.linear(w48_t).squeeze(0).float().cpu()

        feats_100 = np.repeat(feats_50, 2, axis=0)
        t_len = min(feats_100.shape[0], f0_np.shape[0], lin_spec.shape[1])
        if t_len < SEG_FRAMES + 4:
            continue

        f0_use = f0_np[:t_len].astype(np.float32)
        pitch_q = _quantize_f0_to_rvc_mel(f0_use)
        wav_trim = wav_np[: t_len * HOP_LEN].astype(np.float32)

        torch.save(
            {
                "phone": torch.from_numpy(feats_100[:t_len].astype(np.float32)),
                "pitch": torch.from_numpy(pitch_q),
                "pitchf": torch.from_numpy(f0_use),
                "spec": lin_spec[:, :t_len].contiguous(),
                "wav": torch.from_numpy(wav_trim),
            },
            str(fp),
        )
        item_paths.append(fp)
        faiss_chunks.append(feats_50.astype(np.float32))
        kept += 1

    del rmvpe, hubert, spec_ext
    gc.collect()
    torch.cuda.empty_cache()

    stats = {
        "source_files": len(audio_files),
        "sliced_clips": len(all_clips),
        "kept_clips": kept,
        "total_duration_sec": round(total_sec, 2),
        "median_bw95_hz": round(float(np.median(bw95_vals)), 1),
        "median_bw99_hz": round(float(np.median(bw99_vals)), 1),
    }
    print(f"[prepare] DONE: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return item_paths, faiss_chunks, stats


def _build_faiss_index(faiss_chunks: list[np.ndarray], out_path: Path) -> Path:
    import faiss

    big_npy = np.concatenate(faiss_chunks, axis=0).astype(np.float32)
    np.random.default_rng(42).shuffle(big_npy)
    n_vecs, dim = big_npy.shape
    nlist = min(256, max(8, n_vecs // 39))
    index = faiss.index_factory(dim, f"IVF{nlist},Flat")
    index.train(big_npy)
    batch = 8192
    for i in range(0, n_vecs, batch):
        index.add(big_npy[i : i + batch])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    print(f"[faiss] Saved {out_path} ({n_vecs} vectors, nlist={nlist})", flush=True)
    return out_path


def train_rvc_v2_48k(
    item_paths: list[Path],
    faiss_chunks: list[np.ndarray],
    output_dir: Path,
    model_name: str,
    epochs: int = 120,
    batch_size: int = 16,
    lr: float = 1.5e-4,
    save_epochs: tuple[int, ...] = (40, 80, 120),
    pretrain_g: Path | None = None,
    pretrain_d: Path | None = None,
    device: str | None = None,
    max_steps: int | None = None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    if device is None:
        device = select_best_torch_device()
    dev = torch.device(device)
    amp_bf16 = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    print(f"[train] Device={dev} bf16_autocast={amp_bf16} batch_size={batch_size} epochs={epochs} lr={lr}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    def_g, def_d = _default_pretrain_paths()
    pg = pretrain_g or def_g
    pd = pretrain_d or def_d

    net_g = SynthesizerTrnMs768NSFsidTrain().to(dev)
    net_d = MultiPeriodDiscriminatorV2().to(dev)
    spec_fn = Spectrogram48k().to(dev)

    g_ckpt = torch.load(str(pg), map_location="cpu", weights_only=False)
    g_sd = g_ckpt.get("model", g_ckpt)
    g_miss, g_unexp = net_g.load_state_dict(g_sd, strict=True)
    print(f"[train] Loaded G pretrain {pg.name}: miss={len(g_miss)} unexp={len(g_unexp)}", flush=True)

    d_ckpt = torch.load(str(pd), map_location="cpu", weights_only=False)
    d_sd = d_ckpt.get("model", d_ckpt)
    d_miss, d_unexp = net_d.load_state_dict(d_sd, strict=True)
    print(f"[train] Loaded D pretrain {pd.name}: miss={len(d_miss)} unexp={len(d_unexp)}", flush=True)

    optim_g = torch.optim.AdamW(net_g.parameters(), lr=lr, betas=(0.8, 0.99), eps=1e-9)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=lr, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999875)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999875)

    ds = CachedRvcDataset(item_paths)
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, max(1, len(ds))),
        shuffle=True,
        collate_fn=_collate_rvc,
        drop_last=False,
        num_workers=0,
    )

    saved_ckpts: list[str] = []
    history: list[dict[str, float]] = []
    global_step = 0
    t_start = time.time()

    net_g.train()
    net_d.train()

    # On ROCm (HIP), MIOpen's workspace-0 fallback stalls 1D dilated WaveNet/HiFiGAN
    # conv backward ~4.5x; disabling cuDNN/MIOpen across the entire loop uses fast native
    # ROCm kernels for BOTH forward and backward with zero workspace warnings.
    prev_cudnn = torch.backends.cudnn.enabled
    if dev.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    try:
        for epoch in range(1, epochs + 1):
            ep_mel = 0.0
            ep_kl = 0.0
            ep_g = 0.0
            ep_d = 0.0
            n_batches = 0

            for batch in loader:
                phone = batch["phone"].to(dev)
                pitch = batch["pitch"].to(dev)
                pitchf = batch["pitchf"].to(dev)
                spec = batch["spec"].to(dev)
                wav = batch["wav"].to(dev)
                lengths = batch["lengths"].to(dev)
                sid = torch.zeros(phone.size(0), dtype=torch.long, device=dev)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                    y_hat, ids_slice, _x_mask, (_z, z_p, m_p, logs_p, _m_q, logs_q, y_mask) = net_g(
                        phone, lengths, pitch, pitchf, spec, lengths, sid
                    )
                y_hat_f = y_hat.float()
                y_real = _slice_rand_segments(wav.unsqueeze(1), ids_slice * HOP_LEN, SEG_SAMPLES)

                # Discriminator step (BF16 forward, FP32 LSGAN loss)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y_real, y_hat_f.detach())
                loss_d = _discriminator_loss(y_d_hat_r, y_d_hat_g)
                if not torch.isfinite(loss_d):
                    raise RuntimeError(f"Non-finite discriminator loss at epoch {epoch} step {global_step}")
                optim_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=5.0)
                optim_d.step()

                # Generator step (BF16 forward, FP32 full-band 0–24 kHz mel L1 * 45 + FM * 2 + KL + LSGAN)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                    y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y_real, y_hat_f)
                mel_real = spec_fn.mel(y_real.squeeze(1))
                mel_hat = spec_fn.mel(y_hat_f.squeeze(1))
                loss_mel = F.l1_loss(mel_real, mel_hat) * 45.0
                loss_kl = _kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
                loss_fm = _feature_loss(fmap_r, fmap_g)
                loss_gen = _generator_loss(y_d_hat_g)
                loss_g_all = loss_gen + loss_fm + loss_mel + loss_kl
                if not torch.isfinite(loss_g_all):
                    raise RuntimeError(f"Non-finite generator loss at epoch {epoch} step {global_step}")
                optim_g.zero_grad(set_to_none=True)
                loss_g_all.backward()
                torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=5.0)
                optim_g.step()

                ep_mel += float(loss_mel.item())
                ep_kl += float(loss_kl.item())
                ep_g += float(loss_g_all.item())
                ep_d += float(loss_d.item())
                n_batches += 1
                global_step += 1

                if max_steps is not None and global_step >= max_steps:
                    break

            sched_g.step()
            sched_d.step()

            avg_mel = ep_mel / max(1, n_batches)
            avg_kl = ep_kl / max(1, n_batches)
            avg_g = ep_g / max(1, n_batches)
            avg_d = ep_d / max(1, n_batches)

            if epoch == 1 or epoch % 5 == 0 or epoch in save_epochs or (max_steps is not None and global_step >= max_steps):
                elapsed = time.time() - t_start
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if dev.type == "cuda" else 0.0
                print(
                    f"[train] epoch={epoch:3d}/{epochs} step={global_step:5d} | "
                    f"mel={avg_mel:.2f} kl={avg_kl:.3f} g={avg_g:.2f} d={avg_d:.3f} | "
                    f"vram_peak={vram_mb:.0f}MB elapsed={elapsed:.1f}s",
                    flush=True,
                )
                history.append({"epoch": epoch, "step": global_step, "mel": avg_mel, "kl": avg_kl, "g": avg_g, "d": avg_d})

            if epoch in save_epochs or epoch == epochs:
                tag = f"{model_name}_e{epoch}"
                out_pth = output_dir / f"{tag}.pth"
                torch.save(
                    {
                        "weight": net_g.export_inference_weights(),
                        "config": RVC_V2_48K_CONFIG,
                        "info": f"{epoch}epoch",
                        "sr": "48k",
                        "f0": 1,
                        "version": "v2",
                    },
                    str(out_pth),
                )
                saved_ckpts.append(str(out_pth))
                print(f"[train] Saved checkpoint {out_pth}", flush=True)

            if max_steps is not None and global_step >= max_steps:
                break
    finally:
        torch.backends.cudnn.enabled = prev_cudnn

    # Save final alias + build FAISS index when training a full run.
    index_path: str | None = None
    if faiss_chunks and max_steps is None:
        idx_name = f"added_IVF256_Flat_nprobe_1_{model_name}_v2.index"
        index_path = str(_build_faiss_index(faiss_chunks, output_dir / idx_name))
        final_pth = output_dir / f"{model_name}.pth"
        torch.save(
            {
                "weight": net_g.export_inference_weights(),
                "config": RVC_V2_48K_CONFIG,
                "info": f"{epochs}epoch",
                "sr": "48k",
                "f0": 1,
                "version": "v2",
            },
            str(final_pth),
        )
        saved_ckpts.append(str(final_pth))

    report = {
        "model_name": model_name,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "global_steps": global_step,
        "elapsed_sec": round(time.time() - t_start, 2),
        "saved_checkpoints": saved_ckpts,
        "index_path": index_path,
        "history": history,
    }
    (output_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Veora RVC v2 48 kHz GPU Trainer (TITAN-48k)")
    parser.add_argument("--input", action="append", required=True, help="Input audio file or folder (repeatable)")
    parser.add_argument("--name", required=True, help="Output model name")
    parser.add_argument("--output-dir", required=True, help="Output directory for checkpoints and FAISS index")
    parser.add_argument("--work-dir", default=None, help="Cache directory for cleaned stems/clips/features")
    parser.add_argument("--separate-vocals", action="store_true", help="Run 3-stage BS-RoFormer+Karaoke+UVR cleaning")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--save-epochs", default="40,80,120")
    parser.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision")
    parser.add_argument("--force-reprepare", action="store_true", help="Re-slice and re-extract cached features")
    parser.add_argument("--pretrain-g", default=None)
    parser.add_argument("--pretrain-d", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap for fast sanity testing")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = select_best_torch_device()
    out_dir = Path(args.output_dir)
    work_dir = Path(args.work_dir) if args.work_dir else out_dir / "_dataset_work"
    inputs = [Path(p) for p in args.input]
    save_eps = tuple(int(x.strip()) for x in args.save_epochs.split(",") if x.strip())

    items, faiss_chunks, prep_stats = prepare_dataset(
        inputs=inputs,
        work_dir=work_dir,
        separate_vocals=args.separate_vocals,
        device=device,
        force_reprepare=args.force_reprepare,
    )
    report = train_rvc_v2_48k(
        item_paths=items,
        faiss_chunks=faiss_chunks,
        output_dir=out_dir,
        model_name=args.name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_epochs=save_eps,
        pretrain_g=Path(args.pretrain_g) if args.pretrain_g else None,
        pretrain_d=Path(args.pretrain_d) if args.pretrain_d else None,
        device=device,
        max_steps=args.max_steps,
        use_bf16=not args.no_bf16,
    )
    report["prepare_stats"] = prep_stats
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[veora-train] COMPLETE: {args.name}", flush=True)


if __name__ == "__main__":
    main()
