"""Pure-PyTorch RVC v2 / v1 NSF-HiFiGAN Singing Voice Conversion Synthesizer.

Exact state-dict compatibility with standard RVC `.pth` checkpoints (e.g. `Kokoro_v2_48k.pth`)
and HuggingFace Transformers `HubertModel` ContentVec embedder — zero `fairseq` dependency.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch.nn.utils import remove_weight_norm, weight_norm

from veora_infer.pipelines.voice_convert import (
    preshift_contentvec_guide as _preshift_contentvec_guide,
    smooth_voiced_f0_log as _smooth_voiced_f0_log,
)

LRELU_SLOPE = 0.1


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    if "Conv" in m.__class__.__name__:
        m.weight.data.normal_(mean, std)


def convert_pad_shape(pad_shape: list[list[int]]) -> list[int]:
    return [item for sublist in reversed(pad_shape) for item in sublist]


def sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


class LayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            rel_stddev = self.k_channels**-0.5
            self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)
            self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)

    def forward(self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        b, d, t_s = k.size()
        t_t = q.size(2)
        q = q.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        k = k.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        v = v.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(q / math.sqrt(self.k_channels), k.transpose(-2, -1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(q / math.sqrt(self.k_channels), key_rel)
            scores = scores + self._relative_position_to_absolute_position(rel_logits)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = self.drop(F.softmax(scores, dim=-1))
        output = torch.matmul(p_attn, v)
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_rel = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + self._matmul_with_relative_values(relative_weights, value_rel)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return self.conv_o(output)

    def _matmul_with_relative_values(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, y.unsqueeze(0))

    def _matmul_with_relative_keys(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))

    def _get_relative_embeddings(self, rel_emb: torch.Tensor, length: int) -> torch.Tensor:
        assert self.window_size is not None
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded = F.pad(rel_emb, convert_pad_shape([[0, 0], [pad_length, pad_length], [0, 0]]))
        else:
            padded = rel_emb
        return padded[:, slice_start:slice_end]

    def _relative_position_to_absolute_position(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, 1]]))
        x_flat = x.view(batch, heads, length * 2 * length)
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [0, length - 1]]))
        x_final = x_flat.view(batch, heads, length + 1, 2 * length - 1)
        return x_final[:, :, :length, length - 1 :]

    def _absolute_position_to_relative_position(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, length - 1]]))
        x_flat = x.view(batch, heads, length**2 + length * (length - 1))
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [length, 0]]))
        x_final = x_flat.view(batch, heads, length, 2 * length)
        return x_final[:, :, :, 1:]


class FFN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, filter_channels: int, kernel_size: int, p_dropout: float = 0.0) -> None:
        super().__init__()
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv_1(x * x_mask)
        x = F.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 1,
        p_dropout: float = 0.0,
        window_size: int = 10,
    ) -> None:
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout, window_size))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout))
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for attn, n1, ffn, n2 in zip(self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2):
            y = attn(x, x, attn_mask)
            x = n1(x + self.drop(y))
            y = ffn(x, x_mask)
            x = n2(x + self.drop(y))
        return x * x_mask


class TextEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        f0: bool = True,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(in_channels, hidden_channels)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        self.emb_pitch = nn.Embedding(256, hidden_channels) if f0 else None
        self.encoder = TransformerEncoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, phone: torch.Tensor, pitch: torch.Tensor | None, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pitch is not None and self.emb_pitch is not None:
            x = self.emb_phone(phone) + self.emb_pitch(pitch)
        else:
            x = self.emb_phone(phone)
        x = x * math.sqrt(self.hidden_channels)
        x = self.lrelu(x)
        x = x.transpose(1, -1)
        x_mask = sequence_mask(lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


def fused_add_tanh_sigmoid_multiply(input_a: torch.Tensor, input_b: torch.Tensor, n_channels: int) -> torch.Tensor:
    in_act = input_a + input_b
    return torch.tanh(in_act[:, :n_channels, :]) * torch.sigmoid(in_act[:, n_channels:, :])


class WN(nn.Module):
    def __init__(self, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int = 0, p_dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)
        if gin_channels != 0:
            self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight")
        for i in range(n_layers):
            dilation = dilation_rate**i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(weight_norm(nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding), name="weight"))
            res_skip_ch = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight"))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        output = torch.zeros_like(x)
        if g is not None and self.gin_channels != 0:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None and self.gin_channels != 0:
                offset = i * 2 * self.hidden_channels
                g_l = g[:, offset : offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = self.drop(fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels))
            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip[:, : self.hidden_channels, :]) * x_mask
                output = output + res_skip[:, self.hidden_channels :, :]
            else:
                output = output + res_skip
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


class Flip(nn.Module):
    def forward(self, x: torch.Tensor, *args: Any, reverse: bool = False, **kwargs: Any) -> torch.Tensor:
        x = torch.flip(x, [1])
        return x


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, p_dropout: float = 0.0, gin_channels: int = 0, mean_only: bool = True) -> None:
        super().__init__()
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - int(mean_only)), 1)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = False) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        m = stats if self.mean_only else stats[:, : self.half_channels, :]
        logs = torch.zeros_like(m) if self.mean_only else stats[:, self.half_channels :, :]
        x1 = (x1 - m) * torch.exp(-logs) * x_mask if reverse else (m + x1 * torch.exp(logs)) * x_mask
        return torch.cat([x0, x1], 1)


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, n_flows: int = 4, gin_channels: int = 0) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels, mean_only=True))
            self.flows.append(Flip())

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = False) -> torch.Tensor:
        flows = reversed(self.flows) if reverse else self.flows
        for flow in flows:
            x = flow(x, x_mask, g=g, reverse=reverse)
        return x

    def remove_weight_norm(self) -> None:
        for i in range(0, len(self.flows), 2):
            self.flows[i].enc.remove_weight_norm()


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d))) for d in dilation]
        )
        self.convs2 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))) for _ in dilation]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(F.leaky_relu(x, LRELU_SLOPE))
            xt = c2(F.leaky_relu(xt, LRELU_SLOPE))
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d))) for d in dilation]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            x = c(F.leaky_relu(x, LRELU_SLOPE)) + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs:
            remove_weight_norm(l)


class SineGen(nn.Module):
    def __init__(self, samp_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 0.0) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0: torch.Tensor) -> torch.Tensor:
        return (f0 > self.voiced_threshold).float()

    def _f02sine(self, f0: torch.Tensor, upp: int) -> torch.Tensor:
        a = torch.arange(1, upp + 1, dtype=f0.dtype, device=f0.device)
        rad = f0 / self.sampling_rate * a
        rad2 = torch.fmod(rad[:, :-1, -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad[:, 1:, :] = rad[:, 1:, :] + rad_acc
        rad = rad.reshape(f0.shape[0], -1, 1)
        b = torch.arange(1, self.dim + 1, dtype=f0.dtype, device=f0.device).reshape(1, 1, -1)
        rad = rad * b
        rand_ini = torch.rand(1, 1, self.dim, device=f0.device)
        rand_ini[..., 0] = 0
        rad[:, 0, :] = rad[:, 0, :] + rand_ini
        return torch.sin(2 * np.pi * rad)

    @torch.no_grad()
    def forward(self, f0: torch.Tensor, upp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = f0.unsqueeze(-1)
        sine_waves = self._f02sine(f0, upp) * self.sine_amp
        uv = self._f02uv(f0)
        uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3.0
        noise = noise_amp * torch.randn_like(sine_waves)
        sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, add_noise_std: float = 0.003, voiced_threshod: float = 0.0) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, upp: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sine_wavs, uv, _ = self.l_sin_gen(x, upp)
        sine_wavs = sine_wavs.to(dtype=self.l_linear.weight.dtype)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        noise = torch.randn_like(uv) * self.sine_amp / 3.0
        return sine_merge, noise, uv


class GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int = 0,
        sr: int = 48000,
    ) -> None:
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = int(math.prod(upsample_rates))
        self.m_source = SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0, voiced_threshod=10.0)
        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = ResBlock1 if resblock == "1" else ResBlock2
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(weight_norm(nn.ConvTranspose1d(upsample_initial_channel // (2**i), c_cur, k, u, padding=(k - u) // 2)))
            if i + 1 < len(upsample_rates):
                stride_f0 = int(math.prod(upsample_rates[i + 1 :]))
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(resblock_cls(ch, k, tuple(d)))

        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1) if gin_channels != 0 else None

    def forward(self, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            har_source, _, _ = self.m_source(f0.float(), self.upp)
        har_source = har_source.transpose(1, 2).to(dtype=x.dtype)
        x = self.conv_pre(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x = x + self.noise_convs[i](har_source)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class SynthesizerTrnMsNSFsid(nn.Module):
    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
        phone_dim: int = 768,
    ) -> None:
        super().__init__()
        self.enc_p = TextEncoder(phone_dim, inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True)
        self.dec = GeneratorNSF(inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels=gin_channels, sr=sr)
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
        noise_scale: float = 0.50,
    ) -> torch.Tensor:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * float(noise_scale)) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        o = self.dec((z * x_mask), nsff0, g=g)
        return o

    def remove_weight_norm(self) -> None:
        self.flow.remove_weight_norm()
        self.dec.remove_weight_norm()


def _normalize_rvc_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Handle both legacy `weight_g`/`weight_v` and newer `parametrizations.weight.original0/1` keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("enc_q."):
            continue
        if ".parametrizations.weight.original0" in k:
            out[k.replace(".parametrizations.weight.original0", ".weight_g")] = v
        elif ".parametrizations.weight.original1" in k:
            out[k.replace(".parametrizations.weight.original1", ".weight_v")] = v
        else:
            out[k] = v
    return out


def _quantize_f0_to_rvc_mel(f0_hz: np.ndarray) -> np.ndarray:
    f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
    f0_mel = np.zeros_like(f0_hz, dtype=np.float32)
    voiced = f0_hz > 0.0
    f0_mel[voiced] = 1127.0 * np.log(1.0 + f0_hz[voiced] / 700.0)
    pitch = np.zeros_like(f0_hz, dtype=np.int64)
    pitch[voiced] = np.clip(
        np.rint((f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0),
        1,
        255,
    ).astype(np.int64)
    return pitch


def _median_smooth_voiced_f0(f0_hz: np.ndarray, radius: int = 3) -> np.ndarray:
    """Apply median smoothing strictly inside contiguous voiced F0 runs so onsets/consonants stay sharp."""
    if radius < 1 or f0_hz.size < 3:
        return f0_hz.copy()
    out = f0_hz.astype(np.float32, copy=True)
    voiced = out > 0.0
    k = 2 * radius + 1
    n = out.shape[0]
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        if j - i >= 3:
            win = min(k, j - i)
            if win % 2 == 0:
                win -= 1
            if win >= 3:
                out[i:j] = median_filter(out[i:j], size=win, mode="nearest")
        i = j
    return out


def _find_quiet_split(audio_16k: np.ndarray, target_pos: int, search_radius: int = 6400) -> int:
    """Search within ±search_radius samples (~±0.4 s) for the lowest-energy 20 ms frame aligned to 160-sample hop."""
    n = audio_16k.shape[0]
    lo = max(1600, target_pos - search_radius)
    hi = min(n - 1600, target_pos + search_radius)
    if hi <= lo + 320:
        return (target_pos // 160) * 160
    win = 320
    seg = audio_16k[lo:hi]
    n_hops = max(1, (seg.shape[0] - win) // 160 + 1)
    best_e = float("inf")
    best_pos = target_pos
    for h in range(n_hops):
        s = h * 160
        frame = seg[s : s + win]
        e = float(np.mean(frame * frame))
        if e < best_e:
            best_e = e
            best_pos = lo + s + win // 2
    return (best_pos // 160) * 160


def _rms_match_envelope(source: np.ndarray, converted: np.ndarray, sample_rate: int, mix_rate: float = 0.25) -> np.ndarray:
    """Smooth overlapping Hann-window RMS envelope (40 ms win, 10 ms hop) interpolated sample-by-sample."""
    n = converted.shape[0]
    if n == 0:
        return converted
    win = max(256, int(sample_rate * 0.040))
    hop = max(64, int(sample_rate * 0.010))
    s = source[:n] if source.shape[0] >= n else np.pad(source, (0, n - source.shape[0]))
    if n <= win:
        s_rms = float(np.sqrt(np.mean(s * s) + 1e-8))
        c_rms = float(np.sqrt(np.mean(converted * converted) + 1e-8))
        gain = float(np.clip((s_rms / c_rms) ** (1.0 - mix_rate), 0.25, 4.0))
        return (converted * gain).astype(np.float32)

    hann = np.hanning(win).astype(np.float32)
    hann_sum = float(np.sum(hann)) + 1e-8
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    centers = (starts + win // 2).astype(np.float64)

    # Vectorized strided frame views over source and converted waveforms.
    s_frames = np.lib.stride_tricks.sliding_window_view(s, win)[::hop]
    c_frames = np.lib.stride_tricks.sliding_window_view(converted, win)[::hop]
    s_rms = np.sqrt(np.sum((s_frames * s_frames) * hann, axis=1) / hann_sum + 1e-8)
    c_rms = np.sqrt(np.sum((c_frames * c_frames) * hann, axis=1) / hann_sum + 1e-8)
    ratios = np.clip((s_rms / c_rms) ** (1.0 - mix_rate), 0.25, 4.0).astype(np.float64)

    env = np.interp(np.arange(n, dtype=np.float64), centers, ratios).astype(np.float32)
    return (converted * env).astype(np.float32)


class RvcV2Converter:
    """Full ROCm/CUDA/CPU RVC v2 (or v1) converter with ContentVec + optional FAISS + NSF-HiFiGAN."""

    def __init__(
        self,
        model_path: str | Path,
        contentvec_dir: str | Path,
        index_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        from transformers import HubertModel

        if device is None:
            from veora_infer.vram_governor import select_best_torch_device

            device = select_best_torch_device()
        self.device = torch.device(device)
        # Keep generator in float32 on ROCm gfx1100 for rock-solid NSF harmonic phase stability.
        self.dtype = torch.float32

        ckpt: dict[str, Any] = torch.load(str(model_path), map_location="cpu", weights_only=False)
        cfg = list(ckpt["config"])
        self.version = str(ckpt.get("version", "v2"))
        self.tgt_sr = int(cfg[-1])
        self.phone_dim = 768 if self.version == "v2" else 256

        # Infer `spk_embed_dim` dynamically from checkpoint.
        weight_sd = _normalize_rvc_state_dict(ckpt["weight"])
        n_spk = int(weight_sd["emb_g.weight"].shape[0])
        cfg[-3] = n_spk

        self.net_g = SynthesizerTrnMsNSFsid(*cfg, phone_dim=self.phone_dim)
        missing, unexpected = self.net_g.load_state_dict(weight_sd, strict=False)
        real_missing = [k for k in missing if not k.startswith("enc_q.")]
        if real_missing:
            raise RuntimeError(f"RVC checkpoint missing inference weights: {real_missing[:10]}")
        if unexpected:
            raise RuntimeError(f"RVC checkpoint has unexpected weights: {unexpected[:10]}")
        self.net_g.eval()
        self.net_g.to(self.device)

        self.hubert = HubertModel.from_pretrained(str(contentvec_dir))
        self.hubert.eval()
        self.hubert.to(self.device)

        self.index = None
        self.big_npy: np.ndarray | None = None
        if index_path and Path(index_path).is_file():
            try:
                import faiss

                self.index = faiss.read_index(str(index_path))
                if hasattr(self.index, "nprobe"):
                    nlist = int(getattr(self.index, "nlist", 16))
                    self.index.nprobe = min(16, max(1, nlist))
                self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
            except Exception as exc:
                self.index = None
                self.big_npy = None
                self._index_warning = f"FAISS load warning: {exc}"
            else:
                self._index_warning = ""
        else:
            self._index_warning = ""

    def _extract_features(self, audio_16k: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            wav = torch.from_numpy(audio_16k).float().unsqueeze(0).to(self.device)
            outputs = self.hubert(wav, output_hidden_states=True)
            if self.version == "v2":
                feats = outputs.hidden_states[-1]  # 12th layer [1, T, 768]
            else:
                feats = self.hubert.final_proj(outputs.hidden_states[9]) if hasattr(self.hubert, "final_proj") else outputs.hidden_states[9]
            return feats.squeeze(0).float().cpu().numpy()

    def _apply_faiss_and_protect(
        self,
        feats_50hz: np.ndarray,
        f0_100hz: np.ndarray,
        index_rate: float,
        protect: float,
    ) -> np.ndarray:
        feats_orig = np.repeat(feats_50hz, 2, axis=0)
        if self.index is not None and self.big_npy is not None and index_rate > 0.01:
            query = feats_50hz.astype(np.float32, copy=False)
            dists, idxs = self.index.search(query, k=8)
            weights = (1.0 / np.maximum(dists, 1e-6)) ** 2
            weights /= np.sum(weights, axis=1, keepdims=True)
            retrieved = np.sum(self.big_npy[idxs] * weights[:, :, np.newaxis], axis=1)
            blended_50hz = (1.0 - index_rate) * query + index_rate * retrieved
            feats_100 = np.repeat(blended_50hz, 2, axis=0)
        else:
            feats_100 = feats_orig.copy()

        # Pad 1-4 trailing frames when HuBERT receptive field ends slightly shorter than f0 grid.
        if feats_100.shape[0] > 0 and feats_100.shape[0] < f0_100hz.shape[0]:
            deficit = f0_100hz.shape[0] - feats_100.shape[0]
            feats_100 = np.pad(feats_100, ((0, deficit), (0, 0)), mode="edge")
            feats_orig = np.pad(feats_orig, ((0, deficit), (0, 0)), mode="edge")

        # Align length cleanly with f0 grid.
        t_len = min(feats_100.shape[0], f0_100hz.shape[0])
        feats_100 = feats_100[:t_len]
        feats_orig = feats_orig[:t_len]
        f0 = f0_100hz[:t_len]

        # Consonant / unvoiced protection blends original unindexed features on unvoiced frames.
        if protect < 0.5 and self.index is not None:
            unvoiced = (f0 < 1.0)[:, np.newaxis].astype(np.float32)
            p_mask = unvoiced * protect + (1.0 - unvoiced)
            feats_100 = feats_100 * p_mask + feats_orig * (1.0 - p_mask)
        return feats_100.astype(np.float32)

    @torch.inference_mode()
    def convert(
        self,
        vocal: np.ndarray,
        sample_rate: int,
        target_f0_hz: np.ndarray,
        hop_samples: int,
        index_rate: float = 0.65,
        protect: float = 0.33,
        formant_shift: float = 1.0,
        noise_scale: float = 0.50,
        sid: int = 0,
        chunk_sec: float = 12.0,
        pad_sec: float = 1.0,
        overlap_sec: float = 0.12,
        semitones: float = 0.0,
        source_f0_hz: np.ndarray | None = None,
        progress_cb: Any = None,
        cancel_check: Any = None,
    ) -> tuple[np.ndarray, list[str]]:
        warnings: list[str] = []
        if self._index_warning:
            warnings.append(self._index_warning)

        mono = np.mean(vocal, axis=0).astype(np.float32) if vocal.ndim == 2 else vocal.astype(np.float32)
        orig_len = mono.shape[0]
        if sample_rate != 16000:
            audio_16k = resample_poly(mono, 16000, sample_rate).astype(np.float32)
        else:
            audio_16k = mono.copy()

        # 5th-order 48 Hz Butterworth highpass removes sub-sonic rumble before ContentVec & vocoder.
        if audio_16k.shape[0] > 64:
            hp_sos = butter(5, 48.0, btype="high", fs=16000.0, output="sos")
            audio_16k = sosfiltfilt(hp_sos, audio_16k).astype(np.float32)

        # Estimate effective upward/downward register shift in semitones.
        if abs(float(semitones)) > 0.01:
            effective_shift_st = float(semitones)
        elif source_f0_hz is not None and source_f0_hz.size > 0 and target_f0_hz.size > 0:
            src_v = source_f0_hz[source_f0_hz > 45.0]
            tgt_v = target_f0_hz[target_f0_hz > 45.0]
            if src_v.size >= 10 and tgt_v.size >= 10:
                effective_shift_st = float(12.0 * math.log2(float(np.median(tgt_v)) / float(np.median(src_v))))
            else:
                effective_shift_st = 0.0
        else:
            effective_shift_st = 0.0

        # Build exact 100 Hz F0 array matching audio_16k (160-sample hop) with light voiced median filter.
        n_100hz_orig = int(math.ceil(audio_16k.shape[0] / 160.0))
        if target_f0_hz.shape[0] != n_100hz_orig and target_f0_hz.shape[0] > 0:
            x_s = np.linspace(0.0, 1.0, target_f0_hz.shape[0], dtype=np.float32)
            x_d = np.linspace(0.0, 1.0, n_100hz_orig, dtype=np.float32)
            f0_100 = np.interp(x_d, x_s, target_f0_hz).astype(np.float32)
            f0_100[f0_100 < 45.0] = 0.0
        else:
            f0_100 = target_f0_hz.astype(np.float32).copy()
        f0_100 = _median_smooth_voiced_f0(f0_100, radius=1)

        # Cross-gender upward shift (>= +5 st): tame coarse vocal-fry pitch jitter & adapt RMS mix.
        if effective_shift_st >= 5.0:
            f0_100 = _smooth_voiced_f0_log(f0_100, sigma=1.8)
            rms_mix_rate = float(np.clip(0.55 + (effective_shift_st - 5.0) * (0.27 / 4.0), 0.55, 0.82))
        else:
            rms_mix_rate = 0.35

        # Duration-preserving Formant Shift: alpha > 1.0 raises formants (brighter/sharper timbre)
        # while keeping exact song duration and musical pitch unchanged.
        alpha = float(np.clip(formant_shift, 0.75, 1.35))
        use_formant_warp = abs(alpha - 1.0) > 0.005
        if use_formant_warp:
            up_num = max(1, int(round(alpha * 1000.0)))
            dn_den = 1000
            audio_work = resample_poly(audio_16k, up_num, dn_den).astype(np.float32)
            n_100hz = int(math.ceil(audio_work.shape[0] / 160.0))
            xf_s = np.linspace(0.0, 1.0, f0_100.shape[0], dtype=np.float32)
            xf_d = np.linspace(0.0, 1.0, n_100hz, dtype=np.float32)
            f0_work = np.interp(xf_d, xf_s, f0_100).astype(np.float32)
            voiced_mask = f0_work >= 45.0
            f0_work[voiced_mask] = np.clip(f0_work[voiced_mask] / alpha, 45.0, 1100.0)
            f0_work[~voiced_mask] = 0.0
        else:
            audio_work = audio_16k
            n_100hz = n_100hz_orig
            f0_work = f0_100

        # On cross-gender upward shifts (e.g. male -> female/anime), pre-shift formants/pitch
        # ONLY on the 16 kHz ContentVec guide so linguistic features land inside the female register,
        # while keeping the 48 kHz HiFiGAN synthesis completely unwarped.
        if effective_shift_st >= 5.0 and not use_formant_warp:
            guide_ratio = float(np.clip(2.0 ** (effective_shift_st * 0.44 / 12.0), 1.24, 1.40))
            guide_work = _preshift_contentvec_guide(audio_work, guide_ratio)
        else:
            guide_work = audio_work

        # Build silence-guided chunk boundaries aligned to 160-sample hops.
        total_16k = audio_work.shape[0]
        chunk_16k = max(16000 * 4, (int(chunk_sec * 16000) // 160) * 160)
        pad_16k = (int(pad_sec * 16000) // 160) * 160
        overlap_16k = (int(overlap_sec * 16000) // 160) * 160
        tgt_hop = self.tgt_sr // 100  # 480 samples @ 48 kHz

        boundaries: list[int] = [0]
        cursor = 0
        while cursor + chunk_16k < total_16k - 1600:
            split = _find_quiet_split(audio_work, cursor + chunk_16k, search_radius=6400)
            if split <= cursor + 16000:
                split = cursor + chunk_16k
            boundaries.append(split)
            cursor = split
        boundaries.append(total_16k)
        total_chunks = max(1, len(boundaries) - 1)

        out_tgt = np.zeros(n_100hz * tgt_hop, dtype=np.float32)
        win_tgt = np.zeros(n_100hz * tgt_hop, dtype=np.float32)
        sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)

        for c_idx in range(total_chunks):
            if cancel_check and cancel_check():
                raise RuntimeError("cancelled")
            if progress_cb:
                progress_cb(0.05 + 0.88 * (c_idx / total_chunks), f"RVC v2 GPU 合成 ({c_idx + 1}/{total_chunks})")

            b_start = boundaries[c_idx]
            b_end = boundaries[c_idx + 1]
            # True overlapping core regions around every internal split.
            core_start = max(0, b_start - (overlap_16k // 2 if c_idx > 0 else 0))
            core_end = min(total_16k, b_end + (overlap_16k // 2 if c_idx + 1 < total_chunks else 0))
            ctx_start = max(0, core_start - pad_16k)
            ctx_end = min(total_16k, core_end + pad_16k)

            seg_guide = guide_work[ctx_start:ctx_end]
            feats_50 = self._extract_features(seg_guide)
            f0_start = ctx_start // 160
            f0_end = min(f0_work.shape[0], ctx_end // 160 + 2)
            f0_seg = f0_work[f0_start:f0_end]
            feats_100 = self._apply_faiss_and_protect(feats_50, f0_seg, index_rate, protect)
            t_len = feats_100.shape[0]
            if t_len < 4:
                continue

            f0_use = f0_seg[:t_len]
            pitch_q = _quantize_f0_to_rvc_mel(f0_use)

            phone_t = torch.from_numpy(feats_100).unsqueeze(0).to(self.device)
            lengths_t = torch.tensor([t_len], dtype=torch.long, device=self.device)
            pitch_t = torch.from_numpy(pitch_q).unsqueeze(0).to(self.device)
            f0_t = torch.from_numpy(f0_use).unsqueeze(0).to(self.device)

            # On ROCm (HIP), MIOpen's workspace-0 fallback stalls 1D dilated WaveNet/HiFiGAN convs ~4-5x
            # and recompiles on every variable silence-split chunk length. Native ROCm kernels are fast & exact.
            is_hip = self.device.type == "cuda" and getattr(torch.version, "hip", None) is not None
            with torch.backends.cudnn.flags(enabled=not is_hip):
                gen = self.net_g.infer(phone_t, lengths_t, pitch_t, f0_t, sid_t, noise_scale=noise_scale)
            wav_seg = gen[0, 0].float().cpu().numpy()

            # Slice overlapping core region and apply smooth Hann crossfade summing to unity.
            trim_l = ((core_start - ctx_start) // 160) * tgt_hop
            core_frames = ((core_end - core_start) // 160) * tgt_hop
            dst_start = (core_start // 160) * tgt_hop
            core_wav = wav_seg[trim_l : trim_l + core_frames]
            if core_wav.size > 0:
                dst_end = min(out_tgt.shape[0], dst_start + core_wav.shape[0])
                seg_len = dst_end - dst_start
                fade = min((overlap_16k // 160) * tgt_hop, seg_len // 3)
                w = np.ones(seg_len, dtype=np.float32)
                if fade > 0 and c_idx > 0:
                    w[:fade] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
                if fade > 0 and c_idx + 1 < total_chunks:
                    w[-fade:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
                out_tgt[dst_start:dst_end] += core_wav[:seg_len] * w
                win_tgt[dst_start:dst_end] += w

        out_tgt /= np.maximum(win_tgt, 1e-5)

        if use_formant_warp:
            out_tgt = resample_poly(out_tgt, 1000, max(1, int(round(alpha * 1000.0)))).astype(np.float32)

        if self.tgt_sr != sample_rate:
            out_sr = resample_poly(out_tgt, sample_rate, self.tgt_sr).astype(np.float32)
        else:
            out_sr = out_tgt

        if out_sr.shape[0] < orig_len:
            out_sr = np.pad(out_sr, (0, orig_len - out_sr.shape[0]))
        else:
            out_sr = out_sr[:orig_len]

        # Match dynamic RMS contour smoothly while preserving natural character resonance.
        out_sr = _rms_match_envelope(mono, out_sr, sample_rate, mix_rate=rms_mix_rate)
        peak = float(np.max(np.abs(out_sr)))
        if peak > 0.99:
            out_sr *= 0.98 / peak

        if progress_cb:
            progress_cb(1.0, "RVC v2 GPU 合成完成")

        return np.stack([out_sr, out_sr], axis=0), warnings
