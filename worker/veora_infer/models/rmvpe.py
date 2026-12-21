"""Pure-PyTorch RMVPE neural pitch extractor matching official `rmvpe.pt` weights 1-to-1.

Architecture:
- 128-bin HTK mel spectrogram at 16 kHz (n_fft=1024, hop=160 -> exact 100 Hz frame rate)
- 5-level DeepUnet encoder / 4-level intermediate / 5-level decoder with residual conv blocks
- BiGRU(256) + Linear(512 -> 360) predicting cents salience bins (20 cents spacing, base 1997.38 Hz)
- Local weighted average decoding around argmax salience peak with configurable voicing threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn
from scipy.signal import resample_poly


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Conv2d(in_channels, out_channels, (1, 1))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        for block in self.conv:
            x = block(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels: list[int] = []
        for i in range(n_encoders):
            self.layers.append(
                ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum=momentum)
            )
            self.latent_channels.append(out_channels)
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        concat_tensors: list[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_inters: int,
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.n_decoders = n_decoders
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class E2E(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        n_gru: int,
        kernel_size: tuple[int, int],
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * 128, 256, n_gru),
                nn.Linear(512, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * 128, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


class MelSpectrogram16k(nn.Module):
    def __init__(
        self,
        n_mel_channels: int = 128,
        sampling_rate: int = 16000,
        win_length: int = 1024,
        hop_length: int = 160,
        mel_fmin: float = 30.0,
        mel_fmax: float = 8000.0,
    ) -> None:
        super().__init__()
        self.n_fft = win_length
        self.win_length = win_length
        self.hop_length = hop_length
        mel_basis = librosa_mel_fn(
            sr=sampling_rate,
            n_fft=win_length,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
            htk=True,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("hann_window", torch.hann_window(win_length))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        pad = (self.n_fft - self.hop_length) // 2
        audio_p = F.pad(audio.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        # Keep STFT in float32 for numerical stability on ROCm.
        fft = torch.stft(
            audio_p.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window.float(),
            center=False,
            return_complex=True,
        )
        mag = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.mel_basis.float(), mag)
        return torch.log(torch.clamp(mel, min=1e-5))


class RMVPEExtractor:
    """High-accuracy neural F0 pitch extractor using official `rmvpe.pt` checkpoint."""

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        if device is None:
            from veora_infer.vram_governor import select_best_torch_device

            device = select_best_torch_device()
        self.device = torch.device(device)
        self.is_half = self.device.type == "cuda"

        model = E2E(4, 1, (2, 2))
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt)
        model.eval()
        if self.is_half:
            model = model.half()
        self.model = model.to(self.device)
        self.mel = MelSpectrogram16k().to(self.device)

        # Precompute cents table matching official RMVPE salience mapping.
        cents_mapping = 20.0 * np.arange(360) + 1997.3794084376191
        self.cents_mapping = np.pad(cents_mapping, (4, 4))

    def _to_local_average_f0(self, hidden: np.ndarray, thred: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
        t_len = hidden.shape[0]
        centers = np.argmax(hidden, axis=1)
        conf = np.max(hidden, axis=1).astype(np.float32)

        padded = np.pad(hidden, ((0, 0), (4, 4)))
        idx = centers[:, None] + np.arange(9)[None, :]
        local_salience = np.take_along_axis(padded, idx, axis=1)
        local_cents = self.cents_mapping[idx]

        weighted = np.sum(local_salience * local_cents, axis=1) / np.maximum(
            np.sum(local_salience, axis=1), 1e-8
        )
        weighted[conf <= thred] = 0.0

        f0 = np.zeros(t_len, dtype=np.float32)
        voiced = weighted > 0.0
        f0[voiced] = 10.0 * (2.0 ** (weighted[voiced] / 1200.0))
        f0[f0 < 40.0] = 0.0
        return f0, np.where(voiced, conf, 0.0).astype(np.float32)

    @torch.inference_mode()
    def infer_audio(
        self,
        mono: np.ndarray,
        sample_rate: int,
        target_hop_samples: int = 480,
        thred: float = 0.03,
        chunk_sec: float = 20.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract 100 Hz F0 contour & confidence from arbitrary sample rate mono audio."""
        if mono.size == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        if sample_rate != 16000:
            audio_16k = resample_poly(mono.astype(np.float32), 16000, sample_rate).astype(np.float32)
        else:
            audio_16k = mono.astype(np.float32, copy=False)

        # Process in chunks aligned to 160-sample hop (10 ms) with 32-frame pad multiples required by DeepUnet.
        chunk_samples = int(chunk_sec * 16000)
        hop = 160
        total_16k = audio_16k.shape[0]
        all_salience: list[np.ndarray] = []

        pos = 0
        while pos < total_16k:
            end = min(total_16k, pos + chunk_samples)
            seg = audio_16k[pos:end]
            t_seg = torch.from_numpy(seg).to(self.device)
            mel = self.mel(t_seg)  # [1, 128, T]
            n_frames = mel.shape[-1]
            pad_frames = (32 - (n_frames % 32)) % 32
            if pad_frames > 0:
                mel = F.pad(mel, (0, pad_frames), mode="constant")
            if self.is_half:
                mel = mel.half()
            hidden = self.model(mel).squeeze(0).float().cpu().numpy()  # [T_pad, 360]
            all_salience.append(hidden[:n_frames])
            pos = end

        salience = np.concatenate(all_salience, axis=0) if all_salience else np.zeros((0, 360), dtype=np.float32)
        f0_100, conf_100 = self._to_local_average_f0(salience, thred=thred)

        # Interpolate cleanly onto caller's exact frame grid (`ceil(len / target_hop_samples)`).
        target_len = (mono.shape[0] + target_hop_samples - 1) // target_hop_samples
        if f0_100.shape[0] != target_len and target_len > 0 and f0_100.shape[0] > 0:
            x_src = np.arange(f0_100.shape[0], dtype=np.float32)
            x_dst = np.linspace(0.0, max(0.0, float(f0_100.shape[0] - 1)), num=target_len, dtype=np.float32)
            f0_out = np.interp(x_dst, x_src, f0_100).astype(np.float32)
            conf_out = np.interp(x_dst, x_src, conf_100).astype(np.float32)
            f0_out[conf_out < thred] = 0.0
            return f0_out, conf_out
        return f0_100, conf_100


def unwrap_model_info(obj: Any) -> str:
    return type(obj).__name__
