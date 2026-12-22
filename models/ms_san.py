# -*- coding: utf-8 -*-
"""Module 2: Lightweight Multi-Scale Spectral Attention Network (MS-SAN, Section III-D, Fig. 4, Eqs. (5)-(8)).

Design highlights:
  1. Multi-resolution spectral inputs: log-Mel (80 bins), linear STFT (257 bins), and CQT (84 bins),
     with log compression, per-utterance (F, T) CMVN, and mild training-only SpecAugment (<=15% F/T).
  2. Compact 4-block multi-scale residual encoders [Eq. (5)] (channels 1 -> 64 -> 128 -> 256 -> 512):
     - Block 1 (stem): standard parallel 3x3 / 5x5 / 7x7 convs (16 ch/branch fused to 64);
     - Blocks 2-3: depthwise-separable 3x3 / 5x5 / 7x7 branches, stride 2x2;
     - Block 4: depthwise-separable 3x3 / 5x5 branches, stride 1x2 (preserving 2x frequency resolution);
     - GroupNorm(8) + GELU + Dropout2d(0.1) throughout for small-batch stability.
  3. Frequency-time dual attention [Eq. (6)] and global average pooling [Eqs. (7)-(8)] -> z_freq in R^{512}.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from nnAudio.features.cqt import CQT1992v2
except ImportError:
    from nnAudio.Spectrogram import CQT1992v2


class ResidualConvBlock(nn.Module):
    """Multi-scale Residual Convolutional Block (RCB) with standard stem and depthwise-separable deep blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = (2, 2),
        kernels: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.1,
        stem_branch_channels: int = 16,
    ):
        super().__init__()
        if in_channels == 1:
            # Standard multi-scale stem for 1-channel spectrogram input
            self.branches = nn.ModuleList(
                nn.Conv2d(1, stem_branch_channels, k, stride=stride, padding=k // 2, bias=False)
                for k in kernels
            )
            mid_channels = stem_branch_channels * len(kernels)
        else:
            # Depthwise-separable multi-scale branches for compact backend parameterization
            self.branches = nn.ModuleList(
                nn.Conv2d(
                    in_channels, in_channels, k, stride=stride,
                    padding=k // 2, groups=in_channels, bias=False,
                )
                for k in kernels
            )
            mid_channels = in_channels * len(kernels)

        self.pw = nn.Conv2d(mid_channels, out_channels, 1, bias=False)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.norm(self.pw(torch.cat([conv(x) for conv in self.branches], dim=1)))
        return self.drop(self.act(r + self.shortcut(x)))


class FrequencyTimeDualAttention(nn.Module):
    """Frequency-time dual-axis attention module (reduction ratio r = 16, Eq. (6))."""

    def __init__(self, channels: int = 512, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)

        def _make_branch():
            return nn.Sequential(
                nn.Conv1d(channels, mid, 1),
                nn.ReLU(),
                nn.Conv1d(mid, 1, 1),
                nn.Sigmoid(),
            )

        self.freq_mlp = _make_branch()   # Temporal GAP -> frequency attention weights [B, 1, F']
        self.time_mlp = _make_branch()   # Frequency GAP -> temporal attention weights [B, 1, T']

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        a_f = self.freq_mlp(u.mean(dim=3)).unsqueeze(-1)   # [B, 1, F', 1]
        a_t = self.time_mlp(u.mean(dim=2)).unsqueeze(2)    # [B, 1, 1, T']
        return u * a_f * a_t


class SpectralBranch(nn.Module):
    """Single-view spectral encoder: 4 RCBs + frequency-time dual attention + GAP [Eq. (7)]."""

    def __init__(self, use_attention: bool = True, reduction: int = 16, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualConvBlock(1, 64, stride=(2, 2), kernels=(3, 5, 7), dropout=dropout),
            ResidualConvBlock(64, 128, stride=(2, 2), kernels=(3, 5, 7), dropout=dropout),
            ResidualConvBlock(128, 256, stride=(2, 2), kernels=(3, 5, 7), dropout=dropout),
            ResidualConvBlock(256, 512, stride=(1, 2), kernels=(3, 5), dropout=dropout),
        ])
        self.attn = FrequencyTimeDualAttention(512, reduction) if use_attention else None

    def forward(self, spec: torch.Tensor, checkpoint: bool = False) -> torch.Tensor:
        u = spec
        for block in self.blocks:
            if checkpoint and torch.is_grad_enabled():
                u = grad_checkpoint(block, u, use_reentrant=False)
            else:
                u = block(u)
        if self.attn is not None:
            u = self.attn(u)
        return u.mean(dim=(2, 3))        # Global average pooling -> [B, 512]


class MSSAN(nn.Module):
    """Three-view Multi-Scale Spectral Attention Network (2.66M parameters)."""

    def __init__(self, cfg):
        super().__init__()
        self.eps = cfg.spec_eps
        self.specaug = bool(getattr(cfg, "ms_san_specaug", True))
        dropout = float(getattr(cfg, "ms_san_dropout", 0.1))

        # Three complementary GPU-computed spectral transforms
        self.mel = torchaudio_mel(cfg)
        self.linear = torchaudio_linear(cfg)
        self.cqt = CQT1992v2(
            sr=cfg.sample_rate,
            hop_length=cfg.hop_length,
            fmin=cfg.cqt_fmin,
            n_bins=cfg.cqt_bins,
            bins_per_octave=cfg.cqt_bins_per_octave,
            trainable=False,
            verbose=False,
        )

        use_attn = bool(getattr(cfg, "use_dual_attn", True))
        self.branches = nn.ModuleList(
            [SpectralBranch(use_attn, cfg.attn_reduction, dropout) for _ in range(3)]
        )
        # Concatenate three 512-d branch vectors (1536-d) and project to 512-d with LayerNorm, Eq. (8)
        self.proj = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(512 * 3, cfg.freq_dim),
            nn.LayerNorm(cfg.freq_dim),
        )

    @staticmethod
    def _cmvn(spec: torch.Tensor) -> torch.Tensor:
        """Per-utterance (F, T) Cepstral Mean and Variance Normalization."""
        mean = spec.mean(dim=(2, 3), keepdim=True)
        std = spec.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-5)
        return (spec - mean) / std

    @staticmethod
    def _specaug(spec: torch.Tensor, max_f_ratio: float = 0.15, max_t_ratio: float = 0.15) -> torch.Tensor:
        """Mild training-only SpecAugment masking at most one frequency band (<=15%) and one time band (<=15%)."""
        b, _, f, t = spec.shape
        out = spec.clone()
        max_fw = max(1, int(f * max_f_ratio))
        max_tw = max(1, int(t * max_t_ratio))
        for i in range(b):
            fw = int(torch.randint(0, max_fw + 1, (1,)).item())
            if fw > 0:
                f0 = int(torch.randint(0, f - fw + 1, (1,)).item())
                out[i, :, f0:f0 + fw, :] = 0.0
            tw = int(torch.randint(0, max_tw + 1, (1,)).item())
            if tw > 0:
                t0 = int(torch.randint(0, t - tw + 1, (1,)).item())
                out[i, :, :, t0:t0 + tw] = 0.0
        return out

    @torch.no_grad()
    def _spectra(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        """Compute log-compressed, CMVN-normalized [log-Mel, Linear, CQT] spectrograms in FP32."""
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            w = waveform.float()
            mel = self._cmvn(torch.log(self.mel(w).clamp_min(0.0) + self.eps).unsqueeze(1))
            lin = self._cmvn(torch.log(self.linear(w).clamp_min(0.0) + self.eps).unsqueeze(1))
            cqt = self._cmvn(torch.log(self.cqt(w).clamp_min(0.0) + self.eps).unsqueeze(1))
            specs = [mel, lin, cqt]
            if self.training and self.specaug:
                specs = [self._specaug(s) for s in specs]
        return specs

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode raw audio [B, L] into 512-d spectral embedding z_freq ([B, 512])."""
        specs = self._spectra(waveform)
        ckpt = self.training and torch.is_grad_enabled() and waveform.is_cuda
        vecs = [branch(spec, checkpoint=ckpt) for branch, spec in zip(self.branches, specs)]
        return self.proj(torch.cat(vecs, dim=-1))


def torchaudio_mel(cfg):
    """Construct Mel power spectrogram transform."""
    import torchaudio

    return torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        power=2.0,
    )


def torchaudio_linear(cfg):
    """Construct linear STFT power spectrogram transform."""
    import torchaudio

    return torchaudio.transforms.Spectrogram(
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        power=2.0,
    )
