# -*- coding: utf-8 -*-
"""Full end-to-end deepfake speech detection model (Section III-A, Fig. 2, and Eq. (9)).

Data flow:
  Raw audio x in R^{B x 64,600}
    ├─► XLS-R-300M (24 hidden layers) ─► LAWA ─► z_time in R^{B x 512}
    └─► MS-SAN (log-Mel / Linear / CQT)       ─► z_freq in R^{B x 512}
          │
          ▼ Gated residual fusion [Eq. (9)]: z_fusion = LN(z_time + gamma * (g_f * z_freq))
          ▼ SD-CL three-subspace disentanglement and binary classification (z_spoof only at inference)

Setting `cfg.head == "sls"` switches to the unified-protocol XLS-R + SLS baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lawa import LAWA
from .ms_san import MSSAN
from .sdcl import SDCLHead, SDCLLoss, WCE_WEIGHTS
from .sls_head import SLSHead
from .xlsr import XLSREncoder


class PaperModel(nn.Module):
    """End-to-end detector combining hierarchical time-frequency modeling and SD-CL."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.head_type = getattr(cfg, "head", "sdcl")
        self.use_ms_san = bool(getattr(cfg, "use_ms_san", True))
        self.freq_dropout = float(getattr(cfg, "freq_dropout", 0.25))

        # Self-supervised frontend: XLS-R-300M (317.39M parameters)
        self.xlsr = XLSREncoder(cfg.xlsr_ckpt, cfg.num_layers, cfg.hidden_dim)

        if self.head_type == "sls":
            self.sls = SLSHead(cfg)
        elif self.head_type == "sdcl":
            # Module 1: LAWA (3.81M parameters)
            self.lawa = LAWA(
                cfg.hidden_dim,
                cfg.num_layers,
                cfg.time_dim,
                cfg.lawa_cgn_hidden,
                cfg.lawa_saw_hidden,
                cfg.lawa_asp_hidden,
                gate=getattr(cfg, "lawa_gate", "sigmoid_res"),
                res_scale=float(getattr(cfg, "lawa_res_scale", 1.0)),
                use_cgn=bool(getattr(cfg, "use_cgn", True)),
            )
            if self.use_ms_san:
                # Module 2: Lightweight MS-SAN (2.66M parameters)
                self.ms_san = MSSAN(cfg)
                # Gated residual fusion (0.53M parameters), Eq. (9)
                self.freq_gate = nn.Sequential(
                    nn.Linear(cfg.time_dim + cfg.freq_dim, cfg.freq_dim),
                    nn.Sigmoid(),
                )
                self.freq_scale = nn.Parameter(
                    torch.tensor(float(getattr(cfg, "freq_scale_init", 0.2)), dtype=torch.float32)
                )
                self.fuse_norm = nn.LayerNorm(cfg.time_dim)
            else:
                self.ms_san = None
                self.freq_gate = None
                self.freq_scale = None
                self.fuse_norm = None

            # Module 3: SD-CL disentanglement head and five-term loss (1.72M parameters)
            self.sdcl = SDCLHead(cfg)
            self.criterion = SDCLLoss(cfg)
        else:
            raise ValueError(f"Unsupported backend head: {self.head_type!r}; expected 'sdcl' | 'sls'")

    def encode(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract fused time-frequency embedding z_fusion ([B, 512]) and LAWA layer weights ([B, 24])."""
        layers = self.xlsr(waveform)                 # 24 x [B, T, 1024]
        z_time, w = self.lawa(layers)                # [B, 512], [B, 24]
        if self.ms_san is not None:
            z_freq = self.ms_san(waveform)           # [B, 512]
            gate = self.freq_gate(torch.cat([z_time, z_freq], dim=-1))
            # Apply 25% spectral modality dropout during training to prevent single-stream over-reliance
            if self.training and self.freq_dropout > 0.0:
                keep = (
                    torch.rand(z_freq.size(0), 1, device=z_freq.device) >= self.freq_dropout
                ).to(z_freq.dtype)
                gate = gate * keep
            fused = self.fuse_norm(z_time + self.freq_scale.to(z_time.dtype) * (gate * z_freq))
            return fused, w
        return z_time, w

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full forward pass returning classification logits, subspace embeddings, and layer weights."""
        if self.head_type == "sls":
            return {"logits": self.sls(self.xlsr(waveform))}
        fused, w = self.encode(waveform)
        out = self.sdcl(fused)
        out["layer_weights"] = w
        return out

    def loss(
        self,
        out: dict,
        labels: torch.Tensor,
        speakers: torch.Tensor,
        phone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total training loss and per-term loss dictionary."""
        if self.head_type == "sls":
            w = torch.tensor(WCE_WEIGHTS, device=out["logits"].device, dtype=torch.float32)
            l_cls = F.cross_entropy(out["logits"].float(), labels, weight=w)
            return {"total": l_cls, "cls": l_cls.detach()}
        return self.criterion(out, labels, speakers, phone)

    @torch.no_grad()
    def logits(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return detection score: logit(spoof) - logit(bonafide), higher indicates spoof."""
        if self.head_type == "sls":
            logits = self.sls(self.xlsr(waveform))
        else:
            fused, _ = self.encode(waveform)
            # Run SD-CL classifier in FP32 to match training precision
            with torch.autocast(device_type=waveform.device.type, enabled=False):
                logits = self.sdcl.classify(fused.float())
        return logits[:, 1] - logits[:, 0]


def parameter_report(model: nn.Module) -> dict[str, dict[str, int]]:
    """Compute per-module total and trainable parameter counts (Table VII)."""
    if model.head_type == "sls":
        groups = {"frontend": model.xlsr, "sls_head": model.sls}
    else:
        groups = {
            "frontend": model.xlsr,
            "lawa": model.lawa,
            "ms_san": model.ms_san if model.ms_san is not None else nn.Identity(),
            "fusion_gate": nn.ModuleList(
                [m for m in (model.freq_gate, model.fuse_norm) if m is not None]
            ),
            "sdcl_encoders": nn.ModuleList(
                [model.sdcl.content, model.sdcl.speaker, model.sdcl.spoof]
            ),
            "sdcl_heads": nn.ModuleList(
                [model.sdcl.p_spoof, model.sdcl.classifier,
                 model.sdcl.speaker_cls, model.sdcl.phone]
            ),
        }
    rep = {}
    for name, mod in groups.items():
        total = sum(p.numel() for p in mod.parameters())
        trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        rep[name] = {"total": total, "trainable": trainable}
    rep["total"] = {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return rep
