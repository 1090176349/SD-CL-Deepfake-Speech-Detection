# -*- coding: utf-8 -*-
"""Unified-protocol baseline: XLS-R + SLS classifier head (Zhang et al., ACM MM 2024).

Used for controlled same-machine comparison against the proposed LAWA + MS-SAN + SD-CL backend
under identical XLS-R-300M weights, RawBoost algo 3 augmentation, and official trial keys
(Tables II, V, and VII).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sdcl import WCE_WEIGHTS


class SLSHead(nn.Module):
    """Sensitive Layer Selection (SLS) classifier head (23.40M parameters)."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_dim
        frames = (cfg.max_audio_length - 400) // 320 + 1   # 201 frames for 64,600 samples
        self.fc0 = nn.Linear(d, 1)
        self.first_bn = nn.BatchNorm2d(1)
        self.fc1 = nn.Linear((frames // 3) * (d // 3), 1024)
        self.fc3 = nn.Linear(1024, 2)
        self.selu = nn.SELU()

    def forward(self, layers: list[torch.Tensor]) -> torch.Tensor:
        pooled = torch.stack([h.mean(dim=1) for h in layers], dim=1)   # [B, 24, D]
        gates = torch.sigmoid(self.fc0(pooled)).unsqueeze(-1)          # [B, 24, 1, 1]
        x = (torch.stack(layers, dim=1) * gates).sum(dim=1)            # [B, T, D]
        x = self.first_bn(x.unsqueeze(1))
        x = self.selu(x)
        x = F.max_pool2d(x, (3, 3))
        x = torch.flatten(x, 1)
        x = self.selu(self.fc1(x))
        x = self.fc3(x)
        x = self.selu(x)
        return F.log_softmax(x, dim=1)

    @staticmethod
    def wce_weights(device, dtype=torch.float32) -> torch.Tensor:
        return torch.tensor(WCE_WEIGHTS, device=device, dtype=dtype)
