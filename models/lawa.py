# -*- coding: utf-8 -*-
"""Module 1: Layer-wise Adaptive Weighted Aggregation (LAWA, Section III-C, Fig. 3, Eqs. (1)-(4)).

Pipeline:
  1. Per-layer statistical pooling [Eq. (1)]: concatenate temporal mean and std into s_l in R^{2d}.
  2. Normalized sigmoid adaptive layer weighting [Eq. (2)]:
         u_l = SAW(LN(s_l)),  w_l = sigma(u_l + b_l) / sum_j sigma(u_j + b_j)
     with zero-initialized bias b_l ensuring stable gradients across all 24 layers.
  3. Top-layer residual anchor aggregation [Eq. (3)]:
         H_agg = LN(H^(24)) + beta * LN(sum_l w_l H^(l)) in R^{T x d}.
  4. Attentive Statistics Pooling (ASP) and SE-CGN channel gating [Eq. (4)]:
         u_asp = ASP(H_agg) in R^{2d},
         z_time = LN(W_t (u_asp * SE-CGN(u_asp)) + b_t) in R^{512}.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LAWA(nn.Module):
    """Layer-wise Adaptive Weighted Aggregation supporting ablation modes (last / weighted_sum)."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_layers: int = 24,
        output_dim: int = 512,
        cgn_hidden: int = 512,
        saw_hidden: int = 256,
        asp_hidden: int = 128,
        gate: str = "sigmoid_res",
        res_scale: float = 1.0,
        use_cgn: bool = True,
    ):
        super().__init__()
        if gate not in ("sigmoid_res", "last", "weighted_sum"):
            raise ValueError(f"Unsupported LAWA gate mode: {gate!r}; expected 'sigmoid_res' | 'last' | 'weighted_sum'")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.stat_dim = 2 * hidden_dim
        self.gate = gate
        self.res_scale = float(res_scale)

        if gate == "last":
            # Baseline ablation: final layer H^(24) with ASP only
            self.stat_norm = None
            self.saw = None
            self.layer_bias = None
            self.cgn = None
        elif gate == "weighted_sum":
            # Control ablation: static learnable 24-layer scalar weighted sum + ASP
            self.stat_norm = None
            self.saw = None
            self.layer_bias = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))
            self.cgn = None
        else:
            # Full LAWA: per-layer standardization + SAW + zero-init bias + SE-CGN
            self.stat_norm = nn.LayerNorm(self.stat_dim)
            self.saw = nn.Sequential(
                nn.Linear(self.stat_dim, saw_hidden),
                nn.ReLU(),
                nn.Linear(saw_hidden, 1),
            )
            self.layer_bias = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))
            self.cgn = (
                nn.Sequential(
                    nn.Linear(self.stat_dim, cgn_hidden),
                    nn.ReLU(),
                    nn.Linear(cgn_hidden, self.stat_dim),
                    nn.Sigmoid(),
                )
                if use_cgn
                else None
            )

        # Attentive Statistics Pooling (ASP) over frames
        self.asp = nn.Sequential(
            nn.Linear(hidden_dim, asp_hidden),
            nn.Tanh(),
            nn.Linear(asp_hidden, 1),
        )

        # Linear projection to 512-d with LayerNorm
        self.proj = nn.Linear(self.stat_dim, output_dim)
        self.out_norm = nn.LayerNorm(output_dim)

    def forward(self, layers: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate 24 frame-level hidden states into z_time ([B, 512]) and weights w ([B, 24])."""
        if len(layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} hidden layers, got {len(layers)}")

        if self.gate == "last":
            agg = F.layer_norm(layers[-1].float(), (self.hidden_dim,))
            w = torch.zeros(agg.size(0), self.num_layers, device=agg.device, dtype=torch.float32)
            w[:, -1] = 1.0
        elif self.gate == "weighted_sum":
            w_vec = F.softmax(self.layer_bias, dim=0)
            w = w_vec.unsqueeze(0).expand(layers[0].size(0), -1)
            H = torch.stack(layers, dim=1)                                    # [B, L, T, d]
            H_agg = (H * w.to(H.dtype)[:, :, None, None]).sum(dim=1)          # [B, T, d]
            agg = F.layer_norm(H_agg.float(), (self.hidden_dim,))
        else:
            # Step 1: Per-layer statistical pooling s_l = [mean; std], Eq. (1)
            stats = []
            for h in layers:
                h32 = h.float()
                mean = h32.mean(dim=1)
                std = torch.sqrt(h32.var(dim=1, unbiased=False) + 1e-8)
                stats.append(torch.cat([mean, std], dim=-1))
            S = torch.stack(stats, dim=1)                                     # [B, L, 2d]

            # Step 2: Normalized sigmoid convex layer weights, Eq. (2)
            scores = self.saw(self.stat_norm(S)).squeeze(-1) + self.layer_bias
            gates = torch.sigmoid(scores)
            w = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-6)       # [B, L]

            # Step 3: Weighted sum + pre-normalized top-layer residual anchor, Eq. (3)
            H = torch.stack(layers, dim=1)                                    # [B, L, T, d]
            H_agg = (H * w.to(H.dtype)[:, :, None, None]).sum(dim=1)          # [B, T, d]
            agg = (
                F.layer_norm(layers[-1].float(), (self.hidden_dim,))
                + self.res_scale * F.layer_norm(H_agg.float(), (self.hidden_dim,))
            )

        # Step 4: Attentive Statistics Pooling (ASP)
        alpha = F.softmax(self.asp(agg), dim=1)                               # [B, T, 1]
        mu = (agg * alpha).sum(dim=1)                                         # [B, d]
        var = ((agg - mu.unsqueeze(1)).pow(2) * alpha).sum(dim=1).clamp_min(0.0)
        std = torch.sqrt(var + 1e-8)
        u_asp = torch.cat([mu, std], dim=-1)                                  # [B, 2d]

        # Step 5: SE-CGN channel gating and 512-d projection, Eq. (4)
        if self.cgn is not None:
            u_asp = u_asp * self.cgn(u_asp)
        z_time = self.out_norm(self.proj(u_asp))                              # [B, 512]
        return z_time, w.detach()
