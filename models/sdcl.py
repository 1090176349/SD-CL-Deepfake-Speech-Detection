# -*- coding: utf-8 -*-
"""Module 3: Structured Subspace Disentangled Contrastive Learning (SD-CL, Section III-E, Fig. 5, Eqs. (10)-(14)).

Projects the 512-d fused representation z_fusion into three 256-d latent subspaces:
  - Content subspace (z_content): supervised via training-only KL distillation L_cnt against a frozen
    392-class IPA phoneme teacher (wav2vec2-lv-60-espeak-cv-ft) to prevent collapse;
  - Speaker subspace (z_speaker): supervised via 20-way linear cross-entropy L_spk strictly over
    bonafide utterances, avoiding noisy mimicry labels from VC/TTS spoofs;
  - Spoof subspace (z_spoof): supervised via class-weighted two-class CE L_cls (0.9 / 0.1) and class-weighted
    excess supervised contrastive loss L_sup. Only z_spoof and the binary classifier run at inference.

Key stability mechanisms:
  1. Auxiliary gradient isolation (aux_grad_scale = 0.0): blocks gradients from auxiliary heads
     from distorting the shared anti-spoofing backbone;
  2. Class-conditional debiased linear CKA [Eq. (13)]: subtracts per-class batch means and computes
     the Song et al. unbiased HSIC_1 estimator (scale-invariant, unbiased w.r.t. batch size B,
     bounded in [0, 1]) with stop-gradient on auxiliary anchors.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Class weights for two-class weighted cross-entropy (0 = bonafide, 1 = spoof; counters ~1:9 class imbalance)
WCE_WEIGHTS = (0.9, 0.1)


class _ScaleGrad(torch.autograd.Function):
    """Identity forward pass with constant-factor gradient scaling in the backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale backward gradients flowing into x (scale=0.0 fully isolates auxiliary branches)."""
    if scale == 1.0:
        return x
    if scale == 0.0:
        return x.detach()
    return _ScaleGrad.apply(x, float(scale))


def _mlp(dims: list[int], dropout: float = 0.0) -> nn.Sequential:
    """Build an MLP with LayerNorm, ReLU, and optional Dropout on hidden layers."""
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class SDCLHead(nn.Module):
    """Three-subspace disentanglement encoders and multi-task heads (1.72M parameters total)."""

    def __init__(self, cfg):
        super().__init__()
        d_in = cfg.time_dim                         # Fused time-frequency embedding dim (512)
        d_sub = cfg.subspace_dim                    # Latent subspace dim (256)
        drop = float(getattr(cfg, "sdcl_dropout", 0.1))
        self.aux_grad_scale = float(getattr(cfg, "aux_grad_scale", 0.0))

        # Three independent subspace encoders
        self.content = _mlp([d_in, 512, d_sub], dropout=drop)
        self.speaker = _mlp([d_in, 512, d_sub], dropout=drop)
        self.spoof = _mlp([d_in, 512, 384, d_sub], dropout=drop)

        # Spoof contrastive projection & classifier + training-only speaker/phoneme heads
        self.p_spoof = _mlp([d_sub, 512, cfg.proj_dim], dropout=0.0)
        self.classifier = nn.Linear(d_sub, 2)       # Binary [bonafide, spoof] logits
        self.speaker_cls = nn.Linear(d_sub, cfg.num_speakers)
        self.phone = nn.Linear(d_sub, 392)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        """Inference-only path: spoof encoder + linear classifier (0.001 GFLOPs)."""
        return self.classifier(self.spoof(h))

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Training forward pass returning subspace embeddings and all task logits."""
        h_aux = scale_grad(h, self.aux_grad_scale)
        zc = self.content(h_aux)
        zs = self.speaker(h_aux)
        zf = self.spoof(h)
        return {
            "logits": self.classifier(zf),
            "z_content": zc,
            "z_speaker": zs,
            "z_spoof": zf,
            "p_spoof": self.p_spoof(zf),
            "spk_logits": self.speaker_cls(zs),
            "phone_logits": self.phone(zc),
        }


def supcon_loss(
    p: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 0.1,
    class_weights: tuple[float, float] | None = WCE_WEIGHTS,
) -> torch.Tensor:
    """Class-weighted excess supervised contrastive loss L_sup in FP32 [Eq. (11)].

    Subtracts the irreducible per-anchor lower bound log|P(i)| so optimal loss equals 0.0,
    and weights anchors by class to prevent majority-class dominance.
    """
    z = F.normalize(p.float(), dim=-1)
    b = z.size(0)
    if b <= 1:
        return z.sum() * 0.0
    sim = z @ z.T / tau
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels.view(-1, 1) == labels.view(1, -1)) & ~eye
    n_pos = pos.sum(dim=1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    sum_pos = log_prob.masked_fill(~pos, 0.0).sum(dim=1)
    per_anchor = (-sum_pos[valid] / n_pos[valid] - torch.log(n_pos[valid].float())).clamp_min(0.0)
    if class_weights is None:
        return per_anchor.mean()
    cw = torch.tensor(class_weights, dtype=torch.float32, device=z.device)
    w = cw[labels[valid]]
    return (per_anchor * w).sum() / w.sum().clamp_min(1e-12)


def _hsic_unbiased(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Unbiased U-statistic HSIC_1 estimator (Song et al., JMLR 2012; requires n >= 4)."""
    n = k.size(0)
    kt = k - torch.diag(torch.diagonal(k))
    lt = l - torch.diag(torch.diagonal(l))
    term1 = (kt * lt).sum()
    term2 = (kt.sum() * lt.sum()) / ((n - 1) * (n - 2))
    term3 = 2.0 * (kt.sum(dim=1) * lt.sum(dim=1)).sum() / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def _class_center(x: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract per-class batch means so independence penalties preserve between-class separation."""
    xf = x.float()
    m0 = labels == 0
    m1 = labels == 1
    n0 = int(m0.sum().item())
    n1 = int(m1.sum().item())
    mean0 = xf[m0].mean(dim=0, keepdim=True) if n0 >= 2 else xf.new_zeros((1, xf.size(1)))
    mean1 = xf[m1].mean(dim=0, keepdim=True) if n1 >= 2 else xf.new_zeros((1, xf.size(1)))
    centered = torch.where(m0.unsqueeze(1), xf - mean0, xf - mean1)
    keep = torch.zeros(xf.size(0), dtype=torch.bool, device=xf.device)
    if n0 >= 2:
        keep = keep | m0
    if n1 >= 2:
        keep = keep | m1
    return centered, keep


def linear_cka_unbiased(
    x: torch.Tensor,
    y: torch.Tensor,
    labels: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Scale-invariant, batch-size-unbiased linear CKA in [0, 1] [Eq. (13)].

    When binary `labels` are supplied, computes class-conditional within-class residuals.
    """
    if labels is not None:
        xc, keep = _class_center(x, labels)
        yc, _ = _class_center(y, labels)
        xc, yc = xc[keep], yc[keep]
    else:
        xc = x.float() - x.float().mean(dim=0, keepdim=True)
        yc = y.float() - y.float().mean(dim=0, keepdim=True)
    if xc.size(0) < 4:
        return x.sum() * 0.0
    k = xc @ xc.T
    l = yc @ yc.T
    hsic_xy = _hsic_unbiased(k, l)
    hsic_xx = _hsic_unbiased(k, k).clamp_min(eps)
    hsic_yy = _hsic_unbiased(l, l).clamp_min(eps)
    return (hsic_xy / torch.sqrt(hsic_xx * hsic_yy)).clamp(0.0, 1.0)


def independent_loss(
    zc: torch.Tensor,
    zs: torch.Tensor,
    zf: torch.Tensor,
    detach_aux: bool = True,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean class-conditional debiased linear CKA across subspace pairs (c,s), (c,f), (s,f) [Eq. (13)]."""
    cka_cs = linear_cka_unbiased(zc, zs, labels=labels)
    if detach_aux:
        cka_cf = linear_cka_unbiased(zc.detach(), zf, labels=labels)
        cka_sf = linear_cka_unbiased(zs.detach(), zf, labels=labels)
    else:
        cka_cf = linear_cka_unbiased(zc, zf, labels=labels)
        cka_sf = linear_cka_unbiased(zs, zf, labels=labels)
    return (cka_cs + cka_cf + cka_sf) / 3.0


class SDCLLoss(nn.Module):
    """Five-term joint SD-CL training objective [Eqs. (10)-(14)]."""

    def __init__(self, cfg):
        super().__init__()
        self.tau = cfg.temperature
        self.w_sup = cfg.lambda_sup
        self.w_spk_ce = cfg.lambda_spk_ce
        self.w_content = cfg.lambda_content
        self.w_indep = cfg.lambda_indep
        self.register_buffer("wce", torch.tensor(WCE_WEIGHTS))

    def forward(
        self,
        out: dict,
        labels: torch.Tensor,
        speakers: torch.Tensor,
        phone: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # 1. Class-weighted two-class CE classification loss L_cls, Eq. (10)
        l_cls = F.cross_entropy(out["logits"].float(), labels, weight=self.wce)
        # 2. Class-weighted excess SupCon loss L_sup, Eq. (11)
        l_sup = supcon_loss(out["p_spoof"], labels, self.tau)

        # 3. Bonafide-only speaker CE loss L_spk, Eq. (12a)
        bona = labels == 0
        if bona.any():
            l_spk_ce = F.cross_entropy(out["spk_logits"][bona].float(), speakers[bona])
        else:
            l_spk_ce = out["spk_logits"].sum() * 0.0

        # 4. Phoneme-teacher KL distillation loss L_cnt, Eq. (12b)
        logp = F.log_softmax(out["phone_logits"].float(), dim=-1)
        if phone is not None:
            q = phone.float()
            valid = q.sum(dim=1) > 0
        else:
            q = torch.zeros_like(logp)
            valid = torch.zeros(logp.size(0), dtype=torch.bool, device=logp.device)
        if valid.any():
            l_phone = F.kl_div(logp[valid], q[valid], reduction="none").sum(dim=1).mean()
        else:
            l_phone = logp.sum() * 0.0

        # 5. Class-conditional debiased linear CKA loss L_indep, Eq. (13)
        l_indep = independent_loss(
            out["z_content"], out["z_speaker"], out["z_spoof"],
            detach_aux=True, labels=labels,
        )

        # Total joint objective, Eq. (14)
        total = (
            l_cls
            + self.w_sup * l_sup
            + self.w_spk_ce * l_spk_ce
            + self.w_content * l_phone
            + self.w_indep * l_indep
        )
        return {
            "total": total,
            "cls": l_cls.detach(),
            "sup": l_sup.detach(),
            "spk_ce": l_spk_ce.detach(),
            "phone": l_phone.detach(),
            "indep": l_indep.detach(),
        }
