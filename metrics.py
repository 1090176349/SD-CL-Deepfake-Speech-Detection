# -*- coding: utf-8 -*-
"""Official ASVspoof 5 Track-1 detection metrics (Section IV-A and Eq. (15)).

Label and score conventions:
  - Label: 0 = bonafide (genuine speech), 1 = spoof (synthesized/converted speech)
  - Score: logit(spoof) - logit(bonafide), where higher scores indicate spoofed speech

Metrics:
  1. EER (%): Equal Error Rate where bonafide miss rate P_miss(tau) equals spoof false-acceptance rate P_fa(tau).
  2. Normalized minDCF [Eq. (15)]:
         DCF(tau) = C_miss * pi_bon * P_miss(tau) + C_fa * pi_spf * P_fa(tau)
         DCF_def  = min(C_miss * pi_bon, C_fa * pi_spf)
         minDCF   = min_tau [ DCF(tau) / DCF_def ]
     With ASVspoof 5 Track-1 cost parameters (C_miss = 1, C_fa = 10, pi_spf = 0.05, pi_bon = 0.95),
     DCF_def = 0.5, yielding minDCF = min_tau (1.9 * P_miss(tau) + P_fa(tau)) in [0, 1].
  3. ROC AUC: Global ranking metric strictly satisfying AUC <= 1 - EER^2.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

# Official ASVspoof 5 Track-1 cost model parameters
C_MISS = 1.0
C_FA = 10.0
P_SPOOF = 0.05


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute Equal Error Rate (%) via linear interpolation at FRR == FAR."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    frr = 1.0 - tpr
    diff = frr - fpr
    idx = int(np.argmax(diff <= 0.0))
    if diff[idx] == 0.0:
        return float(fpr[idx] * 100.0)
    w = diff[idx - 1] / (diff[idx - 1] - diff[idx])
    return float((fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1])) * 100.0)


def _dcf_curve(labels, scores, p_spoof, c_miss, c_fa):
    """Compute P_miss(bonafide), P_fa(spoof), and detection cost across all ROC thresholds."""
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    p_miss = fpr              # Bonafide false-rejection rate
    p_fa = 1.0 - tpr          # Spoof false-acceptance rate
    cost = c_miss * p_miss * (1.0 - p_spoof) + c_fa * p_fa * p_spoof
    c_def = min(c_miss * (1.0 - p_spoof), c_fa * p_spoof)
    return p_miss, p_fa, thr, cost, c_def


def compute_min_dcf(
    labels: np.ndarray,
    scores: np.ndarray,
    p_spoof: float = P_SPOOF,
    c_miss: float = C_MISS,
    c_fa: float = C_FA,
) -> float:
    """Compute normalized minimum Detection Cost Function minDCF [Eq. (15)]."""
    _, _, _, cost, c_def = _dcf_curve(labels, scores, p_spoof, c_miss, c_fa)
    return float(np.min(cost) / c_def)


def compute_metrics(
    labels,
    scores,
    p_spoof: float = P_SPOOF,
    c_miss: float = C_MISS,
    c_fa: float = C_FA,
) -> dict:
    """Compute EER (%), normalized minDCF, ROC AUC, and operating-point diagnostics."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        raise ValueError("Evaluation set must contain both bonafide (0) and spoof (1) samples")

    eer = compute_eer(labels, scores)
    p_miss, p_fa, thr, cost, c_def = _dcf_curve(labels, scores, p_spoof, c_miss, c_fa)
    ie = int(np.argmin(np.abs(p_miss - p_fa)))
    im = int(np.argmin(cost))
    auc = float(roc_auc_score(labels, scores))
    auc_bound = float(1.0 - (eer / 100.0) ** 2)

    def _safe_thr(i: int) -> float | None:
        return float(thr[i]) if np.isfinite(thr[i]) else None

    return {
        "n": int(len(labels)),
        "eer": eer,
        "min_dcf": float(cost[im] / c_def),
        "auc": auc,
        "auc_upper_bound": auc_bound,
        "cost_model": {
            "p_spoof": p_spoof,
            "c_miss": c_miss,
            "c_fa": c_fa,
            "c_def": c_def,
        },
        "eer_threshold": _safe_thr(ie),
        "eer_p_miss_bona": float(p_miss[ie]),
        "eer_p_fa_spoof": float(p_fa[ie]),
        "min_dcf_threshold": _safe_thr(im),
        "min_dcf_p_miss_bona": float(p_miss[im]),
        "min_dcf_p_fa_spoof": float(p_fa[im]),
    }
