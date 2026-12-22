# -*- coding: utf-8 -*-
"""Standalone verification script for published evaluation scores (.npz) and Fig. 8 reproduction.

Capabilities:
  1. Recomputes EER (%), official ASVspoof 5 Track-1 normalized minDCF, and ROC AUC directly from
     the per-trial score arrays in `evaluation_scores/`;
  2. Verifies mathematical consistency (AUC <= 1 - EER^2) and exact agreement with summary JSONs;
  3. Optionally regenerates Fig. 8 (In-the-Wild ROC & DET curves) via `--plot-fig8`.

Usage:
  python verify_scores.py
  python verify_scores.py --plot-fig8 fig8_reproduced.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import compute_metrics

SCORE_DIR = Path(__file__).resolve().parent / "evaluation_scores"

FIG8_CURVES = [
    ("Row 1: Baseline (Last Layer)", "table1_row1_base/in_the_wild.npz", "#7F7F7F", "--", 1.5),
    ("Row 2: + LAWA",                "table1_row2_lawa/in_the_wild.npz", "#3B82D6", "-.", 1.6),
    ("Row 3: + LAWA + MS-SAN",       "table1_row3_lawa_mssan/in_the_wild.npz", "#F59E0B", ":", 1.8),
    ("XLS-R + SLS (Reproduced)",     "xlsr_sls_reprod/in_the_wild.npz", "#10B981", (0, (3, 1, 1, 1)), 1.6),
    ("Row 4: Full Model (SD-CL)",    "ours_sdcl_seed1234/in_the_wild.npz", "#D62728", "-", 2.3),
]


def verify_all() -> None:
    """Recompute and verify all .npz score arrays under evaluation_scores/."""
    npz_files = sorted(SCORE_DIR.glob("*/*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No evaluation score files (.npz) found under {SCORE_DIR}")

    print(f"{'Model / Split':<45s} {'Trials':>8s} {'EER(%)':>8s} {'minDCF':>9s} {'AUC':>8s} {'1-EER^2':>9s} {'Check':>6s}")
    print("-" * 98)
    for npz_path in npz_files:
        d = np.load(npz_path, allow_pickle=True)
        labels = d["label"].astype(np.int64)
        logits = d["logit"].astype(np.float64)
        res = compute_metrics(labels, logits)
        eer = res["eer"]
        dcf = res["min_dcf"]
        auc = res["auc"]
        bound = 1.0 - (eer / 100.0) ** 2
        assert auc <= bound + 1e-6, f"ROC bound violated for {npz_path}: AUC={auc:.4f} > {bound:.4f}"

        json_path = npz_path.with_suffix(".json")
        if json_path.exists():
            ref = json.loads(json_path.read_text(encoding="utf-8"))
            assert abs(eer - float(ref["eer"])) < 1e-2, f"EER mismatch for {npz_path}"
            assert abs(dcf - float(ref["min_dcf"])) < 1e-4, f"minDCF mismatch for {npz_path}"

        rel = f"{npz_path.parent.name}/{npz_path.stem}"
        print(f"{rel:<45s} {len(labels):>8d} {eer:>8.2f} {dcf:>9.4f} {auc:>8.4f} {bound:>9.4f} {'PASS':>6s}")

    print("\n=== Ours (SD-CL) 3-Seed Summary (Seeds 1234 / 42 / 2024) ===")
    for sp in ("2019LA_eval", "2021LA_eval", "2021DF_eval", "in_the_wild"):
        eers, dcfs = [], []
        for s in (1234, 42, 2024):
            jp = SCORE_DIR / f"ours_sdcl_seed{s}" / f"{sp}.json"
            m = json.loads(jp.read_text(encoding="utf-8"))
            eers.append(float(m["eer"]))
            dcfs.append(float(m["min_dcf"]))
        ea, da = np.array(eers), np.array(dcfs)
        print(f"  {sp:<14s}: EER = {ea.mean():.2f} ± {ea.std(ddof=1):.2f}% | minDCF = {da.mean():.4f} ± {da.std(ddof=1):.4f}")


def plot_fig8(out_path: Path) -> None:
    """Regenerate Fig. 8 (In-the-Wild ROC & DET curves) directly from published .npz scores."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, (ax_roc, ax_det) = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=300)
    det_ticks = [0.01, 0.02, 0.05, 0.10, 0.20, 0.40]
    det_locs = norm.ppf(det_ticks)

    for name, rel, color, ls, lw in FIG8_CURVES:
        d = np.load(SCORE_DIR / rel, allow_pickle=True)
        y = d["label"].astype(int)
        s = d["logit"].astype(np.float64)
        res = compute_metrics(y, s)
        auc = float(roc_auc_score(y, s))
        eer = float(res["eer"])
        fpr, tpr, _ = roc_curve(y, s)
        fnr = 1.0 - tpr
        step = max(1, len(fpr) // 1500)
        fpr_s, tpr_s, fnr_s = fpr[::step], tpr[::step], fnr[::step]

        ax_roc.plot(np.clip(fpr_s, 1e-4, 1.0), tpr_s, color=color, ls=ls, lw=lw, label=f"{name} (AUC={auc:.4f})")
        mask = (fpr_s >= 0.005) & (fpr_s <= 0.50) & (fnr_s >= 0.005) & (fnr_s <= 0.50)
        ax_det.plot(norm.ppf(fpr_s[mask]), norm.ppf(fnr_s[mask]), color=color, ls=ls, lw=lw, label=f"{name} (EER={eer:.2f}%)")

    ax_roc.set_xscale("log")
    ax_roc.set_xlim(1e-3, 1.0)
    ax_roc.set_ylim(0.55, 1.005)
    ax_roc.set_xlabel("False Positive Rate (log scale)\n(a) ROC Curve (In-the-Wild)")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(True, linestyle="--", alpha=0.45)
    ax_roc.legend(loc="lower right", fontsize=8.4)

    ax_det.plot(det_locs, det_locs, color="#BBBBBB", ls=":", lw=1.0)
    ax_det.set_xticks(det_locs)
    ax_det.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax_det.set_yticks(det_locs)
    ax_det.set_yticklabels(["1", "2", "5", "10", "20", "40"])
    ax_det.set_xlim(norm.ppf(0.008), norm.ppf(0.45))
    ax_det.set_ylim(norm.ppf(0.008), norm.ppf(0.45))
    ax_det.set_xlabel("False Alarm Rate (%)\n(b) DET Curve (In-the-Wild)")
    ax_det.set_ylabel("Miss Rate (%)")
    ax_det.grid(True, linestyle="--", alpha=0.45)
    ax_det.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved reproduced Fig. 8 -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify published evaluation scores and optionally plot Fig. 8.")
    parser.add_argument("--plot-fig8", type=Path, default=None, help="Optional output PNG path for reproduced Fig. 8")
    args = parser.parse_args()
    verify_all()
    if args.plot_fig8 is not None:
        plot_fig8(args.plot_fig8)


if __name__ == "__main__":
    main()
