# -*- coding: utf-8 -*-
"""Quantitative disentanglement probing script for SD-CL (Section IV-F, Table IV, and Fig. 6).

Extracts the three subspace embeddings (z_content, z_speaker, z_spoof) and 24-layer LAWA weights
on the held-out ASVspoof 2019 LA development set to compute:
  1. Bonafide speaker linear probe accuracy (20 unseen speakers, chance = 5.0%);
  2. Spoofing linear probe (AUC / EER) across subspaces;
  3. Global and within-class debiased linear CKA (wCKA) between all subspace pairs;
  4. Mean 24-layer LAWA attention weights for bonafide vs. spoof utterances.

Usage:
    python probe.py outputs/sdcl_full_seed1234/epoch_3.pth --split 2019LA_dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from data.dataset import PaperDataset
from evaluate import load_checkpoint
from metrics import compute_eer
from models.sdcl import linear_cka_unbiased


def _linear_probe_spoof(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Fit a stratified 70/30 logistic regression probe for spoofing separability."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(X_tr), y_tr)
    scores = clf.decision_function(sc.transform(X_te))
    return {
        "auc": round(float(roc_auc_score(y_te, scores)), 4),
        "eer": round(float(compute_eer(y_te, scores)), 3),
    }


def _linear_probe_speaker(X: np.ndarray, spk: np.ndarray, seed: int = 0) -> dict | None:
    """Evaluate linear speaker readability on bonafide utterances (geometry-preserving RMS + standardized)."""
    vals, counts = np.unique(spk, return_counts=True)
    keep = set(vals[counts >= 4].tolist())
    mask = np.array([s in keep for s in spk])
    if mask.sum() < 20 or len(keep) < 2:
        return None
    Xm, sm = X[mask], spk[mask]
    X_tr, X_te, s_tr, s_te = train_test_split(Xm, sm, test_size=0.3, random_state=seed, stratify=sm)

    # Geometry-preserving global RMS scaling retains relative variance across latent directions
    rms = float(np.sqrt(np.mean(X_tr ** 2))) + 1e-8
    clf_geo = LogisticRegression(max_iter=500, C=1.0).fit(X_tr / rms, s_tr)
    acc_geo = float(accuracy_score(s_te, clf_geo.predict(X_te / rms)))

    # Per-dimension standardized probe for supplementary sensitivity reference
    sc = StandardScaler().fit(X_tr)
    clf_std = LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(X_tr), s_tr)
    acc_std = float(accuracy_score(s_te, clf_std.predict(sc.transform(X_te))))

    return {
        "n_bona": int(mask.sum()),
        "n_speakers": int(len(keep)),
        "chance": round(1.0 / len(keep), 4),
        "acc_geo": round(acc_geo, 4),
        "acc_std": round(acc_std, 4),
    }


def _batch_cka(
    a: np.ndarray,
    b: np.ndarray,
    y_cls: np.ndarray | None = None,
    batch_size: int = 256,
    seed: int = 0,
) -> float:
    """Compute mini-batch averaged debiased linear CKA (within-class when y_cls is provided)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(a))
    vals = []
    for start in range(0, len(idx) - batch_size + 1, batch_size):
        sl = idx[start:start + batch_size]
        ta = torch.from_numpy(a[sl])
        tb = torch.from_numpy(b[sl])
        tl = torch.from_numpy(y_cls[sl]) if y_cls is not None else None
        vals.append(float(linear_cka_unbiased(ta, tb, labels=tl)))
    return round(float(np.mean(vals)) if vals else 0.0, 4)


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description="Quantitative three-subspace disentanglement probing for SD-CL.")
    p.add_argument("checkpoint", type=Path, help="Path to trained SD-CL checkpoint (.pth)")
    p.add_argument("--split", default="2019LA_dev", choices=["2019LA_dev", "2019LA_eval", "in_the_wild"])
    p.add_argument("--max-samples", type=int, default=4000, help="Total stratified samples (<=0 uses full split)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(a.checkpoint)
    if cfg.head != "sdcl":
        raise ValueError("probe.py is only applicable to SD-CL checkpoints")
    model.to(device).eval()

    ds = PaperDataset(cfg, a.split)
    if a.max_samples > 0 and len(ds) > a.max_samples:
        y_all = np.asarray(ds.labels)
        rng = np.random.default_rng(a.seed)
        i0, i1 = np.where(y_all == 0)[0], np.where(y_all == 1)[0]
        n0 = min(len(i0), a.max_samples // 2)
        n1 = min(len(i1), a.max_samples - n0)
        idx = sorted(rng.choice(i0, n0, replace=False).tolist() + rng.choice(i1, n1, replace=False).tolist())
        ds = Subset(ds, idx)

    loader = DataLoader(
        ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
        pin_memory=True, collate_fn=PaperDataset.collate,
    )

    zc_l, zs_l, zf_l, w_l, y_l, s_l = [], [], [], [], [], []
    use_bf16 = device.startswith("cuda")
    for batch in loader:
        x = batch["waveform"].to(device, non_blocking=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            fused, w = model.encode(x)
        with torch.autocast(device, enabled=False):
            out = model.sdcl(fused.float())
        zc_l.append(out["z_content"].cpu().numpy())
        zs_l.append(out["z_speaker"].cpu().numpy())
        zf_l.append(out["z_spoof"].cpu().numpy())
        w_l.append(w.float().cpu().numpy())
        y_l.append(batch["label"].numpy())
        s_l.append(batch["speaker"].numpy())

    subs = {
        "z_content": np.concatenate(zc_l, axis=0),
        "z_speaker": np.concatenate(zs_l, axis=0),
        "z_spoof": np.concatenate(zf_l, axis=0),
    }
    W = np.concatenate(w_l, axis=0)
    y = np.concatenate(y_l, axis=0)
    s = np.concatenate(s_l, axis=0)
    bona = y == 0

    names = ("z_content", "z_speaker", "z_spoof")
    report = {
        "checkpoint": str(a.checkpoint),
        "split": a.split,
        "n_total": int(len(y)),
        "n_bonafide": int(bona.sum()),
        "n_spoof": int((y == 1).sum()),
        "spoof_probe": {k: _linear_probe_spoof(v, y, a.seed) for k, v in subs.items()},
        "speaker_probe_bonafide": {k: _linear_probe_speaker(v[bona], s[bona], a.seed) for k, v in subs.items()},
        "debiased_cka": {
            f"{n1}__{n2}": _batch_cka(subs[n1], subs[n2], seed=a.seed)
            for i, n1 in enumerate(names) for n2 in names[i + 1:]
        },
        "debiased_cka_within_class": {
            f"{n1}__{n2}": _batch_cka(subs[n1], subs[n2], y_cls=y, seed=a.seed)
            for i, n1 in enumerate(names) for n2 in names[i + 1:]
        },
        "lawa_weights_bonafide": [round(float(v), 5) for v in W[bona].mean(axis=0)],
        "lawa_weights_spoof": [round(float(v), 5) for v in W[y == 1].mean(axis=0)],
    }

    out_path = a.out or (a.checkpoint.parent / f"probe_{a.checkpoint.stem}_{a.split}.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"[Probe] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
