# -*- coding: utf-8 -*-
"""Unified inference and scoring engine outputting traceable .npz score arrays and .json metric reports."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from metrics import compute_metrics


@torch.inference_mode()
def score(
    model,
    loader,
    cfg,
    device: str = "cuda",
    path: str | Path | None = None,
    progress: bool = True,
    amp: str = "bf16",
) -> dict:
    """Run inference over a DataLoader, compute EER / minDCF / AUC, and optionally save per-trial scores."""
    model.eval()
    keys, attacks, speakers, labels, logits = [], [], [], [], []
    t0 = time.time()
    total = len(loader) if hasattr(loader, "__len__") else None
    done = 0
    use_bf16 = (amp == "bf16") and device.startswith("cuda")

    for i, batch in enumerate(loader, 1):
        x = batch["waveform"].to(device, non_blocking=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            logit = model.logits(x)
        logits.append(logit.float().cpu())
        labels.append(batch["label"])
        speakers.append(batch["speaker"])
        keys.extend(batch["file_id"])
        attacks.extend(batch["attack"])
        done += len(batch["label"])
        if progress and (i == 1 or i % 100 == 0 or i == total):
            print(f"  [Eval] {i}/{total} batches ({done:,} trials) elapsed {time.time() - t0:.0f}s", flush=True)

    y = torch.cat(labels).numpy()
    s = torch.cat(speakers).numpy()
    z = torch.cat(logits).numpy()
    if not np.isfinite(z).all():
        raise ValueError("Non-finite values (NaN/Inf) encountered in inference logits")

    res = compute_metrics(y, z, cfg.p_spoof, cfg.c_miss, cfg.c_fa)
    res["score_gap"] = float(z[y == 1].mean() - z[y == 0].mean()) if (y == 1).any() else float("nan")

    if path is not None:
        np.savez(
            path,
            key=np.array(keys),
            attack=np.array(attacks),
            label=y,
            speaker=s,
            logit=z,
        )
        with open(str(path).replace(".npz", ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res
