# -*- coding: utf-8 -*-
"""Unified evaluation script across all four benchmarks (Sections IV-A, IV-C, and IV-D).

Restores model architecture from the sibling `args.json` file, loads weights with `strict=True`,
and saves per-trial raw scores to `<out>/<split>.npz` alongside summary metrics in `<out>/<split>.json`.

Usage:
    python evaluate.py outputs/sdcl_full_seed1234/epoch_3.pth
    python evaluate.py outputs/sdcl_full_seed1234/epoch_3.pth --splits 2021LA_eval in_the_wild
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import Config
from data.dataset import EXPECTED, PaperDataset
from engine import score
from models.detector import PaperModel


def load_checkpoint(path: Path, head: str | None = None) -> tuple[PaperModel, Config]:
    """Reconstruct Config from args.json and load checkpoint weights with strict=True."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]

    cfg = Config()
    args_file = path.parent / "args.json"
    if args_file.exists():
        meta = json.loads(args_file.read_text(encoding="utf-8"))
        cfg.head = meta.get("head", cfg.head)
        if "use_ms_san" in meta:
            cfg.use_ms_san = bool(meta["use_ms_san"])
        if "use_cgn" in meta:
            cfg.use_cgn = bool(meta["use_cgn"])
        if "use_dual_attn" in meta:
            cfg.use_dual_attn = bool(meta["use_dual_attn"])
        if "lawa_gate" in meta and meta["lawa_gate"]:
            cfg.lawa_gate = meta["lawa_gate"]
        if "lawa_res_scale" in meta and meta["lawa_res_scale"] is not None:
            cfg.lawa_res_scale = float(meta["lawa_res_scale"])
    if head:
        cfg.head = head

    model = PaperModel(cfg)
    model.load_state_dict(sd, strict=True)
    return model, cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained deepfake speech detector on four benchmarks.")
    p.add_argument("checkpoint", type=Path, help="Path to trained checkpoint (.pth)")
    p.add_argument(
        "--splits",
        nargs="+",
        default=["2019LA_eval", "2021LA_eval", "2021DF_eval", "in_the_wild"],
        help="Benchmark splits to evaluate",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=None, help="Output directory for score files (default: <ckpt_dir>/scores)")
    p.add_argument("--head", choices=["sdcl", "sls"], default=None, help="Optional backend head override")
    p.add_argument("--amp", choices=["bf16", "fp32"], default="bf16", help="Frontend precision (classifier head stays FP32)")
    a = p.parse_args()

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(a.checkpoint, a.head)
    model.to(device).eval()

    out = a.out or (a.checkpoint.parent / "scores")
    out.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        ds = PaperDataset(cfg, split)
        if len(ds) != EXPECTED[split]:
            print(f"[Warning] {split} has {len(ds)} trials (expected {EXPECTED[split]})", flush=True)
        loader = DataLoader(
            ds, batch_size=16, num_workers=a.workers, pin_memory=True, collate_fn=PaperDataset.collate
        )
        res = score(model, loader, cfg, device, out / f"{split}.npz", amp=a.amp)
        print(f"[{split}] EER={res['eer']:.2f}% | minDCF={res['min_dcf']:.4f} | AUC={res['auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
