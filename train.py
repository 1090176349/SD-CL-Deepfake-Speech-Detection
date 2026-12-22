# -*- coding: utf-8 -*-
"""End-to-end training script (Section IV-B training protocol).

Default training protocol:
  - Training set: ASVspoof 2019 LA train only (25,380 utterances, no target-domain adaptation);
  - Augmentation: online RawBoost algo 3 (SSI) + mild training-only MS-SAN SpecAugment + 25% spectral modality dropout;
  - Differential optimization: Adam (wd=1e-4), XLS-R-300M frontend lr=1e-6 (200-step linear warmup), backend head_lr=2e-5;
  - Mixed precision: bfloat16 for XLS-R-300M and time-frequency encoders, FP32 for SD-CL head and losses;
  - Schedule & selection: fixed 4-epoch cosine schedule (6,348 updates), checkpoint selected strictly by
    minimum training classification loss L_cls (zero dev/test leakage; 2019 LA dev reserved for probing);
  - Disk management: retains best and latest FP32 state_dict checkpoints and prunes redundant intermediates.

Usage:
    # Full SD-CL framework (default paper recipe)
    python train.py --tag sdcl_full --seed 1234

    # Three-seed replication
    python train.py --tag sdcl_full --seed 42
    python train.py --tag sdcl_full --seed 2024

    # Unified-protocol XLS-R + SLS baseline
    python train.py --tag xlsr_sls --head sls --seed 1234

    # Fast smoke test (3 training steps + 32 dev samples)
    python train.py --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config import Config
from data.dataset import PaperDataset
from engine import score
from models.detector import PaperModel, parameter_report


def seed_all(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _update_lrs(
    opt: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    warmup_steps: int,
    cosine: bool,
) -> None:
    """Apply frontend linear warmup and cosine annealing decay (floor = 0.1x base LR)."""
    for grp in opt.param_groups:
        base = grp["base_lr"]
        if grp.get("name") == "backbone" and warmup_steps > 0 and step <= warmup_steps:
            scale = step / float(warmup_steps)
        elif cosine and total_steps > warmup_steps:
            prog = min(max(step - warmup_steps, 0) / float(max(total_steps - warmup_steps, 1)), 1.0)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            scale = 1.0
        grp["lr"] = base * scale


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train SD-CL + XLS-R-300M deepfake speech detector.")
    p.add_argument("--tag", type=str, default="sdcl_full", help="Experiment output directory prefix")
    p.add_argument("--seed", type=int, default=1234, help="Random seed (paper reports 1234, 42, 2024)")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="Output root directory")
    p.add_argument("--workers", type=int, default=3, help="Number of DataLoader worker processes")
    p.add_argument("--smoke", action="store_true", help="Run 3-step smoke test + 32-sample inference")

    # Architecture and ablation flags
    p.add_argument("--head", choices=["sdcl", "sls"], default="sdcl",
                   help="Backend head: sdcl (proposed) or sls (XLS-R+SLS baseline)")
    p.add_argument("--lawa-gate", choices=["sigmoid_res", "last", "weighted_sum"], default=None,
                   help="LAWA aggregation mode: sigmoid_res (default), last, or weighted_sum")
    p.add_argument("--lawa-res-scale", type=float, default=None, help="LAWA top-layer residual anchor scale")
    p.add_argument("--no-cgn", action="store_true", help="Ablation: disable SE-CGN channel gating in LAWA")
    p.add_argument("--no-ms-san", action="store_true", help="Ablation: disable MS-SAN spectral branch")
    p.add_argument("--no-dual-attn", action="store_true", help="Ablation: disable frequency-time dual attention")
    p.add_argument("--no-specaug", action="store_true", help="Ablation: disable training-only SpecAugment")
    p.add_argument("--freq-dropout", type=float, default=None, help="Spectral modality dropout probability")

    # SD-CL loss weights and waveform augmentation
    p.add_argument("--no-aux", action="store_true", help="Ablation: keep L_cls only (disable auxiliary SD-CL losses)")
    p.add_argument("--lambda-sup", type=float, default=None, help="Weight for excess SupCon loss")
    p.add_argument("--lambda-spk-ce", type=float, default=None, help="Weight for bonafide speaker CE loss")
    p.add_argument("--lambda-content", type=float, default=None, help="Weight for phoneme KL distillation loss")
    p.add_argument("--lambda-indep", type=float, default=None, help="Weight for class-conditional debiased CKA loss")
    p.add_argument("--aux-grad-scale", type=float, default=None, help="Auxiliary branch gradient scale (default 0.0)")
    p.add_argument("--rawboost", choices=["rb3", "rb12", "none"], default="rb3",
                   help="Online waveform augmentation: rb3 (algo 3, default), rb12 (algo 5), or none")

    # Optimization and memory settings
    p.add_argument("--batch-size", type=int, default=None, help="Mini-batch size (default 16)")
    p.add_argument("--epochs", type=int, default=None, help="Training epochs (default 4)")
    p.add_argument("--patience", type=int, default=None, help="Early stopping patience (default 4)")
    p.add_argument("--lr", type=float, default=None, help="XLS-R-300M frontend learning rate (default 1e-6)")
    p.add_argument("--head-lr", type=float, default=None, help="Backend differential learning rate (default 2e-5)")
    p.add_argument("--warmup-steps", type=int, default=None, help="Frontend warmup steps (default 200)")
    p.add_argument("--no-cosine", action="store_true", help="Disable cosine learning rate decay")
    p.add_argument("--grad-clip", type=float, default=None, help="Max gradient norm (default 5.0)")
    p.add_argument("--amp", choices=["bf16", "fp32"], default="bf16", help="Frontend mixed-precision mode")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable XLS-R gradient checkpointing")
    p.add_argument("--log-every", type=int, default=250, help="Log interval in steps")
    p.add_argument("--keep-all-epochs", action="store_true", help="Keep all epoch checkpoints instead of pruning")
    return p


def main() -> None:
    a = build_parser().parse_args()
    cfg = Config()

    # Apply CLI overrides to Config
    cfg.head = a.head
    cfg.use_ms_san = not a.no_ms_san
    cfg.use_cgn = not a.no_cgn
    cfg.use_dual_attn = not a.no_dual_attn
    cfg.ms_san_specaug = not a.no_specaug
    if a.freq_dropout is not None:
        cfg.freq_dropout = a.freq_dropout
    if a.lawa_gate is not None:
        cfg.lawa_gate = a.lawa_gate
    if a.lawa_res_scale is not None:
        cfg.lawa_res_scale = a.lawa_res_scale
    if a.batch_size is not None:
        cfg.batch_size = a.batch_size
    if a.epochs is not None:
        cfg.epochs = a.epochs
    if a.patience is not None:
        cfg.patience = a.patience
    cfg.rawboost = None if a.rawboost == "none" else a.rawboost

    if a.lambda_sup is not None:
        cfg.lambda_sup = a.lambda_sup
    if a.lambda_spk_ce is not None:
        cfg.lambda_spk_ce = a.lambda_spk_ce
    if a.lambda_content is not None:
        cfg.lambda_content = a.lambda_content
    if a.lambda_indep is not None:
        cfg.lambda_indep = a.lambda_indep
    if a.aux_grad_scale is not None:
        cfg.aux_grad_scale = a.aux_grad_scale
    if cfg.head == "sls" or a.no_aux:
        cfg.lambda_sup = cfg.lambda_spk_ce = cfg.lambda_content = cfg.lambda_indep = 0.0

    if a.lr is not None:
        cfg.lr = a.lr
    if a.head_lr is not None:
        cfg.head_lr = a.head_lr
    elif cfg.head == "sls":
        cfg.head_lr = cfg.lr

    if a.warmup_steps is not None:
        cfg.warmup_steps = a.warmup_steps
    elif cfg.head == "sls":
        cfg.warmup_steps = 0

    if a.grad_clip is not None:
        cfg.grad_clip = a.grad_clip
    elif cfg.head == "sls":
        cfg.grad_clip = 0.0

    use_cosine = not a.no_cosine
    monitor = "cls" if cfg.head == "sdcl" else "total"

    seed_all(a.seed)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = PaperDataset(cfg, "2019LA_train", train=True)
    gen = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
        num_workers=a.workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=PaperDataset.collate,
    )

    model = PaperModel(cfg).to(device)
    if not a.no_grad_ckpt:
        model.xlsr.enable_grad_checkpointing(True)

    rep = parameter_report(model)
    print(
        f"[Train] device={device} | head={cfg.head} | lawa={cfg.lawa_gate} | "
        f"ms_san={cfg.use_ms_san} | rawboost={cfg.rawboost} | batch={cfg.batch_size} | "
        f"epochs={cfg.epochs} | lr=({cfg.lr:.1e}, {cfg.head_lr:.1e}) | "
        f"trainable={rep['total']['trainable']:,} / {rep['total']['total']:,}",
        flush=True,
    )

    # Differential parameter groups for XLS-R frontend vs. backend modules
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("xlsr.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("xlsr.")]
    param_groups = [
        {"params": backbone_params, "lr": cfg.lr, "base_lr": cfg.lr, "name": "backbone"},
        {"params": head_params, "lr": cfg.head_lr, "base_lr": cfg.head_lr, "name": "head"},
    ]
    opt = torch.optim.Adam(param_groups, weight_decay=cfg.weight_decay)

    total_steps = cfg.epochs * len(train_loader)
    out = a.out / f"{a.tag}_seed{a.seed}"
    if not a.smoke:
        out.mkdir(parents=True, exist_ok=True)
        meta = dict(
            seed=a.seed,
            head=cfg.head,
            use_ms_san=cfg.use_ms_san,
            use_cgn=cfg.use_cgn,
            use_dual_attn=cfg.use_dual_attn,
            ms_san_specaug=cfg.ms_san_specaug,
            freq_dropout=cfg.freq_dropout,
            lawa_gate=cfg.lawa_gate,
            lawa_res_scale=cfg.lawa_res_scale,
            rawboost=cfg.rawboost,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            backbone_lr=cfg.lr,
            head_lr=cfg.head_lr,
            warmup_steps=cfg.warmup_steps,
            cosine=use_cosine,
            grad_clip=cfg.grad_clip,
            monitor=monitor,
            lambda_sup=cfg.lambda_sup,
            lambda_spk_ce=cfg.lambda_spk_ce,
            lambda_content=cfg.lambda_content,
            lambda_indep=cfg.lambda_indep,
            aux_grad_scale=cfg.aux_grad_scale,
        )
        (out / "args.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    use_bf16 = (a.amp == "bf16") and device == "cuda"
    best, best_epoch, stale, epochs_done, global_step = float("inf"), None, 0, 0, 0

    for epoch in range(cfg.epochs):
        model.train()
        gen.manual_seed(a.seed * 1000 + epoch)
        t0, sums, win_sums, win_n, n = time.time(), {}, {}, 0, 0
        steps_per_epoch = len(train_loader)

        for step, batch in enumerate(train_loader):
            global_step += 1
            _update_lrs(opt, global_step, total_steps, cfg.warmup_steps, use_cosine)
            x = batch["waveform"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            s = batch["speaker"].to(device, non_blocking=True)
            phone_b = batch["phone"].to(device, non_blocking=True) if "phone" in batch else None

            opt.zero_grad(set_to_none=True)
            if cfg.head == "sls":
                with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                    losses = model.loss(model(x), y, s, phone_b)
            else:
                # Frontend & time-frequency encoders in bf16; SD-CL head & losses in FP32
                with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                    fused, _ = model.encode(x)
                with torch.autocast(device, enabled=False):
                    losses = model.loss(model.sdcl(fused.float()), y, s, phone_b)

            losses["total"].backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    [p for grp in opt.param_groups for p in grp["params"]], cfg.grad_clip
                )
            opt.step()

            n += 1
            win_n += 1
            for k, v in losses.items():
                val = float(v.detach())
                sums[k] = sums.get(k, 0.0) + val
                win_sums[k] = win_sums.get(k, 0.0) + val

            if (not a.smoke) and a.log_every > 0 and (step + 1) % a.log_every == 0:
                el = time.time() - t0
                eta = el / (step + 1) * (steps_per_epoch - step - 1)
                wavg = {k: round(v / win_n, 4) for k, v in win_sums.items()}
                lrs_now = {grp["name"]: f"{grp['lr']:.2e}" for grp in opt.param_groups}
                print(
                    f"  [Epoch {epoch} | {step + 1}/{steps_per_epoch}] {wavg} lrs={lrs_now} "
                    f"elapsed={el:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
                win_sums, win_n = {}, 0

            if a.smoke and step == 2:
                print("[Smoke] Step-3 losses:", {k: round(float(v), 4) for k, v in losses.items()}, flush=True)
                break

        if a.smoke:
            dev_ds = PaperDataset(cfg, "2019LA_dev")
            idx = [i for i, v in enumerate(dev_ds.labels) if v == 0][:16] + [
                i for i, v in enumerate(dev_ds.labels) if v == 1
            ][:16]
            loader = DataLoader(Subset(dev_ds, idx), batch_size=16, shuffle=False, collate_fn=PaperDataset.collate)
            print("[Smoke] Eval passed:", score(model, loader, cfg, device, progress=False, amp=a.amp), flush=True)
            return

        tr = {k: v / n for k, v in sums.items()}
        metric = float(tr[monitor])
        improved = metric < best
        stale = 0 if improved else stale + 1
        if improved:
            best, best_epoch = metric, epoch

        row = dict(
            epoch=epoch,
            **{f"lr_{grp['name']}": grp["lr"] for grp in opt.param_groups},
            **tr,
            monitor=monitor,
            metric=metric,
            best=best,
            stale=stale,
            seconds=round(time.time() - t0, 1),
        )
        print(json.dumps(row), flush=True)
        with open(out / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        # Save FP32 state_dict and keep only best + latest epochs by default
        torch.save(model.state_dict(), out / f"epoch_{epoch}.pth")
        if not a.keep_all_epochs:
            keep = {f"epoch_{best_epoch}.pth", f"epoch_{epoch}.pth"}
            for old in out.glob("epoch_*.pth"):
                if old.name not in keep:
                    old.unlink(missing_ok=True)
        epochs_done = epoch + 1

        if stale >= cfg.patience:
            print(f"[EarlyStop] Epoch {epoch} finished; best train {monitor}={best:.6f} (epoch_{best_epoch}.pth)", flush=True)
            break

    sel = dict(
        select=f"train_{monitor}",
        patience=cfg.patience,
        best_metric=best,
        best_epoch=best_epoch,
        best_file=f"epoch_{best_epoch}.pth",
        epochs_trained=epochs_done,
    )
    (out / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print("[Done] Checkpoint selection:", json.dumps(sel), flush=True)


if __name__ == "__main__":
    main()
