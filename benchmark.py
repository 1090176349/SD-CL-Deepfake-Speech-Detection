# -*- coding: utf-8 -*-
"""Per-module complexity and inference efficiency profiler (Section IV-J and Table VII).

Measures and compares the proposed SD-CL model against XLS-R+SLS on identical GPU hardware
for 4.0375 s (64,600-sample) inputs:
  - Per-module parameter counts (M)
  - Per-module GFLOPs (via PyTorch FlopCounterMode)
  - Single-utterance (b=1) and batched (b=16) GPU latency (ms), RTF, and peak VRAM (GiB)

Usage:
    python benchmark.py --out outputs/complexity_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from config import Config
from models.detector import PaperModel, parameter_report


def measure_system(head: str, device: str = "cuda", n_warmup: int = 10, n_runs: int = 40) -> dict:
    """Profile parameters, GFLOPs, latency, RTF, and peak VRAM for a given backend head."""
    cfg = Config()
    cfg.head = head
    model = PaperModel(cfg).to(device).eval()
    params = parameter_report(model)

    # 1. Per-module GFLOPs (b=1, 64,600 samples)
    x1 = torch.randn(1, cfg.max_audio_length, device=device)
    with torch.inference_mode():
        with FlopCounterMode(display=False) as fc:
            _ = model.logits(x1)
        total_gflops = fc.get_total_flops() / 1e9

    module_gflops: dict[str, float] = {}
    with torch.inference_mode():
        with FlopCounterMode(display=False) as fc:
            layers = model.xlsr(x1)
        module_gflops["frontend"] = round(fc.get_total_flops() / 1e9, 4)

        if head == "sls":
            with FlopCounterMode(display=False) as fc:
                _ = model.sls(layers)
            module_gflops["sls_head"] = round(fc.get_total_flops() / 1e9, 4)
        else:
            with FlopCounterMode(display=False) as fc:
                z_time, _ = model.lawa(layers)
            module_gflops["lawa"] = round(fc.get_total_flops() / 1e9, 4)

            with FlopCounterMode(display=False) as fc:
                z_freq = model.ms_san(x1)
            module_gflops["ms_san"] = round(fc.get_total_flops() / 1e9, 4)

            with FlopCounterMode(display=False) as fc:
                gate = model.freq_gate(torch.cat([z_time, z_freq], dim=-1))
                fused = model.fuse_norm(z_time + model.freq_scale * (gate * z_freq))
            module_gflops["fusion_gate"] = round(fc.get_total_flops() / 1e9, 4)

            with FlopCounterMode(display=False) as fc:
                _ = model.sdcl.classify(fused.float())
            module_gflops["sdcl_infer"] = round(fc.get_total_flops() / 1e9, 4)

    # 2. Latency, RTF, and peak VRAM at b=1 and b=16
    audio_sec = cfg.max_audio_length / float(cfg.sample_rate)
    timing = {}
    for bs in (1, 16):
        xb = torch.randn(bs, cfg.max_audio_length, device=device)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            for _ in range(n_warmup):
                _ = model.logits(xb)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model.logits(xb)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) / n_runs * 1000.0
        per_utt_ms = dt_ms / bs
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.startswith("cuda") else 0.0
        timing[f"lat_b{bs}_ms_per_utt"] = round(per_utt_ms, 2)
        timing[f"rtf_b{bs}"] = round(per_utt_ms / (audio_sec * 1000.0), 5)
        timing[f"peak_vram_b{bs}_gib"] = round(peak_gib, 3)

    return {
        "head": head,
        "params": params,
        "total_gflops": round(total_gflops, 3),
        "module_gflops": module_gflops,
        **timing,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Per-module parameter, GFLOPs, latency, and VRAM benchmark.")
    p.add_argument("--out", type=Path, default=Path("outputs/complexity_benchmark.json"))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {
        "ours_sdcl": measure_system("sdcl", device),
        "xlsr_sls": measure_system("sls", device),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
