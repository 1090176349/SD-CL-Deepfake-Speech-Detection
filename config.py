# -*- coding: utf-8 -*-
"""Global configuration for dataset paths, architecture dimensions, loss weights, and training protocol.

Architecture corresponds to Section III of the paper:
  - SSL Frontend: end-to-end fine-tuned XLS-R-300M (24 Transformer layers, 1024-d hidden states)
  - Module 1 (LAWA): Layer-wise Adaptive Weighted Aggregation (normalized sigmoid weights + top-layer residual anchor + ASP + SE-CGN)
  - Module 2 (MS-SAN): Lightweight Multi-Scale Spectral Attention Network (log-Mel / Linear / CQT + depthwise-separable RCBs + dual attention + gated residual fusion)
  - Module 3 (SD-CL): Structured Subspace Disentangled Contrastive Learning (content / speaker / spoof subspaces + class-conditional debiased linear CKA)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LOCAL_ROOT = HERE / ".data-root"

# Dataset root directory: reads SDCL_DATA_ROOT env var first, then local .data-root file
DATA_ROOT = Path(
    os.getenv("SDCL_DATA_ROOT")
    or (_LOCAL_ROOT.read_text(encoding="utf-8").strip() if _LOCAL_ROOT.is_file() else "datasets")
).expanduser()


def _split(protocol: str, audio: str, fmt: str, subset: str | None = None) -> dict:
    """Build protocol/audio descriptor for a single dataset split."""
    return {
        "protocol_file": str(DATA_ROOT / protocol),
        "audio_dir": str(DATA_ROOT / audio),
        "format": fmt,
        "subset": subset,
    }


def _datasets() -> dict:
    """Define the four official benchmark splits used in Section IV-A."""
    return {
        "2019LA_train": _split(
            "ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
            "ASVspoof2019/LA/ASVspoof2019_LA_train/flac",
            "2019",
        ),
        "2019LA_dev": _split(
            "ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
            "ASVspoof2019/LA/ASVspoof2019_LA_dev/flac",
            "2019",
        ),
        "2019LA_eval": _split(
            "ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
            "ASVspoof2019/LA/ASVspoof2019_LA_eval/flac",
            "2019",
        ),
        "2021LA_eval": _split(
            "ASVspoof2021/LA/keys/LA/CM/trial_metadata.txt",
            "ASVspoof2021/LA/ASVspoof2021_LA_eval/flac",
            "2021",
            subset="eval",  # Official evaluation subset: 148,176 trials
        ),
        "2021DF_eval": _split(
            "ASVspoof2021/DF/keys/DF/CM/trial_metadata.txt",
            "ASVspoof2021/DF/ASVspoof2021_DF_eval/flac",
            "2021",
            subset="eval",  # Official evaluation subset: 533,928 trials
        ),
        "in_the_wild": _split(
            "release_in_the_wild/meta.csv",
            "release_in_the_wild",
            "itw",          # Zero-shot out-of-domain benchmark: 31,779 clips
        ),
    }


@dataclass
class Config:
    """Default hyperparameters for the proposed SD-CL framework."""

    datasets: dict = field(default_factory=_datasets)

    # ---------------- Audio Preprocessing ----------------
    sample_rate: int = 16000
    max_audio_length: int = 64600       # 4.0375 s: truncate longer clips, repeat-pad shorter clips

    # ---------------- Self-Supervised Frontend (XLS-R-300M) ----------------
    xlsr_ckpt: str = str(HERE / "pretrained" / "xlsr2_300m" / "xlsr2_300m.pt")
    num_layers: int = 24                # Number of Transformer hidden layers
    hidden_dim: int = 1024              # Hidden state dimension per layer
    head: str = "sdcl"                  # "sdcl" (proposed framework) | "sls" (XLS-R+SLS baseline)

    # ---------------- Module 1: LAWA ----------------
    time_dim: int = 512                 # Temporal embedding dimension
    lawa_cgn_hidden: int = 512          # SE-CGN bottleneck dimension (2d -> 512 -> 2d)
    lawa_saw_hidden: int = 256          # Shared SAW hidden dimension (2d -> 256 -> 1)
    lawa_asp_hidden: int = 128          # Attentive Statistics Pooling hidden dimension (d -> 128 -> 1)
    lawa_gate: str = "sigmoid_res"      # "sigmoid_res" (default) | "last" (base ablation) | "weighted_sum" (static sum control)
    lawa_res_scale: float = 1.0         # Top-layer residual anchor scale
    use_cgn: bool = True                # Enable SE-CGN channel gating

    # ---------------- Module 2: MS-SAN & Gated Residual Fusion ----------------
    use_ms_san: bool = True             # Enable multi-scale spectral branch
    use_dual_attn: bool = True          # Enable frequency-time dual attention
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 80                    # Log-Mel frequency bins
    linear_bins: int = 257              # Linear STFT frequency bins (n_fft // 2 + 1)
    cqt_bins: int = 84                  # CQT bins (7 octaves x 12)
    cqt_fmin: float = 32.7              # CQT minimum frequency (C1)
    cqt_bins_per_octave: int = 12
    spec_eps: float = 1e-6              # Log compression epsilon
    attn_reduction: int = 16            # Dual-attention bottleneck reduction ratio
    freq_dim: int = 512                 # Spectral embedding dimension
    ms_san_dropout: float = 0.1         # Spatial Dropout2d probability in RCBs
    ms_san_specaug: bool = True         # Mild training-only SpecAugment on CMVN spectrograms
    freq_dropout: float = 0.25          # Training-only spectral modality dropout probability
    freq_scale_init: float = 0.2        # Initial residual fusion scalar gamma_0

    # ---------------- Module 3: SD-CL ----------------
    subspace_dim: int = 256             # Subspace dimension (content / speaker / spoof)
    proj_dim: int = 256                 # Contrastive projection dimension
    temperature: float = 0.1            # Supervised contrastive temperature tau
    num_speakers: int = 20              # Number of training speakers in ASVspoof 2019 LA train
    sdcl_dropout: float = 0.1
    phone_cache: str = ""               # Phoneme teacher cache path (default: pretrained/phoneme/2019LA_train.json)
    lambda_sup: float = 0.1             # Weight for class-balanced excess SupCon loss
    lambda_spk_ce: float = 0.1          # Weight for bonafide-only speaker CE loss
    lambda_content: float = 0.1         # Weight for phoneme-teacher KL distillation loss
    lambda_indep: float = 0.1           # Weight for class-conditional debiased linear CKA loss
    aux_grad_scale: float = 0.0         # Auxiliary gradient isolation factor (0.0 = full isolation)

    # ---------------- Data Augmentation ----------------
    rawboost: str | None = "rb3"        # "rb3" (RawBoost algo 3, SSI) | None (no-augmentation ablation)

    # ---------------- Optimization & Schedule ----------------
    batch_size: int = 16
    epochs: int = 4                     # Fixed 4-epoch cosine schedule (6,348 gradient updates)
    patience: int = 4                   # Early-stopping patience (selects minimum training L_cls)
    lr: float = 1e-6                    # XLS-R-300M frontend learning rate
    head_lr: float = 2e-5               # Backend modules differential learning rate
    weight_decay: float = 1e-4
    warmup_steps: int = 200             # Linear warmup steps for frontend
    grad_clip: float = 5.0              # Max gradient norm clipping

    # ---------------- Official Cost Model (ASVspoof 5 Track-1 minDCF) ----------------
    # DCF_def = min(C_miss * (1 - pi_spoof), C_fa * pi_spoof) = 0.5
    # Normalized minDCF = min_tau (1.9 * P_miss(tau) + 1.0 * P_fa(tau)) in [0, 1]
    p_spoof: float = 0.05
    c_miss: float = 1.0
    c_fa: float = 10.0
