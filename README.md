# SD-CL for Cross-Domain Deepfake Speech Detection

Official PyTorch implementation and public evaluation scores for:

> **Deepfake Speech Detection Based on Hierarchical Adaptive Aggregation Time-Frequency Modeling and Structured Subspace Disentangled Contrastive Learning**  
> Ruixing Zhang, Bin Li, and Degang Xu  
> *College of Information Science and Engineering, Henan University of Technology*

---

## 1. Overview

This repository provides an end-to-end framework for cross-domain audio deepfake detection that combines an end-to-end fine-tuned **XLS-R-300M** self-supervised frontend with a compact **8.71M-parameter** backend composed of three modules:

1. **LAWA (Layer-wise Adaptive Weighted Aggregation, `3.81M`)**: Extracts per-layer temporal statistics (`[mean; std]`) from all 24 XLS-R-300M Transformer hidden layers, applies LayerNorm standardization, computes normalized sigmoid convex layer weights (with zero-initialized bias $b_l$) combined with a pre-normalized top-layer residual anchor $H^{(24)}$, followed by Attentive Statistics Pooling (ASP) and a Squeeze-and-Excitation Channel Gating Network (SE-CGN) to produce $z_{\text{time}} \in \mathbb{R}^{512}$.
2. **MS-SAN (Multi-Scale Spectral Attention Network, `2.66M` + Gated Residual Fusion `0.53M`)**: Extracts three per-utterance CMVN-normalized spectral views (80-bin log-Mel, 257-bin linear STFT, 84-bin CQT) with mild training-only SpecAugment, encodes each view via 4 lightweight multi-scale residual blocks (GroupNorm(8), depthwise-separable convolutions in Blocks 2–4) and frequency-time dual attention to obtain $z_{\text{freq}} \in \mathbb{R}^{512}$, and fuses $z_{\text{time}}$ and $z_{\text{freq}}$ through gated residual fusion (with 25% training-only spectral modality dropout) into $z_{\text{fusion}} \in \mathbb{R}^{512}$.
3. **SD-CL (Structured Subspace Disentangled Contrastive Learning, `1.72M`)**: Projects $z_{\text{fusion}}$ into three 256-d latent subspaces (content $z_{\text{content}}$, speaker $z_{\text{speaker}}$, and spoof $z_{\text{spoof}}$), trained with:
   - Class-weighted two-class cross-entropy $\mathcal{L}_{\text{cls}}$ (`0.9 / 0.1`) + class-weighted excess supervised contrastive loss $\mathcal{L}_{\text{sup}}$;
   - Bonafide-only 20-way speaker cross-entropy $\mathcal{L}_{\text{spk}}$ (preventing noisy VC/TTS mimicry labels from corrupting speaker centroids);
   - Training-only phoneme-level KL knowledge distillation $\mathcal{L}_{\text{cnt}}$ (matching normalized 392-class empirical phoneme distributions from frozen `facebook/wav2vec2-lv-60-espeak-cv-ft`) to prevent content subspace collapse;
   - Auxiliary gradient isolation (`aux_grad_scale = 0.0`) + batch-size-unbiased Class-Conditional Debiased Linear CKA ($\mathcal{L}_{\text{indep}}$).
   - **At inference, only the $z_{\text{spoof}}$ encoder and binary linear classifier are executed (`0.001 GFLOPs`)**, requiring zero speaker or phoneme labels.

---

## 2. Repository Structure

```text
SDCL_XLSR300M/
├── config.py                 # Centralized dataset paths, model dimensions, and training/eval hyperparameters
├── train.py                  # End-to-end training script (4-epoch cosine schedule, differential LR, leakage-free L_cls selection)
├── evaluate.py               # Unified evaluation across all four benchmarks (outputs .npz scores + .json metrics)
├── verify_scores.py          # Standalone score verifier: recomputes Tables I-III/VI from evaluation_scores/ and reproduces Fig. 8
├── probe.py                  # Quantitative disentanglement probing (speaker linear probe, within-class wCKA, LAWA layer weights)
├── benchmark.py              # Per-module parameter count, GFLOPs, GPU latency, RTF, and peak VRAM profiler
├── engine.py                 # Inference scoring engine
├── metrics.py                # Official ASVspoof 5 Track-1 normalized minDCF, EER, and ROC AUC
├── evaluation_scores/        # Published per-trial score arrays (.npz), summary metrics, and probe/complexity JSONs
├── models/
│   ├── xlsr.py               # fairseq XLS-R-300M 24-layer extractor (with gradient checkpointing)
│   ├── lawa.py               # Module 1: Layer-wise Adaptive Weighted Aggregation (LAWA)
│   ├── ms_san.py             # Module 2: Lightweight Multi-Scale Spectral Attention Network (MS-SAN)
│   ├── sdcl.py               # Module 3: Structured Subspace Disentangled Contrastive Learning (SD-CL)
│   ├── sls_head.py           # Unified-protocol baseline: XLS-R + SLS classifier
│   └── detector.py           # Full end-to-end detector (PaperModel) and per-module parameter breakdown
├── data/
│   ├── dataset.py            # Unified loader for ASVspoof 2019 LA, 2021 LA, 2021 DF, and In-the-Wild
│   └── rawboost.py           # Online RawBoost waveform augmentation (algorithm 3 SSI)
└── tests/
    └── test_model.py         # Unit tests for modules, mathematical invariants, and metric bounds
```

---

## 3. Installation & Setup

### 3.1 Environment

```bash
conda create -n sdcl python=3.10 -y
conda activate sdcl
pip install -r requirements.txt
```

### 3.2 Pre-trained Weights & External Assets

1. **XLS-R-300M Checkpoint**: Download Meta's official `xlsr2_300m.pt` and place it at `pretrained/xlsr2_300m/xlsr2_300m.pt`.
2. **fairseq Source**: Place a pure-Python `fairseq` directory compatible with `xlsr2_300m.pt` under `third_party/fairseq/` (no C++ compilation required).
3. **Phoneme Teacher Cache (Training Only)**: Pre-extract utterance-level IPA phoneme events on ASVspoof 2019 LA train using frozen `facebook/wav2vec2-lv-60-espeak-cv-ft` and save to `pretrained/phoneme/2019LA_train.json` (not needed at inference).

### 3.3 Dataset Layout

Set the dataset root via the `SDCL_DATA_ROOT` environment variable or a `.data-root` file in the project root:

```text
<SDCL_DATA_ROOT>/
├── ASVspoof2019/LA/
│   ├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019_LA_train/flac/
│   ├── ASVspoof2019_LA_dev/flac/
│   └── ASVspoof2019_LA_eval/flac/
├── ASVspoof2021/
│   ├── LA/{keys/LA/CM/trial_metadata.txt, ASVspoof2021_LA_eval/flac/}
│   └── DF/{keys/DF/CM/trial_metadata.txt, ASVspoof2021_DF_eval/flac/}
└── release_in_the_wild/
    ├── meta.csv
    └── *.wav
```

---

## 4. Quick Start & Score Verification

### 4.1 Verify Published Scores & Unit Tests (No GPU / Datasets Required)

All raw per-trial score files (`.npz`) and summary reports (`.json`) corresponding to the paper's tables and figures are included in `evaluation_scores/`. You can independently verify every metric and regenerate **Fig. 8** immediately:

```bash
# Run unit tests for modules, gradient isolation, debiased CKA, and metric bounds
python -m unittest discover -s tests -v

# Recompute EER, official ASVspoof 5 Track-1 minDCF, and AUC (verifying AUC <= 1 - EER^2)
python verify_scores.py

# Reproduce Fig. 8 (In-the-Wild ROC & DET curves) directly from the published .npz score arrays
python verify_scores.py --plot-fig8 fig8_reproduced.png
```

### 4.2 End-to-End Training

```bash
# Train the full SD-CL framework (default paper recipe: 4-epoch cosine, RawBoost algo 3, bf16 + fp32 SD-CL)
python train.py --tag sdcl_full --seed 1234

# Repeat across three independent random seeds to compute mean ± std
python train.py --tag sdcl_full --seed 42
python train.py --tag sdcl_full --seed 2024

# Unified-protocol baseline comparison (XLS-R + SLS)
python train.py --tag xlsr_sls --head sls --seed 1234
```

### 4.3 Evaluation, Disentanglement Probing & Complexity Profiling

```bash
# Evaluate a trained checkpoint across all four official benchmarks
python evaluate.py outputs/sdcl_full_seed1234/epoch_3.pth

# Quantitative disentanglement probes on held-out ASVspoof 2019 LA dev
python probe.py outputs/sdcl_full_seed1234/epoch_3.pth --split 2019LA_dev

# Per-module parameter, GFLOPs, latency, RTF, and peak VRAM benchmark
python benchmark.py --out outputs/complexity_benchmark.json
```

---

## 5. Summary of Results

All models are trained exclusively on **ASVspoof 2019 LA train** with online **RawBoost algo 3**, selected strictly by minimum training classification loss (zero dev/test leakage), and evaluated on the official trial subsets (`2019 LA`: 71,237; `2021 LA`: 148,176; `2021 DF`: 533,928; `In-the-Wild`: 31,779) using official ASVspoof 5 Track-1 normalized `minDCF`:

| System | Params | 2019 LA (EER / minDCF) | 2021 LA (EER / minDCF) | 2021 DF (EER / minDCF) | In-the-Wild (EER / minDCF / AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XLS-R + SLS (reprod.) | 340.8M | 0.34% / 0.0096 | 3.66% / 0.1045 | **2.04% / 0.0504** | 7.90% / 0.2236 / 0.9688 |
| **Ours (Best Seed, 1234)** | **326.1M** | **0.26% / 0.0068** | **3.30% / 0.0912** | 2.76% / 0.0681 | **7.58% / 0.1939 / 0.9780** |
| **Ours (3-Seed Mean ± Std)** | **326.1M** | **0.53±0.25% / 0.0150** | **3.87±0.60% / 0.1009** | **2.95±0.27% / 0.0738** | **8.19±0.57% / 0.2161 / 0.9748** |

**Quantitative Disentanglement Verification (Held-Out ASVspoof 2019 LA dev, 3-Seed Mean ± Std):**
- Bonafide speaker linear probe (20 speakers, chance `5.0%`): `z_speaker = 94.05 ± 0.63%` vs. `z_spoof = 60.61 ± 7.50%` (`−33.44%` speaker stripping);
- Within-class debiased linear CKA: `wCKA(z_speaker, z_spoof) = 0.133 ± 0.016`, `wCKA(z_content, z_spoof) = 0.194 ± 0.028`;
- Content non-degeneracy probe (392 IPA classes): phoneme teacher KL `0.915 ± 0.001` (vs. uniform `3.236`, `−71.7%`), dominant phoneme Top-1 `24.28 ± 2.60%` (`93×` chance `0.26%`), Top-5 `75.95%`.

---

## 6. Citation & License

This codebase is released under the [MIT License](LICENSE). If you find this work useful, please cite:

```bibtex
@article{zhang2026sdcl,
  title   = {Deepfake Speech Detection Based on Hierarchical Adaptive Aggregation Time-Frequency Modeling and Structured Subspace Disentangled Contrastive Learning},
  author  = {Zhang, Ruixing and Li, Bin and Xu, Degang},
  journal = {IEEE Access},
  year    = {2026}
}
```
