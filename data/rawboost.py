# -*- coding: utf-8 -*-
"""Online RawBoost waveform augmentation wrapper (Tak et al., ICASSP 2022).

Defaults to RawBoost algorithm 3 (SSI: stationary signal-independent additive colored noise),
applied online during training to improve cross-codec and cross-domain robustness (Section IV-B, Table III).
"""

from __future__ import annotations

import argparse
import copy

import numpy as np
import torch
from scipy import signal


def randRange(x1, x2, integer):
    y = np.random.uniform(low=x1, high=x2, size=(1,))
    if integer:
        y = int(y)
    return y


def normWav(x, always):
    if always:
        x = x / np.amax(abs(x))
    elif np.amax(abs(x)) > 1:
        x = x / np.amax(abs(x))
    return x


def genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs):
    """Generate multi-band notch FIR filter coefficients."""
    b = 1
    for _ in range(0, nBands):
        fc = randRange(minF, maxF, 0)
        bw = randRange(minBW, maxBW, 0)
        c = randRange(minCoeff, maxCoeff, 1)
        if c / 2 == int(c / 2):
            c = c + 1
        f1 = max(fc - bw / 2, 1 / 1000)
        f2 = min(fc + bw / 2, fs / 2 - 1 / 1000)
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs), b)

    G = randRange(minG, maxG, 0)
    _, h = signal.freqz(b, 1, fs=fs)
    b = pow(10, G / 20) * b / np.amax(abs(h))
    return b


def filterFIR(x, b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    return y[int(N / 2):int(y.shape[0] - N / 2)]


def LnL_convolutive_noise(
    x, N_f, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff,
    minG, maxG, minBiasLinNonLin, maxBiasLinNonLin, fs,
):
    """Linear and non-linear convolutive noise (LnL)."""
    y = [0] * x.shape[0]
    for i in range(0, N_f):
        if i == 1:
            minG = minG - minBiasLinNonLin
            maxG = maxG - maxBiasLinNonLin
        b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
        y = y + filterFIR(np.power(x, (i + 1)), b)
    y = y - np.mean(y)
    return normWav(y, 0)


def ISD_additive_noise(x, P, g_sd):
    """Impulsive signal-dependent additive noise (ISD)."""
    beta = randRange(0, P, 0)
    y = copy.deepcopy(x)
    x_len = x.shape[0]
    n = int(x_len * (beta / 100))
    p = np.random.permutation(x_len)[:n]
    f_r = np.multiply(((2 * np.random.rand(p.shape[0])) - 1), ((2 * np.random.rand(p.shape[0])) - 1))
    y[p] = x[p] + g_sd * x[p] * f_r
    return normWav(y, 0)


def SSI_additive_noise(
    x, SNRmin, SNRmax, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs,
):
    """Stationary signal-independent additive colored noise (SSI, RawBoost algo 3)."""
    noise = np.random.normal(0, 1, x.shape[0])
    b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
    noise = filterFIR(noise, b)
    noise = normWav(noise, 1)
    SNR = randRange(SNRmin, SNRmax, 0)
    noise = noise / np.linalg.norm(noise, 2) * np.linalg.norm(x, 2) / (10.0 ** (0.05 * SNR))
    return x + noise


def process_Rawboost_feature(feature, sr, args, algo):
    """Dispatch official RawBoost algorithm (3 = SSI, 5 = LnL + ISD)."""
    if algo == 3:
        return SSI_additive_noise(
            feature, args.SNRmin, args.SNRmax, args.nBands,
            args.minF, args.maxF, args.minBW, args.maxBW,
            args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr,
        )
    if algo == 5:
        feature = LnL_convolutive_noise(
            feature, args.N_f, args.nBands, args.minF, args.maxF,
            args.minBW, args.maxBW, args.minCoeff, args.maxCoeff,
            args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr,
        )
        return ISD_additive_noise(feature, args.P, args.g_sd)
    raise ValueError(f"Unsupported RawBoost algorithm ID: {algo}")


# Official RawBoost acoustic defaults
DEFAULTS = argparse.Namespace(
    nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000, minCoeff=10, maxCoeff=100,
    minG=0, maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20,
    N_f=5, P=10, g_sd=2, SNRmin=10, SNRmax=40,
)


class RawBoostFx:
    """Deterministic PyTorch DataLoader wrapper for online RawBoost augmentation.

    Args:
        mode: "rb3" for algo 3 (SSI, default) or "rb12" for algo 5 (LnL + ISD).
    """

    def __init__(self, mode: str = "rb3"):
        if mode not in ("rb3", "rb12"):
            raise ValueError(f"Unknown RawBoost mode: {mode!r}")
        self.algo = 3 if mode == "rb3" else 5

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_base"):
            self._base = int(torch.initial_seed()) % (2 ** 32)
            self._n = 0
        np.random.seed((self._base + self._n) % (2 ** 32))
        self._n += 1
        y = process_Rawboost_feature(x.numpy(), 16000, DEFAULTS, self.algo)
        y = np.asarray(y, dtype=np.float32)
        if not np.isfinite(y).all():
            raise ValueError("Non-finite values (NaN/Inf) produced by RawBoost augmentation")
        return torch.from_numpy(y)
