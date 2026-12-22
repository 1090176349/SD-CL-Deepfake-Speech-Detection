# -*- coding: utf-8 -*-
"""Unit tests for core architectural modules, mathematical invariants, and metric bounds.

Usage:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from config import Config
from metrics import compute_eer, compute_metrics, compute_min_dcf
from models.lawa import LAWA
from models.ms_san import MSSAN
from models.sdcl import SDCLHead, SDCLLoss, independent_loss, linear_cka_unbiased, supcon_loss


class TestMetrics(unittest.TestCase):
    """Verify official ASVspoof 5 Track-1 minDCF, EER, and ROC AUC upper bound."""

    def test_perfect_and_random_scores(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 500 + [1] * 500)
        s_perf = np.concatenate([-np.ones(500), np.ones(500)])
        m_perf = compute_metrics(y, s_perf)
        self.assertAlmostEqual(m_perf["eer"], 0.0, places=4)
        self.assertAlmostEqual(m_perf["min_dcf"], 0.0, places=4)
        self.assertAlmostEqual(m_perf["auc"], 1.0, places=4)

        s_mix = np.concatenate([rng.normal(-1.0, 1.0, 500), rng.normal(1.0, 1.0, 500)])
        m_mix = compute_metrics(y, s_mix)
        self.assertGreaterEqual(m_mix["min_dcf"], 0.0)
        self.assertLessEqual(m_mix["min_dcf"], 1.0)
        # Strictly verify ROC bound: AUC <= 1 - EER^2
        self.assertLessEqual(m_mix["auc"], m_mix["auc_upper_bound"] + 1e-6)


class TestLAWA(unittest.TestCase):
    """Verify LAWA output shapes, convex weight normalization, and gradient flow across modes."""

    def test_lawa_modes(self):
        for gate in ("sigmoid_res", "last", "weighted_sum"):
            mod = LAWA(hidden_dim=64, num_layers=6, output_dim=32,
                       cgn_hidden=32, saw_hidden=16, asp_hidden=16, gate=gate)
            layers = [torch.randn(4, 25, 64, requires_grad=True) for _ in range(6)]
            z, w = mod(layers)
            self.assertEqual(tuple(z.shape), (4, 32))
            self.assertEqual(tuple(w.shape), (4, 6))
            self.assertTrue(torch.allclose(w.sum(dim=-1), torch.ones(4), atol=1e-5))
            z.sum().backward()
            self.assertIsNotNone(layers[-1].grad)


class TestMSSAN(unittest.TestCase):
    """Verify MS-SAN multi-view spectrogram extraction, CMVN, SpecAugment, and dual attention."""

    def test_ms_san_forward_and_cmvn(self):
        cfg = Config()
        cfg.ms_san_specaug = True
        mod = MSSAN(cfg)
        wav = torch.randn(2, cfg.max_audio_length)
        mod.train()
        z = mod(wav)
        self.assertEqual(tuple(z.shape), (2, cfg.freq_dim))
        self.assertTrue(torch.isfinite(z).all())

        # Confirm per-utterance CMVN yields zero mean and unit variance
        spec = torch.randn(2, 1, 80, 100) * 5.0 + 3.0
        normed = MSSAN._cmvn(spec)
        self.assertTrue(torch.allclose(normed.mean(dim=(2, 3)), torch.zeros(2, 1), atol=1e-4))
        self.assertTrue(torch.allclose(normed.std(dim=(2, 3), unbiased=False), torch.ones(2, 1), atol=1e-3))


class TestSDCL(unittest.TestCase):
    """Verify SD-CL auxiliary gradient isolation, debiased linear CKA invariances, and joint losses."""

    def test_aux_gradient_isolation(self):
        cfg = Config()
        cfg.aux_grad_scale = 0.0
        head = SDCLHead(cfg)
        h = torch.randn(8, cfg.time_dim, requires_grad=True)
        out = head(h)
        # Backpropagating only through speaker and phoneme heads must leave h.grad as None
        (out["spk_logits"].sum() + out["phone_logits"].sum()).backward()
        self.assertIsNone(h.grad)

    def test_debiased_cka_invariance_and_bounds(self):
        torch.manual_seed(0)
        x = torch.randn(32, 64)
        y = torch.randn(32, 64)
        # Isotropic scaling invariance
        c1 = linear_cka_unbiased(x, x * 7.5)
        self.assertAlmostEqual(float(c1), 1.0, places=3)
        # Independent Gaussian matrices yield near-zero debiased CKA
        c_ind = linear_cka_unbiased(x, y)
        self.assertGreaterEqual(float(c_ind), 0.0)
        self.assertLess(float(c_ind), 0.15)
        # Class-conditional CKA is invariant to large between-class shifts
        labels = torch.tensor([0] * 16 + [1] * 16)
        x_shift = x + labels.float().unsqueeze(1) * 20.0
        c_cond = linear_cka_unbiased(x_shift, y, labels=labels)
        self.assertLess(float(c_cond), 0.15)

    def test_sdcl_loss_and_supcon_lower_bound(self):
        cfg = Config()
        head = SDCLHead(cfg)
        crit = SDCLLoss(cfg)
        h = torch.randn(16, cfg.time_dim, requires_grad=True)
        labels = torch.tensor([0] * 4 + [1] * 12)
        speakers = torch.randint(0, cfg.num_speakers, (16,))
        phone = torch.softmax(torch.randn(16, 392), dim=-1)
        out = head(h)
        losses = crit(out, labels, speakers, phone)
        for k, v in losses.items():
            self.assertTrue(torch.isfinite(v), f"Non-finite loss term: {k}")
            self.assertGreaterEqual(float(v.detach()), -1e-6)
        losses["total"].backward()
        self.assertIsNotNone(h.grad)

        # Excess SupCon lower bound approaches 0 for perfectly clustered projections
        p = torch.zeros(8, 16)
        p[:4, 0] = 1.0
        p[4:, 1] = 1.0
        self.assertLess(float(supcon_loss(p, torch.tensor([0] * 4 + [1] * 4), tau=0.05)), 1e-4)


if __name__ == "__main__":
    unittest.main()
