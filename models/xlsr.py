# -*- coding: utf-8 -*-
"""Self-supervised XLS-R-300M frontend wrapper (Section III-B).

Loads Meta's official fairseq checkpoint `xlsr2_300m.pt` retaining its native configuration
(24 Transformer layers, 1024-d hidden states, layer_norm_first=True, dropout=0, layerdrop=0),
and extracts all 24 frame-level hidden states {H^(1), ..., H^(24)} in R^{B x T x 1024} for LAWA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

# Add vendored pure-Python fairseq source to sys.path if present (no C++ extensions required)
_FAIRSEQ_SRC = Path(__file__).resolve().parents[1] / "third_party" / "fairseq"
if _FAIRSEQ_SRC.is_dir() and str(_FAIRSEQ_SRC) not in sys.path:
    sys.path.insert(0, str(_FAIRSEQ_SRC))


def load_xlsr_checkpoint(checkpoint_path: str | Path):
    """Load fairseq XLS-R-300M checkpoint and return (model, cfg, task)."""
    from fairseq import checkpoint_utils

    path = str(Path(checkpoint_path))
    if not Path(path).is_file():
        raise FileNotFoundError(f"XLS-R-300M checkpoint not found: {path}")

    # Compatibility shim for PyTorch >= 2.6 default weights_only=True
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([path])
    finally:
        torch.load = orig_load
    return models[0], cfg, task


class XLSREncoder(nn.Module):
    """End-to-end fine-tunable XLS-R-300M multi-layer feature extractor."""

    def __init__(self, checkpoint_path: str | Path, num_layers: int = 24, hidden_dim: int = 1024):
        super().__init__()
        self.model, self.cfg, _ = load_xlsr_checkpoint(checkpoint_path)
        model_cfg = self.cfg.model
        self.num_layers = int(model_cfg.encoder_layers)
        self.hidden_dim = int(model_cfg.encoder_embed_dim)
        if self.num_layers != num_layers or self.hidden_dim != hidden_dim:
            raise ValueError(
                f"Checkpoint dimensions ({self.num_layers}x{self.hidden_dim}) do not match config ({num_layers}x{hidden_dim})"
            )

        # Full end-to-end fine-tuning
        for p in self.model.parameters():
            p.requires_grad = True
        self.grad_checkpointing = False

    def enable_grad_checkpointing(self, enabled: bool = True) -> None:
        """Enable/disable PyTorch gradient checkpointing across all 24 Transformer layers without altering state_dict keys."""
        self.grad_checkpointing = bool(enabled)
        for layer in self.model.encoder.layers:
            if not hasattr(layer, "_orig_forward"):
                layer._orig_forward = layer.forward
            orig = layer._orig_forward
            if self.grad_checkpointing:
                def _wrap(fn, mod):
                    def ckpt_forward(
                        x,
                        self_attn_mask=None,
                        self_attn_padding_mask=None,
                        need_weights=False,
                        att_args=None,
                    ):
                        if mod.training and torch.is_grad_enabled() and x.requires_grad:
                            def _run(inp):
                                out, _ = fn(
                                    inp,
                                    self_attn_mask=self_attn_mask,
                                    self_attn_padding_mask=self_attn_padding_mask,
                                    need_weights=False,
                                    att_args=att_args,
                                )
                                return out

                            return grad_checkpoint(_run, x, use_reentrant=False), None
                        return fn(
                            x,
                            self_attn_mask=self_attn_mask,
                            self_attn_padding_mask=self_attn_padding_mask,
                            need_weights=need_weights,
                            att_args=att_args,
                        )

                    return ckpt_forward

                layer.forward = _wrap(orig, layer)
            else:
                layer.forward = orig

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.train(mode)
        return self

    def forward(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        """Extract all 24 Transformer hidden states.

        Args:
            waveform: 16 kHz raw audio tensor of shape [B, L] (default L = 64,600).
        Returns:
            List of 24 tensors of shape [B, T, 1024] (T = 201 for L = 64,600).
        """
        out = self.model(waveform, mask=False, features_only=True)
        return [entry[0].transpose(0, 1) for entry in out["layer_results"]]

    def settings(self) -> dict:
        """Return summary of key pre-trained backbone configuration fields."""
        c = self.cfg.model
        keys = (
            "encoder_layers",
            "encoder_embed_dim",
            "layer_norm_first",
            "dropout",
            "attention_dropout",
            "activation_dropout",
            "encoder_layerdrop",
        )
        return {k: c.get(k) for k in keys}
