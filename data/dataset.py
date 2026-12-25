# -*- coding: utf-8 -*-
"""Unified dataset loader for all four benchmarks (Section IV-A).

Supported splits and official trial counts:
  - ASVspoof 2019 LA: train (25,380) / dev (24,844) / eval (71,237)
  - ASVspoof 2021 LA: official evaluation subset (148,176)
  - ASVspoof 2021 DF: official evaluation subset (533,928)
  - In-the-Wild: zero-shot out-of-domain evaluation set (31,779)

Label convention: 0 = bonafide, 1 = spoof.
Length standardization: all waveforms are resampled to 16 kHz and standardized to 64,600 samples
(4.0375 s) via first-segment truncation or repeat-padding. During training, RawBoost algo 3 is
applied online prior to length standardization.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, default_collate

SPLITS = ("2019LA_train", "2019LA_dev", "2019LA_eval", "2021LA_eval", "2021DF_eval", "in_the_wild")

EXPECTED = {
    "2019LA_train": 25380,
    "2019LA_dev": 24844,
    "2019LA_eval": 71237,
    "2021LA_eval": 148176,
    "2021DF_eval": 533928,
    "in_the_wild": 31779,
}


class PaperDataset(Dataset):
    """Unified anti-spoofing dataset with speaker IDs and training-only empirical phoneme distributions."""

    def __init__(self, cfg, split: str, train: bool = False):
        if split not in SPLITS:
            raise ValueError(f"Unknown dataset split: {split!r}; expected one of {SPLITS}")
        self.cfg = cfg
        self.split = split
        self.train = train
        d = cfg.datasets[split]
        self.audio_dir = d["audio_dir"]

        self.audio_files: list[str] = []
        self.file_ids: list[str] = []
        self.labels: list[int] = []
        self.attacks: list[str] = []
        self.speakers: list[str] = []
        self.speaker_ids: list[int] = []
        self._speaker_index: dict[str, int] = {}

        self._read_protocol(d)

        # Online RawBoost waveform augmentation during training
        self.augment = None
        if train and cfg.rawboost:
            from .rawboost import RawBoostFx
            self.augment = RawBoostFx(cfg.rawboost)

        # Phoneme teacher cache (loaded only during training when lambda_content > 0)
        self.phoneme: dict = {}
        self.use_phoneme = bool(train and getattr(cfg, "lambda_content", 0.0) > 0.0)
        if self.use_phoneme:
            cache = cfg.phone_cache or str(
                Path(__file__).resolve().parents[1] / "pretrained/phoneme/2019LA_train.json"
            )
            self.phoneme = json.loads(Path(cache).read_text(encoding="utf-8"))
            print(f"[Dataset] Loaded phoneme teacher cache: {len(self.phoneme)} utterances ({cache})", flush=True)

    def _phone_target(self, fid: str, start: int, end: int) -> torch.Tensor:
        """Compute normalized 392-class IPA phoneme histogram soft target over [start, end)."""
        events = self.phoneme.get(fid)
        hist = torch.zeros(392)
        if not events:
            return hist
        tokens = [v for t, v in events if start <= t < end]
        if not tokens:
            return hist
        return torch.bincount(torch.tensor(tokens), minlength=392).float() / len(tokens)

    def _spk(self, name: str) -> int:
        if name not in self._speaker_index:
            self._speaker_index[name] = len(self._speaker_index)
        return self._speaker_index[name]

    def _add(self, spk: str, fid: str, label: int, attack: str, filename: str) -> None:
        self.speakers.append(spk)
        self.speaker_ids.append(self._spk(spk))
        self.file_ids.append(fid)
        self.labels.append(label)
        self.attacks.append(attack)
        self.audio_files.append(filename)

    def _read_protocol(self, d: dict) -> None:
        """Parse ASVspoof 2019, ASVspoof 2021, or In-the-Wild protocol metadata."""
        fmt, subset = d["format"], d.get("subset")
        files = set(os.listdir(self.audio_dir))
        with open(d["protocol_file"], encoding="utf-8") as f:
            if fmt == "2019":
                for line in f:
                    p = line.split()
                    if len(p) < 5 or p[4].lower() not in ("bonafide", "spoof"):
                        continue
                    name = p[1] + ".flac"
                    if name not in files:
                        continue
                    spoof = p[4].lower() == "spoof"
                    self._add(p[0], p[1], int(spoof), p[3] if spoof else "bonafide", name)
            elif fmt == "2021":
                for line in f:
                    p = line.split()
                    if len(p) < 8 or p[5].lower() not in ("bonafide", "spoof"):
                        continue
                    if subset and p[7] != subset:
                        continue
                    name = p[1] + ".flac"
                    if name not in files:
                        continue
                    spoof = p[5].lower() == "spoof"
                    self._add(p[0], p[1], int(spoof), p[4] if spoof else "bonafide", name)
            elif fmt == "itw":
                for row in csv.DictReader(f):
                    name = row["file"].strip()
                    if name not in files:
                        continue
                    spoof = row["label"].strip().lower() == "spoof"
                    self._add(
                        row["speaker"].strip(),
                        name.split(".")[0],
                        int(spoof),
                        "spoof" if spoof else "bonafide",
                        name,
                    )
            else:
                raise ValueError(f"Unsupported protocol format: {fmt!r}")

    def __len__(self) -> int:
        return len(self.file_ids)

    def _load(self, name: str) -> torch.Tensor:
        """Load mono float32 waveform and resample to 16 kHz if necessary."""
        path = os.path.join(self.audio_dir, name)
        try:
            data, sr = sf.read(path, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            x = torch.from_numpy(np.ascontiguousarray(data))
        except Exception:
            wav, sr = torchaudio.load(path)
            x = wav.mean(dim=0) if wav.shape[0] > 1 else wav.squeeze(0)
        if sr != self.cfg.sample_rate:
            x = torchaudio.functional.resample(x, sr, self.cfg.sample_rate)
        return x.float()

    @staticmethod
    def _tile(x: torch.Tensor, n: int) -> torch.Tensor:
        """Repeat-pad shorter waveforms to target length n."""
        if x.numel() == 0:
            return torch.zeros(n)
        reps = (n + x.numel() - 1) // x.numel()
        return x.repeat(reps)[:n]

    def __getitem__(self, i: int) -> dict:
        n = self.cfg.max_audio_length
        x = self._load(self.audio_files[i])
        span = (0, min(x.numel(), n))
        if self.augment is not None:
            x = self.augment(x)                      # Apply RawBoost before truncation/padding
        x = x[:n] if x.numel() >= n else self._tile(x, n)
        out = {
            "waveform": x,
            "label": self.labels[i],
            "speaker": self.speaker_ids[i],
            "file_id": self.file_ids[i],
            "attack": self.attacks[i],
        }
        if self.use_phoneme:
            out["phone"] = self._phone_target(self.file_ids[i], span[0], span[1])
        return out

    @staticmethod
    def collate(rows: list[dict]) -> dict:
        """Collate individual utterance dicts into a batched dictionary."""
        out = default_collate([{k: r[k] for k in ("waveform", "label", "speaker")} for r in rows])
        out["file_id"] = [r["file_id"] for r in rows]
        out["attack"] = [r["attack"] for r in rows]
        if "phone" in rows[0]:
            out["phone"] = torch.stack([r["phone"] for r in rows])
        return out
