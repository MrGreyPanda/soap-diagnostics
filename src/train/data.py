"""Deterministic token-shard dataset and disjoint calibration/eval splits."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch


class TokenShardStream:
    """Deterministic sequential batch iterator over a flat 1D token .npy/.bin array."""

    def __init__(
        self,
        token_path: str | Path,
        seq_len: int,
        batch_size: int,
        start_seq_idx: int = 0,
    ) -> None:
        self.token_path = Path(token_path)
        self.tokens = np.load(self.token_path, mmap_mode="r")
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.stride = self.seq_len + 1
        self.num_sequences = max((len(self.tokens) - 1) // self.seq_len, 1)
        self.cursor = int(start_seq_idx) % self.num_sequences

    def get_batch(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        seqs = []
        for _ in range(self.batch_size):
            start = (self.cursor * self.seq_len) % max(len(self.tokens) - self.seq_len, 1)
            chunk = np.asarray(self.tokens[start : start + self.seq_len], dtype=np.int64)
            if len(chunk) < self.seq_len:
                pad = np.zeros(self.seq_len - len(chunk), dtype=np.int64)
                chunk = np.concatenate([chunk, pad])
            seqs.append(chunk)
            self.cursor = (self.cursor + 1) % self.num_sequences
        arr = torch.from_numpy(np.stack(seqs, axis=0)).to(device=device, dtype=torch.long)
        return {"input_ids": arr, "labels": arr.clone()}

    def iter_fixed_batches(
        self,
        num_batches: int,
        device: torch.device | str = "cpu",
        reset_cursor: bool = True,
    ) -> list[dict[str, torch.Tensor]]:
        saved = self.cursor
        if reset_cursor:
            self.cursor = 0
        out = [self.get_batch(device=device) for _ in range(num_batches)]
        if reset_cursor:
            self.cursor = saved
        return out

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield self.get_batch()


def save_token_splits(
    all_tokens: np.ndarray,
    out_dir: str | Path,
    train_frac: float = 0.85,
    calib_frac: float = 0.05,
    probe_frac: float = 0.05,
) -> dict[str, Path]:
    """Split a deterministic 1D token stream into disjoint train/calib/ptq_probe/eval .npy files."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    n = len(all_tokens)
    i1 = int(n * train_frac)
    i2 = i1 + int(n * calib_frac)
    i3 = i2 + int(n * probe_frac)

    splits = {
        "train": all_tokens[:i1],
        "calib": all_tokens[i1:i2],
        "ptq_probe": all_tokens[i2:i3],
        "eval": all_tokens[i3:],
    }
    paths: dict[str, Path] = {}
    for name, arr in splits.items():
        p = out_path / f"{name}.npy"
        np.save(p, np.asarray(arr, dtype=np.int32))
        paths[name] = p
    return paths
