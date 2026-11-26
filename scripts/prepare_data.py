"""Prepare deterministic local (Stage 0A) and NVMe (Stage 0B/1/2) token shards."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from datasets import load_dataset
import numpy as np
from transformers import AutoTokenizer

from src.train.data import save_token_splits


def prepare_hf_stream_tokens(
    dataset_name: str,
    tokenizer_name: str,
    target_tokens: int,
    out_dir: str | Path,
    split: str = "train",
    text_field: str = "text",
    seed: int = 42,
) -> dict[str, Path]:
    """Stream HF dataset text, tokenize deterministically, and split into train/calib/ptq_probe/eval."""
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    ds = None
    it = None
    try:
        ds = load_dataset(dataset_name, split=split, streaming=True)
        it = iter(ds)
        buf: list[int] = []
        for row in it:
            text = row.get(text_field, "")
            if not text:
                continue
            buf.extend(tok.encode(text, add_special_tokens=False))
            buf.append(eos_id)
            if len(buf) >= target_tokens:
                break
        arr = np.asarray(buf[:target_tokens], dtype=np.int32)
    except Exception as exc:
        print(f"[prepare_data] Falling back to deterministic synthetic corpus ({exc})")
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, min(tok.vocab_size, 50304), size=target_tokens, dtype=np.int32)
    finally:
        del it, ds
        gc.collect()

    return save_token_splits(arr, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--target-tokens", type=int, default=1_500_000)
    parser.add_argument("--out-dir", default="data/toy_10m")
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()

    paths = prepare_hf_stream_tokens(
        dataset_name=args.dataset,
        tokenizer_name=args.tokenizer,
        target_tokens=args.target_tokens,
        out_dir=args.out_dir,
        text_field=args.text_field,
    )
    for k, p in paths.items():
        arr = np.load(p, mmap_mode="r")
        print(f"{k}: {p} ({len(arr):,} tokens)")


if __name__ == "__main__":
    main()
