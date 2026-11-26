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
    token_field: str = "tokens",
    data_dir: str | None = None,
    revision: str | None = None,
    allow_synthetic_fallback: bool = False,
    seed: int = 42,
) -> dict[str, Path]:
    """Stream HF dataset (raw text or pre-tokenized) and split into disjoint .npy shards."""
    tok = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    ds = None
    it = None
    buf: list[int] = []
    try:
        load_kwargs: dict = {"split": split, "streaming": True}
        if data_dir is not None:
            load_kwargs["data_dir"] = data_dir
        ds = load_dataset(dataset_name, **load_kwargs)
        it = iter(ds)
        for row in it:
            if token_field in row and row[token_field] is not None:
                ids = [int(t) for t in row[token_field]]
                buf.extend(ids)
                if not ids or ids[-1] != eos_id:
                    buf.append(eos_id)
            elif text_field in row and row[text_field]:
                buf.extend(tok.encode(str(row[text_field]), add_special_tokens=False))
                buf.append(eos_id)
            else:
                raise KeyError(
                    f"Row missing non-empty '{token_field}' or '{text_field}'. "
                    f"Available keys: {list(row.keys())}"
                )
            if len(buf) >= target_tokens:
                break
        if len(buf) < target_tokens:
            raise RuntimeError(
                f"Streamed only {len(buf):,} tokens from {dataset_name} (< target {target_tokens:,})."
            )
        arr = np.asarray(buf[:target_tokens], dtype=np.int32)
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Failed to prepare tokens from {dataset_name}: {exc}"
            ) from exc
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
    parser.add_argument("--revision", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--target-tokens", type=int, default=1_500_000)
    parser.add_argument("--out-dir", default="data/toy_10m")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--token-field", default="tokens")
    parser.add_argument("--allow-synthetic-fallback", action="store_true")
    args = parser.parse_args()

    paths = prepare_hf_stream_tokens(
        dataset_name=args.dataset,
        tokenizer_name=args.tokenizer,
        target_tokens=args.target_tokens,
        out_dir=args.out_dir,
        text_field=args.text_field,
        token_field=args.token_field,
        data_dir=args.data_dir,
        revision=args.revision,
        allow_synthetic_fallback=args.allow_synthetic_fallback,
    )
    for k, p in paths.items():
        arr = np.load(p, mmap_mode="r")
        print(f"{k}: {p} ({len(arr):,} tokens)")


if __name__ == "__main__":
    main()
