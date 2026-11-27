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

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_mmap_path = out_path / "_stream_tmp.int32.mmap"
    ds = None
    it = None
    mmap_arr = np.memmap(tmp_mmap_path, dtype=np.int32, mode="w+", shape=(target_tokens,))
    written = 0

    def _append_chunk(ids_chunk: np.ndarray) -> bool:
        nonlocal written
        if written >= target_tokens or ids_chunk.size == 0:
            return written >= target_tokens
        take = min(int(ids_chunk.size), target_tokens - written)
        mmap_arr[written : written + take] = ids_chunk[:take]
        written += take
        return written >= target_tokens

    try:
        load_kwargs: dict = {"split": split, "streaming": True}
        if data_dir is not None:
            load_kwargs["data_dir"] = data_dir
        ds = load_dataset(dataset_name, **load_kwargs)
        it = iter(ds)
        text_batch: list[str] = []
        for row in it:
            if token_field in row and row[token_field] is not None:
                ids = [int(t) for t in row[token_field]]
                if not ids or ids[-1] != eos_id:
                    ids.append(eos_id)
                if _append_chunk(np.asarray(ids, dtype=np.int32)):
                    break
            elif text_field in row and row[text_field]:
                text_batch.append(str(row[text_field]))
                if len(text_batch) >= 512:
                    encoded = tok(text_batch, add_special_tokens=False)["input_ids"]
                    flat = [tok_id for seq in encoded for tok_id in (*seq, eos_id)]
                    text_batch.clear()
                    if _append_chunk(np.asarray(flat, dtype=np.int32)):
                        break
            else:
                raise KeyError(
                    f"Row missing non-empty '{token_field}' or '{text_field}'. "
                    f"Available keys: {list(row.keys())}"
                )
        if text_batch and written < target_tokens:
            encoded = tok(text_batch, add_special_tokens=False)["input_ids"]
            flat = [tok_id for seq in encoded for tok_id in (*seq, eos_id)]
            _append_chunk(np.asarray(flat, dtype=np.int32))
        if written < target_tokens:
            raise RuntimeError(
                f"Streamed only {written:,} tokens from {dataset_name} (< target {target_tokens:,})."
            )
        mmap_arr.flush()
        paths = save_token_splits(mmap_arr, out_path)
    except Exception as exc:
        if not allow_synthetic_fallback:
            del mmap_arr
            tmp_mmap_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to prepare tokens from {dataset_name}: {exc}"
            ) from exc
        print(f"[prepare_data] Falling back to deterministic synthetic corpus ({exc})")
        rng = np.random.default_rng(seed)
        chunk_sz = 1_000_000
        vocab_hi = min(tok.vocab_size, 50304)
        for start in range(0, target_tokens, chunk_sz):
            end = min(start + chunk_sz, target_tokens)
            mmap_arr[start:end] = rng.integers(0, vocab_hi, size=end - start, dtype=np.int32)
        mmap_arr.flush()
        paths = save_token_splits(mmap_arr, out_path)
    finally:
        del it, ds
        if "mmap_arr" in locals():
            del mmap_arr
        gc.collect()
        tmp_mmap_path.unlink(missing_ok=True)

    return paths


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
