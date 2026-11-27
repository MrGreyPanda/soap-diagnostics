"""Measure exact peak VRAM and SOAP QR/eigh step overhead for 124M and OLMo-2-0425-1B."""

from __future__ import annotations

import argparse
import time

import torch
import yaml

from src.optim.baselines import build_optimizer
from src.optim.soap_instrumented import InstrumentedSOAP
from src.train.trainer import build_olmo2_model, lm_cross_entropy_loss, parse_dtype, select_device


def profile_config(cfg_path: str, steps: int = 12, log_step: int = 10) -> dict[str, float]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = select_device()
    dtype = parse_dtype(str(cfg["training"].get("dtype", "bfloat16")), device)
    model = build_olmo2_model(
        cfg["model"],
        dtype=dtype,
        device=device,
        gradient_checkpointing=bool(cfg["training"].get("gradient_checkpointing", False)),
    )
    opt = build_optimizer(model, cfg["training"])

    b = int(cfg["data"]["micro_batch_size"])
    t = int(cfg["data"]["seq_len"])
    vocab = int(cfg["model"]["vocab_size"])
    batch = {
        "input_ids": torch.randint(0, vocab, (b, t), device=device),
        "labels": torch.randint(0, vocab, (b, t), device=device),
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_times = []
    eigh_time = 0.0
    for s in range(1, steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = lm_cross_entropy_loss(model, batch)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - t0)

        if s == log_step and isinstance(opt, InstrumentedSOAP):
            t_e0 = time.perf_counter()
            opt.extract_spectra_and_bases(include_eigvecs=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eigh_time = time.perf_counter() - t_e0

    peak_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )
    total_params = sum(p.numel() for p in model.parameters())
    mean_step = sum(step_times[2:]) / max(len(step_times[2:]), 1)
    return {
        "config": cfg_path,
        "device": str(device),
        "total_params": float(total_params),
        "peak_vram_gb": peak_gb,
        "mean_step_sec": mean_step,
        "tokens_per_sec": float((b * t) / max(mean_step, 1e-6)),
        "eigh_log_sec": eigh_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    stats = profile_config(args.config, steps=args.steps)
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
