"""Training runner supporting WSD, WSO, and Stage 0A/0B/1/2 configurations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import yaml

from src.train.data import TokenShardStream
from src.train.trainer import select_device, train_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--schedule", choices=["wsd", "wso"], default="wsd")
    parser.add_argument("--optimizer", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-at-step", type=int, default=None)
    parser.add_argument("--branch-from", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-milestone-diagnostics", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.optimizer is not None:
        cfg["training"]["optimizer"] = args.optimizer
    if args.lr is not None:
        cfg["training"]["lr"] = float(args.lr)
    if args.skip_milestone_diagnostics:
        cfg["training"]["skip_milestone_diagnostics"] = True
    if args.compile:
        cfg["training"]["compile"] = True
    if args.micro_batch_size is not None:
        cfg["data"]["micro_batch_size"] = int(args.micro_batch_size)
    if args.grad_accum_steps is not None:
        cfg["data"]["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.seed is not None:
        cfg["seed"] = args.seed

    out_path = Path(args.out_dir)
    if args.branch_from is not None and not (out_path / "latest" / "checkpoint.pt").exists():
        src_dir = Path(args.branch_from)
        src_ckpt = src_dir / "branch" / "checkpoint.pt"
        if not src_ckpt.exists():
            src_ckpt = src_dir / "latest" / "checkpoint.pt"
        if not src_ckpt.exists():
            raise FileNotFoundError(f"Branch checkpoint not found under {src_dir}")
        (out_path / "latest").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ckpt, out_path / "latest" / "checkpoint.pt")
        if (src_dir / "milestones").exists() and not (out_path / "milestones").exists():
            shutil.copytree(src_dir / "milestones", out_path / "milestones")
        src_parquet = src_dir / "metrics_wsd.parquet"
        dst_parquet = out_path / f"metrics_{args.schedule}.parquet"
        if src_parquet.exists() and not dst_parquet.exists():
            shutil.copy2(src_parquet, dst_parquet)

    device = select_device()
    b = int(cfg["data"]["micro_batch_size"])
    t = int(cfg["data"]["seq_len"])
    data_dir = Path(args.data_dir)
    train_stream = TokenShardStream(data_dir / "train.npy", seq_len=t, batch_size=b)
    eval_stream = TokenShardStream(data_dir / "eval.npy", seq_len=t, batch_size=b)
    if "eval_batches" in cfg["data"]:
        eval_batches_n = int(cfg["data"]["eval_batches"])
    elif "eval_tokens" in cfg["data"]:
        eval_batches_n = math.ceil(int(cfg["data"]["eval_tokens"]) / float(max(b * t, 1)))
    else:
        eval_batches_n = 8
    eval_batches_n = max(1, min(eval_batches_n, max(eval_stream.num_sequences // b, 1)))
    eval_batches = eval_stream.iter_fixed_batches(eval_batches_n, device=device)

    summary = train_run(
        cfg=cfg,
        train_stream=train_stream,
        eval_batches=eval_batches,
        output_dir=args.out_dir,
        schedule=args.schedule,
        resume=not args.no_resume,
        max_steps_override=args.max_steps,
        stop_at_step=args.stop_at_step,
    )
    out_json = Path(args.out_dir) / f"summary_{args.schedule}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
