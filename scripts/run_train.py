"""Training runner supporting WSD, WSO, and Stage 0A/0B/1/2 configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-milestone-diagnostics", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.optimizer is not None:
        cfg["training"]["optimizer"] = args.optimizer
    if args.lr is not None:
        cfg["training"]["lr"] = float(args.lr)
    if args.skip_milestone_diagnostics:
        cfg["training"]["skip_milestone_diagnostics"] = True
    if args.seed is not None:
        cfg["seed"] = args.seed

    device = select_device()
    b = int(cfg["data"]["micro_batch_size"])
    t = int(cfg["data"]["seq_len"])
    data_dir = Path(args.data_dir)
    train_stream = TokenShardStream(data_dir / "train.npy", seq_len=t, batch_size=b)
    eval_stream = TokenShardStream(data_dir / "eval.npy", seq_len=t, batch_size=b)
    eval_batches = eval_stream.iter_fixed_batches(int(cfg["data"].get("eval_batches", 8)), device=device)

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
