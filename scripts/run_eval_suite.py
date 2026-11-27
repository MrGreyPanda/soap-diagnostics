"""Run PTQ, V->O rotation decorrelation, SFT probe, and Countdown GRPO sweep on trained checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
import yaml

from src.analysis.quant_eval import apply_vo_orthogonal_rotation, run_ptq_evaluation
from src.posttrain.grpo_probe import run_grpo_beta_sweep
from src.posttrain.sft_probe import run_sft_probe
from src.train.data import TokenShardStream
from src.train.trainer import build_olmo2_model, parse_dtype, select_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--ptq-summary-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = select_device()
    dtype = parse_dtype(str(cfg["training"].get("dtype", "float32")), device)
    model = build_olmo2_model(cfg["model"], dtype=dtype, device=device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)

    b = int(cfg["data"]["micro_batch_size"])
    t = int(cfg["data"]["seq_len"])
    data_dir = Path(args.data_dir)
    eval_cfg = cfg["eval"]

    calib_batches = TokenShardStream(data_dir / "calib.npy", seq_len=t, batch_size=b).iter_fixed_batches(
        int(eval_cfg.get("gptq_calib_batches", 8)), device=device
    )
    probe_batches = TokenShardStream(data_dir / "ptq_probe.npy", seq_len=t, batch_size=b).iter_fixed_batches(
        int(eval_cfg.get("ptq_probe_batches", 8)), device=device
    )
    eval_batches = TokenShardStream(data_dir / "eval.npy", seq_len=t, batch_size=b).iter_fixed_batches(
        int(cfg["data"].get("eval_batches", 8)), device=device
    )

    ptq = run_ptq_evaluation(model, calib_batches, probe_batches, summary_only=args.ptq_summary_only)
    rot_model = apply_vo_orthogonal_rotation(model, seed=42)
    ptq_vo_rotated = run_ptq_evaluation(rot_model, calib_batches, probe_batches, methods=("int4_rtn",), summary_only=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sft = run_sft_probe(
        model,
        tok,
        eval_batches,
        steps=int(eval_cfg.get("sft_steps", 10)),
    )

    num_operands = 4 if int(cfg["model"]["hidden_size"]) >= 1536 else 3
    grpo = run_grpo_beta_sweep(
        model,
        tok,
        output_dir=str(Path(args.out_json).parent / "grpo_tmp"),
        betas=tuple(float(x) for x in eval_cfg.get("grpo_betas", [0.01, 0.05])),
        num_samples=16,
        num_operands=num_operands,
        max_steps=int(eval_cfg.get("grpo_steps", 6)),
        num_generations=int(eval_cfg.get("grpo_num_generations", 4)),
        max_completion_length=int(eval_cfg.get("grpo_max_completion_length", 64)),
        use_vllm=args.use_vllm,
        seed=int(cfg.get("seed", 42)),
    )

    payload = {
        "checkpoint": args.checkpoint,
        "ptq": ptq,
        "ptq_vo_rotated": ptq_vo_rotated,
        "sft": sft,
        "grpo_sweep": grpo,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved evaluation bundle to {out_path}")


if __name__ == "__main__":
    main()
