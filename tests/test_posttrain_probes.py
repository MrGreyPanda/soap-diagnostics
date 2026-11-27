"""Unit tests for Countdown Zero-RL verifier, SFT probe, GRPO probe, and SIGTERM checkpoint determinism."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.posttrain.grpo_probe import (
    countdown_reward_func,
    generate_countdown_dataset,
    safe_eval_countdown_expr,
    score_countdown_completion,
)
from src.posttrain.sft_probe import run_sft_probe
from src.train.data import TokenShardStream, save_token_splits
from src.train.trainer import build_olmo2_model, select_device, train_run


def test_countdown_ast_and_graded_reward() -> None:
    val, used = safe_eval_countdown_expr("(5 + 2) * 2")
    assert val == 14.0 and used == [5, 2, 2]

    # Exact match gives 1.0; multiset violation gives 0.1; valid arithmetic wrong value gives (0.25, 0.75)
    assert score_countdown_completion(" (5 + 2) * 2 = 14", 14, [5, 2, 2]) == 1.0
    assert score_countdown_completion(" 5 + 5 + 4", 14, [5, 2, 2]) == 0.1
    partial = score_countdown_completion(" 5 + 2", 14, [5, 2, 2])
    assert 0.25 < partial < 0.75

    ds = generate_countdown_dataset(num_samples=8, num_operands=3, seed=42)
    rewards = countdown_reward_func(
        ["(5 + 2) * 2", "invalid text", "1 + 1", "999"],
        [ds[0]["target"], ds[1]["target"], ds[2]["target"], ds[3]["target"]],
        [ds[0]["nums"], ds[1]["nums"], ds[2]["nums"], ds[3]["nums"]],
    )
    assert len(rewards) == 4
    assert torch.tensor(rewards).std().item() > 0.0


def test_sigterm_checkpoint_resume_exact_determinism() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rng = np.random.default_rng(123)
        tokens = rng.integers(0, 128, size=2048, dtype=np.int32)
        splits = save_token_splits(tokens, tmp_path / "data")

        cfg = {
            "seed": 7,
            "model": {
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 32,
                "tie_word_embeddings": True,
            },
            "data": {"seq_len": 16, "micro_batch_size": 2, "grad_accum_steps": 1},
            "training": {
                "optimizer": "soap",
                "lr": 5e-4,
                "weight_decay": 0.1,
                "precondition_frequency": 3,
                "warmup_steps": 2,
                "total_steps": 8,
                "branch_step": 6,
                "dtype": "float32",
                "log_interval": 4,
                "milestone_steps": [4, 8],
            },
        }

        eval_stream = TokenShardStream(splits["eval"], seq_len=16, batch_size=2)
        eval_batches = eval_stream.iter_fixed_batches(2, device=select_device())

        # Uninterrupted 8 steps
        s1 = TokenShardStream(splits["train"], seq_len=16, batch_size=2)
        res_full = train_run(cfg, s1, eval_batches, tmp_path / "run_full", schedule="wsd", resume=False)

        # Split at step 4 and resume to step 8
        s2 = TokenShardStream(splits["train"], seq_len=16, batch_size=2)
        train_run(cfg, s2, eval_batches, tmp_path / "run_resumed", schedule="wsd", resume=False, stop_at_step=4)
        s3 = TokenShardStream(splits["train"], seq_len=16, batch_size=2)
        res_resumed = train_run(cfg, s3, eval_batches, tmp_path / "run_resumed", schedule="wsd", resume=True)

        assert abs(res_full["last_val_loss"] - res_resumed["last_val_loss"]) < 1e-6


class _OfflineCharTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (ord(ch) % 250) for ch in text]


def test_sft_probe_runs_cleanly() -> None:
    cfg = {
        "vocab_size": 256,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 64,
        "tie_word_embeddings": True,
    }
    model = build_olmo2_model(cfg, dtype=torch.float32, device=torch.device("cpu"))
    tok = _OfflineCharTokenizer()
    x = torch.randint(1, 250, (2, 16))
    res = run_sft_probe(model, tok, [{"input_ids": x, "labels": x}], steps=3, batch_size=2, max_length=64)
    assert math.isfinite(res["final_task_loss"]) and math.isfinite(res["retention_delta_nats"])


def test_target_tokens_milestone_fractions_and_wso_branch_ema() -> None:
    import shutil

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rng = np.random.default_rng(77)
        tokens = rng.integers(0, 128, size=4096, dtype=np.int32)
        splits = save_token_splits(tokens, tmp_path / "data")

        # 2 * 16 * 1 = 32 tokens/step -> target_tokens=320 => total_steps=10, branch_step=8
        cfg = {
            "seed": 11,
            "model": {
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 32,
                "tie_word_embeddings": True,
            },
            "data": {"seq_len": 16, "micro_batch_size": 2, "grad_accum_steps": 1, "target_tokens": 320},
            "training": {
                "optimizer": "soap",
                "lr": 1e-3,
                "weight_decay": 0.1,
                "precondition_frequency": 2,
                "warmup_steps": 2,
                "branch_fraction": 0.80,
                "ema_decay": 0.5,
                "dtype": "float32",
                "log_interval": 100,
                "milestone_fractions": [0.30, 0.80, 1.00],
            },
        }
        eval_stream = TokenShardStream(splits["eval"], seq_len=16, batch_size=2)
        eval_batches = eval_stream.iter_fixed_batches(2, device=select_device())

        s1 = TokenShardStream(splits["train"], seq_len=16, batch_size=2)
        base_dir = tmp_path / "base_wsd"
        train_run(cfg, s1, eval_batches, base_dir, schedule="wsd", resume=False)
        assert (base_dir / "milestones" / "model_step_3.pt").exists()
        assert (base_dir / "milestones" / "model_step_8.pt").exists()
        assert (base_dir / "milestones" / "model_step_10.pt").exists()
        assert (base_dir / "branch" / "checkpoint.pt").exists()

        # Branch WSO from immutable 80% branch checkpoint
        wso_dir = tmp_path / "branch_wso"
        (wso_dir / "latest").mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_dir / "branch" / "checkpoint.pt", wso_dir / "latest" / "checkpoint.pt")
        s2 = TokenShardStream(splits["train"], seq_len=16, batch_size=2)
        res_wso = train_run(cfg, s2, eval_batches, wso_dir, schedule="wso", resume=True)
        assert res_wso["tokens_seen"] == 320
        ema_ckpt = torch.load(wso_dir / "milestones" / "model_wso_ema_final.pt", map_location="cpu", weights_only=True)
        branch_ckpt = torch.load(base_dir / "milestones" / "model_step_8.pt", map_location="cpu", weights_only=True)
        step10_ckpt = torch.load(wso_dir / "milestones" / "model_step_10.pt", map_location="cpu", weights_only=True)
        # EMA weights must be finite and close to late-training weights rather than step-0 random init
        k = "model.layers.0.self_attn.q_proj.weight"
        assert torch.isfinite(ema_ckpt[k]).all()
        diff_from_branch = (ema_ckpt[k].float() - branch_ckpt[k].float()).abs().max().item()
        diff_from_step10 = (ema_ckpt[k].float() - step10_ckpt[k].float()).abs().max().item()
        assert diff_from_branch > 0.0 and diff_from_step10 < 0.05
