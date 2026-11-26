"""Countdown Zero-RL GRPO probe: dataset generation, graded verifier, pass@k, and beta_KL sweep."""

from __future__ import annotations

import ast
from collections import Counter
import copy
import operator
from pathlib import Path
import random
import re
from typing import Any

from datasets import Dataset
import torch
from trl import GRPOConfig, GRPOTrainer

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.truediv,
}


def safe_eval_countdown_expr(expr: str) -> tuple[float | None, list[int]]:
    """Safely evaluate a basic arithmetic expression and return (value, used_integers)."""
    expr = expr.strip()
    if not expr or len(expr) > 64:
        return None, []
    try:
        node = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None, []

    used_nums: list[int] = []

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            used_nums.append(int(n.value))
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
            val = -int(n.operand.value)
            used_nums.append(val)
            return float(val)
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_BINOPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, (ast.Div, ast.FloorDiv)) and abs(right) < 1e-12:
                raise ZeroDivisionError
            return float(_ALLOWED_BINOPS[type(n.op)](left, right))
        raise ValueError("Unsupported AST node")

    try:
        val = _eval(node)
        return val, used_nums
    except (ValueError, ZeroDivisionError, OverflowError):
        return None, []


def generate_countdown_dataset(
    num_samples: int = 128,
    num_operands: int = 3,
    seed: int = 42,
    few_shot_base_prompt: bool = True,
) -> Dataset:
    """Create Countdown arithmetic prompts (minimal few-shot base completion for 124M/10M)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for _ in range(num_samples):
        nums = [rng.randint(1, 12) for _ in range(num_operands)]
        # Construct guaranteed solvable target via random binary tree ops
        vals = list(nums)
        rng.shuffle(vals)
        acc = vals[0]
        for nxt in vals[1:]:
            op = rng.choice(["+", "-", "*"])
            if op == "+":
                acc = acc + nxt
            elif op == "-":
                acc = acc - nxt
            else:
                acc = acc * nxt
        target = acc

        nums_str = ", ".join(str(n) for n in nums)
        if few_shot_base_prompt:
            prompt = (
                "Target: 14 | Numbers: 2, 5, 4 -> Expr: (5 + 2) * 2 = 14\n"
                "Target: 11 | Numbers: 3, 4, 2 -> Expr: 3 * 4 - 1\n"
                f"Target: {target} | Numbers: {nums_str} -> Expr:"
            )
        else:
            prompt = (
                f"Using the numbers [{nums_str}] at most once each with +, -, *, /, "
                f"write an arithmetic expression equal to {target}.\nExpression:"
            )
        rows.append({"prompt": prompt, "target": int(target), "nums": nums})
    return Dataset.from_list(rows)


def score_countdown_completion(completion: str, target: int, allowed_nums: list[int]) -> float:
    """Graded reward in [0, 1]: partial credit for valid arithmetic + number usage + target closeness."""
    first_line = completion.splitlines()[0].strip() if completion else ""
    expr_part = first_line.split("=")[0].strip()
    expr_match = re.search(r"[\d\s\+\-\*/\(\)]+", expr_part)
    if not expr_match:
        return 0.0
    candidate = expr_match.group(0).strip()
    val, used = safe_eval_countdown_expr(candidate)
    if val is None or not used:
        return 0.0

    # Check multiset validity against allowed_nums
    avail = Counter(allowed_nums)
    used_cnt = Counter(used)
    valid_multiset = all(used_cnt[k] <= avail[k] for k in used_cnt)
    if not valid_multiset:
        return 0.1

    diff = abs(val - float(target))
    if diff < 1e-6:
        return 1.0
    # Smooth partial reward so small models retain non-zero advantage variance
    closeness = 0.5 / (1.0 + diff / max(abs(float(target)), 1.0))
    return float(0.25 + closeness)


def countdown_reward_func(completions: list[str], target: list[int], nums: list[list[int]], **kwargs) -> list[float]:
    return [
        score_countdown_completion(comp, int(t), list(n_list))
        for comp, t, n_list in zip(completions, target, nums)
    ]


@torch.no_grad()
def evaluate_countdown_pass_at_k(
    model: torch.nn.Module,
    tokenizer,
    dataset: Dataset,
    k: int = 8,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
) -> dict[str, float]:
    """Evaluate baseline pass@1, pass@k, mean reward, and rollout reward std."""
    model.eval()
    device = next(model.parameters()).device
    rewards_all: list[float] = []
    pass1_hits = 0
    passk_hits = 0

    for row in dataset:
        inputs = tokenizer(row["prompt"], return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            max_new_tokens=max_new_tokens,
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        )
        comp_rewards: list[float] = []
        for idx in range(k):
            comp_text = tokenizer.decode(out[idx, prompt_len:], skip_special_tokens=True)
            comp_rewards.append(score_countdown_completion(comp_text, int(row["target"]), list(row["nums"])))
        rewards_all.extend(comp_rewards)
        if comp_rewards[0] >= 0.999:
            pass1_hits += 1
        if any(r >= 0.999 for r in comp_rewards):
            passk_hits += 1

    n = max(len(dataset), 1)
    r_tensor = torch.tensor(rewards_all, dtype=torch.float32) if rewards_all else torch.zeros(1)
    return {
        "pass@1": float(pass1_hits / n),
        f"pass@{k}": float(passk_hits / n),
        "mean_reward": float(r_tensor.mean().item()),
        "reward_std": float(r_tensor.std(unbiased=False).item()),
    }


def run_grpo_beta_sweep(
    base_model: torch.nn.Module,
    tokenizer,
    output_dir: str,
    betas: tuple[float, ...] = (0.01, 0.04),
    num_samples: int = 32,
    num_operands: int = 3,
    max_steps: int = 10,
    num_generations: int = 4,
    max_completion_length: int = 64,
    lr: float = 1e-5,
    use_vllm: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run Zero-RL Countdown GRPO across beta_KL values and return Reward vs. KL metrics."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"

    train_ds = generate_countdown_dataset(
        num_samples=num_samples,
        num_operands=num_operands,
        seed=seed,
        few_shot_base_prompt=(num_operands <= 3),
    )
    eval_ds = generate_countdown_dataset(
        num_samples=min(16, max(4, num_samples // 4)),
        num_operands=num_operands,
        seed=seed + 999,
        few_shot_base_prompt=(num_operands <= 3),
    )

    sweep_results: list[dict[str, Any]] = []
    ref_dir = Path(output_dir) / "ref_policy"
    ref_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(ref_dir)
    tokenizer.save_pretrained(ref_dir)

    for beta_kl in betas:
        model_copy = copy.deepcopy(base_model)
        model_copy.config._name_or_path = str(ref_dir)
        pre_eval = evaluate_countdown_pass_at_k(
            model_copy,
            tokenizer,
            eval_ds,
            k=min(num_generations, 8),
            max_new_tokens=min(max_completion_length, 32),
        )
        run_dir = f"{output_dir}/beta_{beta_kl}"
        grpo_cfg = GRPOConfig(
            output_dir=run_dir,
            max_steps=max_steps,
            per_device_train_batch_size=min(num_generations, 4),
            gradient_accumulation_steps=1,
            generation_batch_size=num_generations,
            learning_rate=lr,
            beta=float(beta_kl),
            num_generations=num_generations,
            max_completion_length=max_completion_length,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            use_vllm=use_vllm,
            seed=seed,
        )
        trainer = GRPOTrainer(
            model=model_copy,
            reward_funcs=countdown_reward_func,
            args=grpo_cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )
        train_out = trainer.train()
        history = trainer.state.log_history
        kls = [float(h["kl"]) for h in history if "kl" in h]
        rewards = [float(h["reward"]) for h in history if "reward" in h]
        post_eval = evaluate_countdown_pass_at_k(
            trainer.model,
            tokenizer,
            eval_ds,
            k=min(num_generations, 8),
            max_new_tokens=min(max_completion_length, 32),
        )
        sweep_results.append(
            {
                "beta_kl": float(beta_kl),
                "pre_eval": pre_eval,
                "post_eval": post_eval,
                "final_train_loss": float(train_out.training_loss),
                "mean_kl": float(sum(kls) / len(kls)) if kls else 0.0,
                "final_kl": float(kls[-1]) if kls else 0.0,
                "final_train_reward": float(rewards[-1]) if rewards else post_eval["mean_reward"],
            }
        )
    return sweep_results
