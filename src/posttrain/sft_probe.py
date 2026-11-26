"""Fixed-step SFT probe tracking task loss vs. held-out base perplexity retention."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.analysis.quant_eval import evaluate_cross_entropy_nats


def generate_synthetic_sft_examples(num_examples: int = 64, seed: int = 101) -> list[dict[str, str]]:
    """Generate lightweight arithmetic/QA SFT examples for local Stage 0A probing."""
    import random

    rng = random.Random(seed)
    examples: list[dict[str, str]] = []
    for _ in range(num_examples):
        a = rng.randint(1, 30)
        b = rng.randint(1, 30)
        op = rng.choice(["+", "-", "*"])
        ans = a + b if op == "+" else (a - b if op == "-" else a * b)
        examples.append(
            {
                "prompt": f"Question: Compute {a} {op} {b}.\nAnswer:",
                "completion": f" {ans}\n",
            }
        )
    return examples


def run_sft_probe(
    base_model: nn.Module,
    tokenizer,
    heldout_eval_batches: list[dict[str, torch.Tensor]],
    sft_examples: list[dict[str, str]] | None = None,
    steps: int = 20,
    lr: float = 2e-5,
    batch_size: int = 4,
    max_length: int = 128,
) -> dict[str, Any]:
    """Run fixed-step SFT on a copy of base_model and measure task loss vs. held-out PPL retention."""
    model = copy.deepcopy(base_model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if sft_examples is None:
        sft_examples = generate_synthetic_sft_examples(num_examples=max(steps * batch_size, 32))

    pre_heldout_nats = evaluate_cross_entropy_nats(model, heldout_eval_batches)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    task_losses: list[float] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    for step in range(steps):
        batch_items = [
            sft_examples[(step * batch_size + i) % len(sft_examples)]
            for i in range(batch_size)
        ]
        input_ids_list: list[list[int]] = []
        label_list: list[list[int]] = []
        for item in batch_items:
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            c_ids = tokenizer.encode(item["completion"], add_special_tokens=False)
            full = (p_ids + c_ids)[:max_length]
            lbl = ([-100] * len(p_ids) + c_ids)[:max_length]
            if len(full) < 2:
                continue
            input_ids_list.append(full)
            label_list.append(lbl)

        if not input_ids_list:
            continue
        max_l = max(len(x) for x in input_ids_list)
        inp_tensor = torch.full((len(input_ids_list), max_l), pad_id, dtype=torch.long, device=device)
        lbl_tensor = torch.full((len(input_ids_list), max_l), -100, dtype=torch.long, device=device)
        for row_idx, (inp_row, lbl_row) in enumerate(zip(input_ids_list, label_list)):
            inp_tensor[row_idx, : len(inp_row)] = torch.tensor(inp_row, dtype=torch.long, device=device)
            lbl_tensor[row_idx, : len(lbl_row)] = torch.tensor(lbl_row, dtype=torch.long, device=device)

        if int((lbl_tensor[:, 1:] != -100).sum().item()) == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=inp_tensor).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = lbl_tensor[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        loss.backward()
        optimizer.step()
        task_losses.append(float(loss.item()))

    post_heldout_nats = evaluate_cross_entropy_nats(model, heldout_eval_batches)
    return {
        "steps": steps,
        "initial_task_loss": task_losses[0] if task_losses else math.nan,
        "final_task_loss": task_losses[-1] if task_losses else math.nan,
        "mean_task_loss": sum(task_losses) / max(len(task_losses), 1),
        "pre_heldout_nats": pre_heldout_nats,
        "post_heldout_nats": post_heldout_nats,
        "retention_delta_nats": post_heldout_nats - pre_heldout_nats,
        "pre_heldout_ppl": math.exp(min(pre_heldout_nats, 20.0)),
        "post_heldout_ppl": math.exp(min(post_heldout_nats, 20.0)),
    }
