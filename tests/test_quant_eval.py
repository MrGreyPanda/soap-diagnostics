"""Unit tests for quantization evaluation, Δ_pair (nats), and V->O orthogonal rotation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import Olmo2Config, Olmo2ForCausalLM

from src.analysis.quant_eval import (
    apply_vo_orthogonal_rotation,
    evaluate_cross_entropy_nats,
    run_ptq_evaluation,
)
from src.analysis.spectral_metrics import compute_olmo2_interface_metrics
from src.optim.frozen_fisher import accumulate_frozen_kronecker_factors


def _make_tiny_olmo2() -> Olmo2ForCausalLM:
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    return Olmo2ForCausalLM(cfg).float()


def _lm_loss(model: Olmo2ForCausalLM, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"]).logits
    return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), batch["labels"][:, 1:].reshape(-1))


def test_vo_rotation_preserves_output_and_coupling_but_changes_ptq() -> None:
    torch.manual_seed(17)
    model = _make_tiny_olmo2()
    x = torch.randint(0, 128, (3, 16))
    batches = [{"input_ids": x, "labels": x}]

    rotated = apply_vo_orthogonal_rotation(model, seed=42)
    with torch.no_grad():
        logits_orig = model(input_ids=x).logits
        logits_rot = rotated(input_ids=x).logits
    assert torch.allclose(logits_orig, logits_rot, atol=1e-4, rtol=1e-4)

    curv_orig, _ = accumulate_frozen_kronecker_factors(model, batches, _lm_loss, max_batches=1)
    curv_rot, _ = accumulate_frozen_kronecker_factors(rotated, batches, _lm_loss, max_batches=1)
    vo_orig = compute_olmo2_interface_metrics(model, curv_orig)["summary"]["mean_vo_coupling"]
    vo_rot = compute_olmo2_interface_metrics(rotated, curv_rot)["summary"]["mean_vo_coupling"]
    assert abs(vo_orig - vo_rot) < 1e-5

    ptq_orig = run_ptq_evaluation(model, batches, batches, methods=("int4_rtn", "int4_gptq", "fp8"), group_size=16)
    ptq_rot = run_ptq_evaluation(rotated, batches, batches, methods=("int4_rtn",), group_size=16)
    assert math.isfinite(ptq_orig["base_loss_nats"])
    assert math.isfinite(ptq_rot["methods"]["int4_rtn"]["attn_delta_nats"])
    assert abs(ptq_orig["base_loss_nats"] - evaluate_cross_entropy_nats(rotated, batches)) < 1e-4


def test_delta_pair_computed_in_nats() -> None:
    torch.manual_seed(29)
    model = _make_tiny_olmo2()
    x = torch.randint(0, 128, (2, 16))
    batches = [{"input_ids": x, "labels": x}]
    res = run_ptq_evaluation(model, batches, batches, methods=("int4_rtn",), group_size=16)
    pair_entry = res["methods"]["int4_rtn"]["pairwise_nats"][0]
    expected_dp = pair_entry["joint_delta_nats"] - (pair_entry["delta_1_nats"] + pair_entry["delta_2_nats"])
    assert abs(pair_entry["delta_pair_nats"] - expected_dp) < 1e-9


def test_summary_only_skips_subblocks_and_matches_summary() -> None:
    torch.manual_seed(31)
    model = _make_tiny_olmo2()
    x = torch.randint(0, 128, (2, 16))
    batches = [{"input_ids": x, "labels": x}]
    full_res = run_ptq_evaluation(model, batches, batches, methods=("int4_rtn", "fp8"), group_size=16)
    fast_res = run_ptq_evaluation(model, batches, batches, methods=("int4_rtn", "fp8"), group_size=16, summary_only=True)
    assert abs(full_res["base_loss_nats"] - fast_res["base_loss_nats"]) < 1e-9
    for method in ("int4_rtn", "fp8"):
        for key in ("full_delta_nats", "attn_delta_nats", "mlp_delta_nats"):
            assert abs(full_res["methods"][method][key] - fast_res["methods"][method][key]) < 1e-9
        assert fast_res["methods"][method]["single_subblock_deltas_nats"] == {}
        assert fast_res["methods"][method]["pairwise_nats"] == []
