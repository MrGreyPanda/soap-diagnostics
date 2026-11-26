"""Mandatory Stage 0A mathematical invariance & orientation tests for spectral_metrics."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import Olmo2Config, Olmo2ForCausalLM

from src.analysis.spectral_metrics import (
    compute_olmo2_interface_metrics,
    excess_overlap,
    principal_angle_overlap,
    spectral_summary,
)
from src.optim.frozen_fisher import accumulate_frozen_kronecker_factors


def _make_2layer_olmo2(num_heads: int = 4, num_kv_heads: int = 2) -> Olmo2ForCausalLM:
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=32,
        rms_norm_eps=1e-12,
        tie_word_embeddings=True,
    )
    return Olmo2ForCausalLM(cfg).float()


def _lm_loss(model: Olmo2ForCausalLM, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"]).logits
    return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), batch["labels"][:, 1:].reshape(-1))


def _random_orthogonal(d: int, generator: torch.Generator) -> torch.Tensor:
    mat = torch.randn(d, d, generator=generator)
    q, _ = torch.linalg.qr(mat)
    return q


def test_bilinear_scale_invariance() -> None:
    torch.manual_seed(11)
    model = _make_2layer_olmo2(num_heads=4, num_kv_heads=4)
    x = torch.randint(0, 128, (3, 12))
    batch = [{"input_ids": x, "labels": x}]

    with torch.no_grad():
        base_logits = model(input_ids=x).logits.clone()

    curv_base, spec_base = accumulate_frozen_kronecker_factors(
        model, batch, _lm_loss, max_batches=1, top_k=16, bottom_k=16
    )
    iface_base = compute_olmo2_interface_metrics(model, curv_base)

    # Apply exact output-preserving transformations:
    # 1. Scalar bilinear rescaling on V -> O (7.3)
    # 2. Per-head orthogonal rotation on V -> O (W_V -> Q W_V, W_O -> W_O Q^T)
    # 3. Scalar bilinear rescaling on q_norm (3.1) and k_norm (1/3.1)
    # 4. RMSNorm scale absorption across q_norm (W_Q * 5.0), post_attention_layernorm (W_O * 4.0),
    #    and post_feedforward_layernorm (W_down * 4.0)
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            d_h = attn.head_dim
            num_h = attn.config.num_attention_heads
            q_blocks = [_random_orthogonal(d_h, gen) for _ in range(num_h)]
            Q_full = torch.block_diag(*q_blocks)

            attn.v_proj.weight.copy_(7.3 * (Q_full @ attn.v_proj.weight))
            attn.o_proj.weight.copy_((attn.o_proj.weight @ Q_full.T) / 7.3)

            attn.q_norm.weight.mul_(3.1)
            attn.k_norm.weight.div_(3.1)

            attn.q_proj.weight.mul_(5.0)
            attn.o_proj.weight.mul_(4.0)
            layer.mlp.down_proj.weight.mul_(4.0)

        new_logits = model(input_ids=x).logits.clone()

    assert torch.allclose(base_logits, new_logits, atol=1e-4, rtol=1e-4)

    curv_new, spec_new = accumulate_frozen_kronecker_factors(
        model, batch, _lm_loss, max_batches=1, top_k=16, bottom_k=16
    )
    iface_new = compute_olmo2_interface_metrics(model, curv_new)

    for mod_name in spec_base:
        for axis in ("out", "in"):
            s1 = spectral_summary(spec_base[mod_name][f"evals_{axis}"])
            s2 = spectral_summary(spec_new[mod_name][f"evals_{axis}"])
            for k in ("spectral_entropy_norm", "erank", "pr", "top1_frac"):
                rel_diff = abs(s1[k] - s2[k]) / max(abs(s1[k]), 1.0)
                assert rel_diff < 1e-4, f"{mod_name} {axis} {k}: {s1[k]} vs {s2[k]}"

    for key in (
        "mean_vo_coupling",
        "mean_qk_unscaled",
        "mean_attn_to_up_unscaled",
        "mean_ffn_to_next_q_proj_unscaled",
    ):
        v1 = iface_base["summary"][key]
        v2 = iface_new["summary"][key]
        assert abs(v1 - v2) < 1e-5, f"{key} mismatch: {v1} vs {v2}"


def test_axis_orientation_and_haar_null() -> None:
    gen = torch.Generator().manual_seed(7)
    d = 64
    spec = torch.cat([torch.linspace(10.0, 4.0, 4), torch.full((d - 4,), 0.05)])

    # Planted rank-4 alignment: L1 and R2 share top-4 eigenvectors
    U = _random_orthogonal(d, gen)
    L1 = (U * spec.unsqueeze(0)) @ U.T
    R2_aligned = (U * spec.unsqueeze(0)) @ U.T
    res_aligned = excess_overlap(L1, R2_aligned)
    assert res_aligned["c_excess"] > 0.999

    # Haar-random bases with identical spiked spectrum
    V = _random_orthogonal(d, gen)
    R2_rand = (V * spec.unsqueeze(0)) @ V.T
    res_rand = excess_overlap(L1, R2_rand)
    assert abs(res_rand["c_excess"]) < 0.15

    # Verify analytical sigma_haar against empirical Monte Carlo Haar draws
    draws = []
    for _ in range(400):
        Q_mc = _random_orthogonal(d, gen)
        R_mc = (Q_mc * spec.unsqueeze(0)) @ Q_mc.T
        draws.append(excess_overlap(L1, R_mc)["c_frob"])
    emp_std = float(torch.tensor(draws).std(unbiased=True).item())
    ana_std = res_rand["sigma_haar"]
    assert abs(emp_std - ana_std) / ana_std < 0.20, f"emp={emp_std}, ana={ana_std}"

    # Verify top-k principal angle overlap
    assert abs(principal_angle_overlap(U[:, :4], U[:, :4]) - 1.0) < 1e-6


def test_gqa_slicing_and_swiglu() -> None:
    torch.manual_seed(21)
    model = _make_2layer_olmo2(num_heads=4, num_kv_heads=2)
    x = torch.randint(0, 128, (2, 10))
    curv, _ = accumulate_frozen_kronecker_factors(
        model, [{"input_ids": x, "labels": x}], _lm_loss, max_batches=1
    )
    iface = compute_olmo2_interface_metrics(model, curv)
    s = iface["summary"]
    for req_key in (
        "mean_qk_unscaled",
        "mean_qk_rope_pair",
        "mean_vo_coupling",
        "mean_r_o_intra_head_energy_frac",
        "mean_swiglu_up_to_down",
        "mean_swiglu_up_diag_corr",
        "mean_r_down_off_diag_energy_frac",
        "lag_1_unscaled",
    ):
        assert req_key in s and math.isfinite(s[req_key]), f"Missing or non-finite {req_key}"
