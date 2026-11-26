"""Scale-invariant spectral metrics and Olmo2 four-interface curvature coupling."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _sym_fp32(mat: torch.Tensor) -> torch.Tensor:
    m = mat.detach().float()
    return 0.5 * (m + m.T)


def spectral_summary(evals: torch.Tensor, eps: float = 1e-30) -> dict[str, float]:
    """Compute scale-invariant spectral summaries from non-negative eigenvalues."""
    ev = evals.detach().float().clamp_min(0.0)
    ev, _ = torch.sort(ev, descending=True)
    d = ev.numel()
    tr = ev.sum().clamp_min(eps)
    p = ev / tr
    nonzero = p > 0
    entropy = -(p[nonzero] * p[nonzero].log()).sum()
    norm_entropy = entropy / math.log(max(d, 2))
    erank = torch.exp(entropy)
    pr = (tr * tr) / ev.square().sum().clamp_min(eps)
    top1_frac = ev[0] / tr
    top8_frac = ev[: min(8, d)].sum() / tr
    bottom_half_frac = ev[d // 2 :].sum() / tr
    return {
        "dim": float(d),
        "spectral_entropy_norm": float(norm_entropy.item()),
        "erank": float(erank.item()),
        "pr": float(pr.item()),
        "pr_ratio": float(pr.item() / float(d)),
        "top1_frac": float(top1_frac.item()),
        "top8_frac": float(top8_frac.item()),
        "bottom_half_frac": float(bottom_half_frac.item()),
    }


def excess_overlap(
    L_A: torch.Tensor,
    R_B: torch.Tensor,
    eps: float = 1e-8,
    isotropic_pr_ratio_limit: float = 0.95,
) -> dict[str, float]:
    """Compute C^Frob, exact Haar null C^rand, C^excess, and analytical O(d) z_Haar."""
    A = _sym_fp32(L_A)
    B = _sym_fp32(R_B)
    assert A.shape == B.shape and A.ndim == 2 and A.shape[0] == A.shape[1], (
        f"Expected matching square matrices, got {tuple(A.shape)} and {tuple(B.shape)}"
    )
    d = A.shape[0]

    tr_A = torch.trace(A)
    tr_B = torch.trace(B)
    if tr_A <= eps or tr_B <= eps:
        return {
            "c_frob": 0.0,
            "c_rand": 1.0,
            "c_excess": 0.0,
            "z_haar": 0.0,
            "sigma_haar": 0.0,
            "pr_A": 0.0,
            "pr_B": 0.0,
            "near_isotropic": 1.0,
        }

    A_hat = A / tr_A
    B_hat = B / tr_B
    norm_A_sq = A_hat.square().sum().clamp_min(1e-30)
    norm_B_sq = B_hat.square().sum().clamp_min(1e-30)
    norm_A = torch.sqrt(norm_A_sq)
    norm_B = torch.sqrt(norm_B_sq)

    # Since A_hat, B_hat are symmetric, tr(A_hat @ B_hat) == sum(A_hat * B_hat) in O(d^2)
    c_frob = float(((A_hat * B_hat).sum() / (norm_A * norm_B)).clamp(0.0, 1.0).item())
    pr_A = float((1.0 / norm_A_sq).item())
    pr_B = float((1.0 / norm_B_sq).item())
    c_rand = float(math.sqrt(max(pr_A * pr_B, 0.0)) / float(d))

    near_iso = float((c_rand > isotropic_pr_ratio_limit))
    c_excess = float((c_frob - c_rand) / max(1.0 - c_rand, eps))

    # Exact analytical Haar O(d) variance via centered Frobenius norms
    eye_over_d = torch.eye(d, device=A_hat.device, dtype=torch.float32) / float(d)
    A_c_sq = (A_hat - eye_over_d).square().sum()
    B_c_sq = (B_hat - eye_over_d).square().sum()
    if d > 1:
        var_haar = (
            (2.0 / float((d - 1) * (d + 2)))
            * (A_c_sq / norm_A_sq).item()
            * (B_c_sq / norm_B_sq).item()
        )
    else:
        var_haar = 0.0
    sigma_haar = math.sqrt(max(var_haar, 1e-30))
    z_haar = float((c_frob - c_rand) / sigma_haar) if var_haar > 0.0 else 0.0

    return {
        "c_frob": c_frob,
        "c_rand": c_rand,
        "c_excess": c_excess,
        "z_haar": z_haar,
        "sigma_haar": sigma_haar,
        "pr_A": pr_A,
        "pr_B": pr_B,
        "near_isotropic": near_iso,
    }


def principal_angle_overlap(Q_out_k: torch.Tensor, Q_in_k: torch.Tensor) -> float:
    """Compute top-k principal-angle subspace overlap C^PA_k = (1/k) ||Q_out^T Q_in||_F^2."""
    q1 = Q_out_k.detach().float()
    q2 = Q_in_k.detach().float()
    assert q1.shape == q2.shape and q1.ndim == 2
    k = q1.shape[1]
    return float(((q1.T @ q2).square().sum() / float(k)).item())


def rope_rotary_pair_overlap(L_Q_head: torch.Tensor, L_K_head: torch.Tensor) -> float:
    """RoPE-invariant 2x2 rotary-pair energy alignment for Olmo2 rotate_half (m, m + d_h//2)."""
    A = _sym_fp32(L_Q_head)
    B = _sym_fp32(L_K_head)
    d_h = A.shape[0]
    half = d_h // 2
    dA = torch.diag(A)
    dB = torch.diag(B)
    pair_A = dA[:half] + dA[half : 2 * half]
    pair_B = dB[:half] + dB[half : 2 * half]
    denom = (pair_A.norm() * pair_B.norm()).clamp_min(1e-30)
    c_pair = float((pair_A @ pair_B / denom).clamp(0.0, 1.0).item())
    # Excess over uniform pair-energy baseline
    pr_A = float(((pair_A.sum() ** 2) / pair_A.square().sum().clamp_min(1e-30)).item())
    pr_B = float(((pair_B.sum() ** 2) / pair_B.square().sum().clamp_min(1e-30)).item())
    c_rand = math.sqrt(max(pr_A * pr_B, 0.0)) / float(max(half, 1))
    return float((c_pair - c_rand) / max(1.0 - c_rand, 1e-8))


def unscale_rmsnorm_grad_cov(L_mat: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Map pre-RMSNorm gradient covariance L_A into post-norm coordinates via D_gamma^{-1} L_A D_gamma^{-1}."""
    L = _sym_fp32(L_mat)
    g = gamma.detach().float().to(L.device)
    safe_g = torch.where(g >= 0, g.clamp_min(eps), g.clamp_max(-eps))
    inv_g = 1.0 / safe_g
    return L * (inv_g.unsqueeze(1) * inv_g.unsqueeze(0))


def pullback_rmsnorm_input_cov(R_mat: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Pull downstream sensitivity R_B back across RMSNorm into pre-norm space via D_gamma R_B D_gamma."""
    R = _sym_fp32(R_mat)
    g = gamma.detach().float().to(R.device)
    return R * (g.unsqueeze(1) * g.unsqueeze(0))


def _diag_corr_and_offdiag(L_mat: torch.Tensor, R_mat: torch.Tensor) -> tuple[float, float]:
    dL = torch.diag(_sym_fp32(L_mat))
    dR = torch.diag(_sym_fp32(R_mat))
    dL_c = dL - dL.mean()
    dR_c = dR - dR.mean()
    denom = (dL_c.norm() * dR_c.norm()).clamp_min(1e-30)
    corr = float((dL_c @ dR_c / denom).item()) if denom > 1e-29 else 0.0

    R_sym = _sym_fp32(R_mat)
    total_sq = R_sym.square().sum().clamp_min(1e-30)
    diag_sq = dR.square().sum()
    off_diag_frac = float((1.0 - diag_sq / total_sq).clamp(0.0, 1.0).item())
    return corr, off_diag_frac


def compute_olmo2_interface_metrics(
    model: nn.Module,
    curvatures: dict[str, dict[str, Any]],
    activation_covs: dict[str, torch.Tensor] | None = None,
    lags: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Compute cross-layer & intra-block curvature coupling across Olmo2's four interfaces."""
    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(cfg.hidden_size // num_heads)
    kv_group_size = max(num_heads // num_kv_heads, 1)

    def _get(layer_idx: int, submod: str, proj: str, key: str) -> torch.Tensor | None:
        name = f"model.layers.{layer_idx}.{submod}.{proj}"
        entry = curvatures.get(name)
        if entry is None:
            return None
        return entry.get(key)

    per_layer: list[dict[str, float]] = []
    for l in range(num_layers):
        layer_obj = model.model.layers[l]
        row: dict[str, float] = {"layer": float(l)}

        L_Q = _get(l, "self_attn", "q_proj", "L_out")
        L_K = _get(l, "self_attn", "k_proj", "L_out")
        L_V = _get(l, "self_attn", "v_proj", "L_out")
        R_O = _get(l, "self_attn", "o_proj", "R_in")
        L_O = _get(l, "self_attn", "o_proj", "L_out")
        R_gate = _get(l, "mlp", "gate_proj", "R_in")
        R_up = _get(l, "mlp", "up_proj", "R_in")
        L_gate = _get(l, "mlp", "gate_proj", "L_out")
        L_up = _get(l, "mlp", "up_proj", "L_out")
        R_down = _get(l, "mlp", "down_proj", "R_in")
        L_down = _get(l, "mlp", "down_proj", "L_out")

        # 1. Peri-Norm Residual Boundary: W_O^(l) -> post_attention_layernorm -> W_gate/up^(l)
        if L_O is not None and R_up is not None:
            gamma_attn = layer_obj.post_attention_layernorm.weight
            row["attn_to_up_raw"] = excess_overlap(L_O, R_up)["c_excess"]
            row["attn_to_up_unscaled"] = excess_overlap(unscale_rmsnorm_grad_cov(L_O, gamma_attn), R_up)["c_excess"]
            row["attn_to_up_rq2_pullback"] = excess_overlap(L_O, pullback_rmsnorm_input_cov(R_up, gamma_attn))["c_excess"]
        if L_O is not None and R_gate is not None:
            gamma_attn = layer_obj.post_attention_layernorm.weight
            row["attn_to_gate_raw"] = excess_overlap(L_O, R_gate)["c_excess"]
            row["attn_to_gate_unscaled"] = excess_overlap(unscale_rmsnorm_grad_cov(L_O, gamma_attn), R_gate)["c_excess"]

        # 1b. Peri-Norm Residual Boundary: W_down^(l) -> post_feedforward_layernorm -> W_Q/K/V^(l+1)
        if l + 1 < num_layers and L_down is not None:
            gamma_ffn = layer_obj.post_feedforward_layernorm.weight
            L_down_unscaled = unscale_rmsnorm_grad_cov(L_down, gamma_ffn)
            for nxt_proj in ("q_proj", "k_proj", "v_proj"):
                R_nxt = _get(l + 1, "self_attn", nxt_proj, "R_in")
                if R_nxt is not None:
                    row[f"ffn_to_next_{nxt_proj}_raw"] = excess_overlap(L_down, R_nxt)["c_excess"]
                    row[f"ffn_to_next_{nxt_proj}_unscaled"] = excess_overlap(L_down_unscaled, R_nxt)["c_excess"]
                    row[f"ffn_to_next_{nxt_proj}_rq2_pullback"] = excess_overlap(
                        L_down, pullback_rmsnorm_input_cov(R_nxt, gamma_ffn)
                    )["c_excess"]

        # 2. Intra-Attention: QK (with q_norm/k_norm + GQA + RoPE pair check) & VO + cross-head R_O energy
        if L_Q is not None and L_K is not None:
            q_gamma = getattr(layer_obj.self_attn, "q_norm", None)
            k_gamma = getattr(layer_obj.self_attn, "k_norm", None)
            L_Q_u = unscale_rmsnorm_grad_cov(L_Q, q_gamma.weight) if q_gamma is not None else _sym_fp32(L_Q)
            L_K_u = unscale_rmsnorm_grad_cov(L_K, k_gamma.weight) if k_gamma is not None else _sym_fp32(L_K)
            L_Q_r = _sym_fp32(L_Q)
            L_K_r = _sym_fp32(L_K)

            qk_u_vals, qk_r_vals, qk_rope_vals = [], [], []
            for h in range(num_heads):
                kv_h = h // kv_group_size
                qs, qe = h * head_dim, (h + 1) * head_dim
                ks, ke = kv_h * head_dim, (kv_h + 1) * head_dim
                qk_u_vals.append(excess_overlap(L_Q_u[qs:qe, qs:qe], L_K_u[ks:ke, ks:ke])["c_excess"])
                qk_r_vals.append(excess_overlap(L_Q_r[qs:qe, qs:qe], L_K_r[ks:ke, ks:ke])["c_excess"])
                qk_rope_vals.append(rope_rotary_pair_overlap(L_Q_u[qs:qe, qs:qe], L_K_u[ks:ke, ks:ke]))
            row["qk_unscaled"] = float(sum(qk_u_vals) / len(qk_u_vals))
            row["qk_raw"] = float(sum(qk_r_vals) / len(qk_r_vals))
            row["qk_rope_pair"] = float(sum(qk_rope_vals) / len(qk_rope_vals))

        if L_V is not None and R_O is not None:
            L_V_s = _sym_fp32(L_V)
            R_O_s = _sym_fp32(R_O)
            vo_vals = []
            intra_sq = 0.0
            for h in range(num_heads):
                kv_h = h // kv_group_size
                os_, oe = h * head_dim, (h + 1) * head_dim
                vs, ve = kv_h * head_dim, (kv_h + 1) * head_dim
                r_block = R_O_s[os_:oe, os_:oe]
                intra_sq += float(r_block.square().sum().item())
                vo_vals.append(excess_overlap(L_V_s[vs:ve, vs:ve], r_block)["c_excess"])
            row["vo_coupling"] = float(sum(vo_vals) / len(vo_vals))
            total_ro_sq = float(R_O_s.square().sum().clamp_min(1e-30).item())
            row["r_o_intra_head_energy_frac"] = float(intra_sq / total_ro_sq)

        # 3. Intra-MLP SwiGLU (subspace + coordinate diagonal/off-diagonal)
        if L_up is not None and R_down is not None:
            row["swiglu_up_to_down"] = excess_overlap(L_up, R_down)["c_excess"]
            corr_up, off_frac = _diag_corr_and_offdiag(L_up, R_down)
            row["swiglu_up_diag_corr"] = corr_up
            row["r_down_off_diag_energy_frac"] = off_frac
        if L_gate is not None and R_down is not None:
            row["swiglu_gate_to_down"] = excess_overlap(L_gate, R_down)["c_excess"]
            corr_gate, _ = _diag_corr_and_offdiag(L_gate, R_down)
            row["swiglu_gate_diag_corr"] = corr_gate

        # Optional Activation PCA control
        if activation_covs is not None:
            cov_a = activation_covs.get(f"layer_{l}_out")
            cov_b = activation_covs.get(f"layer_{l + 1}_in")
            if cov_a is not None and cov_b is not None:
                row["activation_pca_coupling"] = excess_overlap(cov_a, cov_b)["c_excess"]

        per_layer.append(row)

    # 4. Lag-k Residual-Stream Control: W_down^(l) -> W_Q^(l+k)
    lag_summary: dict[str, float] = {}
    for k in lags:
        raw_vals, unscaled_vals = [], []
        for l in range(num_layers - k):
            L_down = _get(l, "mlp", "down_proj", "L_out")
            R_q_k = _get(l + k, "self_attn", "q_proj", "R_in")
            if L_down is None or R_q_k is None:
                continue
            gamma_ffn = model.model.layers[l].post_feedforward_layernorm.weight
            raw_vals.append(excess_overlap(L_down, R_q_k)["c_excess"])
            unscaled_vals.append(excess_overlap(unscale_rmsnorm_grad_cov(L_down, gamma_ffn), R_q_k)["c_excess"])
        if raw_vals:
            lag_summary[f"lag_{k}_raw"] = float(sum(raw_vals) / len(raw_vals))
            lag_summary[f"lag_{k}_unscaled"] = float(sum(unscaled_vals) / len(unscaled_vals))

    # Aggregate global means across layers
    summary: dict[str, float] = {}
    all_keys = {k for r in per_layer for k in r if k != "layer"}
    for key in sorted(all_keys):
        vals = [r[key] for r in per_layer if key in r]
        if vals:
            summary[f"mean_{key}"] = float(sum(vals) / len(vals))
    summary.update(lag_summary)
    return {"per_layer": per_layer, "summary": summary}
