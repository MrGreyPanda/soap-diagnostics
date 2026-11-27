"""INT4 (RTN + GPTQ) & FP8 quantization evaluation, Δ_pair (nats), and V->O rotation controls."""

from __future__ import annotations

import copy
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_weight_rtn(weight: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Symmetric per-group Round-To-Nearest (RTN) fake quantization."""
    w = weight.detach().float()
    d_out, d_in = w.shape
    qmax = (1 << (bits - 1)) - 1
    if group_size <= 0 or group_size >= d_in:
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / float(qmax)
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return (q * scale).to(weight.dtype)

    pad = (group_size - (d_in % group_size)) % group_size
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    wg = w_pad.view(d_out, -1, group_size)
    scale = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / float(qmax)
    qg = torch.clamp(torch.round(wg / scale), -qmax, qmax) * scale
    return qg.view(d_out, -1)[:, :d_in].to(weight.dtype)


def quantize_weight_fp8_sim(weight: torch.Tensor) -> torch.Tensor:
    """Simulate E4M3 FP8 per-channel quantization (3-bit mantissa rounding + clamping)."""
    w = weight.detach().float()
    if hasattr(torch, "float8_e4m3fn"):
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        w_scaled = (w / scale).clamp(-448.0, 448.0)
        q = w_scaled.to(torch.float8_e4m3fn).float() * scale
        return q.to(weight.dtype)
    return quantize_weight_rtn(weight, bits=8, group_size=-1)


def quantize_weight_gptq_diag(
    weight: torch.Tensor,
    hessian_xx: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    damp_percent: float = 0.01,
    blocksize: int = 64,
) -> torch.Tensor:
    """GPTQ Cholesky Hessian-compensated quantization (Frantar et al., ICLR 2023)."""
    W = weight.detach().float().clone()
    H = hessian_xx.detach().float().clone()
    d_in = W.shape[1]
    qmax = (1 << (bits - 1)) - 1

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = damp_percent * torch.mean(torch.diag(H)).clamp_min(1e-8)
    diag_idx = torch.arange(d_in, device=H.device)
    H[diag_idx, diag_idx] += damp

    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        return quantize_weight_rtn(weight, bits=bits, group_size=group_size)

    Q = torch.zeros_like(W)
    for i1 in range(0, d_in, blocksize):
        i2 = min(i1 + blocksize, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w_col = W1[:, i]
            d_inv = Hinv1[i, i].clamp_min(1e-8)
            if group_size > 0 and col_idx % group_size == 0:
                g_end = min(col_idx + group_size, d_in)
                g_scale = W[:, col_idx:g_end].abs().amax(dim=1).clamp_min(1e-8) / float(qmax)
            elif col_idx == 0:
                g_scale = W.abs().amax(dim=1).clamp_min(1e-8) / float(qmax)

            q_col = torch.clamp(torch.round(w_col / g_scale), -qmax, qmax) * g_scale
            Q1[:, i] = q_col
            err = (w_col - q_col) / d_inv
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        Q[:, i1:i2] = Q1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q.to(weight.dtype)


@torch.no_grad()
def collect_input_hessians_and_activation_stats(
    model: nn.Module,
    calib_batches: Iterable[dict[str, torch.Tensor]],
    max_batches: int = 128,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, float]]]:
    """Collect X^T X input Hessians and single-layer outlier metrics (Kurtosis, MMR, L2) for baselines."""
    model.eval()
    target_mods: dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name:
            target_mods[name] = mod

    xtx: dict[str, torch.Tensor] = {
        name: torch.zeros(mod.in_features, mod.in_features, device=mod.weight.device, dtype=torch.float32)
        for name, mod in target_mods.items()
    }
    act_stats: dict[str, dict[str, float]] = {
        name: {"sum_abs": 0.0, "max_abs": 0.0, "sum_sq": 0.0, "sum_quad": 0.0, "count": 0.0}
        for name in target_mods
    }

    hooks = []
    for name, mod in target_mods.items():
        def _make_hook(mod_name: str):
            def _hook(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                xtx[mod_name].add_(x.T @ x)
                st = act_stats[mod_name]
                abs_x = x.abs()
                st["sum_abs"] += float(abs_x.sum().item())
                st["max_abs"] = max(st["max_abs"], float(abs_x.max().item()))
                sq = x.square()
                st["sum_sq"] += float(sq.sum().item())
                st["sum_quad"] += float(sq.square().sum().item())
                st["count"] += float(x.numel())
            return _hook
        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    n_tokens = 0
    for idx, batch in enumerate(calib_batches):
        if idx >= max_batches:
            break
        inp_ids = batch["input_ids"]
        n_tokens += inp_ids.numel()
        model(input_ids=inp_ids)

    for h in hooks:
        h.remove()

    baselines: dict[str, dict[str, float]] = {}
    for name, mod in target_mods.items():
        if n_tokens > 0:
            xtx[name].div_(float(n_tokens))
        st = act_stats[name]
        cnt = max(st["count"], 1.0)
        mean_abs = st["sum_abs"] / cnt
        mean_sq = st["sum_sq"] / cnt
        mean_quad = st["sum_quad"] / cnt
        act_mmr = st["max_abs"] / max(mean_abs, 1e-12)
        act_kurt = mean_quad / max(mean_sq * mean_sq, 1e-24)

        w = mod.weight.detach().float()
        w_abs = w.abs()
        w_mmr = float((w_abs.max() / w_abs.mean().clamp_min(1e-12)).item())
        w_var = w.square().mean().clamp_min(1e-24)
        w_kurt = float((w.pow(4).mean() / (w_var * w_var)).item())
        baselines[name] = {
            "weight_frob": float(w.norm().item()),
            "weight_mmr": w_mmr,
            "weight_kurtosis": w_kurt,
            "act_l2_rms": float(mean_sq ** 0.5),
            "act_mmr": float(act_mmr),
            "act_kurtosis": float(act_kurt),
        }
    return xtx, baselines


@torch.no_grad()
def evaluate_cross_entropy_nats(
    model: nn.Module,
    eval_batches: list[dict[str, torch.Tensor]],
) -> float:
    """Compute exact token-averaged cross-entropy loss in nats."""
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    for batch in eval_batches:
        inp = batch["input_ids"].to(device)
        lbl = batch["labels"].to(device)
        logits = model(input_ids=inp).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = lbl[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_loss += float(loss_sum.item())
        total_tokens += int(shift_labels.numel())
    return total_loss / float(max(total_tokens, 1))


def apply_vo_orthogonal_rotation(model: nn.Module, seed: int = 1234) -> nn.Module:
    """Apply isolated per-head random orthogonal rotation Q on V -> O (output-preserving)."""
    rotated = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for layer in rotated.model.layers:
            attn = layer.self_attn
            d_h = attn.head_dim
            num_h = attn.config.num_attention_heads
            num_kv = getattr(attn.config, "num_key_value_heads", num_h)
            if num_h != num_kv:
                # For GQA, tie rotation within each KV group
                kv_qs = [
                    torch.linalg.qr(torch.randn(d_h, d_h, generator=gen))[0]
                    for _ in range(num_kv)
                ]
                group = num_h // num_kv
                Q_v = torch.block_diag(*kv_qs).to(device=attn.v_proj.weight.device, dtype=torch.float32)
                Q_o = torch.block_diag(*[kv_qs[h // group] for h in range(num_h)]).to(
                    device=attn.o_proj.weight.device, dtype=torch.float32
                )
            else:
                hs = [torch.linalg.qr(torch.randn(d_h, d_h, generator=gen))[0] for _ in range(num_h)]
                Q_v = torch.block_diag(*hs).to(device=attn.v_proj.weight.device, dtype=torch.float32)
                Q_o = Q_v

            attn.v_proj.weight.copy_((Q_v @ attn.v_proj.weight.float()).to(attn.v_proj.weight.dtype))
            attn.o_proj.weight.copy_((attn.o_proj.weight.float() @ Q_o.T).to(attn.o_proj.weight.dtype))
    return rotated


def _quantize_module_group(
    model: nn.Module,
    mod_names: list[str],
    method: str,
    xtx: dict[str, torch.Tensor] | None,
    group_size: int = 128,
) -> dict[str, torch.Tensor]:
    originals: dict[str, torch.Tensor] = {}
    mod_map = dict(model.named_modules())
    with torch.no_grad():
        for name in mod_names:
            mod = mod_map[name]
            originals[name] = mod.weight.detach().clone()
            if method == "int4_rtn":
                q = quantize_weight_rtn(mod.weight, bits=4, group_size=group_size)
            elif method == "int4_gptq":
                assert xtx is not None and name in xtx
                q = quantize_weight_gptq_diag(mod.weight, xtx[name], bits=4, group_size=group_size)
            elif method == "fp8":
                q = quantize_weight_fp8_sim(mod.weight)
            else:
                raise ValueError(f"Unknown quantization method: {method}")
            mod.weight.copy_(q)
    return originals


def _restore_module_group(model: nn.Module, originals: dict[str, torch.Tensor]) -> None:
    mod_map = dict(model.named_modules())
    with torch.no_grad():
        for name, w in originals.items():
            mod_map[name].weight.copy_(w)


def run_ptq_evaluation(
    model: nn.Module,
    calib_batches: list[dict[str, torch.Tensor]],
    probe_batches: list[dict[str, torch.Tensor]],
    methods: tuple[str, ...] = ("int4_rtn", "int4_gptq", "fp8"),
    group_size: int = 128,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Run full-model, blockwise (Attn vs. MLP), and optional pairwise Δ_pair(l, l+1) PTQ evaluation in nats."""
    num_layers = int(model.config.num_hidden_layers)
    base_loss_nats = evaluate_cross_entropy_nats(model, probe_batches)
    xtx, layer_baselines = collect_input_hessians_and_activation_stats(
        model, calib_batches, max_batches=len(calib_batches)
    )

    attn_mods = [f"model.layers.{l}.self_attn.{p}" for l in range(num_layers) for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
    mlp_mods = [f"model.layers.{l}.mlp.{p}" for l in range(num_layers) for p in ("gate_proj", "up_proj", "down_proj")]

    results: dict[str, Any] = {
        "base_loss_nats": base_loss_nats,
        "base_ppl": float(torch.exp(torch.tensor(min(base_loss_nats, 20.0))).item()),
        "layer_baselines": layer_baselines,
        "methods": {},
    }

    for method in methods:
        # Full model, all-Attn, all-MLP
        orig = _quantize_module_group(model, attn_mods + mlp_mods, method, xtx, group_size)
        full_loss = evaluate_cross_entropy_nats(model, probe_batches)
        _restore_module_group(model, orig)

        orig = _quantize_module_group(model, attn_mods, method, xtx, group_size)
        attn_loss = evaluate_cross_entropy_nats(model, probe_batches)
        _restore_module_group(model, orig)

        orig = _quantize_module_group(model, mlp_mods, method, xtx, group_size)
        mlp_loss = evaluate_cross_entropy_nats(model, probe_batches)
        _restore_module_group(model, orig)

        single_deltas: dict[str, float] = {}
        pairwise: list[dict[str, Any]] = []
        if not summary_only:
            # Subblock drops & pairwise Δ_pair(l, l+1) in nats
            subblocks: list[tuple[str, list[str]]] = []
            for l in range(num_layers):
                subblocks.append(
                    (f"L{l}_attn", [f"model.layers.{l}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj", "o_proj")])
                )
                subblocks.append(
                    (f"L{l}_mlp", [f"model.layers.{l}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")])
                )

            for bname, mods in subblocks:
                o = _quantize_module_group(model, mods, method, xtx, group_size)
                single_deltas[bname] = evaluate_cross_entropy_nats(model, probe_batches) - base_loss_nats
                _restore_module_group(model, o)

            for idx in range(len(subblocks) - 1):
                b1, mods1 = subblocks[idx]
                b2, mods2 = subblocks[idx + 1]
                o = _quantize_module_group(model, mods1 + mods2, method, xtx, group_size)
                joint_delta = evaluate_cross_entropy_nats(model, probe_batches) - base_loss_nats
                _restore_module_group(model, o)
                delta_pair = joint_delta - (single_deltas[b1] + single_deltas[b2])
                pairwise.append(
                    {
                        "pair": f"{b1}->{b2}",
                        "delta_1_nats": single_deltas[b1],
                        "delta_2_nats": single_deltas[b2],
                        "joint_delta_nats": joint_delta,
                        "delta_pair_nats": delta_pair,
                    }
                )

        results["methods"][method] = {
            "full_delta_nats": full_loss - base_loss_nats,
            "attn_delta_nats": attn_loss - base_loss_nats,
            "mlp_delta_nats": mlp_loss - base_loss_nats,
            "single_subblock_deltas_nats": single_deltas,
            "pairwise_nats": pairwise,
        }
    return results
