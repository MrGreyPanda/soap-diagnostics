"""Instrumented SOAP wrapper with explicit axis metadata, AdamW routing, and fp32 spectral extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn as nn

from src.optim.soap import SOAP

TARGET_PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LinearParamMeta:
    """Explicit shape and preconditioning metadata for a tracked nn.Linear weight."""

    module_name: str
    layer_idx: int
    proj_name: str
    axis_out_dim: int
    axis_in_dim: int
    is_preconditioned_out: bool
    is_preconditioned_in: bool


def parse_layer_and_proj(module_name: str) -> tuple[int, str] | None:
    """Extract (layer_idx, proj_name) for Olmo2DecoderLayer linear projections."""
    match = re.search(r"(?:^|\.)layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$", module_name)
    if not match:
        return None
    layer_idx = int(match.group(1))
    proj_name = match.group(2)
    if proj_name not in TARGET_PROJECTIONS:
        return None
    return layer_idx, proj_name


def partition_model_parameters(
    model: nn.Module,
    max_precond_dim: int = 10000,
) -> tuple[list[tuple[nn.Parameter, LinearParamMeta]], list[nn.Parameter], list[nn.Parameter]]:
    """Partition model parameters into tracked 2D hidden linear weights vs. AdamW-routed weights.

    Embeddings, lm_head, and all 1D weights (including RMSNorm weights and biases) are routed to AdamW.
    """
    tracked_2d: list[tuple[nn.Parameter, LinearParamMeta]] = []
    other_2d_or_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []

    tracked_param_ids: set[int] = set()
    for mod_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(tok in mod_name for tok in ("lm_head", "embed_tokens")):
            continue
        parsed = parse_layer_and_proj(mod_name)
        if parsed is None:
            continue
        layer_idx, proj_name = parsed
        w = module.weight
        if not w.requires_grad:
            continue
        assert w.ndim == 2, f"Expected 2D weight for {mod_name}, got shape {tuple(w.shape)}"
        assert w.shape == (module.out_features, module.in_features), (
            f"Axis convention violation in {mod_name}: weight shape {tuple(w.shape)} != "
            f"(out={module.out_features}, in={module.in_features})"
        )
        meta = LinearParamMeta(
            module_name=mod_name,
            layer_idx=layer_idx,
            proj_name=proj_name,
            axis_out_dim=module.out_features,
            axis_in_dim=module.in_features,
            is_preconditioned_out=module.out_features <= max_precond_dim,
            is_preconditioned_in=module.in_features <= max_precond_dim,
        )
        tracked_2d.append((w, meta))
        tracked_param_ids.add(id(w))
        if module.bias is not None and module.bias.requires_grad:
            adamw_no_decay.append(module.bias)
            tracked_param_ids.add(id(module.bias))

    seen_param_ids = set(tracked_param_ids)
    for param_name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_param_ids:
            continue
        seen_param_ids.add(id(param))
        if param.ndim < 2 or "norm" in param_name or "bias" in param_name:
            adamw_no_decay.append(param)
        else:
            # embed_tokens, lm_head, or any non-projection 2D tensor
            other_2d_or_decay.append(param)

    return tracked_2d, other_2d_or_decay, adamw_no_decay


class InstrumentedSOAP:
    """Wraps nikhilvyas/SOAP for hidden 2D projections and hybrid AdamW for embeddings/1D norms."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 6e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        precondition_frequency: int = 10,
        max_precond_dim: int = 10000,
    ) -> None:
        self.model = model
        self.max_precond_dim = max_precond_dim
        tracked_2d, adamw_decay, adamw_no_decay = partition_model_parameters(
            model, max_precond_dim=max_precond_dim
        )
        if not tracked_2d:
            raise ValueError("No Olmo2DecoderLayer linear projections found for SOAP tracking.")

        self.tracked_params: list[tuple[nn.Parameter, LinearParamMeta]] = tracked_2d
        self.meta_by_param_id: dict[int, LinearParamMeta] = {
            id(p): meta for p, meta in tracked_2d
        }

        soap_params = [p for p, _ in tracked_2d]
        self.soap = SOAP(
            soap_params,
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            merge_dims=False,
            precondition_1d=False,
        )

        adamw_groups: list[dict[str, Any]] = []
        if adamw_decay:
            adamw_groups.append({"params": adamw_decay, "weight_decay": weight_decay})
        if adamw_no_decay:
            adamw_groups.append({"params": adamw_no_decay, "weight_decay": 0.0})
        self.adamw = (
            torch.optim.AdamW(adamw_groups, lr=lr, betas=betas, eps=eps)
            if adamw_groups
            else None
        )

        # Verify no parameter overlap and all 1D norm/embedding params are in AdamW.
        soap_ids = {id(p) for p in soap_params}
        adamw_ids = {
            id(p) for g in (self.adamw.param_groups if self.adamw else []) for p in g["params"]
        }
        assert soap_ids.isdisjoint(adamw_ids), "SOAP and AdamW parameter sets must be disjoint."
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "embed_tokens" in name or "lm_head" in name or "norm" in name:
                assert id(p) not in soap_ids, f"Parameter {name} must route to AdamW, not SOAP."

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups = list(self.soap.param_groups)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        return groups

    def set_lr(self, lr: float) -> None:
        for group in self.soap.param_groups:
            group["lr"] = lr
        if self.adamw is not None:
            for group in self.adamw.param_groups:
                group["lr"] = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.soap.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        self.soap.step()
        if self.adamw is not None:
            self.adamw.step()

    def state_dict(self) -> dict[str, Any]:
        return {
            "soap": self.soap.state_dict(),
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.soap.load_state_dict(state_dict["soap"])
        if self.adamw is not None and state_dict.get("adamw") is not None:
            self.adamw.load_state_dict(state_dict["adamw"])

    @torch.no_grad()
    def extract_curvatures(self) -> dict[str, dict[str, Any]]:
        """Return raw fp32 (L=axis='out', R=axis='in') matrices from SOAP state['GG']."""
        curvatures: dict[str, dict[str, Any]] = {}
        for p, meta in self.tracked_params:
            state = self.soap.state.get(p)
            if not state or "GG" not in state:
                continue
            gg = state["GG"]
            L_out = gg[0].detach().float() if len(gg) > 0 and isinstance(gg[0], torch.Tensor) else None
            R_in = gg[1].detach().float() if len(gg) > 1 and isinstance(gg[1], torch.Tensor) else None
            if L_out is not None:
                assert L_out.shape == (meta.axis_out_dim, meta.axis_out_dim), (
                    f"{meta.module_name}: L_out shape {tuple(L_out.shape)} != "
                    f"({meta.axis_out_dim}, {meta.axis_out_dim})"
                )
            if R_in is not None:
                assert R_in.shape == (meta.axis_in_dim, meta.axis_in_dim), (
                    f"{meta.module_name}: R_in shape {tuple(R_in.shape)} != "
                    f"({meta.axis_in_dim}, {meta.axis_in_dim})"
                )
            curvatures[meta.module_name] = {
                "meta": meta,
                "L_out": L_out,
                "R_in": R_in,
                "Q_out": (
                    state["Q"][0].detach().float()
                    if state.get("Q") is not None and isinstance(state["Q"][0], torch.Tensor)
                    else None
                ),
                "Q_in": (
                    state["Q"][1].detach().float()
                    if state.get("Q") is not None and isinstance(state["Q"][1], torch.Tensor)
                    else None
                ),
            }
        return curvatures

    @torch.no_grad()
    def extract_spectra_and_bases(
        self,
        top_k: int = 64,
        bottom_k: int = 64,
        include_eigvecs: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Run exact fp32 torch.linalg.eigh on logging/milestone steps only."""
        results: dict[str, dict[str, Any]] = {}
        for mod_name, entry in self.extract_curvatures().items():
            out_dict: dict[str, Any] = {"meta": entry["meta"]}
            for axis_key, mat_key in (("out", "L_out"), ("in", "R_in")):
                mat = entry[mat_key]
                if mat is None:
                    continue
                sym = 0.5 * (mat + mat.T)
                evals, evecs = torch.linalg.eigh(sym)
                # Sort descending
                evals = torch.flip(evals, [0]).clamp_min(0.0)
                evecs = torch.flip(evecs, [1])
                d = evals.numel()
                out_dict[f"evals_{axis_key}"] = evals.cpu()
                if include_eigvecs:
                    kt = min(top_k, d)
                    kb = min(bottom_k, d)
                    out_dict[f"top_evecs_{axis_key}"] = evecs[:, :kt].cpu()
                    out_dict[f"bottom_evecs_{axis_key}"] = evecs[:, d - kb :].cpu()
            results[mod_name] = out_dict
        return results
