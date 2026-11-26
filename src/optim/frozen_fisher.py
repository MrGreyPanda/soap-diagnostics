"""Frozen-checkpoint Kronecker factor accumulator at exact training (B, T) parity."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

from src.optim.soap_instrumented import LinearParamMeta, partition_model_parameters


def accumulate_frozen_kronecker_factors(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    loss_fn: Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor],
    max_batches: int = 128,
    max_precond_dim: int = 10000,
    expected_batch_shape: tuple[int, int] | None = None,
    top_k: int = 64,
    bottom_k: int = 64,
    include_eigvecs: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Accumulate exact fp32 (L_l = E[G G^T], R_l = E[G^T G]) over frozen probe batches.

    Requires strict (B, T) microbatch parity with SOAP training because G = (dL/dY)^T X
    contains cross-token Gram terms across N = B * T tokens.
    """
    tracked_2d, _, _ = partition_model_parameters(model, max_precond_dim=max_precond_dim)
    if not tracked_2d:
        raise ValueError("No target linear layers found for frozen Kronecker accumulation.")

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    accum_L: dict[str, torch.Tensor] = {}
    accum_R: dict[str, torch.Tensor] = {}
    meta_map: dict[str, LinearParamMeta] = {}
    for p, meta in tracked_2d:
        meta_map[meta.module_name] = meta
        accum_L[meta.module_name] = torch.zeros(
            meta.axis_out_dim, meta.axis_out_dim, device=p.device, dtype=torch.float32
        )
        accum_R[meta.module_name] = torch.zeros(
            meta.axis_in_dim, meta.axis_in_dim, device=p.device, dtype=torch.float32
        )

    num_batches = 0
    for batch in batches:
        if num_batches >= max_batches:
            break
        if expected_batch_shape is not None and "input_ids" in batch:
            actual_shape = tuple(batch["input_ids"].shape[:2])
            if actual_shape != expected_batch_shape:
                raise ValueError(
                    f"Microbatch (B, T) parity mismatch: expected {expected_batch_shape}, got {actual_shape}"
                )
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        with torch.no_grad():
            for p, meta in tracked_2d:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                accum_L[meta.module_name].add_(g @ g.T)
                accum_R[meta.module_name].add_(g.T @ g)
        num_batches += 1

    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    if num_batches == 0:
        raise ValueError("No batches processed in accumulate_frozen_kronecker_factors.")

    curvatures: dict[str, dict[str, Any]] = {}
    spectra: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for mod_name, meta in meta_map.items():
            L_out = accum_L[mod_name] / float(num_batches)
            R_in = accum_R[mod_name] / float(num_batches)
            curvatures[mod_name] = {
                "meta": meta,
                "L_out": L_out,
                "R_in": R_in,
            }
            spec_entry: dict[str, Any] = {"meta": meta}
            for axis_key, mat in (("out", L_out), ("in", R_in)):
                sym = 0.5 * (mat + mat.T)
                evals, evecs = torch.linalg.eigh(sym)
                evals = torch.flip(evals, [0]).clamp_min(0.0)
                evecs = torch.flip(evecs, [1])
                d = evals.numel()
                spec_entry[f"evals_{axis_key}"] = evals.cpu()
                if include_eigvecs:
                    kt = min(top_k, d)
                    kb = min(bottom_k, d)
                    spec_entry[f"top_evecs_{axis_key}"] = evecs[:, :kt].cpu()
                    spec_entry[f"bottom_evecs_{axis_key}"] = evecs[:, d - kb :].cpu()
            spectra[mod_name] = spec_entry

    return curvatures, spectra
