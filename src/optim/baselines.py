"""Baseline optimizers (AdamW, Muon, Shampoo) with uniform parameter routing."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.optim.soap import restore_fp32_optimizer_state
from src.optim.soap_instrumented import InstrumentedSOAP, partition_model_parameters


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization for Muon (https://kellerjordan.github.io/posts/muon/)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden weights with arXiv:2502.16982 RMS-aligned LR scaling."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                update_g = g.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(update_g, steps=ns_steps)
                # Liu et al. (arXiv:2502.16982) RMS-aligned LR scaling: 0.2 * sqrt(max(d_out, d_in))
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
        return loss


class Shampoo(torch.optim.Optimizer):
    """Kronecker-factored Shampoo baseline with inverse-fourth-root preconditioning and AdamW grafting."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-6,
        weight_decay: float = 0.1,
        precondition_frequency: int = 10,
        max_precond_dim: int = 10000,
        graft_adamw: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            graft_adamw=graft_adamw,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _inv_fourth_root(mat: torch.Tensor, eps: float) -> torch.Tensor:
        sym = 0.5 * (mat + mat.T)
        evals, evecs = torch.linalg.eigh(sym + eps * torch.eye(sym.shape[0], device=sym.device, dtype=sym.dtype))
        evals = evals.clamp_min(eps)
        inv_root = evals.pow(-0.25)
        return (evecs * inv_root.unsqueeze(0)) @ evecs.T

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            wd = group["weight_decay"]
            freq = group["precondition_frequency"]
            max_dim = group["max_precond_dim"]
            graft = group["graft_adamw"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(g)
                    state["v"] = torch.zeros_like(g)
                    d_out, d_in = g.shape
                    state["L"] = torch.zeros(d_out, d_out, device=g.device, dtype=torch.float32) if d_out <= max_dim else None
                    state["R"] = torch.zeros(d_in, d_in, device=g.device, dtype=torch.float32) if d_in <= max_dim else None
                    state["L_inv"] = torch.eye(d_out, device=g.device, dtype=torch.float32) if d_out <= max_dim else None
                    state["R_inv"] = torch.eye(d_in, device=g.device, dtype=torch.float32) if d_in <= max_dim else None

                state["step"] += 1
                t = state["step"]
                state["m"].mul_(beta1).add_(g, alpha=1.0 - beta1)
                state["v"].mul_(beta2).add_(g.square(), alpha=1.0 - beta2)

                if state["L"] is not None:
                    state["L"].lerp_(g @ g.T, 1.0 - beta2)
                if state["R"] is not None:
                    state["R"].lerp_(g.T @ g, 1.0 - beta2)

                if t == 1 or t % freq == 0:
                    if state["L"] is not None:
                        state["L_inv"] = self._inv_fourth_root(state["L"], eps=eps)
                    if state["R"] is not None:
                        state["R_inv"] = self._inv_fourth_root(state["R"], eps=eps)

                precond_m = state["m"]
                if state["L_inv"] is not None:
                    precond_m = state["L_inv"] @ precond_m
                if state["R_inv"] is not None:
                    precond_m = precond_m @ state["R_inv"]

                if graft:
                    m_hat = state["m"] / (1.0 - beta1**t)
                    v_hat = state["v"] / (1.0 - beta2**t)
                    adam_step = m_hat / (v_hat.sqrt() + eps)
                    denom = precond_m.norm() + 1e-12
                    update = precond_m * (adam_step.norm() / denom)
                else:
                    update = precond_m / (1.0 - beta1**t)

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        restore_fp32_optimizer_state(self, state_dict)


class HybridBaselineOptimizer:
    """Uniform wrapper for AdamW, Muon+AdamW, and Shampoo+AdamW with identical set_lr/state_dict API."""

    def __init__(self, primary: torch.optim.Optimizer, adamw_aux: torch.optim.Optimizer | None = None) -> None:
        self.primary = primary
        self.adamw_aux = adamw_aux

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups = list(self.primary.param_groups)
        if self.adamw_aux is not None:
            groups.extend(self.adamw_aux.param_groups)
        return groups

    def set_lr(self, lr: float) -> None:
        for g in self.primary.param_groups:
            g["lr"] = lr
        if self.adamw_aux is not None:
            for g in self.adamw_aux.param_groups:
                g["lr"] = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.primary.zero_grad(set_to_none=set_to_none)
        if self.adamw_aux is not None:
            self.adamw_aux.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.primary.step()
        if self.adamw_aux is not None:
            self.adamw_aux.step()

    def state_dict(self) -> dict[str, Any]:
        return {
            "primary": self.primary.state_dict(),
            "adamw_aux": self.adamw_aux.state_dict() if self.adamw_aux is not None else None,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.primary.load_state_dict(state_dict["primary"])
        if self.adamw_aux is not None and state_dict.get("adamw_aux") is not None:
            self.adamw_aux.load_state_dict(state_dict["adamw_aux"])


def build_optimizer(model: nn.Module, train_cfg: dict[str, Any]):
    """Build InstrumentedSOAP or a hybrid baseline optimizer from training config."""
    name = train_cfg.get("optimizer", "soap").lower()
    lr = float(train_cfg.get("lr", 6e-4))
    wd = float(train_cfg.get("weight_decay", 0.1))
    betas = tuple(float(b) for b in train_cfg.get("betas", [0.95, 0.95]))
    adamw_betas = tuple(float(b) for b in train_cfg.get("adamw_betas", [0.9, 0.95]))
    eps = float(train_cfg.get("eps", 1e-8))
    max_precond_dim = int(train_cfg.get("max_precond_dim", 10000))

    if name == "soap":
        return InstrumentedSOAP(
            model,
            lr=lr,
            weight_decay=wd,
            betas=betas,
            shampoo_beta=float(train_cfg.get("shampoo_beta", 0.95)),
            eps=eps,
            precondition_frequency=int(train_cfg.get("precondition_frequency", 10)),
            max_precond_dim=max_precond_dim,
        )

    tracked_2d, adamw_decay, adamw_no_decay = partition_model_parameters(
        model, max_precond_dim=max_precond_dim
    )
    hidden_2d = [p for p, _ in tracked_2d]

    if name == "adamw":
        groups = [
            {"params": hidden_2d + adamw_decay, "weight_decay": wd},
            {"params": adamw_no_decay, "weight_decay": 0.0},
        ]
        groups = [g for g in groups if g["params"]]
        return HybridBaselineOptimizer(torch.optim.AdamW(groups, lr=lr, betas=adamw_betas, eps=eps))

    aux_groups = []
    if adamw_decay:
        aux_groups.append({"params": adamw_decay, "weight_decay": wd})
    if adamw_no_decay:
        aux_groups.append({"params": adamw_no_decay, "weight_decay": 0.0})
    aux_lr = float(train_cfg.get("aux_lr", lr))
    adamw_aux = torch.optim.AdamW(aux_groups, lr=aux_lr, betas=adamw_betas, eps=eps) if aux_groups else None

    if name == "muon":
        muon = Muon(
            hidden_2d,
            lr=lr,
            momentum=float(train_cfg.get("muon_momentum", 0.95)),
            weight_decay=wd,
            ns_steps=int(train_cfg.get("muon_ns_steps", 5)),
        )
        return HybridBaselineOptimizer(muon, adamw_aux)

    if name == "shampoo":
        shampoo = Shampoo(
            hidden_2d,
            lr=lr,
            beta1=adamw_betas[0],
            beta2=float(train_cfg.get("shampoo_beta", adamw_betas[1])),
            eps=float(train_cfg.get("shampoo_eps", 1e-6)),
            weight_decay=wd,
            precondition_frequency=int(train_cfg.get("precondition_frequency", 10)),
            max_precond_dim=max_precond_dim,
            graft_adamw=bool(train_cfg.get("shampoo_graft_adamw", True)),
        )
        return HybridBaselineOptimizer(shampoo, adamw_aux)

    raise ValueError(f"Unsupported optimizer: {name}")
