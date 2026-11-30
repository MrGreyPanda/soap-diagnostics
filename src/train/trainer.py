"""Unified Olmo2 trainer with WSD/WSO/EMA branching, SIGTERM auto-resume, and Parquet spectral logging."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import signal
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Olmo2Config, Olmo2ForCausalLM

from src.analysis.quant_eval import evaluate_cross_entropy_nats
from src.analysis.spectral_metrics import compute_olmo2_interface_metrics, spectral_summary
from src.optim.baselines import build_optimizer
from src.optim.frozen_fisher import accumulate_frozen_kronecker_factors
from src.optim.soap_instrumented import InstrumentedSOAP


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state().cpu()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if hasattr(torch, "mps") and torch.backends.mps.is_available() and "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


def select_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    s = dtype_str.lower()
    if s in ("bf16", "bfloat16"):
        if device.type == "cpu":
            return torch.bfloat16
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def build_olmo2_model(
    model_cfg: dict[str, Any],
    dtype: torch.dtype,
    device: torch.device,
    gradient_checkpointing: bool = False,
) -> Olmo2ForCausalLM:
    if "pretrained_repo_id" in model_cfg:
        model = Olmo2ForCausalLM.from_pretrained(
            model_cfg["pretrained_repo_id"],
            revision=model_cfg.get("pinned_revision", "main"),
            torch_dtype=dtype,
        ).to(device)
    else:
        cfg = Olmo2Config(
            vocab_size=int(model_cfg["vocab_size"]),
            hidden_size=int(model_cfg["hidden_size"]),
            intermediate_size=int(model_cfg["intermediate_size"]),
            num_hidden_layers=int(model_cfg["num_hidden_layers"]),
            num_attention_heads=int(model_cfg["num_attention_heads"]),
            num_key_value_heads=int(model_cfg.get("num_key_value_heads", model_cfg["num_attention_heads"])),
            max_position_embeddings=int(model_cfg.get("max_position_embeddings", 1024)),
            rms_norm_eps=float(model_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(model_cfg.get("rope_theta", 500000.0)),
            tie_word_embeddings=bool(model_cfg.get("tie_word_embeddings", True)),
        )
        model = Olmo2ForCausalLM(cfg).to(device=device, dtype=dtype)

    if gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    return model


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    schedule: str,
    branch_step: int,
    min_lr_ratio: float = 0.05,
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    if schedule.lower() == "wso" or step < branch_step:
        return base_lr
    # WSD cosine decay after branch_step
    decay_steps = max(total_steps - branch_step, 1)
    progress = min(max(float(step - branch_step) / float(decay_steps), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def lm_cross_entropy_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"]).logits
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = batch["labels"][:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def save_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: Any,
    step: int,
    tokens_seen: int,
    data_cursor: int,
    ema_state: dict[str, torch.Tensor] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_dir / "checkpoint.pt.tmp"
    final_path = ckpt_dir / "checkpoint.pt"
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng_state": get_rng_state(),
        "ema_state": ema_state,
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(final_path)
    return final_path


def load_checkpoint(
    ckpt_path: Path,
    model: nn.Module,
    optimizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    set_rng_state(payload["rng_state"])
    return payload


def _save_milestone_spectra(
    milestone_dir: Path,
    step: int,
    model: nn.Module,
    spectra: dict[str, dict[str, Any]],
    save_full_curvatures: dict[str, dict[str, Any]] | None = None,
) -> None:
    milestone_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v.detach().to(dtype=torch.bfloat16).cpu() for k, v in model.state_dict().items()},
        milestone_dir / f"model_step_{step}.pt",
    )
    # Save all fp32 eigenvalues + top/bottom-k fp32 eigenvectors
    clean_spectra: dict[str, dict[str, Any]] = {}
    for mod_name, entry in spectra.items():
        meta = entry["meta"]
        clean_spectra[mod_name] = {
            "layer_idx": meta.layer_idx,
            "proj_name": meta.proj_name,
            "axis_out_dim": meta.axis_out_dim,
            "axis_in_dim": meta.axis_in_dim,
            "is_preconditioned_out": meta.is_preconditioned_out,
            "is_preconditioned_in": meta.is_preconditioned_in,
        }
        for k, v in entry.items():
            if k != "meta" and isinstance(v, torch.Tensor):
                clean_spectra[mod_name][k] = v.to(dtype=torch.float32).cpu()
    torch.save(clean_spectra, milestone_dir / f"spectra_step_{step}.pt")

    if save_full_curvatures is not None:
        full_curv = {
            mod_name: {
                "L_out": e["L_out"].to(dtype=torch.float32).cpu() if e.get("L_out") is not None else None,
                "R_in": e["R_in"].to(dtype=torch.float32).cpu() if e.get("R_in") is not None else None,
            }
            for mod_name, e in save_full_curvatures.items()
        }
        torch.save(full_curv, milestone_dir / f"full_curvatures_step_{step}.pt")


def _write_metrics_parquet(
    parquet_path: Path,
    log_rows: list[dict[str, Any]],
    prev_table: pa.Table | None = None,
) -> None:
    """Atomically flush accumulated training metric rows (merging any resumed rows) to Parquet."""
    if not log_rows:
        return
    all_keys = list(dict.fromkeys(k for row in log_rows for k in row.keys()))
    norm_rows = [{k: row.get(k, None) for k in all_keys} for row in log_rows]
    table = pa.Table.from_pylist(norm_rows)
    if prev_table is not None:
        table = pa.concat_tables([prev_table, table], promote_options="default")
    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path)
    tmp_path.replace(parquet_path)


def train_run(
    cfg: dict[str, Any],
    train_stream,
    eval_batches: list[dict[str, torch.Tensor]],
    output_dir: str | Path,
    schedule: str = "wsd",
    resume: bool = True,
    max_steps_override: int | None = None,
    stop_at_step: int | None = None,
) -> dict[str, Any]:
    """Execute a pre-training run (with optional branching/resume) and emit Parquet logs + milestones."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = select_device()
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    dtype = parse_dtype(str(train_cfg.get("dtype", "float32")), device)

    set_all_seeds(int(cfg.get("seed", 42)))
    model = build_olmo2_model(
        cfg["model"],
        dtype=dtype,
        device=device,
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", False)),
    )
    optimizer = build_optimizer(model, train_cfg)

    grad_accum = int(data_cfg.get("grad_accum_steps", 1))
    tokens_per_step = max(int(data_cfg["micro_batch_size"]) * int(data_cfg["seq_len"]) * grad_accum, 1)
    if max_steps_override is not None:
        total_steps = int(max_steps_override)
    elif "total_steps" in train_cfg:
        total_steps = int(train_cfg["total_steps"])
    elif "target_tokens" in data_cfg:
        total_steps = math.ceil(int(data_cfg["target_tokens"]) / float(tokens_per_step))
    else:
        total_steps = 300

    branch_step = int(train_cfg.get("branch_step", int(total_steps * float(train_cfg.get("branch_fraction", 0.80)))))
    if "warmup_steps" in train_cfg:
        warmup_steps = int(train_cfg["warmup_steps"])
    elif "resume_warmup_tokens" in data_cfg:
        warmup_steps = math.ceil(int(data_cfg["resume_warmup_tokens"]) / float(tokens_per_step))
    else:
        warmup_steps = 20
    log_interval = int(train_cfg.get("log_interval", 25))
    if "milestone_steps" in train_cfg:
        milestone_steps = set(int(s) for s in train_cfg["milestone_steps"])
    elif "milestone_fractions" in train_cfg:
        milestone_steps = {
            max(1, min(total_steps, int(round(float(frac) * total_steps))))
            for frac in train_cfg["milestone_fractions"]
        } | {branch_step, total_steps}
    else:
        milestone_steps = {branch_step, total_steps}
    base_lr = float(train_cfg.get("lr", 6e-4))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    fisher_batches_n = int(train_cfg.get("fisher_probe_batches", 8))
    skip_milestone_diagnostics = bool(train_cfg.get("skip_milestone_diagnostics", False))
    ckpt_interval = int(train_cfg.get("ckpt_interval", 5000))
    use_compile = bool(train_cfg.get("compile", False)) and device.type == "cuda"
    fwd_model: nn.Module = torch.compile(model) if use_compile else model

    start_step = 0
    tokens_seen = 0
    loaded_ema_state: dict[str, torch.Tensor] | None = None

    ckpt_file = out_path / "latest" / "checkpoint.pt"
    if resume and ckpt_file.exists():
        loaded = load_checkpoint(ckpt_file, model, optimizer, device)
        start_step = int(loaded["step"])
        tokens_seen = int(loaded["tokens_seen"])
        train_stream.cursor = int(loaded["data_cursor"])
        loaded_ema_state = loaded.get("ema_state")

    ema_state: dict[str, torch.Tensor] | None = None
    if schedule.lower() == "wso":
        if loaded_ema_state is not None:
            ema_state = loaded_ema_state
        else:
            ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    sigterm_received = False

    def _handle_sigterm(signum, frame):
        nonlocal sigterm_received
        sigterm_received = True

    old_handler = signal.signal(signal.SIGTERM, _handle_sigterm)

    log_rows: list[dict[str, Any]] = []
    parquet_path = out_path / f"metrics_{schedule}.parquet"
    prev_parquet_table = pq.read_table(parquet_path) if (resume and parquet_path.exists()) else None
    logging_time_total = 0.0
    train_start_time = time.perf_counter()

    try:
        for step in range(start_step + 1, total_steps + 1):
            if stop_at_step is not None and step > stop_at_step:
                break

            lr = compute_lr(step - 1, total_steps, base_lr, warmup_steps, schedule, branch_step)
            optimizer.set_lr(lr)
            optimizer.zero_grad(set_to_none=True)
            fwd_model.train()

            step_loss = 0.0
            for _ in range(grad_accum):
                batch = train_stream.get_batch(device=device)
                loss = lm_cross_entropy_loss(fwd_model, batch) / float(grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                tokens_seen += int(batch["input_ids"].numel())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if ema_state is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema_state and torch.is_floating_point(v):
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

            is_milestone = step in milestone_steps or step == total_steps
            is_log_step = (step % log_interval == 0) or is_milestone

            if is_log_step:
                t_log0 = time.perf_counter()
                val_loss = evaluate_cross_entropy_nats(fwd_model, eval_batches)
                fwd_model.train()

                if not skip_milestone_diagnostics and isinstance(optimizer, InstrumentedSOAP):
                    curvatures = optimizer.extract_curvatures()
                    spectra = optimizer.extract_spectra_and_bases(
                        top_k=int(train_cfg.get("top_k_eigvecs", 64)),
                        bottom_k=int(train_cfg.get("bottom_k_eigvecs", 64)),
                        include_eigvecs=is_milestone,
                    )
                elif not skip_milestone_diagnostics and is_milestone:
                    probe_b = train_stream.iter_fixed_batches(fisher_batches_n, device=device, reset_cursor=True)
                    curvatures, spectra = accumulate_frozen_kronecker_factors(
                        model,
                        probe_b,
                        lm_cross_entropy_loss,
                        max_batches=fisher_batches_n,
                        max_precond_dim=int(train_cfg.get("max_precond_dim", 10000)),
                        expected_batch_shape=(int(data_cfg["micro_batch_size"]), int(data_cfg["seq_len"])),
                        top_k=int(train_cfg.get("top_k_eigvecs", 64)),
                        bottom_k=int(train_cfg.get("bottom_k_eigvecs", 64)),
                        include_eigvecs=True,
                    )
                else:
                    curvatures, spectra = {}, {}

                row: dict[str, Any] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "schedule": schedule,
                    "optimizer": str(train_cfg.get("optimizer", "soap")),
                    "lr": lr,
                    "train_loss": step_loss,
                    "val_loss": val_loss,
                }
                if curvatures:
                    iface = compute_olmo2_interface_metrics(model, curvatures)
                    row.update(iface["summary"])
                if spectra:
                    eranks_attn, eranks_mlp = [], []
                    for s_entry in spectra.values():
                        meta = s_entry["meta"]
                        for ax in ("out", "in"):
                            if f"evals_{ax}" in s_entry:
                                er = spectral_summary(s_entry[f"evals_{ax}"])["erank"]
                                if meta.proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                                    eranks_attn.append(er)
                                else:
                                    eranks_mlp.append(er)
                    if eranks_attn:
                        row["mean_erank_attn"] = float(sum(eranks_attn) / len(eranks_attn))
                    if eranks_mlp:
                        row["mean_erank_mlp"] = float(sum(eranks_mlp) / len(eranks_mlp))

                log_rows.append(row)
                _write_metrics_parquet(parquet_path, log_rows, prev_table=prev_parquet_table)
                if is_milestone and spectra:
                    _save_milestone_spectra(
                        out_path / "milestones",
                        step,
                        model,
                        spectra,
                        save_full_curvatures=(curvatures if step == total_steps else None),
                    )
                logging_time_total += time.perf_counter() - t_log0

            if step == branch_step and not skip_milestone_diagnostics:
                save_checkpoint(
                    out_path / "branch",
                    model,
                    optimizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    data_cursor=train_stream.cursor,
                    ema_state=ema_state,
                )

            is_periodic_ckpt = (ckpt_interval > 0 and step % ckpt_interval == 0)
            if sigterm_received or step == stop_at_step or ((is_milestone or is_periodic_ckpt) and not skip_milestone_diagnostics):
                save_checkpoint(
                    out_path / "latest",
                    model,
                    optimizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    data_cursor=train_stream.cursor,
                    ema_state=ema_state,
                )
                if sigterm_received:
                    break
    finally:
        signal.signal(signal.SIGTERM, old_handler)

    total_wall = max(time.perf_counter() - train_start_time, 1e-6)
    _write_metrics_parquet(parquet_path, log_rows, prev_table=prev_parquet_table)

    # Save final EMA checkpoint for WSO if available
    if ema_state is not None and not sigterm_received and (stop_at_step is None or stop_at_step >= total_steps):
        ema_model = copy.deepcopy(model)
        ema_model.load_state_dict(ema_state)
        (out_path / "milestones").mkdir(parents=True, exist_ok=True)
        torch.save(
            {k: v.detach().to(dtype=torch.bfloat16).cpu() for k, v in ema_model.state_dict().items()},
            out_path / "milestones" / "model_wso_ema_final.pt",
        )

    return {
        "output_dir": str(out_path),
        "tokens_seen": tokens_seen,
        "logging_overhead_frac": float(logging_time_total / total_wall),
        "wall_seconds": total_wall,
        "interrupted": sigterm_received,
        "num_log_rows": len(log_rows),
        "last_val_loss": log_rows[-1]["val_loss"] if log_rows else math.nan,
    }
