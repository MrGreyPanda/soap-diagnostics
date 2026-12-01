"""Aggregate Stage 1 Wave 1 outputs, compute per-layer coupling + milestone PTQ, and test Gate 2 regressions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch
import yaml

from src.analysis.quant_eval import run_ptq_evaluation
from src.analysis.spectral_metrics import compute_olmo2_interface_metrics, spectral_summary
from src.train.data import TokenShardStream
from src.train.trainer import build_olmo2_model, parse_dtype, select_device


RUNS_DEFAULT = ("soap_s42", "soap_s42_wso", "adamw_s42", "adamw_s42_wso", "muon_s42", "shampoo_s42")


def _ols_nested_ftest(
    y: np.ndarray,
    X_base: np.ndarray,
    X_add: np.ndarray,
) -> dict[str, float]:
    """Compare nested OLS models: base vs. base + add via partial R^2 and exact F-test."""
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    Xb = np.hstack([ones, X_base]) if X_base.shape[1] > 0 else ones
    Xf = np.hstack([Xb, X_add])

    beta_b, _, rank_b, _ = np.linalg.lstsq(Xb, y, rcond=None)
    beta_f, _, rank_f, _ = np.linalg.lstsq(Xf, y, rcond=None)

    res_b = y - Xb @ beta_b
    res_f = y - Xf @ beta_f
    rss_b = float(np.sum(res_b**2))
    rss_f = float(np.sum(res_f**2))
    tss = float(np.sum((y - np.mean(y)) ** 2))

    r2_base = 1.0 - (rss_b / tss) if tss > 0 else 0.0
    r2_full = 1.0 - (rss_f / tss) if tss > 0 else 0.0
    delta_r2 = r2_full - r2_base

    df1 = max(rank_f - rank_b, 1)
    df2 = max(n - rank_f, 1)
    if rss_f <= 1e-30 or rss_b <= rss_f:
        f_stat = 0.0
        p_val = 1.0
    else:
        f_stat = ((rss_b - rss_f) / df1) / (rss_f / df2)
        p_val = float(stats.f.sf(f_stat, df1, df2))

    return {
        "n": int(n),
        "r2_base": float(r2_base),
        "r2_full": float(r2_full),
        "delta_r2": float(delta_r2),
        "f_stat": float(f_stat),
        "p_value": float(p_val),
        "df1": int(df1),
        "df2": int(df2),
    }


def _agg_subblock_baselines(layer_baselines: dict[str, dict[str, float]], layer: int, btype: str) -> dict[str, float]:
    projs = ("q_proj", "k_proj", "v_proj", "o_proj") if btype == "attn" else ("gate_proj", "up_proj", "down_proj")
    sub_cat = "self_attn" if btype == "attn" else "mlp"
    entries = [layer_baselines[f"model.layers.{layer}.{sub_cat}.{p}"] for p in projs]
    keys = ("weight_frob", "weight_mmr", "weight_kurtosis", "act_l2_rms", "act_mmr", "act_kurtosis")
    return {k: float(np.mean([e[k] for e in entries])) for k in keys}


def _agg_subblock_spectra(spectra: dict[str, dict[str, Any]], layer: int, btype: str) -> dict[str, float]:
    projs = ("q_proj", "k_proj", "v_proj", "o_proj") if btype == "attn" else ("gate_proj", "up_proj", "down_proj")
    sub_cat = "self_attn" if btype == "attn" else "mlp"
    eranks_in, eranks_out, pr_in, pr_out, top1_out = [], [], [], [], []
    for p in projs:
        st = spectra.get(f"model.layers.{layer}.{sub_cat}.{p}", {})
        if "evals_in" in st:
            si = spectral_summary(st["evals_in"])
            eranks_in.append(si["erank"])
            pr_in.append(si["pr_ratio"])
        if "evals_out" in st:
            so = spectral_summary(st["evals_out"])
            eranks_out.append(so["erank"])
            pr_out.append(so["pr_ratio"])
            top1_out.append(so["top1_frac"])
    return {
        "erank_in": float(np.mean(eranks_in)) if eranks_in else 0.0,
        "erank_out": float(np.mean(eranks_out)) if eranks_out else 0.0,
        "pr_ratio_in": float(np.mean(pr_in)) if pr_in else 0.0,
        "pr_ratio_out": float(np.mean(pr_out)) if pr_out else 0.0,
        "top1_frac_out": float(np.mean(top1_out)) if top1_out else 0.0,
    }


def compute_gate2_regressions(
    subblock_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run pooled, split Attention/MLP, rank, and run-fixed-effects Gate 2 nested OLS F-tests."""
    regressions: dict[str, Any] = {}
    sb_df = pd.DataFrame(subblock_rows)
    pw_df = pd.DataFrame(pairwise_rows)

    attn_geom_cols = ["vo_coupling", "erank_in", "pr_ratio_in", "attn_to_up_unscaled", "qk_unscaled", "r_o_intra_head_energy_frac"]
    mlp_geom_cols = ["erank_in", "erank_out", "pr_ratio_in", "swiglu_up_to_down", "r_down_off_diag_energy_frac", "ffn_to_next_q_proj_unscaled"]
    base_cols = ["layer", "weight_mmr", "weight_kurtosis", "weight_frob", "act_mmr", "act_kurtosis"]

    for meth in ("int4_rtn", "int4_gptq", "fp8"):
        sub = sb_df[sb_df["method"] == meth]
        if len(sub) >= 20:
            is_attn = (sub["btype"] == "attn").astype(float).to_numpy()
            X_base = np.column_stack([is_attn, sub[base_cols].to_numpy()])
            X_geom = sub[[
                "erank_in", "erank_out", "vo_coupling", "qk_unscaled",
                "swiglu_up_to_down", "attn_to_up_unscaled", "ffn_to_next_q_proj_unscaled",
            ]].to_numpy()
            regressions[f"subblock_{meth}_all"] = _ols_nested_ftest(sub["delta_nats"].to_numpy(), X_base, X_geom)

        for btype, geom_cols in (("attn", attn_geom_cols), ("mlp", mlp_geom_cols)):
            sub_b = sb_df[(sb_df["method"] == meth) & (sb_df["btype"] == btype)]
            if len(sub_b) < 20:
                continue
            Xb = sub_b[base_cols].to_numpy()
            Xg = sub_b[geom_cols].to_numpy()
            y = sub_b["delta_nats"].to_numpy()
            y_rank = stats.rankdata(y)
            regressions[f"subblock_{btype}_{meth}_ols"] = _ols_nested_ftest(y, Xb, Xg)
            regressions[f"subblock_{btype}_{meth}_rank"] = _ols_nested_ftest(y_rank, Xb, Xg)
            dummies = pd.get_dummies(sub_b["run"], drop_first=True, dtype=float).to_numpy()
            if dummies.shape[1] > 0:
                fe_cols = geom_cols[:4] if btype == "attn" else ["erank_in", "erank_out", "pr_ratio_in", "swiglu_up_to_down", "ffn_to_next_q_proj_unscaled"]
                regressions[f"subblock_{btype}_{meth}_run_fe_ols"] = _ols_nested_ftest(
                    y, np.hstack([dummies, Xb]), sub_b[fe_cols].to_numpy()
                )

        pw_sub = pw_df[pw_df["method"] == meth]
        if len(pw_sub) >= 20:
            is_am = (pw_sub["iface_type"] == "attn_to_mlp").astype(float).to_numpy()
            X_base_pw = np.column_stack([
                pw_sub["layer"].to_numpy(),
                is_am,
                pw_sub["delta_1_nats"].to_numpy(),
                pw_sub["delta_2_nats"].to_numpy(),
                pw_sub["max_weight_mmr"].to_numpy(),
                pw_sub["max_weight_kurtosis"].to_numpy(),
                pw_sub["mean_weight_frob"].to_numpy(),
                pw_sub["max_act_mmr"].to_numpy(),
                pw_sub["max_act_kurtosis"].to_numpy(),
            ])
            X_lag = np.column_stack([
                pw_sub["lag_2_unscaled"].to_numpy(),
                pw_sub["lag_4_unscaled"].to_numpy(),
            ])
            X_iface = np.column_stack([
                pw_sub["c_iface_unscaled"].to_numpy(),
                pw_sub["c_iface_rq2_pullback"].to_numpy(),
            ])
            regressions[f"pairwise_{meth}_iface_over_baselines"] = _ols_nested_ftest(
                pw_sub["delta_pair_nats"].to_numpy(), X_base_pw, X_iface
            )
            regressions[f"pairwise_{meth}_iface_over_baselines_and_lag"] = _ols_nested_ftest(
                pw_sub["delta_pair_nats"].to_numpy(), np.hstack([X_base_pw, X_lag]), X_iface
            )
    return regressions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--from-report", default=None, help="Recompute regressions offline from an existing report JSON")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--runs", nargs="*", default=list(RUNS_DEFAULT))
    parser.add_argument("--run-milestone-ptq", action="store_true")
    args = parser.parse_args()

    if args.from_report is not None:
        payload = json.loads(Path(args.from_report).read_text(encoding="utf-8"))
        payload["gate2_regressions"] = compute_gate2_regressions(
            payload["subblock_rows"], payload["pairwise_rows"]
        )
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Updated Gate 2 regressions in", out_path)
        print("GATE2_REGRESSIONS:", json.dumps(payload["gate2_regressions"], indent=2))
        return

    if not args.runs_dir or not args.config or not args.data_dir:
        parser.error("--runs-dir, --config, and --data-dir are required unless --from-report is passed.")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = select_device()
    dtype = parse_dtype(str(cfg["training"].get("dtype", "float32")), device)
    b = int(cfg["data"]["micro_batch_size"])
    t = int(cfg["data"]["seq_len"])
    data_dir = Path(args.data_dir)
    eval_cfg = cfg["eval"]

    calib_batches: list[dict[str, torch.Tensor]] = []
    probe_batches: list[dict[str, torch.Tensor]] = []
    if args.run_milestone_ptq:
        calib_stream = TokenShardStream(data_dir / "calib.npy", seq_len=t, batch_size=b)
        probe_stream = TokenShardStream(data_dir / "ptq_probe.npy", seq_len=t, batch_size=b)
        calib_n = max(1, min(math.ceil(int(eval_cfg.get("gptq_calib_sequences", 128)) / max(b, 1)), calib_stream.num_sequences // b))
        probe_n = max(1, min(math.ceil(int(eval_cfg.get("ptq_probe_tokens", 393216)) / max(b * t, 1)), probe_stream.num_sequences // b))
        calib_batches = calib_stream.iter_fixed_batches(calib_n, device=device)
        probe_batches = probe_stream.iter_fixed_batches(probe_n, device=device)

    runs_root = Path(args.runs_dir)
    subblock_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    run_summaries: dict[str, Any] = {}

    for run_name in args.runs:
        run_dir = runs_root / run_name
        eval_path = run_dir / "eval_step_38147.json"
        if not eval_path.exists():
            continue
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        sched = "wso" if run_name.endswith("_wso") else "wsd"
        summary_path = run_dir / f"summary_{sched}.json"
        summary_data = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        parquet_path = run_dir / f"metrics_{sched}.parquet"
        df = pd.read_parquet(parquet_path) if parquet_path.exists() else pd.DataFrame()

        # Per-layer coupling from full_curvatures_step_38147.pt
        model = build_olmo2_model(cfg["model"], dtype=dtype, device=device)
        ckpt_path = run_dir / "milestones" / "model_step_38147.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        curv_path = run_dir / "milestones" / "full_curvatures_step_38147.pt"
        curvatures = torch.load(curv_path, map_location=device, weights_only=False) if curv_path.exists() else {}
        coupling = compute_olmo2_interface_metrics(model, curvatures) if curvatures else {"per_layer": [], "summary": {}}
        del curvatures

        spec_path = run_dir / "milestones" / "spectra_step_38147.pt"
        spectra = torch.load(spec_path, map_location="cpu", weights_only=False) if spec_path.exists() else {}

        milestone_ptq: list[dict[str, Any]] = []
        if args.run_milestone_ptq:
            for mp in sorted((run_dir / "milestones").glob("model_step_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1))):
                step_num = int(re.search(r"(\d+)", mp.stem).group(1))
                if step_num == 38147:
                    milestone_ptq.append({
                        "step": 38147,
                        "base_loss_nats": eval_data["ptq"]["base_loss_nats"],
                        **{f"{meth}_{metric}": eval_data["ptq"]["methods"][meth][metric] for meth in ("int4_rtn", "int4_gptq", "fp8") for metric in ("full_delta_nats", "attn_delta_nats", "mlp_delta_nats")},
                    })
                    continue
                model.load_state_dict(torch.load(mp, map_location=device, weights_only=True))
                ptq_m = run_ptq_evaluation(model, calib_batches, probe_batches, methods=("int4_rtn", "fp8"), summary_only=True)
                milestone_ptq.append({
                    "step": step_num,
                    "base_loss_nats": ptq_m["base_loss_nats"],
                    **{f"{meth}_{metric}": vals[metric] for meth, vals in ptq_m["methods"].items() for metric in ("full_delta_nats", "attn_delta_nats", "mlp_delta_nats")},
                })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        per_layer_map = {int(r["layer"]): r for r in coupling.get("per_layer", [])}
        last_df_row = df.iloc[-1].to_dict() if not df.empty else {}
        lag_2 = float(last_df_row.get("lag_2_unscaled", coupling.get("summary", {}).get("lag_2_unscaled", 0.0)))
        lag_4 = float(last_df_row.get("lag_4_unscaled", coupling.get("summary", {}).get("lag_4_unscaled", 0.0)))

        run_summaries[run_name] = {
            "summary": summary_data,
            "ptq_summary": {
                "base_loss_nats": eval_data["ptq"]["base_loss_nats"],
                "methods": {m: {k: v for k, v in mv.items() if k in ("full_delta_nats", "attn_delta_nats", "mlp_delta_nats")} for m, mv in eval_data["ptq"]["methods"].items()},
                "vo_rotated_int4_rtn_full": eval_data["ptq_vo_rotated"]["methods"]["int4_rtn"]["full_delta_nats"],
            },
            "sft": eval_data["sft"],
            "grpo_sweep": eval_data["grpo_sweep"],
            "coupling_summary": coupling.get("summary", {}),
            "coupling_per_layer": coupling.get("per_layer", []),
            "milestone_ptq": milestone_ptq,
        }

        layer_baselines = eval_data["ptq"]["layer_baselines"]
        for meth in ("int4_rtn", "int4_gptq", "fp8"):
            mdata = eval_data["ptq"]["methods"][meth]
            for bname, delta_nats in mdata.get("single_subblock_deltas_nats", {}).items():
                m = re.match(r"L(\d+)_(attn|mlp)", bname)
                if not m:
                    continue
                layer = int(m.group(1))
                btype = m.group(2)
                lb = _agg_subblock_baselines(layer_baselines, layer, btype)
                sp = _agg_subblock_spectra(spectra, layer, btype)
                cl = per_layer_map.get(layer, {})
                subblock_rows.append({
                    "run": run_name,
                    "method": meth,
                    "layer": layer,
                    "btype": btype,
                    "delta_nats": float(delta_nats),
                    **lb,
                    **sp,
                    "vo_coupling": float(cl.get("vo_coupling", 0.0)),
                    "qk_unscaled": float(cl.get("qk_unscaled", 0.0)),
                    "r_o_intra_head_energy_frac": float(cl.get("r_o_intra_head_energy_frac", 0.0)),
                    "swiglu_up_to_down": float(cl.get("swiglu_up_to_down", 0.0)),
                    "r_down_off_diag_energy_frac": float(cl.get("r_down_off_diag_energy_frac", 0.0)),
                    "attn_to_up_unscaled": float(cl.get("attn_to_up_unscaled", 0.0)),
                    "attn_to_up_rq2_pullback": float(cl.get("attn_to_up_rq2_pullback", 0.0)),
                    "ffn_to_next_q_proj_unscaled": float(cl.get("ffn_to_next_q_proj_unscaled", 0.0)),
                    "ffn_to_next_q_proj_rq2_pullback": float(cl.get("ffn_to_next_q_proj_rq2_pullback", 0.0)),
                    "lag_2_unscaled": lag_2,
                    "lag_4_unscaled": lag_4,
                })

            for pw in mdata.get("pairwise_nats", []):
                pair_str = pw["pair"]
                m_attn_mlp = re.match(r"L(\d+)_attn->L(\d+)_mlp", pair_str)
                m_mlp_attn = re.match(r"L(\d+)_mlp->L(\d+)_attn", pair_str)
                if m_attn_mlp:
                    layer = int(m_attn_mlp.group(1))
                    iface_type = "attn_to_mlp"
                    cl = per_layer_map.get(layer, {})
                    c_iface = float(cl.get("attn_to_up_unscaled", 0.0))
                    c_iface_raw = float(cl.get("attn_to_up_raw", 0.0))
                    c_iface_pb = float(cl.get("attn_to_up_rq2_pullback", 0.0))
                    b_in = _agg_subblock_baselines(layer_baselines, layer, "attn")
                    b_out = _agg_subblock_baselines(layer_baselines, layer, "mlp")
                elif m_mlp_attn:
                    layer = int(m_mlp_attn.group(1))
                    iface_type = "mlp_to_next_attn"
                    cl = per_layer_map.get(layer, {})
                    c_iface = float(cl.get("ffn_to_next_q_proj_unscaled", 0.0))
                    c_iface_raw = float(cl.get("ffn_to_next_q_proj_raw", 0.0))
                    c_iface_pb = float(cl.get("ffn_to_next_q_proj_rq2_pullback", 0.0))
                    b_in = _agg_subblock_baselines(layer_baselines, layer, "mlp")
                    b_out = _agg_subblock_baselines(layer_baselines, layer + 1, "attn")
                else:
                    continue
                pairwise_rows.append({
                    "run": run_name,
                    "method": meth,
                    "layer": layer,
                    "iface_type": iface_type,
                    "pair": pair_str,
                    "delta_1_nats": float(pw["delta_1_nats"]),
                    "delta_2_nats": float(pw["delta_2_nats"]),
                    "joint_delta_nats": float(pw["joint_delta_nats"]),
                    "delta_pair_nats": float(pw["delta_pair_nats"]),
                    "c_iface_unscaled": c_iface,
                    "c_iface_raw": c_iface_raw,
                    "c_iface_rq2_pullback": c_iface_pb,
                    "lag_2_unscaled": lag_2,
                    "lag_4_unscaled": lag_4,
                    "max_weight_mmr": max(b_in["weight_mmr"], b_out["weight_mmr"]),
                    "max_weight_kurtosis": max(b_in["weight_kurtosis"], b_out["weight_kurtosis"]),
                    "mean_weight_frob": 0.5 * (b_in["weight_frob"] + b_out["weight_frob"]),
                    "max_act_mmr": max(b_in["act_mmr"], b_out["act_mmr"]),
                    "max_act_kurtosis": max(b_in["act_kurtosis"], b_out["act_kurtosis"]),
                })

    regressions = compute_gate2_regressions(subblock_rows, pairwise_rows)

    payload = {
        "runs": run_summaries,
        "gate2_regressions": regressions,
        "subblock_rows": subblock_rows,
        "pairwise_rows": pairwise_rows,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved Stage 1 Gate 2 report to", out_path)
    print("GATE2_REGRESSIONS:", json.dumps(regressions, indent=2))


if __name__ == "__main__":
    main()
