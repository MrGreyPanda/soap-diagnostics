"""Generate all 5 vector PDF paper figures (pdf.fonttype=42, Okabe-Ito, 300 DPI) + .tex tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Okabe-Ito colorblind-safe palette
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]

RUN_LABELS = {
    "soap_s42": "SOAP (WSD)",
    "soap_s42_wso": "SOAP (WSO+EMA)",
    "adamw_s42": "AdamW (WSD)",
    "adamw_s42_wso": "AdamW (WSO+EMA)",
    "muon_s42": "Muon (WSD)",
    "shampoo_s42": "Shampoo (WSD)",
}

RUN_COLORS = {
    "soap_s42": OKABE_ITO[0],
    "soap_s42_wso": OKABE_ITO[5],
    "adamw_s42": OKABE_ITO[1],
    "adamw_s42_wso": OKABE_ITO[4],
    "muon_s42": OKABE_ITO[2],
    "shampoo_s42": OKABE_ITO[3],
}


def _save_fig(fig: plt.Figure, pdf_path: Path, png_path: Path | None = None) -> None:
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    if png_path is not None:
        fig.savefig(png_path, bbox_inches="tight", dpi=240, facecolor="white")


def make_fig1_schematic(out_dir: Path, png_dir: Path | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.1), dpi=300)
    ax.axis("off")
    boxes = [
        (0.03, 0.54, 0.23, 0.30, "Layer l W_O / W_down\nPre-Norm L_A (axis='out')", OKABE_ITO[0]),
        (0.32, 0.54, 0.25, 0.30, "Peri-RMSNorm D_gamma\nUnscale: D_g^-1 L_A D_g^-1\nPullback: D_g R_B D_g", OKABE_ITO[1]),
        (0.63, 0.54, 0.34, 0.30, "Layer l+1 Inputs\nR_B (axis='in') -> C_excess", OKABE_ITO[2]),
        (0.03, 0.10, 0.44, 0.28, "Intra-Attention: QK-Norm/RoPE (C^QK) & V->O (C^VO)", OKABE_ITO[3]),
        (0.53, 0.10, 0.44, 0.28, "Intra-MLP SwiGLU: Subspace + Diag Correlation", OKABE_ITO[4]),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.16, edgecolor=color, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax.annotate("", xy=(0.32, 0.69), xytext=(0.26, 0.69), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.63, 0.69), xytext=(0.57, 0.69), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("OLMo-2 Curvature Interface Extraction", fontsize=10.5, fontweight="bold")
    _save_fig(fig, out_dir / "fig1_interface_schematic.pdf", png_dir / "fig1_interface_schematic.png" if png_dir else None)
    plt.close(fig)


def make_fig2_evolution_and_lag(df, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=300)
    steps = df["step"].to_numpy()
    if "mean_erank_attn" in df.columns:
        axes[0].plot(steps, df["mean_erank_attn"], color=OKABE_ITO[0], label="Attention erank", lw=2)
    if "mean_erank_mlp" in df.columns:
        axes[0].plot(steps, df["mean_erank_mlp"], color=OKABE_ITO[1], label="MLP erank", lw=2)
    axes[0].set_title("Subspace Effective Rank Over Pre-Training")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Mean erank")
    axes[0].legend(frameon=False)

    for idx, k in enumerate((1, 2, 4, 8)):
        col = f"lag_{k}_unscaled"
        if col in df.columns:
            axes[1].plot(steps, df[col], color=OKABE_ITO[idx], label=f"Lag k={k}", lw=1.8)
    axes[1].set_title("Cross-Layer Coupling vs. Lag-k Control")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Excess Overlap (C_excess)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_subspace_evolution_lagk.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_stage1_evolution(runs_dir: Path, out_dir: Path, png_dir: Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)
    for run in ("soap_s42", "soap_s42_wso", "adamw_s42", "muon_s42", "shampoo_s42"):
        sched = "wso" if run.endswith("_wso") else "wsd"
        p = runs_dir / run / f"metrics_{sched}.parquet"
        if not p.exists():
            continue
        df = pq.read_table(p).to_pandas().dropna(subset=["mean_erank_attn"])
        if run.endswith("_wso"):
            df = df[df["step"] >= 30517]
        is_soap = run.startswith("soap")
        marker = None if is_soap else "o"
        ms = 0.0 if is_soap else 3.8
        ls = "-" if is_soap else "--"
        steps = df["step"].to_numpy() / 1000.0
        axes[0].plot(steps, df["mean_erank_attn"], color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8, linestyle=ls, marker=marker, markersize=ms)
        axes[1].plot(steps, df["mean_vo_coupling"], color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8, linestyle=ls, marker=marker, markersize=ms)

    axes[0].axvline(30.517, color="gray", linestyle=":", lw=1.2)
    axes[0].set_title("(a) Attention Effective Rank (erank)")
    axes[0].set_xlabel("Step (x1k)")
    axes[0].set_ylabel("Mean Attn erank")
    axes[0].legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2)
    axes[0].set_ylim(0, 128)

    axes[1].axvline(30.517, color="gray", linestyle=":", lw=1.2)
    axes[1].set_title("(b) Intra-Head Value-to-Output Alignment (C^VO)")
    axes[1].set_xlabel("Step (x1k)")
    axes[1].set_ylabel("Mean C^VO")
    fig.tight_layout()
    _save_fig(fig, out_dir / "fig2_subspace_evolution_lagk.pdf", None)
    plt.close(fig)

    if png_dir is not None:
        fig_gh, ax_gh = plt.subplots(1, 3, figsize=(13.6, 3.7), dpi=240)
        for run in ("soap_s42", "soap_s42_wso", "adamw_s42", "muon_s42", "shampoo_s42"):
            sched = "wso" if run.endswith("_wso") else "wsd"
            p = runs_dir / run / f"metrics_{sched}.parquet"
            if not p.exists():
                continue
            df = pq.read_table(p).to_pandas().dropna(subset=["mean_erank_attn"])
            if run.endswith("_wso"):
                df = df[df["step"] >= 30517]
            is_soap = run.startswith("soap")
            marker = None if is_soap else "o"
            ms = 0.0 if is_soap else 3.8
            ls = "-" if is_soap else "--"
            steps = df["step"].to_numpy() / 1000.0
            ax_gh[0].plot(steps, df["mean_erank_attn"], color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8, linestyle=ls, marker=marker, markersize=ms)
            ax_gh[1].plot(steps, df["mean_vo_coupling"], color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8, linestyle=ls, marker=marker, markersize=ms)
            if run == "soap_s42":
                for k_i, k in enumerate((1, 2, 4, 8)):
                    ax_gh[2].plot(steps, df[f"lag_{k}_unscaled"], color=OKABE_ITO[k_i], label=f"Lag k={k} (SOAP-WSD)", lw=1.7)
        for a in ax_gh[:2]:
            a.axvline(30.517, color="gray", linestyle=":", lw=1.2)
            a.set_xlabel("Step (x1k)")
        ax_gh[0].set_title("(a) Attention Effective Rank")
        ax_gh[0].set_ylabel("Mean Attn erank")
        ax_gh[0].set_ylim(0, 128)
        ax_gh[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
        ax_gh[1].set_title("(b) Intra-Head V->O Alignment (C^VO)")
        ax_gh[1].set_ylabel("Mean C^VO")
        ax_gh[2].set_title("(c) Distance Decay: Lag-1 vs. Lag-8 Control")
        ax_gh[2].set_xlabel("Step (x1k)")
        ax_gh[2].set_ylabel("C_excess (FFN_l -> Q_{l+k})")
        ax_gh[2].legend(frameon=False, fontsize=7.6, loc="upper right")
        fig_gh.tight_layout()
        fig_gh.savefig(png_dir / "stage1_subspace_evolution.png", bbox_inches="tight", dpi=240, facecolor="white")
        plt.close(fig_gh)


def make_fig3_ptq_scatter(eval_wsd: dict, eval_wso: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
    for idx, (name, ev) in enumerate([("WSD", eval_wsd), ("WSO", eval_wso)]):
        m = ev["ptq"]["methods"].get("int4_rtn", {})
        pairs = m.get("pairwise_nats", [])
        if pairs:
            xs = [p["delta_1_nats"] + p["delta_2_nats"] for p in pairs]
            ys = [p["delta_pair_nats"] for p in pairs]
            ax.scatter(xs, ys, color=OKABE_ITO[idx], label=f"{name} pairwise Δ_pair", alpha=0.85)
    ax.axhline(0.0, color="gray", linestyle="--", lw=1)
    ax.set_xlabel("Sum of Marginal Subblock Drops ΔL_1 + ΔL_2 (nats)")
    ax.set_ylabel("Super-Additive Interaction Δ_pair (nats)")
    ax.set_title("Quantization Error Propagation (INT4 RTN)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_quantization_propagation.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3_stage1_ptq(report: dict, out_dir: Path, png_dir: Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=300)
    order = ["adamw_s42", "adamw_s42_wso", "shampoo_s42", "soap_s42_wso", "muon_s42", "soap_s42"]
    x = np.arange(len(order))
    w = 0.27
    rtn_vals = [report["runs"][r]["ptq_summary"]["methods"]["int4_rtn"]["full_delta_nats"] for r in order]
    gptq_vals = [report["runs"][r]["ptq_summary"]["methods"]["int4_gptq"]["full_delta_nats"] for r in order]
    vo_vals = [report["runs"][r]["ptq_summary"]["vo_rotated_int4_rtn_full"] for r in order]

    axes[0].bar(x - w, rtn_vals, width=w, color=OKABE_ITO[0], label="INT4 RTN")
    axes[0].bar(x, gptq_vals, width=w, color=OKABE_ITO[2], label="INT4 GPTQ")
    axes[0].bar(x + w, vo_vals, width=w, color=OKABE_ITO[1], label="V->O Rot RTN")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([RUN_LABELS[r].replace(" (", "\n(") for r in order], fontsize=7.5)
    axes[0].set_ylabel("Cross-Entropy Drop ΔL (nats)")
    axes[0].set_title("(a) Full-Model PTQ Degradation (Step 38,147)")
    axes[0].legend(frameon=False, fontsize=8)

    sb = pd.DataFrame(report["subblock_rows"])
    attn_rtn = sb[(sb["method"] == "int4_rtn") & (sb["btype"] == "attn")]
    for run in order:
        sub = attn_rtn[attn_rtn["run"] == run]
        axes[1].scatter(
            sub["vo_coupling"],
            sub["delta_nats"],
            color=RUN_COLORS[run],
            label=RUN_LABELS[run],
            alpha=0.85,
            s=32,
        )
    rho, pval = stats.spearmanr(attn_rtn["vo_coupling"], attn_rtn["delta_nats"])
    axes[1].set_xlabel("Intra-Head V->O Coupling C^VO")
    axes[1].set_ylabel("Attention Subblock INT4 RTN ΔL (nats)")
    axes[1].set_title(f"(b) Attention Subblock Coupling vs. RTN (rho={rho:.2f}, p={pval:.1e})")
    axes[1].legend(frameon=False, fontsize=7.3, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig3_quantization_propagation.pdf", png_dir / "stage1_ptq_and_coupling.png" if png_dir else None)
    plt.close(fig)


def make_fig4_wso_vs_wsd(eval_wsd: dict, eval_wso: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), dpi=300)
    labels = ["WSD", "WSO"]
    sft_losses = [eval_wsd["sft"]["final_task_loss"], eval_wso["sft"]["final_task_loss"]]
    ret_deltas = [eval_wsd["sft"]["retention_delta_nats"], eval_wso["sft"]["retention_delta_nats"]]
    axes[0].bar(labels, sft_losses, color=[OKABE_ITO[0], OKABE_ITO[1]], width=0.45)
    axes[0].set_title("(a) SFT Final Task Loss")
    axes[0].set_ylabel("Task Cross-Entropy (nats)")
    for i, r in enumerate(ret_deltas):
        axes[0].text(i, sft_losses[i], f"Δret={r:+.3f}", ha="center", va="bottom", fontsize=8)

    for idx, (name, ev) in enumerate([("WSD", eval_wsd), ("WSO", eval_wso)]):
        sweep = ev["grpo_sweep"]
        kls = [row["mean_kl"] for row in sweep]
        rews = [row["post_eval"]["mean_reward"] for row in sweep]
        axes[1].plot(kls, rews, marker="o", color=OKABE_ITO[idx], label=name, lw=2)
    axes[1].set_title("(b) Zero-RL GRPO Reward vs. KL")
    axes[1].set_xlabel("Mean KL Divergence")
    axes[1].set_ylabel("Countdown Mean Reward")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_wso_vs_wsd_posttrain.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4_stage1_trajectory_and_sft(report: dict, out_dir: Path, png_dir: Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), dpi=300)
    for run in ("soap_s42", "soap_s42_wso", "adamw_s42", "muon_s42", "shampoo_s42"):
        pts = report["runs"][run]["milestone_ptq"]
        if run.endswith("_wso"):
            pts = [p for p in pts if p["step"] >= 30517]
        steps = [p["step"] / 1000.0 for p in pts]
        vals = [p["int4_rtn_full_delta_nats"] for p in pts]
        axes[0].plot(steps, vals, marker="o", ms=3.5, color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8)
    axes[0].axvline(30.517, color="gray", linestyle=":", lw=1.2)
    axes[0].set_xlabel("Step (x1k)")
    axes[0].set_ylabel("Full INT4 RTN Drop ΔL (nats)")
    axes[0].set_title("(a) INT4 RTN Trajectory (WSO+EMA Branch at 80%)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

    order = ["soap_s42", "soap_s42_wso", "adamw_s42_wso", "adamw_s42", "muon_s42", "shampoo_s42"]
    for run in order:
        sft = report["runs"][run]["sft"]
        axes[1].scatter(
            sft["final_task_loss"],
            sft["retention_delta_nats"],
            color=RUN_COLORS[run],
            s=75,
            label=RUN_LABELS[run],
        )
    axes[1].set_xlabel("SFT Final Task Loss (nats, lower = faster learning)")
    axes[1].set_ylabel("Held-out Forgetting ΔL (nats)")
    axes[1].set_title("(b) 300-Step SFT Plasticity vs. Retention")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, out_dir / "fig4_wso_vs_wsd_posttrain.pdf", png_dir / "stage1_trajectory_and_sft.png" if png_dir else None)
    plt.close(fig)


def make_fig5_correlation(df, eval_wsd: dict, eval_wso: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=300)
    last = df.iloc[-1]
    metrics = {
        "erank_attn": float(last.get("mean_erank_attn", 0.0)),
        "erank_mlp": float(last.get("mean_erank_mlp", 0.0)),
        "vo_coupling": float(last.get("mean_vo_coupling", 0.0)),
        "ptq_int4_attn": float(eval_wsd["ptq"]["methods"]["int4_rtn"]["attn_delta_nats"]),
        "ptq_int4_mlp": float(eval_wsd["ptq"]["methods"]["int4_rtn"]["mlp_delta_nats"]),
        "sft_ret_delta": float(eval_wso["sft"]["retention_delta_nats"] - eval_wsd["sft"]["retention_delta_nats"]),
    }
    names = list(metrics.keys())
    vals = [metrics[n] for n in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=OKABE_ITO[2], alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_title("Summary Spectral & Downstream Diagnostics")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_posttrain_diagnostics.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig5_stage1_within_run(report: dict, out_dir: Path, png_dir: Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)
    sb = pd.DataFrame(report["subblock_rows"])
    order = ["soap_s42", "soap_s42_wso", "muon_s42", "shampoo_s42", "adamw_s42_wso", "adamw_s42"]

    mlp_rtn = sb[(sb["method"] == "int4_rtn") & (sb["btype"] == "mlp")]
    erank_rhos = [stats.spearmanr(mlp_rtn[mlp_rtn["run"] == r]["erank_in"], mlp_rtn[mlp_rtn["run"] == r]["delta_nats"])[0] for r in order]
    mmr_rhos = [stats.spearmanr(mlp_rtn[mlp_rtn["run"] == r]["weight_mmr"], mlp_rtn[mlp_rtn["run"] == r]["delta_nats"])[0] for r in order]
    y = np.arange(len(order))
    h = 0.36
    axes[0].barh(y - h / 2, erank_rhos, height=h, color=OKABE_ITO[0], label="MLP erank_in")
    axes[0].barh(y + h / 2, mmr_rhos, height=h, color=OKABE_ITO[1], label="Weight MMR")
    axes[0].axvline(0.0, color="gray", lw=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([RUN_LABELS[r] for r in order], fontsize=8)
    axes[0].set_xlabel("Within-Run Layer Spearman rho vs. MLP INT4 RTN")
    axes[0].set_title("(a) Layerwise MLP Predictors Across Optimizers")
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    regs = report["gate2_regressions"]
    keys = [
        ("Attn INT4 GPTQ (OLS)", "subblock_attn_int4_gptq_ols"),
        ("Attn INT4 RTN (Rank)", "subblock_attn_int4_rtn_rank"),
        ("Attn INT4 RTN (Run FE)", "subblock_attn_int4_rtn_run_fe_ols"),
        ("MLP INT4 RTN (OLS)", "subblock_mlp_int4_rtn_ols"),
        ("MLP INT4 RTN (Rank)", "subblock_mlp_int4_rtn_rank"),
        ("Pairwise INT4 RTN", "pairwise_int4_rtn_iface_over_baselines"),
    ]
    labels = [k[0] for k in keys]
    r2_base = [regs[k[1]]["r2_base"] for k in keys]
    d_r2 = [regs[k[1]]["delta_r2"] for k in keys]
    pvals = [regs[k[1]]["p_value"] for k in keys]
    y2 = np.arange(len(keys))
    axes[1].barh(y2, r2_base, color="#BDBDBD", label="Baseline R^2 (Depth+Outliers)")
    axes[1].barh(y2, d_r2, left=r2_base, color=OKABE_ITO[2], label="Added Curvature ΔR^2")
    for idx, pv in enumerate(pvals):
        axes[1].text(r2_base[idx] + d_r2[idx] + 0.015, idx, f"p={pv:.3f}", va="center", fontsize=7.8)
    axes[1].set_xlim(0.0, 1.02)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].set_xlabel("Explained Variance R^2")
    axes[1].set_title("(b) Gate 2 Nested Regression Variance Gain")
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig5_posttrain_diagnostics.pdf", png_dir / "stage1_within_run_and_gate2.png" if png_dir else None)
    plt.close(fig)

    if png_dir is not None:
        # Depth profile chart across layers 0..11 for GitHub README
        fig_d, ax_d = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=240)
        attn_rtn = sb[(sb["method"] == "int4_rtn") & (sb["btype"] == "attn")]
        for run in ("soap_s42", "soap_s42_wso", "muon_s42", "shampoo_s42", "adamw_s42"):
            sub = attn_rtn[attn_rtn["run"] == run].sort_values("layer")
            ax_d[0].plot(sub["layer"], sub["delta_nats"] * 1000.0, marker="o", ms=3.5, color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8)
            ax_d[1].plot(sub["layer"], sub["vo_coupling"], marker="o", ms=3.5, color=RUN_COLORS[run], label=RUN_LABELS[run], lw=1.8)
        ax_d[0].set_title("(a) Layerwise Attention INT4 RTN Drop (x1e-3 nats)")
        ax_d[0].set_xlabel("Transformer Layer Index")
        ax_d[0].set_ylabel("INT4 RTN Drop (millinats)")
        ax_d[0].legend(frameon=False, fontsize=7.6, loc="upper right")
        ax_d[1].set_title("(b) Layerwise Intra-Head V->O Alignment (C^VO)")
        ax_d[1].set_xlabel("Transformer Layer Index")
        ax_d[1].set_ylabel("C^VO")
        fig_d.tight_layout()
        fig_d.savefig(png_dir / "stage1_layer_depth_profile.png", bbox_inches="tight", dpi=240, facecolor="white")
        plt.close(fig_d)


def write_latex_table(eval_wsd: dict, eval_wso: dict, out_dir: Path) -> None:
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        "Schedule & Base Loss (nats) & INT4 Attn $\\Delta\\mathcal{L}$ & INT4 MLP $\\Delta\\mathcal{L}$ & SFT Task Loss \\\\\n"
        "\\midrule\n"
        f"WSD & {eval_wsd['ptq']['base_loss_nats']:.4f} & "
        f"{eval_wsd['ptq']['methods']['int4_rtn']['attn_delta_nats']:.4f} & "
        f"{eval_wsd['ptq']['methods']['int4_rtn']['mlp_delta_nats']:.4f} & "
        f"{eval_wsd['sft']['final_task_loss']:.4f} \\\\\n"
        f"WSO & {eval_wso['ptq']['base_loss_nats']:.4f} & "
        f"{eval_wso['ptq']['methods']['int4_rtn']['attn_delta_nats']:.4f} & "
        f"{eval_wso['ptq']['methods']['int4_rtn']['mlp_delta_nats']:.4f} & "
        f"{eval_wso['sft']['final_task_loss']:.4f} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n"
        "\\caption{Stage 0A summary diagnostics comparing WSD vs. WSO.}\n"
        "\\end{table}\n"
    )
    (out_dir / "summary_table.tex").write_text(tex, encoding="utf-8")


def write_stage1_latex_table(report: dict, out_dir: Path) -> None:
    order = ["muon_s42", "adamw_s42", "shampoo_s42", "soap_s42_wso", "adamw_s42_wso", "soap_s42"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Stage~1 ($124\\text{M}$, $2.5\\text{B}$ tokens) summary at step $38{,}147$ across optimizers and schedules.}",
        "\\label{tab:stage1_summary}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Run & Val & \\texttt{INT4} RTN & $V{\\to}O$ Rot & \\texttt{INT4} GPTQ & \\texttt{FP8} & SFT / $\\Delta_{\\text{ret}}$ & $C^{\\text{VO}}$ \\\\",
        "\\midrule",
    ]
    for r in order:
        d = report["runs"][r]
        val_loss = d["summary"].get("last_val_loss", float("nan"))
        ptq = d["ptq_summary"]
        rtn = ptq["methods"]["int4_rtn"]["full_delta_nats"]
        vo = ptq["vo_rotated_int4_rtn_full"]
        gptq = ptq["methods"]["int4_gptq"]["full_delta_nats"]
        fp8 = ptq["methods"]["fp8"]["full_delta_nats"]
        sft_l = d["sft"]["final_task_loss"]
        sft_r = d["sft"]["retention_delta_nats"]
        vo_c = d["coupling_summary"].get("mean_vo_coupling", 0.0)
        lines.append(
            f"{RUN_LABELS[r]} & ${val_loss:.4f}$ & ${rtn:.4f}$ & ${vo:.4f}$ & ${gptq:.4f}$ & ${fp8:.4f}$ & ${sft_l:.3f} / {sft_r:+.4f}$ & ${vo_c:.4f}$ \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (out_dir / "summary_table.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate2-report", default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--png-dir", default=None)
    parser.add_argument("--metrics-parquet", default=None)
    parser.add_argument("--eval-wsd", default=None)
    parser.add_argument("--eval-wso", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = Path(args.png_dir) if args.png_dir else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_schematic(out_dir, png_dir)

    if args.gate2_report is not None:
        report = json.loads(Path(args.gate2_report).read_text(encoding="utf-8"))
        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(args.gate2_report).parent
        make_fig2_stage1_evolution(runs_dir, out_dir, png_dir)
        make_fig3_stage1_ptq(report, out_dir, png_dir)
        make_fig4_stage1_trajectory_and_sft(report, out_dir, png_dir)
        make_fig5_stage1_within_run(report, out_dir, png_dir)
        write_stage1_latex_table(report, out_dir)
        print(f"Generated Stage 1 vector PDFs + summary_table.tex in {out_dir}" + (f" and PNGs in {png_dir}" if png_dir else ""))
        return

    if not args.metrics_parquet or not args.eval_wsd or not args.eval_wso:
        parser.error("Provide --gate2-report or all of --metrics-parquet, --eval-wsd, --eval-wso.")

    df = pq.read_table(args.metrics_parquet).to_pandas()
    eval_wsd = json.loads(Path(args.eval_wsd).read_text(encoding="utf-8"))
    eval_wso = json.loads(Path(args.eval_wso).read_text(encoding="utf-8"))

    make_fig2_evolution_and_lag(df, out_dir)
    make_fig3_ptq_scatter(eval_wsd, eval_wso, out_dir)
    make_fig4_wso_vs_wsd(eval_wsd, eval_wso, out_dir)
    make_fig5_correlation(df, eval_wsd, eval_wso, out_dir)
    write_latex_table(eval_wsd, eval_wso, out_dir)
    print(f"Generated 5 vector PDFs + summary_table.tex in {out_dir}")


if __name__ == "__main__":
    main()
