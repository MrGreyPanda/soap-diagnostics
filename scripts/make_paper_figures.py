"""Generate all 5 vector PDF paper figures (pdf.fonttype=42, Okabe-Ito, 300 DPI) + .tex tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Okabe-Ito colorblind-safe palette
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def make_fig1_schematic(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=300)
    ax.axis("off")
    boxes = [
        (0.04, 0.52, 0.22, 0.30, "Layer l W_O / W_down\nPre-Norm L_A (axis='out')", OKABE_ITO[0]),
        (0.32, 0.52, 0.24, 0.30, "Peri-RMSNorm D_gamma\nUnscale: D_g^-1 L_A D_g^-1\nPullback: D_g R_B D_g", OKABE_ITO[1]),
        (0.62, 0.52, 0.32, 0.30, "Layer l+1 Inputs\nR_B (axis='in') -> C_excess", OKABE_ITO[2]),
        (0.04, 0.10, 0.42, 0.28, "Intra-Attention: QK-Norm/RoPE (C^QK) & V->O (C^VO)", OKABE_ITO[3]),
        (0.52, 0.10, 0.42, 0.28, "Intra-MLP SwiGLU: Subspace + Diag Correlation", OKABE_ITO[4]),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.18, edgecolor=color, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(0.32, 0.67), xytext=(0.26, 0.67), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.62, 0.67), xytext=(0.56, 0.67), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("Fig. 1: Olmo2 Curvature Interface Extraction", fontsize=11, fontweight="bold")
    fig.savefig(out_dir / "fig1_interface_schematic.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_evolution_and_lag(df, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), dpi=300)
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
    ax.set_title("Fig. 3: Quantization Error Propagation (INT4 RTN)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_quantization_propagation.pdf", bbox_inches="tight", dpi=300)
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
    ax.set_title("Fig. 5: Summary Spectral & Downstream Diagnostics")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_posttrain_diagnostics.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-parquet", required=True)
    parser.add_argument("--eval-wsd", required=True)
    parser.add_argument("--eval-wso", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(args.metrics_parquet).to_pandas()
    eval_wsd = json.loads(Path(args.eval_wsd).read_text(encoding="utf-8"))
    eval_wso = json.loads(Path(args.eval_wso).read_text(encoding="utf-8"))

    make_fig1_schematic(out_dir)
    make_fig2_evolution_and_lag(df, out_dir)
    make_fig3_ptq_scatter(eval_wsd, eval_wso, out_dir)
    make_fig4_wso_vs_wsd(eval_wsd, eval_wso, out_dir)
    make_fig5_correlation(df, eval_wsd, eval_wso, out_dir)
    write_latex_table(eval_wsd, eval_wso, out_dir)
    print(f"Generated 5 vector PDFs + summary_table.tex in {out_dir}")


if __name__ == "__main__":
    main()
