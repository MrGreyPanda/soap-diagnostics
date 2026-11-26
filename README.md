# soap-diagnostics

[![CI](https://github.com/MrGreyPanda/soap-diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/MrGreyPanda/soap-diagnostics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Reading the Optimizer's Mind: What SOAP Eigenbases Reveal About Cross-Layer Error Propagation, Quantization, and Post-Training Stability**

`soap-diagnostics` instruments Kronecker-factored second-order optimizers (**SOAP**) during LLM pre-training to extract scale-invariant curvature eigenbases $(L_l, R_l)$ across every hidden linear projection (`W_Q, W_K, W_V, W_O, W_gate, W_up, W_down`) on a unified `OLMo-2` (`Peri-RMSNorm` + `QK-Norm` + `RoPE` + `SwiGLU`) ladder (`124M` birth-to-convergence and `allenai/OLMo-2-0425-1B` `stage1-*` continuation).

![Architecture Overview](docs/architecture_overview.png)

---

## Core Research Questions

1. **Cross-Layer Information Flow (RQ1):** Does null-adjusted cross-layer curvature coupling (`C_excess`) between Layer $l$ output eigenbasis $L_l$ (`axis="out"`) and Layer $l+1$ input eigenbasis $R_{l+1}$ (`axis="in"`) reveal functional circuits and diagnose rank collapse earlier than loss curves or activation PCA?
2. **Quantization Error Propagation (RQ2 — *Beyond Outliers*):** Does cross-layer curvature coupling (separating rotational Attention `QK`/`VO` paths from coordinate-privileged `SwiGLU` MLP paths) predict Attention-vs-MLP `INT4`/`FP8` PTQ degradation and super-additive pairwise interaction $\Delta_{\text{pair}}(l, l+1)$ in cross-entropy loss (nats) across optimizers (`AdamW`, `Shampoo`, `Muon`, `SOAP`) better than isolated single-layer Kurtosis or Max-to-Mean Ratio (MMR)?
3. **Post-Training Stability & WSO vs. WSD in Zero-RL GRPO (RQ3–4, Gate 2 conditional):** Does Warmup-Stable-Only (`WSO` / `WSO + EMA`) retain an advantage over Warmup-Stable-Decay (`WSD`) under `Countdown` Zero-RL **GRPO** Reward–KL Pareto sweeps, and do pre-training spectral entropy / tail eigenvalues predict post-training KL stability?

---

## Key Methodological Safeguards

**Scale-Invariant Coupling:** Computes trace-normalized Frobenius overlap $C^{\text{Frob}}$ minus the exact Haar-random baseline, with a `PR/d > 0.95` stability guard and exact analytical $O(d)$ Haar $z$-score (`z_Haar`) via centered Frobenius norms:

$$C^{\text{rand}}(A \to B) = \frac{\sqrt{\operatorname{PR}(L_A)\,\operatorname{PR}(R_B)}}{d}, \qquad \tilde{C}^{\text{excess}}(A \to B) = \frac{C^{\text{Frob}}(A \to B) - C^{\text{rand}}(A \to B)}{\max(1 - C^{\text{rand}}(A \to B),\; \varepsilon)}$$

**`Olmo2` Interface Wiring:** Distinguishes post-norm residual un-scaling (RQ1) from pre-norm quantization sensitivity pullback (RQ2) across `Peri-RMSNorm` boundaries, handles `q_norm`/`k_norm` + `rotate_half` RoPE pairs + GQA head slicing, measures cross-head Frobenius energy in $R_O$, and compares against `Lag-k` ($k \in \{1, 2, 4, 8\}$) residual controls:

$$\text{RQ1 (post-norm residual): } D_\gamma^{-1} L_A D_\gamma^{-1} \to R_B, \qquad \text{RQ2 (pre-norm pullback): } L_A \to D_\gamma R_B D_\gamma$$

**`fp32` Spectral Extraction & `(B, T)` Parity:** Keeps fast 1-step QR during training while extracting exact `fp32` spectra/eigenvectors only on logging steps, paired with a standalone `fp32` frozen Kronecker accumulator at strict training `(B, T)` parity for `AdamW`, `Muon`, and `Shampoo`.

**Nats-Based Pairwise PTQ & Rotation Control:** Computes $\Delta_{\text{pair}}(l, l+1)$ strictly in cross-entropy nats (avoiding $\exp(\mathcal{L})$ convexity bias) alongside an output-preserving per-head `V -> O` orthogonal rotation check.

---

## Repository Structure

```text
soap-diagnostics/
├── configs/
│   ├── toy_10m.yaml                # Stage 0A local CPU/MPS smoke config (16M Olmo2, seq_len=256)
│   ├── olmo2_124m.yaml             # Stage 0B/1 config (123.6M total / 85.0M non-emb, seq_len=1024)
│   ├── olmo2_1b_stage2.yaml        # Stage 0B/2 config (OLMo-2-0425-1B, 1.485B params, seq_len=2048)
│   └── olmo2_1b_pinned_ref.json    # Pinned HF revision: stage1-step1907359-tokens4001B
├── src/
│   ├── optim/
│   │   ├── soap.py                 # Vendored nikhilvyas/SOAP (fp32 grad promotion + MPS QR/eigh fallback)
│   │   ├── soap_instrumented.py    # Hybrid AdamW routing, axis assertions, fp32 eigh extraction
│   │   ├── baselines.py            # AdamW, Muon (NS-5 + arXiv:2502.16982 LR scaling), Shampoo
│   │   └── frozen_fisher.py        # 64–128 batch fp32 (L_l, R_l) accumulator at exact (B, T) parity
│   ├── analysis/
│   │   ├── spectral_metrics.py     # erank, PR, C^excess, z_Haar, C^PA_k, Olmo2 4-interface metrics
│   │   └── quant_eval.py           # INT4 (RTN + GPTQ), FP8, Δ_pair (nats), V->O rotation, baselines
│   ├── posttrain/
│   │   ├── sft_probe.py            # Fixed-step SFT task-loss vs. held-out PPL retention probe
│   │   └── grpo_probe.py           # Countdown Zero-RL GRPO probe + local ref_policy beta_KL sweep
│   └── train/
│       ├── data.py                 # Deterministic mmap token shard stream & disjoint calib/eval splits
│       └── trainer.py              # WSD/WSO/EMA branching, SIGTERM auto-resume, Parquet telemetry
├── scripts/
│   ├── pin_olmo2_revision.py       # Pin pre-cooldown OLMo-2-0425-1B revision from HF Hub
│   ├── prepare_data.py             # Deterministic token sharding (TinyStories / ClimbMix / olmo-mix)
│   ├── profile_vram.py             # Peak VRAM + 8192x8192 QR/eigh step overhead profiler
│   ├── run_train.py                # Unified training CLI (Stage 0A–2)
│   ├── run_eval_suite.py           # Offline PTQ, V->O rotation, SFT, and GRPO sweep runner
│   └── make_paper_figures.py       # Vector PDFs (pdf.fonttype=42, Okabe-Ito, 300 DPI) + .tex table
├── tests/                          # 13 pytest mathematical, invariance, and determinism tests
├── RESEARCH_PLAN.md                # Full experimental design, gaps, & ~$200 H100 budget ladder
└── REFERENCES.md                   # Curated bibliography
```

---

## Quickstart & Verification

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
```

### Stage 0A Local End-to-End Dry Run (Zero-Cost)

```bash
# 1. Prepare deterministic disjoint token shards
.venv/bin/python scripts/prepare_data.py --target-tokens 500000 --out-dir artifacts/toy_data

# 2. Train 300-step 16M Olmo2 model and branch WSD vs. WSO at step 220
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --out-dir artifacts/toy_run/wsd --schedule wsd --stop-at-step 220 --no-resume
mkdir -p artifacts/toy_run/wso/latest && cp artifacts/toy_run/wsd/latest/checkpoint.pt artifacts/toy_run/wso/latest/checkpoint.pt
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data --out-dir artifacts/toy_run/wsd --schedule wsd
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data --out-dir artifacts/toy_run/wso --schedule wso

# 3. Run PTQ, V->O rotation, SFT, and GRPO probes + generate vector PDFs
.venv/bin/python scripts/run_eval_suite.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --checkpoint artifacts/toy_run/wsd/milestones/model_step_300.pt --out-json artifacts/toy_run/eval_wsd.json
.venv/bin/python scripts/run_eval_suite.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --checkpoint artifacts/toy_run/wso/milestones/model_step_300.pt --out-json artifacts/toy_run/eval_wso.json
.venv/bin/python scripts/make_paper_figures.py \
  --metrics-parquet artifacts/toy_run/wsd/metrics_wsd.parquet \
  --eval-wsd artifacts/toy_run/eval_wsd.json \
  --eval-wso artifacts/toy_run/eval_wso.json \
  --out-dir artifacts/toy_figures
```

---

## Verified Stage 0A Results

* **Test Suite:** `13/13` tests passing (`pytest`), verifying bilinear/scalar/orthogonal/RMSNorm scale invariance (`< 1e-4`), analytical Haar null calibration (`sigma_Haar`), `fp32` eigenvector orthogonality ($\|Q^\top Q - I\|_F \le 9.25\times 10^{-6}$), `bfloat16` SOAP stability, `(B, T)` frozen Fisher parity, `V->O` PTQ rotation invariance, and exact `SIGTERM` checkpoint/RNG resume determinism.
* **End-to-End Pipeline:** Verified on a `16M` `Olmo2Config` dry run (`307,200` tokens, `WSD` vs. `WSO` branched at step 220) producing zero-NaN Parquet telemetry (`37` metrics), `bf16` weights + `fp32` top/bottom-64 spectra, `INT4` RTN/`GPTQ`/`FP8` PTQ + `V->O` rotation metrics, `SFT`/`Countdown` GRPO sweeps, and 5 publication vector PDFs + `.tex` table.

---

## Acknowledgments

* `src/optim/soap.py` adapts [`nikhilvyas/SOAP`](https://github.com/nikhilvyas/SOAP) (Vyas et al., ICLR 2025, `arXiv:2409.11321`) with `fp32` gradient promotion for `bfloat16` training and Apple MPS CPU-fallback for `qr`/`eigh`.
* Stage 2 continuation targets [`allenai/OLMo-2-0425-1B`](https://huggingface.co/allenai/OLMo-2-0425-1B) (`stage1-step1907359-tokens4001B`).
