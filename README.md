# soap-diagnostics

[![CI](https://github.com/MrGreyPanda/soap-diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/MrGreyPanda/soap-diagnostics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Reading the Optimizer's Mind: What SOAP Eigenbases Reveal About Cross-Layer Error Propagation, Quantization, and Post-Training Stability**

`soap-diagnostics` instruments Kronecker-factored second-order optimizers (**SOAP**) during LLM pre-training to extract scale-invariant curvature eigenbases $(L_l, R_l)$ across every hidden linear projection (`W_Q, W_K, W_V, W_O, W_gate, W_up, W_down`) on a unified `OLMo-2` (`Peri-RMSNorm` + `QK-Norm` + `RoPE` + `SwiGLU`) ladder (`124M` birth-to-convergence and `allenai/OLMo-2-0425-1B` `stage1-*` continuation).

📄 **[Read the Draft Paper (PDF)](paper/main.pdf)** · 📝 **[Stage 2 Compute Grant Proposal](docs/compute_grant_proposal.md)** · 📊 **[Reproducible Stage 1 Data (`results/`)](results/)**

![Architecture Overview](docs/architecture_overview.png)

---

## Key Stage 1 Results (`OLMo2-124M`, `6 × 2.5B = 15B` Tokens)

Across six controlled `2.50B`-token runs (`38,147` steps on `Nemotron-ClimbMix`) spanning `SOAP`, `Muon`, `Shampoo`, and `AdamW` under `WSD` decay and `80%`-branched `WSO+EMA`, optimizers reach similar pre-training validation loss yet leave starkly different curvature and quantization geometry:

| Run (`seed=42`) | Val Loss (`eval.npy`) | PTQ Base Loss | `INT4` RTN $\Delta\mathcal{L}$ | $V{\to}O$ Rot RTN | `INT4` GPTQ $\Delta\mathcal{L}$ | `FP8` $\Delta\mathcal{L}$ | SFT Final / Ret $\Delta$ | Attn `erank` | $C^{\text{VO}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Muon (`WSD`)** | **3.0734** | 2.7719 | +0.0369 | +0.0641 | +0.0126 | +0.0038 | 2.065 / +0.0177 | 38.2 | 0.0237 |
| **AdamW (`WSD`)** | 3.0940 | 2.7720 | **+0.0079** | +0.0171 | **+0.0030** | +0.0022 | 1.974 / +0.0017 | 65.9 | 0.1400 |
| **Shampoo (`WSD`)** | 3.1024 | 2.7691 | +0.0184 | +0.0280 | +0.0101 | +0.0020 | 2.145 / +0.0040 | 63.1 | **0.1671** |
| **SOAP (`WSO+EMA`)** | 3.1205 | 2.6354 | +0.0325 | +0.0685 | +0.0104 | +0.0023 | 1.764 / +0.0409 | **67.7** | 0.0326 |
| **AdamW (`WSO+EMA`)** | 3.1283 | 2.6338 | +0.0096 | **+0.0148** | +0.0061 | **+0.0018** | 1.722 / **+0.0004** | 57.3 | 0.1473 |
| **SOAP (`WSD`)** | 3.1328 | 2.8452 | **+0.0606** | **+0.1157** | +0.0122 | +0.0057 | **1.472** / +0.0330 | 30.6 | 0.0124 |

### Headline Empirical Findings

![Stage 1 PTQ and Attention V->O Coupling](docs/figures/stage1_ptq_and_coupling.png)

1. **`7.7×` Optimizer PTQ Gap & Attention $C^{\text{VO}}$ Correlation:** `SOAP-WSD` degrades $7.7\times$ more under weight-only `INT4` RTN (`+0.0606` nats) than `AdamW-WSD` (`+0.0079` nats), with `Muon` second most fragile (`+0.0369` nats) and `Shampoo` intermediate (`+0.0184` nats). Across all 72 Attention subblocks (`6 runs × 12 layers`), intra-head $V \to O$ alignment ($C^{\text{VO}}$) correlates inversely with `INT4` RTN degradation at **Spearman $\rho = -0.7617$ ($p = 7.97 \times 10^{-15}$)**. Random per-head $V \to O$ orthogonal rotations roughly double `INT4` RTN error across every model.

![Stage 1 Subspace Evolution and Lag-k Decay](docs/figures/stage1_subspace_evolution.png)

2. **`WSO+EMA` Reverses Terminal Cooldown Collapse (`-46%` INT4 RTN Drop):** During linear `WSD` decay (`30,517 → 38,147`), `SOAP`'s attention effective rank drops to `30.6` (`MLP` `erank=76.4`, $C^{\text{VO}}=0.0124$). Branching at 80% tokens into constant LR + EMA (`WSO+EMA`) more than doubles attention `erank` (`67.7`), nearly triples $C^{\text{VO}}$ (`0.0326`), and cuts `INT4` RTN degradation by **$46\%$** (`0.0606 → 0.0325` nats) and `FP8` error by **$60\%$** (`0.0057 → 0.0023` nats). Cross-layer alignment also decays monotonically with residual distance (`Lag k=1 > k=4 > k=8`).

![Stage 1 Layerwise Depth Profile](docs/figures/stage1_layer_depth_profile.png)

3. **Early Layers Drive Attention Quantization Fragility:** Layerwise profiling across layers `0..11` shows early blocks (`Layers 0–2`) carry the highest `INT4` RTN drop and near-zero $C^{\text{VO}}$ on `SOAP`/`Muon`, whereas `AdamW` and `Shampoo` maintain higher $C^{\text{VO}}$ across depth (rising to `0.31–0.47` in late layers).

![Stage 1 Trajectory and SFT Plasticity](docs/figures/stage1_trajectory_and_sft.png)

4. **Within-Model Regressions & SFT Plasticity–Retention Trade-Off:** Splitting Attention and SwiGLU MLP subblocks by their physical interfaces, curvature geometry adds statistically significant variance above depth and scalar outlier metrics (weight/activation MMR and Kurtosis):
   - **Attention PTQ:** $\Delta R^2 = +0.142$ ($p = 0.0130$) on `INT4` GPTQ OLS, $\Delta R^2 = +0.071$ ($p = 0.0151$) on `INT4` RTN rank, and **$\Delta R^2 = +0.065$ ($p = 0.0160$) on `INT4` RTN even with run fixed effects**.
   - **MLP PTQ:** $\Delta R^2 = +0.062$ ($p = 0.0408$ OLS) on `INT4` RTN; within `SOAP-WSD` and `SOAP-WSO+EMA`, input `erank` predicts layerwise MLP degradation at **$\rho = -0.895$ and $\rho = -0.881$** (vs. weight MMR $\rho = -0.210$ and $-0.077$).
   - **SFT vs. GRPO Scope Check:** Under 300-step SFT, `SOAP-WSD` achieves the lowest final task loss (`1.472` vs. `1.974` for `AdamW`) at higher held-out forgetting (`+0.0330` vs. `+0.0017` nats). Conversely, at `124M`, adjacent pairwise interactions $\Delta_{\text{pair}}(l, l+1)$ remain small (`< 6e-4` nats, $p = 0.45\text{--}0.60$) and Zero-RL Countdown GRPO stays near baseline ($\text{pass@8} \le 0.125$), focusing Stage 2 (`OLMo-2-0425-1B`) directly on PTQ geometry, pairwise scaling, and SFT retention.

![Stage 1 Within-Run Predictors and Gate 2 Regressions](docs/figures/stage1_within_run_and_gate2.png)

---

## Core Research Questions

1. **Cross-Layer Information Flow (RQ1):** Does null-adjusted cross-layer curvature coupling (`C_excess`) between Layer $l$ output eigenbasis $L_l$ (`axis="out"`) and Layer $l+1$ input eigenbasis $R_{l+1}$ (`axis="in"`) reveal functional circuits and diagnose rank collapse earlier than loss curves or activation PCA?
2. **Quantization Error Propagation (RQ2 — *Beyond Outliers*):** Does cross-layer curvature geometry (separating rotational Attention `QK`/`VO` paths from coordinate-privileged `SwiGLU` MLP paths) predict Attention-vs-MLP `INT4`/`FP8` PTQ degradation and super-additive pairwise interaction $\Delta_{\text{pair}}(l, l+1)$ in cross-entropy loss (nats) across optimizers (`AdamW`, `Shampoo`, `Muon`, `SOAP`) better than isolated single-layer Kurtosis or Max-to-Mean Ratio (MMR)?
3. **Post-Training Plasticity Under WSO vs. WSD (RQ3):** Does keeping constant learning rate + EMA (`WSO+EMA`) vs. terminal decay (`WSD`) preserve PTQ resilience and alter SFT plasticity vs. held-out retention across scales?

---

## Key Methodological Safeguards

**Scale-Invariant Coupling:** Computes trace-normalized Frobenius overlap $C^{\text{Frob}}$ minus the exact Haar-random baseline, with a `PR/d > 0.95` stability guard and exact analytical $O(d)$ Haar $z$-score (`z_Haar`) via centered Frobenius norms:

$$C^{\text{rand}}(A \to B) = \frac{\sqrt{\operatorname{PR}(L_A)\,\operatorname{PR}(R_B)}}{d}, \qquad \tilde{C}^{\text{excess}}(A \to B) = \frac{C^{\text{Frob}}(A \to B) - C^{\text{rand}}(A \to B)}{\max(1 - C^{\text{rand}}(A \to B),\; \varepsilon)}$$

**`Olmo2` Interface Wiring:** Distinguishes post-norm residual un-scaling (RQ1) from pre-norm quantization sensitivity pullback (RQ2) across `Peri-RMSNorm` boundaries, handles `q_norm`/`k_norm` + `rotate_half` RoPE pairs + GQA head slicing, measures cross-head Frobenius energy in $R_O$, and compares against `Lag-k` ($k \in \{1, 2, 4, 8\}$) residual controls:

$$\text{RQ1 (post-norm residual): } D_\gamma^{-1} L_A D_\gamma^{-1} \to R_B, \qquad \text{RQ2 (pre-norm pullback): } L_A \to D_\gamma R_B D_\gamma$$

**`fp32` Spectral Extraction & `(B, T)` Parity:** Keeps fast 1-step QR during training while extracting exact `fp32` spectra/eigenvectors only on logging steps, paired with a standalone `fp32` frozen Kronecker accumulator at strict training `(B, T)` parity for `AdamW`, `Muon`, and `Shampoo` (verified at Pearson $r = 0.9916$ / Spearman $\rho = 0.9851$ on summary interfaces at $1.74\%$ logging overhead).

**Nats-Based Pairwise PTQ & Rotation Control:** Computes $\Delta_{\text{pair}}(l, l+1)$ strictly in cross-entropy nats (avoiding $\exp(\mathcal{L})$ convexity bias) alongside an output-preserving per-head `V -> O` orthogonal rotation check.

---

## Repository Structure

```text
soap-diagnostics/
├── configs/
│   ├── toy_10m.yaml                # Local CPU/MPS smoke config (16M Olmo2, seq_len=256)
│   ├── olmo2_124m.yaml             # Stage 1 config (123.6M total / 85.0M non-emb, seq_len=1024)
│   ├── olmo2_1b_stage2.yaml        # Stage 2 config (OLMo-2-0425-1B, 1.485B params, seq_len=2048)
│   └── olmo2_1b_pinned_ref.json    # Pinned HF revision: stage1-step1907359-tokens4001B
├── src/
│   ├── optim/
│   │   ├── soap.py                 # Vendored nikhilvyas/SOAP (fp32 state restore, MPS fallback)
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
│   ├── analyze_stage1_gate2.py     # Subblock/pairwise regression & milestone PTQ aggregator
│   └── make_paper_figures.py       # Vector PDFs (pdf.fonttype=42, Okabe-Ito) + GitHub PNGs + .tex
├── results/                        # Lightweight reproducible Stage 1 CSV/JSON outputs (218 KB total)
├── docs/
│   ├── figures/                    # Rendered PNG figures displayed in README
│   ├── architecture_overview.png   # Olmo2 curvature interface overview
│   └── compute_grant_proposal.md   # Stage 2 compute grant proposal (with full citations)
├── paper/
│   ├── main.tex                    # LaTeX manuscript (Chapters 1–5)
│   ├── main.pdf                    # Compiled manuscript PDF
│   ├── references.bib              # BibTeX bibliography (34 entries)
│   └── figures/                    # Publication vector PDFs + summary_table.tex
├── tests/                          # 17 pytest mathematical, invariance, bfloat16 & determinism tests
├── RESEARCH_PLAN.md                # Full experimental design & budget ladder
└── REFERENCES.md                   # Curated bibliography
```

---

## Quickstart & Reproduction

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
```

### Inspect Stage 1 Statistics & Regenerate Figures

Lightweight Stage 1 summaries (`stage1_summary.csv`, `stage1_milestone_ptq.csv`, `stage1_subblock_ptq.csv`, and `stage1_regressions.json`) are committed under [`results/`](results/). With full Parquet/eval telemetry under `artifacts/stage1_runs/`, Gate 2 regressions and all figures regenerate in one command:

```bash
.venv/bin/python scripts/analyze_stage1_gate2.py \
  --from-report artifacts/stage1_runs/stage1_gate2_report.json \
  --out-json artifacts/stage1_runs/stage1_gate2_report.json

.venv/bin/python scripts/make_paper_figures.py \
  --gate2-report artifacts/stage1_runs/stage1_gate2_report.json \
  --runs-dir artifacts/stage1_runs \
  --out-dir paper/figures \
  --png-dir docs/figures
```

### Local End-to-End Dry Run (`16M` Smoke Config)

```bash
.venv/bin/python scripts/prepare_data.py --target-tokens 500000 --out-dir artifacts/toy_data
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --out-dir artifacts/toy_run/wsd --schedule wsd --stop-at-step 220 --no-resume
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --out-dir artifacts/toy_run/wsd --schedule wsd
.venv/bin/python scripts/run_train.py --config configs/toy_10m.yaml --data-dir artifacts/toy_data \
  --out-dir artifacts/toy_run/wso --branch-from artifacts/toy_run/wsd --schedule wso
```

---

## Acknowledgments

* `src/optim/soap.py` adapts [`nikhilvyas/SOAP`](https://github.com/nikhilvyas/SOAP) (Vyas et al., ICLR 2025, `arXiv:2409.11321`) with `fp32` state restoration for `bfloat16` training and Apple MPS CPU-fallback for `qr`/`eigh`.
* Stage 2 continuation targets [`allenai/OLMo-2-0425-1B`](https://huggingface.co/allenai/OLMo-2-0425-1B) (`stage1-step1907359-tokens4001B`).
