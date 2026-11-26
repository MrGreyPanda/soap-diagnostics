# soap-diagnostics

**Paper 1:** *Reading the Optimizer's Mind: What SOAP Eigenbases Reveal About Cross-Layer Error Propagation, Quantization, and RL Post-Training*

## Research Scope
- **Cross-Layer Information Flow:** Tracking principal-angle alignment between Layer $l$ output eigenbases ($R_l$) and Layer $l+1$ input eigenbases ($L_{l+1}$) across pre-training.
- **Quantization Propagation:** Explaining Attention (`W_Q, W_K, W_V, W_O`) vs. MLP (`W_gate, W_up, W_down`) `INT4`/`FP8` PTQ degradation via cross-layer curvature coupling.
- **Post-Trainability & WSO vs. WSD in GRPO:** Testing whether pre-training SOAP spectra and non-decaying (WSO) vs. decaying (WSD) schedules predict SFT and GRPO reasoning stability.

## Planned Structure
- `configs/` — Pinned YAML experiment configurations
- `src/` — Instrumented SOAP logger, scale-invariant spectral metrics, PTQ & GRPO probes
- `scripts/` — Stage 0–2 runners and publication plotting pipeline
- `paper/` — LaTeX source and vector PDF figures
