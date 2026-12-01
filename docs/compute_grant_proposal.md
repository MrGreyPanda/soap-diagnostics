# Compute Grant Proposal: *Reading the Optimizer's Mind*

**Project Title:** *Reading the Optimizer's Mind: What SOAP Eigenbases Reveal About Cross-Layer Error Propagation, Quantization, and Post-Training Stability*  
**Applicant:** Simon Menzi (BSc Computational Science & Engineering, ETH Zurich; 3 years Backend Software Engineering)  
**Repository:** `MrGreyPanda/soap-diagnostics` (open-source, MIT License)  
**Requested Scope:** Stage 2 (`OLMo-2-0425-1B`, 1.485B parameters) + Multi-Seed Scaling Validation

---

## 1. Summary

Pre-training language models with second-order Kronecker-factored optimizers such as SOAP (Vyas et al., 2025) constructs left and right gradient-covariance matrices $(L_l, R_l)$ and their eigenbases for every hidden linear layer, then discards them once training finishes. Recent quantization work (*Beyond Outliers*; Vlassis et al., 2025) shows that optimizer choice (AdamW, Shampoo, Muon) strongly changes INT4 and FP8 post-training quantization (PTQ) resilience in ways that single-layer outlier statistics—weight Kurtosis, Max-to-Mean Ratio (MMR), or massive activations (Dettmers et al., 2022; Sun et al., 2024)—cannot predict.

We hypothesize that **cross-layer curvature alignment** between an upstream layer's output covariance eigenbasis ($L_l$) and the downstream layer's input sensitivity eigenbasis ($R_{l+1}$) mediates how quantization perturbations propagate across Transformer blocks, driving super-additive pairwise layer degradation $\Delta_{\text{pair}}(l, l+1)$. We also test whether keeping training at constant learning rate without terminal decay (WSO vs. WSD; Hu et al., 2024; Hägele et al., 2024; Yano et al., 2026) improves or degrades policy stability under Zero-RL reinforcement learning.

All diagnostic software, unit tests (**17/17** passing), Stage 0 hardware pilots, and **Stage 1 (`6 × 2.5B = 15B` training tokens across four optimizers on `OLMo2-124M` on `Nemotron-ClimbMix`; Diao et al., 2025)** have already been completed on self-funded compute. Stage 1 cleanly reproduces *Beyond Outliers*' optimizer PTQ hierarchy (`SOAP-WSD` is $7.7\times$ worse under INT4 RTN than `AdamW-WSD`), shows that branching `SOAP` into `WSO+EMA` at $80\%$ cuts INT4 RTN error by $46\%$, and passes Gate 2 statistical regressions over scalar outlier metrics ($\Delta R^2 = +0.065, p = 0.0160$ with run fixed effects; Attention $C^{\text{VO}}$ Spearman $\rho = -0.7617$). This proposal requests compute funding to carry these validated findings to `1.485B` scale (`allenai/OLMo-2-0425-1B`; OLMo Team, 2025) and publish all curvature logs, milestone weights, and code openly.

---

## 2. Research Questions & Falsification Criteria

1. **Cross-Layer Curvature Flow (RQ1):** Accounting for normalization scale symmetries (Roy & Vetterli, 2007; Li & Arora, 2020; Kunin et al., 2021) and exact `OLMo-2` Peri-RMSNorm $D_\gamma^{-1} L_A D_\gamma^{-1}$ un-scaling (Zhang & Sennrich, 2019; Henry et al., 2020), does analytical Haar-null-subtracted overlap $\tilde{C}^{\text{excess}}_{l \to l+1}$ (adapting Linear-CKA; Kornblith et al., 2019) capture functional circuit formation and detect rank collapse (Dong et al., 2021; Noci et al., 2022) earlier than validation loss or activation PCA?
2. **Quantization Error Propagation (RQ2):** Controlling for validation loss, layer depth, weight norms, Kurtosis, MMR, activation PCA, and lag-$k$ ($k \in \{1,2,4,8\}$) residual-stream baselines, does $\tilde{C}^{\text{excess}}$ explain significant additional variance ($\Delta R^2 > 0, p < 0.05$) in INT4/FP8 PTQ degradation (Frantar et al., 2023) and super-additive pairwise subblock interaction $\Delta_{\text{pair}}(l, l+1)$ (measured in nats), alongside orthogonal rotation controls (Chee et al., 2023; Ashkboos et al., 2024; Liu et al., 2025b)?
3. **Post-Training Stability Under WSO vs. WSD (RQ3–4):** Separating weight averaging from un-decayed optimization (`WSO` vs. `WSO+EMA` vs. `WSD`; Yano et al., 2026; Sanyal et al., 2023; Defazio et al., 2024), does WSO's SFT benefit hold under Zero-RL GRPO (Shao et al., 2024; DeepSeek-AI, 2025; Pan et al., 2025) Reward–KL Pareto sweeps at matched baseline capability, and do tail curvature eigenvalues correlate with downstream stability (Keskar et al., 2017)?

---

## 3. Preliminary Evidence & Gate 2 Verification (Self-Funded Stage 0 & Stage 1)

Every piece of the instrumentation, 124M baseline matrix, and 1.485B training pipeline has already been verified on self-funded compute before requesting external resources:

- **Codebase & Invariants (`17/17` unit tests passing):** Automated tests verify bilinear and RMSNorm scale invariance ($< 10^{-5}$), per-head $V \to O$ rotation invariance, `fp32` eigenvector orthogonality ($< 10^{-4}$), `bfloat16` optimizer-state checkpoint resume, WSO+EMA branching, and deterministic `SIGTERM` recovery.
- **Stage 0 Online SOAP EMA vs. Exact Frozen Fisher:** On `124M` at 1,000 steps (`ClimbMix`), online SOAP EMA factors match exact 128-batch frozen Kronecker Fisher covariances (Martens & Grosse, 2015; Eschenhagen et al., 2023) at **Pearson $r = 0.9916$** (**Spearman $\rho = 0.9851$**) on summary interfaces and $r = 0.9799$ per-layer, while adding only **$1.74\%$** wall-clock logging overhead.
- **Stage 1 Four-Optimizer `124M` Matrix (`6 × 2.5B = 15B` Tokens):** Completed `2.50B`-token runs (`38,147` steps) for `Muon-WSD` (`val_loss = 3.0734`), `AdamW-WSD` (`3.0940`), `Shampoo-WSD` (`3.1024`), `SOAP-WSO+EMA` (`3.1205`), `AdamW-WSO+EMA` (`3.1283`), and `SOAP-WSD` (`3.1328`; Loshchilov & Hutter, 2019; Gupta et al., 2018; Jordan et al., 2024; Liu et al., 2025a), plus a 1k-step `AdamW` LR fairness control ($6\times 10^{-4}$ outperforming $1\times 10^{-3}$–$3\times 10^{-3}$).
- **Stage 1 PTQ & Schedule Recovery (`RQ1–2` Gate 2 Passed):** `SOAP-WSD` suffers **$7.7\times$** higher INT4 RTN degradation (`+0.0606` vs. `+0.0079` nats for `AdamW-WSD`), which GPTQ (Frantar et al., 2023) cuts by $5.0\times$ (`+0.0122`). Crucially, branching `SOAP` at 80% into `WSO+EMA` doubles attention effective rank (`30.6 → 67.7`), nearly triples $V \to O$ coupling (`0.0124 → 0.0326`), and cuts INT4 RTN error by **$46\%$** (`+0.0325` nats) and FP8 error by **$60\%$** (`+0.0023`). Across all 72 Attention subblocks, $C^{\text{VO}}$ correlates with INT4 RTN drop at **Spearman $\rho = -0.7617$** ($p = 7.97 \times 10^{-15}$); nested regressions over depth and scalar outlier metrics (weight/activation MMR and Kurtosis) yield significant added variance ($\Delta R^2 = +0.142, p = 0.0130$ on Attention GPTQ; $\Delta R^2 = +0.065, p = 0.0160$ on Attention RTN with run fixed effects; and within-`SOAP` MLP $\operatorname{erank}_{\text{in}}$ $\rho = -0.895$ vs. MMR $\rho = -0.210$).
- **Stage 1 Downstream Scope Refinement (SFT Plasticity vs. GRPO Null):** In 300-step SFT, `SOAP-WSD` reaches the lowest task loss (`1.472` vs. `1.974` for `AdamW`) at higher held-out forgetting (`+0.0330` vs. `+0.0017` nats). By contrast, 100-step `124M` Countdown Zero-RL GRPO remains near baseline ($\text{pass@8} \le 0.125$), and $124\text{M}$ pairwise $\Delta_{\text{pair}}$ interactions remain tiny ($< 6\times 10^{-4}$ nats). Per our pre-registered Gate 2 rule, **Stage 2 drops Zero-RL GRPO rollouts** to focus compute cleanly on whether curvature geometry, `WSO+EMA` PTQ recovery, SFT retention, and super-additive $\Delta_{\text{pair}}(l, l+1)$ amplification scale to `1.485B`.
- **Measured `1.485B` Fit & Cost Optimization:** Profiling `allenai/OLMo-2-0425-1B` (OLMo Team, 2025; including 48 MLP matrices of size $8192\times 8192$) with gradient checkpointing fits inside a single 80 GB A100 at **$70.15\text{ GB}$ peak VRAM** ($1.95\text{ s/step}$, $4{,}196\text{ tok/s}$), while `RTX PRO 6000` (`bs=64, torch.compile`, `$2.69/hr`) ran the full `124M` Stage 1 matrix (`15B` tokens plus evaluation).

---

## 4. Stage 2 Experimental Plan & Compute Request (`OLMo-2-0425-1B`)

We branch from the pinned pre-cooldown checkpoint `allenai/OLMo-2-0425-1B` (`stage1-step1907359-tokens4001B`) on `allenai/olmo-mix-1124`:

1. **Shared `SOAP` Continuation (`0 → 78%`, `1.05B` tokens):** `35M`-token cold-state warmup + `250M`-token SOAP eigenbasis burn-in (~16,000 steps).
2. **`SOAP-WSD` Cooldown vs. `SOAP-WSO` + EMA (`78% → 100%`, `2 × 0.30B` tokens):** Tests whether terminal cooldown contraction vs. `WSO+EMA` spectral preservation and INT4 PTQ recovery hold at `1.485B`.
3. **`AdamW-WSD` Control (`1.35B` tokens):** Matched data-order control with 128-batch frozen Fisher snapshots at milestone checkpoints.
4. **Downstream Evaluation Suite:** `INT4` (RTN + GPTQ), `FP8`, and $V \to O$ rotation PTQ with $\Delta_{\text{pair}}(l, l+1)$ scaling regressions, plus `Tülu 3` (Lambert et al., 2024) SFT plasticity vs. retention probes (`500` steps).

### Grounded Resource Estimate
- **Total Stage 2 Compute:** ~`3.0B` continuation tokens at `1.485B` parameters plus ~48 milestone `eigh`/Fisher snapshots and PTQ/SFT evaluations (with Zero-RL GRPO rollouts pruned after Stage 1 Gate 2).
- **Based on Measured `1.485B` Throughput (`4,196 tok/s` on A100-80GB):** `3.0B / 4,196 tok/s ≈ 199` A100-80GB GPU-hours, or **60–95 H100-80GB GPU-hours** with `torch.compile` and FlashAttention (scoping to **30–40 H100 hours** for a `1.0B`-token core `SOAP` vs. `AdamW` comparison).
- **Grant Ask:** **65–100 H100-80GB GPU-hours** (roughly **\$200–\$400** in cloud credits or equivalent TRC TPU allocation; **\$1,500–\$3,000** if bundled with multi-seed scaling ablations and independent researcher support).

---

## 5. Open-Source Deliverables

All training scripts, diagnostic modules, unit tests, and plotting code are open-source under the MIT License (`MrGreyPanda/soap-diagnostics`). Upon completing Stage 2, we will release full `fp32` eigenvalue trajectories, cross-layer Parquet logs, milestone weights (`124M` and `1.485B`), and the manuscript (*Reading the Optimizer's Mind*) for public reuse.

---

## References

1. **Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024).** QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. *NeurIPS 2024*. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
2. **Chee, J., Cai, Y., Kuleshov, V., & De Sa, C. (2023).** QuIP: 2-Bit Quantization of Large Language Models With Guarantees. *NeurIPS 2023*. [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
3. **DeepSeek-AI (2025).** DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
4. **Defazio, A., Yang, X., Mehta, H., Mishchenko, K., Khaled, A., & Cutkosky, A. (2024).** The Road Less Scheduled. *NeurIPS 2024*. [arXiv:2405.15682](https://arxiv.org/abs/2405.15682)
5. **Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022).** LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *NeurIPS 2022*. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
6. **Diao, S., Yang, Y., Fu, Y., et al. (2025).** Nemotron-CLIMB: CLustering-based Iterative Data Mixture Bootstrapping for Language Model Pre-training. [arXiv:2504.13161](https://arxiv.org/abs/2504.13161)
7. **Dong, Y., Cordonnier, J.-B., & Loukas, A. (2021).** Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth. *ICML 2021*. [arXiv:2103.03404](https://arxiv.org/abs/2103.03404)
8. **Eschenhagen, R., Immer, A., Turner, R. E., Schneider, F., & Hennig, P. (2023).** Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures. *NeurIPS 2023*. [arXiv:2311.00636](https://arxiv.org/abs/2311.00636)
9. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *ICLR 2023*. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
10. **Gupta, V., Koren, T., & Singer, Y. (2018).** Shampoo: Preconditioned Stochastic Tensor Optimization. *ICML 2018*. [arXiv:1802.09568](https://arxiv.org/abs/1802.09568)
11. **Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., von Werra, L., & Jaggi, M. (2024).** Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. *NeurIPS 2024*. [arXiv:2405.18392](https://arxiv.org/abs/2405.18392)
12. **Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020).** Query-Key Normalization for Transformers. *Findings of EMNLP 2020*. [arXiv:2010.04245](https://arxiv.org/abs/2010.04245)
13. **Hu, S., Tu, Y., Han, X., et al. (2024).** MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)
14. **Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024).** Muon: An optimizer for hidden layers in neural networks. [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)
15. **Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2017).** On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima. *ICLR 2017*. [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
16. **Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019).** Similarity of Neural Network Representations Revisited. *ICML 2019*. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
17. **Kunin, D., Sagastuy-Brena, J., Ganguli, S., Yamins, D. L. K., & Tanaka, H. (2021).** Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics. *ICLR 2021*. [arXiv:2012.04728](https://arxiv.org/abs/2012.04728)
18. **Lambert, N., Morrison, J., Pyatkin, V., et al. (2024).** Tülu 3: Pushing Frontiers in Open Language Model Post-Training. [arXiv:2411.15124](https://arxiv.org/abs/2411.15124)
19. **Li, Z., & Arora, S. (2020).** An Exponential Learning Rate Schedule for Deep Learning. *ICLR 2020*. [arXiv:1910.07454](https://arxiv.org/abs/1910.07454)
20. **Liu, J., Su, J., Yao, X., et al. (2025a).** Muon is Scalable for LLM Training. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)
21. **Liu, Z., Zhao, C., Fedorov, I., et al. (2025b).** SpinQuant: LLM Quantization with Learned Rotations. *ICLR 2025*. [arXiv:2405.16406](https://arxiv.org/abs/2405.16406)
22. **Loshchilov, I., & Hutter, F. (2019).** Decoupled Weight Decay Regularization. *ICLR 2019*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
23. **Martens, J., & Grosse, R. (2015).** Optimizing Neural Networks with Kronecker-factored Approximate Curvature. *ICML 2015*. [arXiv:1503.05671](https://arxiv.org/abs/1503.05671)
24. **Noci, L., Anagnostidis, S., Biggio, L., Orvieto, A., Singh, S. P., & Lucchi, A. (2022).** Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse. *NeurIPS 2022*. [arXiv:2206.03126](https://arxiv.org/abs/2206.03126)
25. **OLMo Team (2025).** 2 OLMo 2 Furious. [arXiv:2501.00656](https://arxiv.org/abs/2501.00656)
26. **Pan, J., Zhang, J., Wang, X., Yuan, L., Peng, H., & Suhr, A. (2025).** TinyZero: Minimal Reproduction of DeepSeek-R1-Zero. [github.com/Jiayi-Pan/TinyZero](https://github.com/Jiayi-Pan/TinyZero)
27. **Roy, O., & Vetterli, M. (2007).** The Effective Rank: A Measure of Effective Dimensionality. *EUSIPCO 2007*.
28. **Sanyal, S., Neerkaje, A., Kaddour, J., Kumar, A., & Sanghavi, S. (2023).** Early Weight Averaging meets High Learning Rates for LLM Pre-training. [arXiv:2306.03241](https://arxiv.org/abs/2306.03241)
29. **Shao, Z., Wang, P., Zhu, Q., et al. (2024).** DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
30. **Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024).** Massive Activations in Large Language Models. *COLM 2024*. [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)
31. **Vlassis, G., Ashkboos, S., Volkova, A., Hoefler, T., & Alistarh, D. (2025).** Beyond Outliers: A Study of Optimizers Under Quantization. [arXiv:2509.23500](https://arxiv.org/abs/2509.23500)
32. **Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2025).** SOAP: Improving and Stabilizing Shampoo using Adam. *ICLR 2025*. [arXiv:2409.11321](https://arxiv.org/abs/2409.11321)
33. **Yano, K., Kiyono, S., Kobayashi, S., Takase, S., & Suzuki, J. (2026).** Pre-training LLM without Learning Rate Decay Enhances Supervised Fine-Tuning. *ICLR 2026*. [arXiv:2603.16127](https://arxiv.org/abs/2603.16127)
34. **Zhang, B., & Sennrich, R. (2019).** Root Mean Square Layer Normalization. *NeurIPS 2019*. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
