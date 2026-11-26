# References & Literature Map (`soap-diagnostics` / Paper 1)

Curated bibliography for **Paper 1 (*Reading the Optimizer's Mind*)**, organized by thematic role in [RESEARCH_PLAN.md](file:///Users/simonmenzi/Developer/ThoughtsOnAI/soap-diagnostics/RESEARCH_PLAN.md).

---

## 1. Core Anchors (Optimizers, Quantization Motivation, & LR Schedules)

* **SOAP:** Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2024). *SOAP: Improving and Stabilizing Shampoo using Adam* (ICLR 2025).  
  * Links: [arXiv:2409.11321](https://arxiv.org/abs/2409.11321) | [GitHub (`nikhilvyas/SOAP`)](https://github.com/nikhilvyas/SOAP)
  * Role: Core optimizer instrumented in Stage 0–2; establishes that Shampoo is equivalent to Adafactor/Adam inside the $(L_l, R_l)$ preconditioner eigenbasis.
* **Beyond Outliers (Primary RQ2 Motivation):** Vlassis, G., Ashkboos, S., Volkova, A., Hoefler, T., & Alistarh, D. (2025). *Beyond Outliers: A Study of Optimizers Under Quantization*.  
  * Link: [arXiv:2509.23500](https://arxiv.org/abs/2509.23500)
  * Role: Demonstrates that single-layer outlier metrics (Kurtosis, MMR) fail to predict PTQ degradation across optimizers (`AdamW`, `Shampoo`, etc.) due to cross-layer error cascading—motivating our $\tilde{C}^{\text{excess}}_{l \to l+1}$ and $\Delta_{\text{pair}}(l, l+1)$ mechanism.
* **WSO (Primary RQ3–4 Motivation):** Yano, K., Kiyono, S., Kobayashi, S., Takase, S., & Suzuki, J. (2026). *Pre-training LLM without Learning Rate Decay Enhances Supervised Fine-Tuning* (ICLR 2026).  
  * Link: [arXiv:2603.16127](https://arxiv.org/abs/2603.16127)
  * Role: Shows Warmup-Stable-Only (`WSO`) preserves flatter basins and outperforms `WSD` after SFT despite higher pre-training loss; motivates our `WSO vs. WSD` Zero-RL GRPO Pareto comparison.

---

## 2. Optimizers, Kronecker Curvature Theory, & Learning-Rate Schedules

* **AdamW:** Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization* (ICLR 2019).  
  * Link: [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
  * Role: Primary first-order baseline and hybrid optimizer for `embed_tokens`, `lm_head`, and norm weights.
* **K-FAC:** Martens, J., & Grosse, R. (2015). *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* (ICML 2015).  
  * Link: [arXiv:1503.05671](https://arxiv.org/abs/1503.05671)
  * Role: Foundational Kronecker Fisher approximation ($\mathbb{E}[gg^\top] \otimes \mathbb{E}[xx^\top]$); contrasts per-token Fisher factors with SOAP's mini-batch gradient $(L_l, R_l)$.
* **EKFAC:** George, T., Laurent, C., Bouthillier, X., Ballas, N., & Vincent, P. (2018). *Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis* (NeurIPS 2018).  
  * Link: [arXiv:1806.03884](https://arxiv.org/abs/1806.03884)
  * Role: Directly anticipates operating inside the Kronecker-factored eigenbasis rather than inverting unrotated factors.
* **K-FAC for Weight-Sharing / Transformers:** Eschenhagen, R., et al. (2023). *Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures* (NeurIPS 2023).  
  * Link: [arXiv:2311.00636](https://arxiv.org/abs/2311.00636)
  * Role: Formalizes `K-FAC-expand` vs. `K-FAC-reduce` over sequence dimensions, grounding our microbatch $(B, T)$ parity control for cross-token Gram terms in $X X^\top$.
* **Shampoo:** Gupta, V., Koren, T., & Singer, Y. (2018). *Shampoo: Preconditioned Stochastic Tensor Optimization* (ICML 2018).  
  * Link: [arXiv:1802.09568](https://arxiv.org/abs/1802.09568)
  * Role: Kronecker-factored second-order baseline in Stage 1, directly connecting to *Beyond Outliers*.
* **Shampoo Preconditioner Theory:** Morwani, D., Shapira, I., Vyas, N., Malach, E., Kakade, S., & Janson, L. (2024). *A New Perspective on Shampoo's Preconditioner* (ICLR 2025).  
  * Link: [arXiv:2406.17748](https://arxiv.org/abs/2406.17748)
  * Role: Establishes what Shampoo's $(L, R)$ factors approximate (one power-iteration step toward optimal Kronecker factorization of $\mathbb{E}[\operatorname{vec}(G)\operatorname{vec}(G)^\top]$) and serves as the direct theoretical precursor to SOAP.
* **Muon:** Jordan, K., et al. (2024). *Muon: An optimizer for hidden layers in neural networks*; and Liu, J., et al. (2025). *Muon is Scalable for LLM Training*.  
  * Links: [Blog (`kellerjordan.github.io/posts/muon`)](https://kellerjordan.github.io/posts/muon/) | [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)
  * Role: Newton-Schulz orthogonalized matrix-update baseline in Stage 1 (`AdamW` on embeddings/norms).
* **WSD (Warmup-Stable-Decay):** Hu, S., et al. (2024). *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*; and Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., von Werra, L., & Jaggi, M. (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (NeurIPS 2024).  
  * Links: [arXiv:2404.06395](https://arxiv.org/abs/2404.06395) | [arXiv:2405.18392](https://arxiv.org/abs/2405.18392)
  * Role: Defines the constant-LR + terminal cooldown (`WSD`) branching protocol used at 75–80% tokens in Stages 1 and 2.
* **Weight Averaging & Schedule-Free (`WSO + EMA` Context):** Sanyal, S., et al. (2023). *Early Weight Averaging meets High Learning Rates for LLM Pre-training*; and Defazio, A., et al. (2024). *The Road Less Scheduled* (NeurIPS 2024).  
  * Links: [arXiv:2306.03241](https://arxiv.org/abs/2306.03241) | [arXiv:2405.15682](https://arxiv.org/abs/2405.15682)
  * Role: Contextualizes `WSO + EMA` vs. `WSD` decay so weight-averaging effects are separated from un-decayed LR stability in RQ3–4.

---

## 3. Subspace Geometry, Effective Rank, Scale Symmetry, & Signal Propagation (RQ1)

* **Effective Rank (`erank`):** Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality* (EUSIPCO 2007).  
  * Role: Defines Shannon-entropy effective rank $\exp(-\sum p_i \log p_i)$ used for scale-invariant spectral tracking of $(L_l, R_l)$.
* **Linear-CKA:** Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). *Similarity of Neural Network Representations Revisited* (ICML 2019).  
  * Link: [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
  * Role: Theoretical basis for cosine-Frobenius matrix overlap $C^{\text{Frob}}(A \to B)$, adapted here to curvature-weighted PSD factors with analytical Haar null subtraction ($\tilde{C}^{\text{excess}}$).
* **SVCCA:** Raghu, M., Gilmer, J., Yosinski, J., & Sohl-Dickstein, J. (2017). *SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability* (NeurIPS 2017).  
  * Link: [arXiv:1706.05806](https://arxiv.org/abs/1706.05806)
  * Role: Standard subspace-alignment comparison baseline alongside Linear-CKA and top-$k$ principal angles $C^{\text{PA}}_k$.
* **Hessian Bulk vs. Outlier Subspace:** Gur-Ari, G., Roberts, D. A., & Dyer, E. (2018). *Gradient Descent Happens in a Tiny Subspace*; and Ghorbani, B., Krishnan, S., & Xiao, Y. (2019). *An Investigation into Neural Net Optimization via Hessian Eigenvalue Density* (ICML 2019).  
  * Links: [arXiv:1812.04754](https://arxiv.org/abs/1812.04754) | [arXiv:1901.10159](https://arxiv.org/abs/1901.10159)
  * Role: Foundational characterization of spike-vs-bulk curvature spectra motivating `erank`, $\operatorname{PR}$, and top-$k$ vs. tail-spectrum diagnostics.
* **Normalization Scale Symmetry:** Li, Z., & Arora, S. (2019). *An Exponential Learning Rate Schedule for Deep Learning* (ICLR 2020); and Kunin, D., et al. (2020). *Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics* (ICLR 2021).  
  * Links: [arXiv:1910.07454](https://arxiv.org/abs/1910.07454) | [arXiv:2012.04728](https://arxiv.org/abs/2012.04728)
  * Role: Formalizes scale invariance and rescaling symmetries induced by normalization layers, underpinning Gap 3 and `RMSNorm` $D_\gamma^{-1}$ un-scaling.
* **Rank Collapse in Attention:** Dong, Y., Cordonnier, J.-B., & Loukas, A. (2021). *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth* (ICML 2021).  
  * Link: [arXiv:2103.03404](https://arxiv.org/abs/2103.03404)
  * Role: Foundational result on attention rank collapse motivating RQ1's early-warning diagnostic tests.
* **Signal Propagation & Gradient Vanishing:** Noci, L., Anagnostidis, S., Biggio, L., Orvieto, A., Singh, S. P., & Lucchi, A. (2022). *Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse* (NeurIPS 2022).  
  * Link: [arXiv:2206.03126](https://arxiv.org/abs/2206.03126)
  * Role: Links rank collapse to vanishing `Q/K` gradients and motivates depth/residual-stream controls (`Lag-k`).

---

## 4. Post-Training Quantization & Outlier / Rotation Baselines (RQ2)

* **GPTQ:** Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR 2023).  
  * Link: [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
  * Role: Hessian-diagonal `INT4` PTQ evaluator in `quant_eval.py`.
* **AWQ:** Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2023). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (MLSys 2024).  
  * Link: [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
  * Role: Activation-salience weight scaling baseline complementing `SmoothQuant` and `GPTQ`.
* **QuIP:** Chee, J., Cai, Y., Kuleshov, V., & De Sa, C. (2023). *QuIP: 2-Bit Quantization of Large Language Models With Guarantees* (NeurIPS 2023).  
  * Link: [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
  * Role: Introduces incoherence processing via orthogonal rotations, motivating our `V -> O` rotation decorrelation control in `quant_eval.py`.
* **LLM.int8() & Activation Outliers:** Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (NeurIPS 2022).  
  * Link: [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
  * Role: Classic outlier-driven quantization degradation baseline.
* **SmoothQuant:** Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (ICML 2023).  
  * Link: [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
  * Role: Diagonal activation/weight scale migration baseline motivating scale-invariant metrics (Gap 3).
* **Massive Activations:** Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive Activations in Large Language Models* (COLM 2024).  
  * Link: [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)
  * Role: Motivates checking radial residual spikes ($I - \hat{y}\hat{y}^\top$) and single-layer activation $L_2$/MMR baselines.
* **QuaRot:** Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (NeurIPS 2024).  
  * Link: [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
  * Role: Orthogonal rotation invariance across residual/attention boundaries; informs our random orthogonal rotation decorrelation control in `quant_eval.py`.
* **SpinQuant:** Liu, Z., Zhao, C., Fedorov, I., Soran, B., Choudhary, D., Krishnamoorthi, R., Chandra, V., Tian, Y., & Blankevoort, T. (2025). *SpinQuant: LLM Quantization with Learned Rotations* (ICLR 2025).  
  * Link: [arXiv:2405.16406](https://arxiv.org/abs/2405.16406)
  * Role: Learned orthogonal rotations across Transformer interfaces; direct conceptual connection to whether SOAP-aligned bases amplify or suppress cross-layer quantization error.
* **FlatQuant:** Sun, Y., et al. (2024). *FlatQuant: Flatness Matters for LLM Quantization*.  
  * Link: [arXiv:2410.09426](https://arxiv.org/abs/2410.09426)
  * Role: Related affine/Kronecker-structured rotation approach for low-bit PTQ flatness.

---

## 5. Model Architecture (`OLMo-2` / `Olmo2Config`)

* **OLMo 2:** OLMo Team (AI2) (2025). *2 OLMo 2 Furious*.  
  * Links: [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | [HuggingFace (`allenai/OLMo-2-0425-1B`)](https://huggingface.co/allenai/OLMo-2-0425-1B)
  * Role: Defines Stage 2's pre-cooldown `stage1-*` model and Stage 1's `Olmo2Config` Peri-`RMSNorm` + `QK-Norm` architecture.
* **RMSNorm:** Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization* (NeurIPS 2019).  
  * Link: [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
  * Role: Defines `post_attention_layernorm`, `post_feedforward_layernorm`, `q_norm`, and `k_norm`.
* **QK-Norm:** Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020). *Query-Key Normalization for Transformers* (Findings of EMNLP 2020); and Dehghani, M., et al. (2023). *Scaling Vision Transformers to 22 Billion Parameters* (ICML 2023).  
  * Links: [arXiv:2010.04245](https://arxiv.org/abs/2010.04245) | [arXiv:2302.05442](https://arxiv.org/abs/2302.05442)
  * Role: Motivates $D_{\gamma_Q}^{-1}, D_{\gamma_K}^{-1}$ un-scaling in `C^QK` and scale-absorption testing in `test_bilinear_scale_invariance`.
* **SwiGLU:** Shazeer, N. (2020). *GLU Variants Improve Transformer*.  
  * Link: [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
  * Role: Explains coordinate-privileged elementwise gating in `Olmo2MLP` (`W_gate`, `W_up`, `W_down`).
* **RoPE:** Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*.  
  * Link: [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
  * Role: Interacts with head-sliced `C^QK` inside `Olmo2Attention` (Gap 2).

---

## 6. Post-Training, GRPO, Datasets, & Benchmarks

* **GRPO (DeepSeekMath):** Shao, Z., Wang, P., Zhu, Q., et al. (DeepSeek-AI) (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*.  
  * Link: [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
  * Role: Introduces Group Relative Policy Optimization (`GRPO`) used in `grpo_probe.py`.
* **Zero-RL (DeepSeek-R1):** DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*.  
  * Link: [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
  * Role: Establishes the Zero-RL paradigm directly from base checkpoints.
* **Countdown Zero-RL Task (TinyZero):** Pan, J., et al. (2025). *TinyZero: Minimal Reproduction of DeepSeek R1-Zero*.  
  * Link: [GitHub (`Jiayi-Pan/TinyZero`)](https://github.com/Jiayi-Pan/TinyZero)
  * Role: Basis for our calibrated `2–3` number (`124M`) and `4`-number (`1B`) `Countdown` Zero-RL probes (Gap 5).
* **Tülu 3 (SFT Probe):** Lambert, N., et al. (2024). *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*.  
  * Link: [arXiv:2411.15124](https://arxiv.org/abs/2411.15124)
  * Role: Source of the Stage 2 fixed-step SFT subset (`sft_probe.py`).
* **ClimbMix (Pre-Training Corpus):** NVIDIA Nemotron-CLIMB (2025). *CLIMB: CLustering-based Iterative Data Mixture Bootstrapping*.  
  * Link: [arXiv:2504.13161](https://arxiv.org/abs/2504.13161)
  * Role: `2.5B`-token pre-training corpus slice for Stage 1 (`124M`).
* **TinyStories (Stage 0A Dry-Run):** Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*  
  * Link: [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
  * Role: Local `$0` `10M` end-to-end smoke-test text slice.
* **MMLU:** Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding* (ICLR 2021).  
  * Link: [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
  * Role: Retention / general-knowledge benchmark in Stage 2 `sft_probe.py`.
* **GSM8K:** Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems*.  
  * Link: [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
  * Role: Motivates Gap 5 (why un-SFTed `124M`/pre-cooldown `1B` models collapse to ~0 reward variance on `GSM8K`, justifying `Countdown` Zero-RL).
* **Flatness & Generalization (RQ3–4 Foundation):** Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima* (ICLR 2017).  
  * Link: [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
  * Role: Foundational link between Hessian eigenvalue spectra/flatness and downstream transfer/stability.
