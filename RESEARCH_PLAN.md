# Research Plan (Paper 1): Reading the Optimizer's Mind

**Status:** Active Primary Focus (`soap-diagnostics`)  
**Scope Decision:** Paper 2 (*Recycle Your Optimizer* — pruning, whitened SVD, Inverse-ALSO) has been split into its own dedicated plan ([soap-compression/RESEARCH_PLAN.md](file:///Users/simonmenzi/Developer/ThoughtsOnAI/soap-compression/RESEARCH_PLAN.md)) so compute and engineering effort stay focused on delivering one clean, rigorous, publishable paper first.

**Working Title:** *Reading the Optimizer's Mind: What SOAP Eigenbases Reveal About Cross-Layer Error Propagation, Quantization, and Post-Training Stability*

**Core Thesis & Narrative Hierarchy:** Pre-training runs using Kronecker-preconditioned optimizers (**SOAP**) compute rich curvature eigenbases $(L_l, R_l)$ for every linear layer (`W_Q, W_K, W_V, W_O, W_gate, W_up, W_down`) and discard them at step $T$. By instrumenting a disciplined two-scale pre-training ladder (`124M` `Olmo2Config` birth-to-convergence and `allenai/OLMo-2-0425-1B` `stage1-*` pre-cooldown continuation) within a **~$200 soft ceiling**, we eliminate architectural confounds across scales, anchor the paper on a unified geometric spine (**RQ1 + RQ2**, non-negotiable core), and test a targeted post-training bridge (**RQ3–4**, conditional on Gate 2 & Stage 2 compute):
1. **Primary Spine — Cross-Layer Information Flow (RQ1):** Does null-adjusted cross-layer curvature coupling $\tilde{C}^{\text{excess}}_{l \to l+1}$ between Layer $l$'s output eigenbasis ($L_l$) and Layer $l+1$'s input eigenbasis ($R_{l+1}$) reveal functional circuits and diagnose rank collapse/dead heads earlier than loss curves or activation PCA?
2. **Primary Spine — Quantization Error Propagation (RQ2 — *Beyond Outliers* Open Question):** Does cross-layer curvature coupling $\tilde{C}^{\text{excess}}_{l \to l+1}$ (splitting rotational Attention `VO`/`QK` paths from coordinate-privileged SwiGLU MLP paths) explain Attention-vs-MLP `INT4`/`FP8` PTQ degradation—and **super-additive pairwise layer error amplification**—across optimizers (`AdamW`, `Shampoo`, `Muon`, `SOAP`) better than isolated single-layer Kurtosis or Max-to-Mean Ratio (MMR)?
3. **Conditional Bridge — WSO vs. WSD in GRPO & Post-Trainability (RQ3–4):** Does the *WSO (ICLR 2026)* SFT advantage over WSD hold or invert under **GRPO** (Reward vs. KL Divergence across $\beta_{\text{KL}}$ sweeps at matched base capability), and do pre-training SOAP spectral entropy / tail eigenvalues predict post-training stability? *(Strictly gated: if Stage 1 Gate 2 fails to show a clean WSO/WSD divergence or Stage 2 GRPO rollout cost threatens the primary budget, drop or defer RQ3–4 to keep RQ1+RQ2 airtight.)*

---

## 1. Mathematical Formulation of Cross-Layer Curvature Coupling

For any PyTorch `nn.Linear(d_in, d_out)` layer with weight $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($Y = X W^\top$ over $N = B \cdot T$ microbatch tokens, where $X \in \mathbb{R}^{N \times d_{\text{in}}}$ and $\nabla_Y \mathcal{L} \in \mathbb{R}^{N \times d_{\text{out}}}$) and minibatch gradient $G = (\nabla_Y \mathcal{L})^\top X$:
$$L = \mathbb{E}[G G^\top] = \mathbb{E}\big[(\nabla_Y \mathcal{L})^\top (X X^\top) (\nabla_Y \mathcal{L})\big] = Q_{\text{out}} \Lambda_{\text{out}} Q_{\text{out}}^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$$
$$R = \mathbb{E}[G^\top G] = \mathbb{E}\big[X^\top (\nabla_Y \mathcal{L})(\nabla_Y \mathcal{L})^\top X\big] = Q_{\text{in}} \Lambda_{\text{in}} Q_{\text{in}}^\top \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$$
*(Note: $L = \mathbb{E}[\|x\|_2^2 g g^\top]$ holds only for single-token $N=1$ updates; for real $N = B \cdot T$ minibatches, cross-token Gram terms in $X X^\top$ make $(L, R)$ microbatch-size dependent—requiring strict $(B, T)$ parity in frozen Fisher comparisons.)*

### Scale-Invariant Coupling Metrics (Solving Full-Basis Degeneracy)
Between an upstream output factor $L_A \in \mathbb{R}^{d \times d}$ and downstream input factor $R_B \in \mathbb{R}^{d \times d}$, computing principal angles across all $d$ eigenvectors is trivially $0^\circ$ ($\cos \theta_m \equiv 1$). Use two complementary scale-invariant metrics:

1. **Primary Online Metric — Excess Curvature-Weighted Overlap ($\tilde{C}^{\text{excess}}$) + Haar $z$-Score:**  
   Normalize both PSD factors to unit trace ($\hat{L}_A = L_A / \operatorname{tr}(L_A)$, $\hat{R}_B = R_B / \operatorname{tr}(R_B)$) and compute their Linear-CKA / cosine-Frobenius overlap (where $\|\boldsymbol{\lambda}\|_2 = \sqrt{\sum_i \lambda_i^2} = \|M\|_F$, not spectral norm $\lambda_{\max}$):
   $$C^{\text{Frob}}(A \to B) = \frac{\operatorname{tr}(\hat{L}_A \hat{R}_B)}{\|\hat{L}_A\|_F \, \|\hat{R}_B\|_F} = \frac{\sum_{i,j=1}^d \lambda^{\text{out}}_i \lambda^{\text{in}}_j \big(q^{\text{out}\top}_i q^{\text{in}}_j\big)^2}{\|\boldsymbol{\lambda}^{\text{out}}\|_2 \, \|\boldsymbol{\lambda}^{\text{in}}\|_2} \in [0, 1]$$
   Subtract the exact analytical Haar-random baseline for identical eigenvalue spectra ($\mathbb{E}[(q^{\text{out}\top}_i q^{\text{in}}_j)^2] = 1/d$):
   $$C^{\text{rand}}(A \to B) = \frac{\sqrt{\operatorname{PR}(L_A) \cdot \operatorname{PR}(R_B)}}{d}, \qquad \operatorname{PR}(M) = \frac{(\operatorname{tr} M)^2}{\operatorname{tr}(M^2)}$$
   $$\tilde{C}^{\text{excess}}(A \to B) = \frac{C^{\text{Frob}}(A \to B) - C^{\text{rand}}(A \to B)}{\max(1 - C^{\text{rand}}(A \to B),\; \varepsilon)}$$
   **Stability Guard & Analytical Haar Variance:** When spectra are near-isotropic ($\sqrt{\operatorname{PR}(L_A)\operatorname{PR}(R_B)}/d > 0.95$, e.g., at step 0), $1 - C^{\text{rand}} \to 0$ amplifies noise; conversely, for rank-1 spikes ($\operatorname{PR} \approx 1$), the Haar null variance $\approx 2/d^2$ gives $\sigma_{\text{Haar}} > C^{\text{rand}}$. Always flag/mask $\operatorname{PR}/d > 0.95$ and log the exact analytical $O(d)$ Haar $z$-score $z_{\text{Haar}} = (C^{\text{Frob}} - C^{\text{rand}}) / \sigma_{\text{Haar}}$ alongside $\tilde{C}^{\text{excess}}$, using centered matrices $\mathring{L}_A = \hat{L}_A - \frac{1}{d}I$, $\mathring{R}_B = \hat{R}_B - \frac{1}{d}I$:
   $$\sigma_{\text{Haar}}^2 = \frac{2}{(d-1)(d+2)} \frac{\|\mathring{L}_A\|_F^2}{\|\hat{L}_A\|_F^2} \frac{\|\mathring{R}_B\|_F^2}{\|\hat{R}_B\|_F^2}$$
   (which reduces to $\frac{2(d-1)}{d^2(d+2)}$ for rank-1 spikes). This isolates *directional alignment* from *spectral concentration* (`erank` drop) and requires only a single $d \times d$ trace product online every 500 steps.
2. **Secondary Milestone Metric — Top-$k$ Principal-Angle Overlap ($C^{\text{PA}}_k$):**  
   At milestone checkpoints (from archived `fp32` top-64 eigenvectors):
   $$C^{\text{PA}}_k(A \to B) = \frac{1}{k} \| Q_{\text{out}, :k}^\top Q_{\text{in}, :k} \|_F^2 = \frac{1}{k} \sum_{m=1}^k \cos^2 \theta_m \quad (\text{Haar baseline } = k/d)$$

### Exact Transformer Interface Wiring (`Olmo2ForCausalLM` Peri-Norm + `QK-Norm`)
Both `124M` (`Olmo2Config`) and `1B` (`allenai/OLMo-2-0425-1B`) share the exact `Olmo2DecoderLayer` wiring (`x + RMSNorm(Sublayer(x))`, plus `q_norm`/`k_norm` inside `Olmo2Attention`). Do not pair all 7 projections naively—measure the four true geometric interfaces:
1. **Peri-Norm Residual Boundary (`W_O^(l) -> post_attention_layernorm -> W_gate/up^(l)` and `W_down^(l) -> post_feedforward_layernorm -> W_Q/K/V^(l+1)`):**  
   In `Olmo2DecoderLayer`, `RMSNorm` sits on the **output** of `W_O` and `W_down` ($\tilde{y} = D_\gamma y / \operatorname{rms}(y)$, $D_\gamma = \operatorname{diag}(\gamma)$) before residual addition, while downstream `W_gate/up^(l)` and `W_Q/K/V^(l+1)` read the residual stream directly. By backpropagation, $\nabla_y \mathcal{L} \approx \frac{1}{\operatorname{rms}(y)}(I - \hat{y}\hat{y}^\top) D_\gamma \nabla_{\tilde{y}} \mathcal{L}$, meaning pre-norm $L_A$ **already contains $D_\gamma$** on both sides (multiplying by $D_\gamma$ again would double-count $\gamma$). To map $L_A$ into post-norm residual coordinates $\tilde{y}$ (RQ1), **un-scale** via $L_{A \to \text{res}} = D_\gamma^{-1} L_A D_\gamma^{-1}$ (clamping $|\gamma_i| \ge \varepsilon$); conversely, for pre-norm quantization perturbations $\delta y = \Delta W_A x$ (RQ2), forward propagation pushes sensitivity covariantly as $D_\gamma \Sigma_{\delta y} D_\gamma$, which corresponds to pulling downstream sensitivity back as $D_\gamma R_B D_\gamma$. Evaluate raw $L_A \to R_B$, `RMSNorm`-unscaled $L_{A \to \text{res}} \to R_B$, and pre-norm RQ2 pullback $L_A \to D_\gamma R_B D_\gamma$ (plus radial projection $I - \hat{y}\hat{y}^\top$ sensitivity in Stage 0B).
2. **Intra-Attention (Per-Head + `QK-Norm` + `RoPE` + GQA-Safe):**  
   `W_Q` and `W_K` do not feed `W_O` and pass through `q_norm`/`k_norm` (`Olmo2RMSNorm` over $H \cdot d_h$ and $H_{\text{kv}} \cdot d_h$) **before** RoPE/attention; slice $D_{\gamma_Q}^{-1} L_{Q,l} D_{\gamma_Q}^{-1}$, $D_{\gamma_K}^{-1} L_{K,l} D_{\gamma_K}^{-1}$, $L_{V,l}$, and $R_{O,l}$ along the head dimension ($H$ query heads, $H_{\text{kv}}$ KV heads, head dim $d_h$; `OLMo-2-0425-1B` uses MHA $H = H_{\text{kv}} = 16$, $d_h = 128$):
   * **QK Score Coupling:** $C^{\text{QK}}_l = \frac{1}{H} \sum_{h=1}^H \tilde{C}^{\text{excess}}\big((D_{\gamma_Q}^{-1} L_{Q,l} D_{\gamma_Q}^{-1})^{(h)} \leftrightarrow (D_{\gamma_K}^{-1} L_{K,l} D_{\gamma_K}^{-1})^{(g(h))}\big)$ (also logging raw $L_{Q,l} \leftrightarrow L_{K,l}$ and $2\times 2$ RoPE rotary-pair subspace alignment, since position-dependent RoPE rotations $R_{\theta \Delta t}$ sit downstream of `q_norm`/`k_norm`)
   * **VO Value-Output Chain:** $C^{\text{VO}}_l = \frac{1}{H} \sum_{h=1}^H \tilde{C}^{\text{excess}}\big(L_{V,l}^{(g(h))} \to R_{O,l}^{(h)}\big)$, plus the free diagnostic of intra-head diagonal vs. cross-head off-diagonal Frobenius energy fraction in $R_{O,l}$ (measuring how strongly `W_O` mixes heads into the residual stream).
3. **Intra-MLP SwiGLU (Coordinate-Privileged vs. Rotational):**  
   Because $\operatorname{SiLU}(W_{\text{gate}}\tilde{x}) \odot (W_{\text{up}}\tilde{x})$ multiplies elementwise in $d_{\text{ff}}$, measure both subspace coupling ($\tilde{C}^{\text{excess}}(L_{\text{up}} \to R_{\text{down}})$, $\tilde{C}^{\text{excess}}(L_{\text{gate}} \to R_{\text{down}})$) and **coordinate metrics**: diagonal correlation $\operatorname{corr}(\operatorname{diag}(L_{\text{up}}), \operatorname{diag}(R_{\text{down}}))$ plus off-diagonal energy $1 - \|\operatorname{diag}(R_{\text{down}})\|_2^2 / \|R_{\text{down}}\|_F^2$.
4. **Lag-$k$ Residual-Stream Control:**  
   Compute $\tilde{C}^{\text{excess}}\big(W_{\text{down}}^{(l)} \to W_Q^{(l+k)}\big)$ for $k \in \{1, 2, 4, 8\}$ alongside unweighted activation PCA coupling $C^{\text{PCA}}(l \to l+1)$. Adjacent coupling ($k=1$) must exceed $k \ge 2$ and activation PCA to rule out shared residual-stream anisotropy.

---

## 2. Technical & Methodological Gaps (Agent Memory & Safeguards)

> **MANDATORY FOR FUTURE AGENTS:** Read these ten safeguards before writing any training, logging, quantization, or evaluation code. Violations here cause silent mathematical bugs, OOMs, or reviewer rejections.

1. **Gap 1 — PyTorch `nn.Linear` Axis Convention for $(L_l, R_l)$:**
   - *The Trap:* In PyTorch `nn.Linear(d_in, d_out)`, `weight` has shape `[d_out, d_in]` ($y = x W^\top$). In SOAP's Kronecker factorization $L_l \otimes R_l$, $L_l \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$ lives in **output** space and $R_l \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ lives in **input** space—the exact opposite of `x @ W` row-vector notation (`[d_in, d_out]`). Any `Conv1D`-style GPT-2 layers use `[d_in, d_out]`.
   - *Required Control:* Never assume left=input or right=output by letter alone. Tag every logged eigenbasis explicitly with `axis="out"` vs. `axis="in"`, assert `Q_out.shape[0] == module.out_features` and `Q_in.shape[0] == module.in_features`, and compute cross-layer coupling strictly as $\text{Layer } l\text{ (output, } L_l\text{)} \leftrightarrow \text{Layer } l+1\text{ (input, } R_{l+1}\text{)}$.
2. **Gap 2 — Residual Stream, Peri-`RMSNorm`, `QK-Norm`, RoPE, and SwiGLU Confounds (Plus Healthy-Run Collapse Risk):**
   - *The Trap:* Adjacent Transformer layers do not compose linearly as $W^{(l+1)} W^{(l)}$. Residual addition, `Olmo2` Peri-`RMSNorm` ($\gamma$ + $1/\|y\|_2$—whose backward pass already embeds $D_\gamma$ into $L_A$), `QK-Norm`, RoPE (which rotates $(2m, 2m+1)$ pairs across positions downstream of `q_norm`/`k_norm`) + Softmax, and SwiGLU elementwise gating sit between projections, and backpropagation through the residual stream induces shared hub directions across all depths. Furthermore, because `OLMo-2` uses `Peri-RMSNorm` + `QK-Norm` specifically to stabilize training, healthy `124M`/`1B` runs may exhibit zero rank collapse/dead heads—leaving RQ1's early-warning claim untested.
   - *Required Control:* (a) Test both raw $L_A$ and `RMSNorm`-unscaled $D_\gamma^{-1} L_A D_\gamma^{-1}$ (never double-applying $D_\gamma L_A D_\gamma$ to gradient covariances) across `post_attention_layernorm`, `post_feedforward_layernorm`, and `q_norm`/`k_norm` boundaries, plus $2\times 2$ RoPE rotary-pair subspace alignment on `QK`; (b) benchmark $\tilde{C}^{\text{excess}}_{l \to l+1}$ against **activation PCA alignment**, **shuffled-layer**, and **lag-$k$ ($k \in \{1, 2, 4, 8\}$)** controls to prove SOAP curvature alignment adds predictive $R^2$ beyond residual-stream anisotropy; (c) include one targeted `124M` instability stress-test (e.g., removing `QK-Norm` or pushing elevated LR) in Stage 1/Contingency so early-warning metrics are tested against a real collapse trajectory.
3. **Gap 3 — `RMSNorm`, Scalar Bilinear, & `V -> O` Orthogonal Symmetries (`W * c`, `W / c`):**
   - *The Trap:* Multiplying $W_V$ by scalar $c$ and $W_O$ by $1/c$ (or rotating per-head $W_V \to Q W_V, W_O \to W_O Q^\top$ with orthogonal $Q$)—or scaling `q_norm.weight` by $c$ and `k_norm.weight` by $1/c$, or scaling norm-preceded $W_Q$, $W_O$, or $W_{\text{down}}$ by scalar $c$ (which `q_norm`, `post_attention_layernorm`, and `post_feedforward_layernorm` absorb via $1/\operatorname{rms}$)—leaves network outputs invariant while distorting raw Frobenius norms and unnormalized SOAP eigenvalues by $c^2$. *(Note: non-uniform per-channel diagonal rescaling $D_\alpha$ on `V -> O` preserves $\operatorname{tr}(L_V R_O)$ but changes Euclidean $\|L_V\|_F$, $\|R_O\|_F$, and individual `erank`; it is not an invariance of per-factor spectral entropy.)*
   - *Required Control:* Never report raw eigenvalue magnitudes across layers or optimizers. Always use **scale-invariant metrics**: normalized spectral entropy, effective rank ($\text{erank} = \exp(-\sum p_i \log p_i)$ with $p_i = \lambda_i / \sum_j \lambda_j$), participation ratio ($\operatorname{PR}$), condition ratios ($\lambda_k / \text{tr}(\Lambda)$), and trace-normalized $\tilde{C}^{\text{excess}}$ / $C^{\text{PA}}_k$. Enforce this with a unit test covering scalar symmetries (`W_V * c, W_O / c`, `q_norm.weight * c, k_norm.weight / c`, and `RMSNorm` scale absorption) plus per-head orthogonal `V -> O` rotation ($W_V \to Q W_V, W_O \to W_O Q^\top$) in Stage 0A.
4. **Gap 4 — `fp16` Precision Loss on Tail Spectra & Eigenvectors:**
   - *The Trap:* Casting saved eigenvalues or bottom-$k$ eigenvectors to `fp16` causes catastrophic underflow on small tail eigenvalues ($\lambda_i / \lambda_{\max} \ll 10^{-3}$) and breaks eigenvector orthogonality ($Q^\top Q \neq I$).
   - *Required Control:* Always save 1D eigenvalue spectra and any archived top/bottom eigenvectors in **`fp32`** (`float32`), not `fp16`. (Model weights remain `bf16`; `fp32` spectra + top-64/bottom-64 eigenvectors only add ~150–420 MB per milestone checkpoint.)
5. **Gap 5 — GRPO Reward Collapse & Rollout Latency (`124M` and Pre-Cooldown `1B`):**
   - *The Trap:* `124M` base models (and pre-cooldown `OLMo-2-0425-1B` without SFT) score near 0% on `GSM8K`, producing zero reward variance within GRPO rollout groups (`std(r) = 0` $\implies$ zero advantage signal). On `124M` trained for only `2.5B` tokens, strict chat/`<think>` instruction tags also cause format-parsing collapse. Additionally, GRPO rollout generation in pure PyTorch/`trl` without `vLLM` colocation is memory-bandwidth bound and can consume 4–8+ H100 hrs on `1B` across $\beta_{\text{KL}}$ sweeps.
   - *Required Control:* Commit to **Zero-RL** (`Countdown` / modular arithmetic directly from pre-trained `WSO` vs. `WSD` checkpoints) as the single clean GRPO entry path at both scales—`2–3` number `Countdown` with a **minimal few-shot base-completion prompt** (no chat/`<think>` tags) for `124M`, and `4`-number `Countdown` for `OLMo-2-0425-1B`, calibrated with graded format + partial-correctness rewards so baseline `pass@8` is 10%–40%. This cleanly isolates WSO's pre-trained basin from SFT's own LR decay (while `sft_probe.py` measures `Tülu-3` SFT separately). Cap GRPO completion length at `256–384` tokens, use `vLLM` colocation if available, and benchmark 100 GRPO steps in Stage 0B before committing Stage 2 rollout hours.
6. **Gap 6 — `OLMo-1B` (`1.485B` Actual Params) `d_ff=8192` Preconditioner VRAM/Latency & Short-Adaptation Confound:**
   - *The Trap:* On `Qwen2.5-3B` ($d_{\text{ff}} = 11008$, 36 layers), storing `gate/up/down` preconditioners + eigenbases in `fp32` takes **~105 GB** alone (on `1.5B`, **~54 GB**). Even on **`allenai/OLMo-2-0425-1B`**, untied `vocab_size=100352` brings total parameters to **1.485B** (`1.074B` non-embedding + `0.411B` embeddings/head), and the 48 `8192×8192` MLP axes (`gate` out, `up` out, `down` in across 16 layers) consume **~25.7 GB VRAM** in `fp32` (`GG` + `Q`) alone (~46–47 GB static+optimizer VRAM before activations), while `8192×8192` QR/eigh calls add substantial step latency. Conversely, capping `max_precond_dim=4096` silently falls back to diagonal Adam on `d_ff`—invalidating full-matrix SOAP claims on MLP layers. Furthermore, running only 1k–2k steps of SOAP training on an AdamW-pretrained checkpoint measures short-horizon adaptation, not true pre-training geometry.
   - *Required Control:* Drop `Qwen2.5-3B` and `Tiny MoE`; keep `embed_tokens` and `lm_head` on hybrid **AdamW** (never matrix SOAP); pin `124M` `Olmo2Config` to `vocab_size=50304`, `tie_word_embeddings=True` (~123.6M total / ~84.9M non-embedding params). Log `is_preconditioned_out`/`is_preconditioned_in` per layer so any `max_precond_dim` setting on `OLMo-2-0425-1B` `d_ff` (`8192`) is explicit, and profile `8192×8192` QR/`eigh` step latency and peak VRAM in Stage 0B. In Stage 2, continue a **pre-cooldown `OLMo-2-0425-1B` `stage1-*` checkpoint** for `1.2B–1.5B` tokens per arm (using a brief `25M–50M` token warmup on resume for both `SOAP` and `AdamW` due to cold optimizer states, and treating the first `250M` tokens as SOAP burn-in).
7. **Gap 7 — Tokenizer, Sequence Length, & Eval/Calibration-Slice Isolation:**
   - *The Trap:* Mixing GPT-2 BPE (`124M` `ClimbMix`) and `OLMo` BPE tokenizers without aligning held-out perplexity domains, varying `seq_len` across runs, or leaking `GPTQ` calibration / SFT prompts into eval slices.
   - *Required Control:* Freeze strictly disjoint calibration (`128` sequences for `GPTQ`), compact PTQ blockwise/pairwise probe (`~250k–500k` tokens so ~60+ layer/pair passes per checkpoint stay fast), and full held-out eval shards (Web, Code, Math) per model family before Stage 1 begins; pin `seq_len` (`1024` for `124M`, `2048` for `OLMo-1B`) consistently per scale; and compare checkpoints across optimizers/schedules at **matched base validation loss** in addition to matched tokens and wall-clock GPU hours.
8. **Gap 8 — Architectural Wiring & Subspace Cutoff Rigor:**
   - *The Trap:* Computing `W_Q/W_K -> W_O` (wrong forward graph), ignoring GQA head-dim mismatches ($d_{\text{kv}} < d_{\text{model}}$), or truncating full-rank bases inconsistently.
   - *Required Control:* Follow the four explicit interfaces in Section 1 (`Residual+RMSNorm`, `QK`, `VO`, `SwiGLU`), slice Attention factors by query/KV heads, and always report both full-spectrum $\tilde{C}^{\text{excess}}$ (online) and top-$k$ $C^{\text{PA}}_k$ (milestones).
9. **Gap 9 — Measuring $(L_l, R_l)$ for `AdamW`/`Muon`, Microbatch $(B, T)$ Parity, & `SOAP` Overhead:**
   - *The Trap:* `AdamW` and `Muon` do not maintain Kronecker factors $(L_l, R_l)$; running a shadow SOAP tracker slows training, while running `torch.linalg.eigh` every `f=10` steps on `OLMo-1B` `d_ff` blows past `< 5%` logging overhead (and SOAP itself is typically 15–35% slower per step than AdamW). Crucially, because $G G^\top = \nabla_Y \mathcal{L}^\top (X X^\top) \nabla_Y \mathcal{L}$ depends on the microbatch token count $N = B \cdot T$, accumulating frozen $(L_l, R_l)$ with a different microbatch $(B, T)$ than SOAP's training step introduces a silent mismatch.
   - *Required Control:* Let `SOAP` train with fast 1-step QR (`precond_freq=10` or `20`), and run exact `torch.linalg.eigh` **only on logging steps** (`every 500` on `124M`, `every 1000` on `OLMo-1B`). For `AdamW` and `Muon` checkpoints at milestones, freeze weights (`optimizer.zero_grad()`) and accumulate exact $L_l, R_l$ in `fp32` over `64–128` probe batches (**0% training overhead**) using the **exact same microbatch $(B, T)$** as SOAP; validate in Stage 0B that for `SOAP`, the 128-batch frozen snapshot matches online EMA $(L_l, R_l)$.
10. **Gap 10 — Pinned `OLMo-2-0425-1B` Revision (`stage1-*`), `124M` Parity, & `WSO`/`WSD` Loss-Matching Confound:**
    - *The Trap:* Different `OLMo` releases vary in norm placement (Pre-LayerNorm vs. `OLMo-2` Peri-`RMSNorm` + `QK-Norm`), GQA vs. MHA, and `d_ff`—creating an architectural confound if `124M` is Pre-Norm while `1B` is Peri-Norm. In GRPO, matching base validation PPL between `WSO` and `WSD` does not guarantee matched starting `pass@8`, and comparing `WSO + EMA` to `WSD` conflates weight-averaging with non-decay (while matching raw `WSO` to an earlier `WSD` checkpoint introduces a token-count confound). Running `SFT -> GRPO` also confounds WSO's pre-trained flatness with SFT's own LR decay.
    - *Required Control:* Pin **`allenai/OLMo-2-0425-1B`** at a verified **`stage1-step*-tokens*B`** pre-cooldown revision (`hidden_size=2048`, `intermediate_size=8192`, `num_hidden_layers=16`, `num_attention_heads=16`, `num_key_value_heads=16`, `rms_norm_eps=1e-6`, `rope_theta=500000`) and instantiate the `124M` model using **`Olmo2Config` / `Olmo2ForCausalLM`** (`vocab_size=50304`, `tie_word_embeddings=True`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `num_key_value_heads=12`, `intermediate_size=2048`) for exact decoder-block parity across scales. Use **Zero-RL (`Countdown`)** directly from pre-trained `WSO` vs. `WSD` checkpoints as the single clean GRPO entry path, evaluate **`WSO` (raw)**, **`WSO + EMA`**, and **`WSD`** separately at both matched tokens and matched validation loss/baseline `pass@8`, and sweep `2–3` values of $\beta_{\text{KL}}$ to plot genuine Reward–KL Pareto frontiers.

---

## 3. Clean 2-Scale Budget & Compute Ladder (~\$140–\$200 Target)

At realistic spot/community rates ($\$2.00\text{–}\$2.70\text{/hr}$ H100 80 GB on RunPod; $\$1.20\text{–}\$1.80\text{/hr}$ A100 80 GB), **\$200 buys ~74–100 gross H100 hours**, or **~52–70 productive H100 hours** after ~30% setup/preemption/retry overhead. Dropping the undertrained `350M` intermediate scale and sizing Stage 2 realistically for `OLMo-2-0425-1B`'s **1.485B total parameters** (`1.074B` non-embedding + `0.411B` untied embeddings/head) aligns the FLOPs budget cleanly with this window:

| Stage | Purpose | Base Models / Data | Runs & Seeds | Compute / Budget |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0A (Local Dry-Run)** | Code, math invariants, unit tests, end-to-end `10M` toy `Olmo2` pipeline + plotting | `~10M` toy `Olmo2Config` on local `TinyStories` / tiny `ClimbMix` slice | CPU / Apple MPS smoke runs | **\$0** (local) |
| **Stage 0B (Cloud Pilot)** | LR/WD/precond-freq sweeps; profile `8192×8192` `OLMo-1B` VRAM & QR/`eigh` overhead; validate 128-batch Fisher vs. SOAP EMA | `124M` `Olmo2Config` (`Olmo2ForCausalLM`) on `ClimbMix` + VRAM/throughput check on `OLMo-2-0425-1B` | 1k-step sweeps for `AdamW`, `Shampoo`, `Muon`, `SOAP` | **2–4 H100 hrs** (\$5–\$12) |
| **Stage 1 (`124M` Core Matrix)** | Birth-to-convergence (~22.5B tok across runs) eigenbases, PTQ propagation, rank-collapse stress test, **WSD vs. WSO/EMA** branching + multi-$\beta_{\text{KL}}$ Zero-RL GRPO | `124M` `Olmo2Config` (`vocab=50304` tied, `2.5B` tokens on `ClimbMix`) | `SOAP` (3 seeds, branch at 80%), `AdamW` (3 seeds WSD + 2 seeds WSO), `Muon` (1 seed WSD), `Shampoo` (1 seed WSD), + 1 short collapse stress run | **18–25 H100 hrs** (\$45–\$68) |
| **Stage 2 (`OLMo-2-1B` Realistic Scale)** | Continued pre-training (`1.2B–1.5B` tok/arm: `25M–50M` resume warmup, `250M` burn-in, branch at 75–80%) + `INT4`/`FP8` PTQ + `Tülu-3` SFT + conditional Zero-RL `GRPO` | `allenai/OLMo-2-0425-1B` (`1.485B` params, `stage1-*` pre-cooldown revision, `olmo-mix` corpus stream) | `SOAP-WSD` vs. `SOAP-WSO`/`EMA` (1.2–1.25×) + `AdamW-WSD` control (1.0×) | **22–31 H100 hrs** (\$55–\$83) |
| **Contingency Reserve** | Spot preemptions, 1 targeted follow-up ablation, or `GRPO` rollout buffer | — | — | **~8–11 H100 hrs** (\$20–\$30) |

**Total planned spend:** ~**42–60 active H100 hrs** (**\$105–\$163**) + **\$20–\$30** reserve = **~\$125–\$193** (cleanly within the **~\$200** ceiling, accounting for `OLMo-2-0425-1B`'s `1.485B` parameter count and `8192×8192` SOAP step overhead).

### Zero-Cloud-Storage Protocol (~30–50 GB local HDD)
- **Dataset Streaming & Deterministic Sharding:** Pre-shard/cache the active `1.5B–2.5B` token slices (`ClimbMix` in Stage 1 and `olmo-mix` in Stage 2) onto the pod's free ephemeral NVMe scratch (deleted on termination) so all optimizers (`SOAP`, `AdamW`, `Muon`, `Shampoo`) and spot-resumed runs consume the exact same deterministic token order.
- **Every 500 steps (`124M`) / 1000 steps (`OLMo-1B`) (`< 1 MB/step`):** Log scalar train/val loss, RMS-normalized weight norms, full 1D `fp32` eigenvalue spectra of $L_l$ (`axis="out"`) and $R_l$ (`axis="in"`), `is_preconditioned_*` flags, and online $\tilde{C}^{\text{excess}}$ across all four Transformer interfaces + Lag-$k$ controls ($k \in \{1, 2, 4, 8\}$).
- **At 10–12 milestone checkpoints (5%, 10%, 25%, 50%, 75%, 80% pre-cooldown, WSO end, WSD end):**
  - Model weights (`bf16`: ~250 MB for `124M`, ~2 GB for `OLMo-1B`).
  - Save **all `fp32` eigenvalues + top-64 & bottom-64 `fp32` eigenvectors** (~150 MB/ckpt for `124M`).
  - Final `124M` checkpoints: archive full `fp32` $(L_l, R_l)$ (~1.5 GB/ckpt) on local external HDD so **Paper 2** can later reuse them with zero re-training.

---

## 4. Fleshed-Out Stage-by-Stage Procedure

### Stage 0A: Local Zero-Cost Build & Verification (\$0 — Complete Before Renting Any GPU)

**Goal:** Guarantee that every line of instrumentation, spectral math, PTQ evaluation, SFT/GRPO probing, and figure generation works cleanly locally before spending \$1 on cloud GPUs.

1. **Pin Target `OLMo-2-0425-1B` Revision & Scaffold `soap-diagnostics/`:**
   - Inspect `allenai/OLMo-2-0425-1B` via `list_repo_refs` and pin the target `stage1-step*-tokens*B` pre-cooldown revision (`hidden_size=2048`, `intermediate_size=8192`, `num_hidden_layers=16`, `num_attention_heads=16`, `num_key_value_heads=16`, Peri-`RMSNorm` + `QK-Norm`), and define the matched `124M` `Olmo2Config` YAML (`vocab_size=50304`, `tie_word_embeddings=True`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `num_key_value_heads=12`, `intermediate_size=2048`).
   - Initialize `pyproject.toml` (`torch`, `transformers`, `datasets`, `scipy`, `pyarrow`, `matplotlib`, `seaborn`, `trl`, `pytest`, `pyyaml`) and `configs/` YAML schema.
   - Implement `src/optim/soap_instrumented.py` wrapping `nikhilvyas/SOAP` (keeping `embed_tokens`, `lm_head`, and all 1D `RMSNorm` weights on hybrid AdamW) with:
     - Explicit `axis_out_dim` / `axis_in_dim` shape assertions per linear module and explicit verification that 1D norm weights route to `AdamW`.
     - Explicit `is_preconditioned_out` / `is_preconditioned_in` tracking.
     - Separation between fast training updates (1-step QR) and exact `torch.linalg.eigh` extraction on logging steps, plus a standalone **frozen-checkpoint Kronecker Fisher accumulator** (`64–128` batches, `fp32`) for `AdamW`, `Muon`, and `Shampoo` milestones.
2. **Implement & Unit-Test `src/analysis/spectral_metrics.py` (\$0):**
   - Implement normalized spectral entropy, `erank`, $\operatorname{PR}(M)$, condition ratios, $\tilde{C}^{\text{excess}}$ (with `PR/d > 0.95` stability guard, exact centered-Frobenius analytical Haar $z$-score, `Olmo2` Peri-`RMSNorm` & `QK-Norm` $D_\gamma^{-1}$ un-scaling, per-head/GQA `QK` & `VO` slicing + $2\times 2$ RoPE rotary-pair check, SwiGLU diagonal/off-diagonal metrics, and Lag-$k$ controls), and $C^{\text{PA}}_k$.
   - **Mandatory `pytest` invariants:**
     - `test_bilinear_scale_invariance`: Scale $W_V \to 7.3 W_V, W_O \to W_O / 7.3$, apply per-head orthogonal rotation $W_V \to Q W_V, W_O \to W_O Q^\top$, scale `q_norm.weight` $\to 3.1 \gamma_Q$ with `k_norm.weight` $\to \gamma_K / 3.1$, and test scale absorption across all three `RMSNorm` boundaries ($W_Q \to 5.0 W_Q$ via `q_norm`, $W_O \to 4.0 W_O$ via `post_attention_layernorm`, and $W_{\text{down}} \to 4.0 W_{\text{down}}$ via `post_feedforward_layernorm`) on a 2-layer `Olmo2DecoderLayer` block; assert all reported spectral metrics, $C^{\text{VO}}_l$, $C^{\text{QK}}_l$, and `RMSNorm`-unscaled $\tilde{C}^{\text{excess}}$ match to `< 1e-5`.
     - `test_axis_orientation_and_haar_null`: Create a 2-layer linear chain $y = W_2 W_1 x$ with planted rank-4 coupling vs. Haar-random bases with spiked spectra; verify $\tilde{C}^{\text{excess}} \approx 1.0$ for planted `(W1_out=L1, W2_in=R2)` and $\approx 0.0$ for random spiked bases (and verify $\sigma_{\text{Haar}}$ against Monte Carlo Haar draws).
     - `test_gqa_and_fp32_orthogonality`: Verify GQA/MHA per-head slicing shapes and run 50 SOAP steps on a `2M` `Olmo2Config` toy transformer; assert `||Q^T Q - I||_F < 1e-4` and `gc`/tensor count stays constant across steps.
3. **Implement Downstream Harnesses & Local Toy End-to-End Dry Run (\$0):**
   - Build `src/analysis/quant_eval.py`: `INT4` (RTN + GPTQ/Hessian-diag on `128` disjoint calibration sequences) and simulated `FP8` PTQ evaluator using a bounded `~250k–500k` token probe slice for per-block/pairwise sweeps (full held-out eval shards on final endpoints), logging (a) per-block (Attention vs. MLP) cross-entropy loss ($\Delta\mathcal{L}$, nats) and perplexity deltas, (b) **super-additive pairwise PTQ error interaction in cross-entropy loss** $\Delta_{\text{pair}}(l, l+1) = \Delta\mathcal{L}(\{l, l+1\}) - [\Delta\mathcal{L}(l) + \Delta\mathcal{L}(l+1)]$ (in nats, eliminating $\exp(\mathcal{L})$ convexity bias; plus an isolated per-head `V -> O` random orthogonal rotation check—preserving $\tilde{C}^{\text{excess}}(L_V \to R_O)$ while decorrelating coordinate-aligned quantization noise from coupled curvature subspaces—alongside global `QuaRot`-style residual rotation), and (c) single-layer Kurtosis, MMR, weight norm, and **activation PCA alignment** baselines.
   - Build `src/posttrain/sft_probe.py` and `src/posttrain/grpo_probe.py`:
     - SFT probe logging task loss vs. held-out base perplexity retention.
     - Zero-RL GRPO probe supporting **minimal few-shot completion `2–3` number `Countdown`/modular arithmetic** (`124M`) and **`4`-number `Countdown`** (`OLMo-2-0425-1B`), verifying baseline `pass@1`/`pass@8` and sweeping $\beta_{\text{KL}}$ to plot Reward vs. KL Divergence Pareto curves.
   - **End-to-End `10M` Toy Smoke Test (CPU/MPS, ~15 min):**
     - Train a `~10M` `Olmo2Config` model for 300 steps on a tiny local text slice (`1M–5M` tokens), branch WSD vs. WSO at step 220, emit `.parquet` logs + 4 milestone checkpoints, run `quant_eval.py`, `sft_probe.py`, `grpo_probe.py`, and run `scripts/make_paper_figures.py` to generate all 5 vector PDF figures + `.tex` tables end-to-end.
4. **Pre-Cloud Ops & Spot-Safety Checks (\$0):**
   - Add `SIGTERM` checkpointing + deterministic auto-resume (`seed`, dataloader offset, optimizer state, RNG state).
   - Write `scripts/profile_vram.py` to measure exact peak VRAM (`max_memory_allocated`) at target sequence length/batch size for `124M` and `OLMo-1B`.
   - **Stage 0A Exit Criterion:** 100% of `pytest` suite passes, `10M` end-to-end pipeline generates clean Parquet logs + all 5 vector PDF figures locally at **\$0 cost**.

---

### Stage 0B: Cloud Micro-Pilot & Gate 1 (\$5–\$12, ~2–4 H100 hrs)

1. Spin up 1× H100 80GB pod; run `scripts/profile_vram.py` on `124M` and `OLMo-1B` (`1.485B` total params; confirm `max_precond_dim` settings, peak VRAM with `48` `8192×8192` MLP axes, and exact `QR`/`eigh` logging overhead).
2. Deterministically shard/cache the `2.5B`-token `ClimbMix` slice (and verify Stage 2 `olmo-mix` streaming/caching) onto ephemeral NVMe scratch.
3. Run 1k-step LR $\times$ weight decay $\times$ preconditioner-frequency (`f ∈ {10, 20, 50}`) sweeps on `124M` for `AdamW`, `Shampoo` (verified `eps`/grafting stability), `Muon` (5-step Newton-Schulz with `arXiv:2502.16982` dimension-aware LR scaling + hybrid `AdamW` on embeddings/1D norms), and `SOAP`.
4. **Validate Frozen Fisher Snapshot & Profile GRPO Throughput:** Confirm on `124M` `SOAP` checkpoints (at identical microbatch $(B, T)$) that the 128-batch frozen-checkpoint $(L_l, R_l)$ estimator matches online EMA $(L_l, R_l)$ ($\tilde{C}^{\text{excess}}$ & spectrum correlation $> 0.98$). Also time 100 GRPO rollout steps (`256–384` max tokens, with `vLLM` colocation if supported) to verify Stage 2 rollout budget.
5. **Gate 1 (Go / No-Go):**
   - Tuned `SOAP` matches or beats tuned `AdamW` at matched tokens.
   - Eigenvalue + online $\tilde{C}^{\text{excess}}$ logging overhead is **$< 5\%$** wall-clock time.
   - `124M` synthetic `Countdown` GRPO probe shows positive reward variance (`std(reward) > 0.05` across 8 rollouts) under the chosen entry protocol.
   - *If Gate 1 fails:* debug on 1k-step runs before unlocking Stage 1 budget.

---

### Stage 1: `124M` Full Pre-Training Trajectories & Ablations (\$45–\$68, ~18–25 H100 hrs)

1. **`124M` Anchor Matrix (2.5B tokens on `ClimbMix`, `vocab_size=50304` tied):**
   - `SOAP` (3 seeds): constant LR until 80% tokens (2.0B), then **branch** into `SOAP-WSO` (constant + EMA checkpoint) vs. `SOAP-WSD` (cosine/linear cooldown) for the final 0.5B tokens.
   - `AdamW` (3 seeds `WSD` + 2 seeds `WSO` branch) to separate the *schedule* effect from the *optimizer* effect.
   - `Muon` (1 seed `WSD`) and `Shampoo` (1 seed `WSD`) for 4-way optimizer-geometry comparison matching *Beyond Outliers* (`arXiv:2509.23500`).
   - **Targeted Collapse Stress Test:** 1 short `124M` `SOAP` instability run (removing `QK-Norm` or pushing elevated LR) to confirm $\tilde{C}^{\text{excess}}$ detects rank collapse/dead heads earlier than loss or activation PCA if standard `Olmo2` runs remain stable.
   - Log 1D `fp32` spectra + online $\tilde{C}^{\text{excess}}$ + Lag-$k$ controls every 500 steps; compute 128-batch frozen $(L_l, R_l)$ on `AdamW`/`Muon`/`Shampoo` milestones; archive final `124M` `(weights, L_l, R_l)` to local HDD.
2. **Offline Analysis & Probes (on pod or cheap A100):**
   - Run `INT4` (RTN + GPTQ) and `FP8` PTQ across milestones and optimizers; regress Attention-vs-MLP PTQ degradation and **super-additive pairwise layer interaction** $\Delta_{\text{pair}}(l, l+1)$ in cross-entropy loss (nats, controlling for layer depth) on MMR/Kurtosis/weight-norm/activation-PCA vs. $\tilde{C}^{\text{excess}}$ (`VO`/`QK` vs. SwiGLU diagonal/subspace) + Lag-$k$ controls.
   - Run fixed SFT probe + synthetic `Countdown` Zero-RL GRPO probe ($\beta_{\text{KL}}$ sweep across 2–3 values, checking baseline `pass@8` parity) comparing **`WSO` (raw)**, **`WSO + EMA`**, and **`WSD`** at both matched tokens and matched validation loss (3 seeds).
3. **Gate 2 (Go / No-Go before Stage 2):**
   - **Primary Gate (RQ1+RQ2):** Cross-layer coupling $\tilde{C}^{\text{excess}}$ explains significant additional variance ($\Delta R^2 > 0$, $p < 0.05$ across seeds/layers, controlling for depth) over MMR, Kurtosis, weight norms, activation PCA, and Lag-$k \ge 2$ baselines on `INT4` PTQ drop / pairwise interaction $\Delta_{\text{pair}}$ (nats). *(If this fails on `124M` after confound checks, stop before Stage 2 and investigate why, saving ~\$55–\$83.)*
   - **Conditional Gate (RQ3–4):** Only carry `WSO vs. WSD` GRPO into Stage 2 if `124M` reveals a statistically significant Reward–KL divergence at matched baseline `pass@8` *and* Stage 0B GRPO profiling confirms Stage 2 fits cleanly within the remaining H100 budget.

---

### Stage 2: Realistic `OLMo-2-0425-1B` Validation & Final Manuscript (\$55–\$83, ~22–31 H100 hrs)

1. **Continued Pre-Training on Pre-Cooldown `OLMo-2-0425-1B` (`1.485B` total params; `1.2B–1.5B` tokens/arm):**
   - Resume the pinned `allenai/OLMo-2-0425-1B` (`stage1-*` pre-cooldown revision, reading from a deterministic NVMe-cached `olmo-mix` token slice) under `SOAP` vs. `AdamW-WSD` control; apply a brief `25M–50M` token LR warmup on resume for both optimizers (cold optimizer state), treat the first `250M` tokens as **SOAP burn-in**, branch `SOAP-WSD` vs. `SOAP-WSO` (plus `EMA`) at 75–80% tokens, and verify whether Attention-vs-MLP $\tilde{C}^{\text{excess}}$ PTQ and super-additive pairwise interaction $\Delta_{\text{pair}}(l, l+1)$ (nats) findings hold at `1.485B` scale.
2. **Real Reasoning Post-Training (`SFT` + Conditional Zero-RL `GRPO`):**
   - Fixed 500-step SFT probe (`Tülu-3` subset + `MMLU` / held-out PPL retention) comparing `WSO`, `WSO + EMA`, and `WSD` at matched tokens and matched base validation loss.
   - *(If Gate 2 clears RQ3–4 & rollout budget fits)* Fixed 500-step **Zero-RL** GRPO probe (`4`-number `Countdown` directly from pre-trained `SOAP-WSO` vs. `SOAP-WSD` checkpoints; `256–384` max tokens, `vLLM` colocation if available, verifying baseline `pass@8` parity) plotting **Reward vs. KL Divergence** Pareto curves and `pass@1` vs. `pass@k` for `WSO` vs. `WSD`.
3. **Publication Pipeline:**
   - Shut down cloud pods permanently; transfer ~30–50 GB Parquet logs + checkpoints to local external HDD.
   - Run `make_paper_figures.py` locally (`pdf.fonttype = 42`, Okabe-Ito palette, 300 DPI vector PDFs, auto-generated `.tex` tables).
   - Release trajectory/spectrum dataset on HF Hub and write Paper 1.

---

## 5. Paper 1 Baselines, Structure & Required Visualizations

### Baselines
- **Quantization Predictors:** Kurtosis, Max-to-Mean Ratio (MMR), weight Frobenius norm, activation $L_2$ norm, post-hoc Hessian trace, activation PCA alignment, and Lag-$k$ ($k \ge 2$) residual-stream controls (evaluated on both blockwise PTQ drop and super-additive pairwise interaction $\Delta_{\text{pair}}(l, l+1)$).
- **Pre-Training Recipes:** Tuned `AdamW` (`WSD` & `WSO`), `Muon` (hybrid with AdamW on embeddings/norms), `Shampoo` (`WSD`, hybrid with AdamW on embeddings/norms), `SOAP-WSD`, and `SOAP-WSO` (with EMA / checkpoint averaging).
- **Subspace Analysis:** Raw activation PCA (unweighted by loss gradients) vs. `RMSNorm`-unscaled SOAP curvature eigenbases (`excess` + `PA_k`).

### Paper 1 Outline & Figures
1. **Introduction:** Optimizer states carry rich geometric telemetry usually discarded; cite *Beyond Outliers* (`arXiv:2509.23500`) and *WSO* (`ICLR 2026`).
2. **Preliminaries & Scale-Invariant Metrics:** Kronecker eigenbases $(L_l, R_l)$ (`axis="out"` / `axis="in"`), `RMSNorm`/bilinear symmetries, null-adjusted $\tilde{C}^{\text{excess}}$ across the four Transformer interfaces, Lag-$k$ control, and `erank`.
3. **Cross-Layer Information Flow Over Pre-Training:** Subspace emergence across depth, Attention (`QK`/`VO`) vs. SwiGLU MLP curvature balance, dead-head/rank-collapse early warnings.
4. **Explaining Quantization Propagation:** Testing $\tilde{C}^{\text{excess}}$ inside Attention (`W_Q,K,V,O`) vs. MLP (`W_gate,up,down`) against `INT4` PTQ drop across optimizers (`AdamW`, `Muon`, `Shampoo`, `SOAP`).
5. **From Pre-Training Spectra to Post-Training (SFT & GRPO):** `WSO` vs. `WSD` on SFT vs. GRPO (`Reward vs. KL` Pareto curves, `pass@1` vs. `pass@k`), and predicting KL stability from tail eigenvalues.
6. **Limitations & Public Trajectory Release.**

* **Fig. 1 — Concept & Interface Schematic:** Extraction of `(L_l, R_l)` across `Olmo2` Peri-`RMSNorm` residual boundaries ($D_\gamma^{-1} L_A D_\gamma^{-1} \to R_B$), per-head `QK-Norm`/`RoPE`/`VO`, and coordinate-privileged SwiGLU.
* **Fig. 2 — Subspace Evolution Heatmap + Lag-$k$ Control:** Depth $\times$ step ridge/matrix plot of `erank` and $\tilde{C}^{\text{excess}}$ across Attention vs. MLP (`5% -> 100%`), showing $k=1$ separating cleanly from $k \in \{2, 4, 8\}$ and activation PCA.
* **Fig. 3 — Quantization Error Propagation Scatter + Regression:** Predicted vs. actual `INT4` cross-entropy loss delta $\Delta\mathcal{L}$ (nats) and pairwise interaction $\Delta_{\text{pair}}$ (MMR/Kurtosis/Activation-PCA vs. $\tilde{C}^{\text{excess}}$), split by Attention vs. MLP across optimizers.
* **Fig. 4 — WSO vs. WSD Post-Training Curves:** Two-panel plot with 3-seed error bands: (a) SFT Loss vs. Retention, (b) GRPO Reward vs. KL Divergence Pareto frontier across $\beta_{\text{KL}}$.
* **Fig. 5 — Post-Trainability Correlation Matrix:** Pre-training spectral entropy / tail capacity vs. downstream SFT/GRPO gain at matched base perplexity and baseline `pass@8`.
