## 5.1 Representation Probing, Fine-Tuning, and Supervised Baseline (Member D)

### Architecture & Scope
- **Linear Probe (Frozen VAE `mu`):** Freezes `vae_z128` `encoder.features + fc_mu` (1,215,040 frozen parameters, excluding the unused `fc_logvar` head) and trains a linear head (`128 -> 10`; 1,290 trainable / 1,216,330 total parameters).
- **MLP Probe (Frozen VAE `mu`):** Freezes the same encoder (1,215,040 frozen parameters) and trains a 1-hidden-layer MLP (`128 -> 256 -> 10`, GELU, Dropout `p=0.2`; 35,594 trainable / 1,250,634 total parameters).
- **Fine-Tuned Encoder:** Initializes the 4-block convolutional trunk (`encoder.features`, 690,624 parameters) directly from `vae_z128_final.pt` with a 10-way linear head (`4096 -> 10`, 40,970 parameters), updating all 731,594 parameters end-to-end.
- **Supervised Baseline:** Architecturally identical 4-block convolutional trunk + linear head (731,594 trainable parameters) trained from random initialization.

### Uniform Training Rules
All four classifiers were trained strictly on `TRAIN` (11,388 images, `64x64` RGB in `[0, 1]`) under identical rules: `seed = 473`, `batch_size = 128`, `RandomHorizontalFlip(p=0.5)` applied identically to input images, cross-entropy loss with `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`T_max = 2,500` steps), validation every 100 steps on `VAL` (1,265 images), and early stopping (`patience = 8` evals) selecting the highest `VAL` Macro-F1 checkpoint. Frozen probes kept `encoder.features` and `fc_mu` in `eval()` mode inside `torch.no_grad()` so BatchNorm running statistics remained invariant.

### Why the Posterior Mean (`mu`) Is Used Instead of Sampled `z`
The VAE encoder outputs parameters of a diagonal Gaussian approximate posterior $q_\phi(z|x) = \mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi^2(x)))$, where stochastic samples follow $z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$. For frozen probing, we extract the deterministic posterior mean $\mu_\phi(x) \in \mathbb{R}^{128}$ rather than a sampled $z$ because $\mu_\phi(x)$ is the expected value (and MAP point estimate) of the posterior; discarding $\sigma_\phi(x) \odot \varepsilon$ prevents sampling noise from inflating gradient variance during probe training and ensures deterministic, reproducible `VAL`/`TEST` predictions.

### VAE Weight-Loading Verification
Before step 1, `vae_z128_final.pt` matched the canonical SHA-256 digest (`3c1c652890a9df4735f563e79ff4ac0eb61c99df043d5fd25be6a0e0379e63d3`) in `results/selected_vae.json`. Programmatic $L_2$ parameter-distance checks confirmed `init_weight_diff_l2 = 0.0` (asserted `< 1e-7`) for Linear Probe, MLP Probe, and Fine-Tuned Encoder, versus `25.8` for the random-init Supervised Baseline. Post-training checks confirmed `post_train_weight_diff_l2 = 0.0` for both frozen probes (zero encoder drift) and `31.9614` for the Fine-Tuned Encoder (genuine end-to-end adaptation).

### Table 1.3 — Unified Milestone 1 Classification & Inference Benchmark (NVIDIA Tesla T4, `64x64` RGB)
Inference time was benchmarked on a Tesla T4 after 20 warm-up passes with `torch.cuda.synchronize()`, measuring end-to-end 500-image inference (`batch_size = 128`, matching the official `TEST` size) and single-image latency (`batch_size = 1`). Probe timings include the frozen VAE encoder forward pass for fair deployment comparison.

| Run ID | Model Family | Init / Scope | Trainable / Total Params | VAL Top-1 | VAL Macro-F1 | TEST Top-1 | TEST Macro-F1 | Train (s) | Inf. 500 imgs (ms) | Latency bs=1 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| `m1_linear_probe_unified` | Linear Probe | Frozen VAE `mu` | 1,290 / 1,216,330 | 0.4688 | 0.4552 | Pending | Pending | 15.1 | 8.55 | 0.653 |
| `m1_mlp_probe_unified` | MLP Probe | Frozen VAE `mu` | 35,594 / 1,250,634 | 0.5518 | 0.5444 | Pending | Pending | 14.5 | 8.72 | 0.826 |
| `m1_finetuned_enc_unified` | Fine-Tuned Encoder | VAE conv trunk | 731,594 / 731,594 | 0.6767 | 0.6747 | Pending | Pending | 33.2 | 8.80 | 0.486 |
| `m1_supervised_base_unified` | Supervised Baseline | Random init | 731,594 / 731,594 | 0.6743 | 0.6731 | Pending | Pending | 32.7 | 9.12 | 0.479 |
