# 3. Controlled Convolutional VAE Study (Member B — Bola)

## 3.1 Probabilistic Formulation, Gaussian Likelihood, and Term Scaling

We train a convolutional Variational Autoencoder (VAE) from scratch (no pretrained weights) on Team T12's $64 \times 64$ RGB subset (`TRAIN`: 11,388 images; `VAL`: 1,265 images; pixels scaled continuously to $[0, 1]$; `TEST` completely untouched). For each input $x \in [0, 1]^{3 \times 64 \times 64}$, the encoder outputs the mean $\mu_\phi(x) \in \mathbb{R}^D$ and log-variance $\log \sigma_\phi^2(x) \in \mathbb{R}^D$ of a diagonal Gaussian approximate posterior $q_\phi(z \mid x) = \mathcal{N}\big(z;\, \mu_\phi(x),\, \mathrm{diag}(\sigma_\phi^2(x))\big)$ matched against an isotropic standard normal prior $p(z) = \mathcal{N}(0, I_D)$. Latent codes are sampled via the reparameterisation trick:
$$z = \mu_\phi(x) + \exp\!\Big(\tfrac{1}{2}\log\sigma_\phi^2(x)\Big) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_D),$$
which moves stochasticity onto a parameter-free auxiliary variable so gradients propagate cleanly into $\mu_\phi$ and $\log\sigma_\phi^2$.

**Observation likelihood choice (Gaussian with fixed $\sigma^2 = 0.5$):** Because natural ImageNet RGB pixel intensities take continuous values across $[0, 1]$ rather than discrete binary states $\{0, 1\}$, a Bernoulli observation likelihood (binary cross-entropy) is statistically misspecified. Instead, we assume a factorised Gaussian likelihood around the decoder's sigmoid-bounded mean $\hat{x}_\theta(z) \in [0, 1]^{3 \times 64 \times 64}$ with fixed isotropic observation variance $\sigma^2 = 0.5$:
$$p_\theta(x \mid z) = \mathcal{N}\big(x;\, \hat{x}_\theta(z),\, \sigma^2 I\big) \implies -\log p_\theta(x \mid z) = \frac{1}{2\sigma^2}\sum_{c=1}^{3}\sum_{h=1}^{64}\sum_{w=1}^{64}\big(x_{c,h,w} - \hat{x}_{c,h,w}\big)^2 + C,$$
where $C = \tfrac{12{,}288}{2}\log(2\pi\sigma^2)$ is an additive constant independent of $(\theta, \phi)$. Setting $\sigma^2 = 0.5$ yields $2\sigma^2 = 1$, so the reconstruction negative log-likelihood reduces exactly to the **summed squared error** over all $3 \times 64 \times 64 = 12{,}288$ pixel-channels (in nats).

**Scaling of reconstruction and KL terms:** Both the reconstruction term and the closed-form KL divergence
$$D_{\mathrm{KL}}\big(q_\phi(z \mid x)\,\|\,\mathcal{N}(0, I_D)\big) = -\frac{1}{2}\sum_{k=1}^{D}\Big(1 + \log\sigma_k^2(x) - \mu_k^2(x) - \sigma_k^2(x)\Big)$$
are **summed** across spatial/channel ($12{,}288$) and latent ($D$) dimensions per image and **averaged** across the mini-batch:
$$\mathcal{L}_\beta(\theta, \phi; x) = \underbrace{\sum_{c,h,w}\big(x_{c,h,w} - \hat{x}_{c,h,w}\big)^2}_{\text{Reconstruction term (nats)}} + \;\beta\,\underbrace{D_{\mathrm{KL}}\big(q_\phi(z \mid x)\,\|\,\mathcal{N}(0, I_D)\big)}_{\text{KL regulariser (nats)}}.$$
Summing both terms preserves their true per-image Evidence Lower Bound (ELBO) scale (with $\beta = 1$, $\mathcal{L}_1$ is the exact negative ELBO up to $C$). Replacing the pixel sum with a per-pixel mean would divide the reconstruction gradient by $12{,}288$—mathematically equivalent to inflating $\beta$ to $12{,}288$ and triggering complete posterior collapse. Notice also that the fixed variance $\sigma^2$ acts implicitly as a relative weight (halving $\sigma^2$ doubles the reconstruction weight, equivalent to halving $\beta$). To compare all runs on a common yardstick regardless of training $\beta$, validation evaluation always reports the same summed squared error, KL divergence, and **true negative ELBO computed at $\beta = 1$** (`VAL Recon + VAL KL`), alongside per-pixel MSE in $[0, 1]$.

---

## 3.2 Convolutional VAE Architecture (Trained 100% from Scratch)

```mermaid
flowchart LR
    X["Input Image x<br/>(3 × 64 × 64)"] --> E["Encoder Trunk<br/>4 × [Conv2d(4×4, s=2, p=1)<br/>+ BatchNorm2d + LeakyReLU(0.2)]<br/>32 → 64 → 128 → 256 ch"]
    E --> F["Flatten<br/>(256 × 4 × 4 = 4,096)"]
    F --> MU["fc_mu: Linear(4096 → D)"]
    F --> LV["fc_logvar: Linear(4096 → D)"]
    MU --> Z["Reparameterise<br/>z = μ + exp(0.5 log σ²) ⊙ ε"]
    LV --> Z
    EPS["ε ~ N(0, I_D)"] --> Z
    Z --> D0["fc: Linear(D → 4096)<br/>Reshape (256 × 4 × 4)"]
    D0 --> D1["Decoder Trunk<br/>3 × [ConvTranspose2d(4×4, s=2, p=1)<br/>+ BatchNorm2d + ReLU]<br/>128 → 64 → 32 ch"]
    D1 --> OUT["Output Head<br/>ConvTranspose2d(32 → 3, 4×4, s=2, p=1)<br/>+ Sigmoid → x̂ (3 × 64 × 64)"]
```

| Module | Tensor Shapes | Weight Status | Parameters (`D=32` / `D=64` / **`D=128` Chosen**) |
| :--- | :--- | :--- | :--- |
| Encoder conv blocks (4 stages) | `(B, 3, 64, 64)` → `(B, 256, 4, 4)` | From scratch | `690,624` |
| Encoder latent heads (`fc_mu`, `fc_logvar`) | `(B, 4096)` → `(B, D)` × 2 | From scratch | `262,208` / `524,416` / **`1,048,832`** |
| Decoder linear + 4 transposed-conv stages | `(B, D)` → `(B, 3, 64, 64)` | From scratch | `825,283` / `956,355` / **`1,218,499`** |
| **Total Convolutional VAE** | `(B, 3, 64, 64)` → `(B, 3, 64, 64)` | **From scratch** *(encoder frozen for M1 probes)* | `1,778,115` / `2,171,395` / **`2,957,955`** |

---

## 3.3 Controlled Six-Run Study and Table 1.2

Starting from `default` ($D = 64$, $\beta = 1.0$, linear KL warm-up over 10 epochs, Adam $\text{lr} = 10^{-3}$, batch size 128, 40 epochs, seed 473 on an NVIDIA Tesla T4), we change **one setting at a time** across six runs with the same 40-epoch budget (`configs/vae_study.json`). Following the brief, latent unit $k$ is **active** when the variance of its posterior mean across all 1,265 `VAL` images exceeds $0.01$ ($\mathrm{Var}_{x \in \mathrm{VAL}}[\mu_k(x)] > 0.01$). Our stated `VAL` selection criterion picks the run with the **lowest `VAL` negative ELBO ($\beta = 1$) among non-collapsed models ($\ge 16$ active units)**.

### Table 1.2 — Milestone 1 Controlled VAE Settings on `VAL` (Regenerated from `results/table_1_2.csv`)

| Run | Latent Dim ($D$) | $\beta$ | KL Warm-up | VAL Recon (nats) | VAL KL (nats) | VAL Neg-ELBO ($\beta=1$) | VAL MSE / pixel | Active Units | Params | Time (s) | Peak GPU (MB) | Chosen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `default` | 64 | 1.0 | on (10 ep) | 205.39 | 66.29 | 271.68 | 0.01491 | 64 / 64 | 2,171,395 | 124.8 | 203.4 | |
| `z32` | 32 | 1.0 | on (10 ep) | 245.63 | 48.56 | 294.20 | 0.01883 | 32 / 32 | 1,778,115 | 126.0 | 198.7 | |
| **`z128`** | **128** | **1.0** | **on (10 ep)** | **190.98** | **71.60** | **262.58** | **0.01346** | **128 / 128** | **2,957,955** | **130.0** | **212.6** | **★ YES** |
| `beta0.25` | 64 | 0.25 | on (10 ep) | 186.11 | 118.84 | 304.95 | 0.01459 | 64 / 64 | 2,171,395 | 128.0 | 203.4 | |
| `beta4` | 64 | 4.0 | on (10 ep) | 285.26 | 24.64 | 309.90 | 0.02014 | **53 / 64** | 2,171,395 | 127.5 | 203.4 | |
| `warmup_off` | 64 | 1.0 | off | 203.45 | 66.01 | 269.46 | 0.01491 | 64 / 64 | 2,171,395 | 127.4 | 203.4 | |

Under our stated `VAL` criterion, **`z128`** (`model_id: vae_z128`, checkpoint `vae_z128_final.pt`, SHA-256 `3c1c652890a9df4735f563e79ff4ac0eb61c99df043d5fd25be6a0e0379e63d3`, indexed identically in `results/selected_vae.json` and `results/checkpoints.csv` via Google Drive) wins with the lowest `VAL` negative ELBO (`262.58`) and lowest per-pixel MSE (`0.01346`).

---

## 3.4 Posterior Collapse and Prediction-vs-Result Analysis

Before running the six-run study, we committed four hypotheses in `results/predictions.md`: (1) `z32` would underfit while **`z128` would leave many of its extra 64 latent units collapsed to the prior** ($\mathrm{Var}_{\mathrm{VAL}}(\mu_k) \le 0.01$) with a `VAL` negative ELBO close to `z64`; (2) `beta0.25` would yield the lowest reconstruction error at the cost of large KL and worse $\beta = 1$ ELBO, whereas `beta4` would cause partial posterior collapse and blurry reconstructions; (3) `warmup_off` would end with fewer active units than `default`; and (4) `default` (or closely `z128`) would win.

**Confirmed predictions (posterior collapse at $\beta = 4$ and rate–distortion trade-off):**
Our $\beta$-scaling predictions held up quantitatively. Relaxing regularisation in `beta0.25` produced the sharpest `VAL` reconstruction error of any run (`186.11` nats), but allowed posterior clouds to drift far from $\mathcal{N}(0, I)$ (`VAL KL = 118.84` nats), degrading its true $\beta = 1$ negative ELBO to `304.95`. Conversely, `beta4` was the **only run to exhibit posterior collapse**, losing 11 latent dimensions (**`53 / 64` active units**). When multiplying KL by 4, encoding subtle spatial or colour nuances along 11 marginal directions cost more in $4 \cdot D_{\mathrm{KL}}$ penalty than it saved in squared pixel error; the encoder therefore collapsed those 11 posteriors onto the prior ($\mu_k(x) \approx 0, \sigma_k^2(x) \approx 1 \implies \mathrm{KL}_k \approx 0$), dropping total `VAL KL` to `24.64` nats while pushing `VAL Recon` up to `285.26` nats (the worst of all six runs).

**Where our prediction was wrong (`z128` active units and `warmup_off`):**
Our prediction that `z128` would suffer widespread unit collapse—and that `warmup_off` would lose active units—was **wrong**: `z128` kept **`128 / 128` active units** (minimum posterior-mean variance `0.0129`, median `0.510`, maximum `1.647`) and beat `default` by `9.10` nats (`262.58` vs. `271.68`), while `warmup_off` retained `64 / 64` active units (`269.46`). Why did `z128` avoid collapse? Classic posterior collapse at $\beta = 1$ typically occurs either on low-complexity datasets (e.g., MNIST, whose intrinsic dimensionality is far below 128) or with high-capacity autoregressive decoders that model pixel correlations without consulting $z$. By contrast, $64 \times 64$ natural ImageNet scenes across ten diverse classes (foliage, water, fur, agricultural machinery) carry substantial colour and spatial entropy, and our lightweight non-autoregressive transposed-convolution decoder depends entirely on $z$ for global structure. Thus `z128` productively used all 128 coordinates—cutting `VAL Recon` by `14.41` nats for only `+5.31` nats of extra KL and `+5.2 s` of training time—though its minimum unit variance (`0.0129`, just above the `0.01` threshold) shows that 128 dimensions is right near the capacity saturation boundary. Similarly, at $\beta = 1.0$, early KL pressure without warm-up was mild enough not to kill units, allowing `warmup_off` to spend all 40 epochs optimising the stationary $\beta = 1$ objective.

---

## 3.5 Training Curves and 10-Class VAL Reconstructions

![Figure 3.1: TRAIN and VAL Reconstruction and KL Divergence Curves across the 6 Controlled Runs](../results/figures/vae_training_curves.png)

**Figure 3.1 Interpretation (Reconstruction and KL Curves):**
In all five warm-up runs (`default`, `z32`, `z128`, `beta0.25`, `beta4`), KL divergence peaks in Epoch 1 (when $\beta_{\text{eff}} = 0.1\,\beta$) as the encoder rapidly separates latent means to drive down pixel error, then anneals smoothly downward until Epoch 10 when $\beta_{\text{eff}}$ reaches its target and both curves plateau with virtually no `TRAIN`–`VAL` overfitting gap. Most notably, the purple `beta4` curve in the upper-right panel shows **posterior collapse unfolding dynamically**: during Epochs 1–3 ($\beta_{\text{eff}} \le 1.2$), `VAL` reconstruction error drops to `~252` nats, but between Epochs 3 and 10—as $\beta_{\text{eff}}$ ramps to `4.0`—`VAL` reconstruction error **climbs back up to `~297` nats** as 11 active units are forced shut onto $\mathcal{N}(0, 1)$. By contrast, `warmup_off` (brown curve) begins at low KL (`~40` nats at Epoch 1) under full $\beta = 1.0$ pressure and rises gradually to `66.01` nats as reconstruction features form.

![Figure 3.2: Original VAL Images (Top) vs. Selected z128 VAE Reconstructions (Bottom) Across All 10 Classes](../results/figures/vae_recon_z128.png)

![Figure 3.3: Collapsed beta4 (β = 4.0, 53/64 Active Units) VAL Reconstructions Across All 10 Classes for Comparison](../results/figures/vae_recon_beta4.png)

**Figures 3.2 & 3.3 Interpretation (VAL Reconstructions Across All 10 Classes):**
Figure 3.2 confirms across every Team T12 class (`0: terrapin` through `9: butternut squash`) that the selected `z128` VAE preserves object silhouette, pose, lighting, and dominant colour regions—including the terrapin carapace (`0`), the dual waterbirds in `red-breasted merganser` (`1`), the dark coat and orange harness accent of the `flat-coated retriever` (`2`), the green pasture around the `curly-coated retriever` (`3`), the curved specular highlight on the `crash helmet` (`6`), the deep blue `water bottle` (`8`), and the warm orange `butternut squash` (`9`). Comparing Figure 3.2 (`z128`) against Figure 3.3 (`beta4`, `53/64` active units) shows how partial posterior collapse washes out smaller foreground objects (e.g., the two mergansers in Class `1` and the dhole in Class `4` nearly vanish into uniform background blur under `beta4`). Even in `z128`, fine high-frequency textures (individual fur curls separating Class `2` from Class `3`, grass blades, and mechanical chainsaw/harvester edges) remain smooth because (i) $96\times$ noisy bottleneck compression ($12{,}288 \to 128$) prioritises low-frequency global structure, and (ii) pixel-wise squared error rewards predicting the conditional mean $\mathbb{E}[x \mid z]$ over plausible fine textures—motivating adversarial perceptual refinement (VAE-GAN) in Milestone 2.
