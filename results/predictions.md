# Pre-Study Predictions — Team T12

## Study 1: Milestone 1 — VAE Controlled Settings Study (6 Runs)

- **Author:** Bola (Member B — VAE Lead)
- **Date written (before running the 6-run study):** 2026-11-26

### Predictions and Reasoning
1. **Latent size (`z32` vs `default` `z64` vs `z128`):**
   - `z32` will have higher VAL reconstruction error than `default` (`z64`) because 32 numbers are a tight bottleneck for 64×64 colour ImageNet scenes with diverse backgrounds, though almost all 32 units should stay active.
   - `z128` will achieve slightly lower reconstruction error than `z64`, but many of the extra dimensions will collapse to the prior (`Var_VAL(mu_k) <= 0.01`), so its active-unit fraction will drop and its total VAL negative ELBO (`beta = 1`) will be close to `z64`.
2. **KL weight (`beta0.25` vs `default` `beta=1.0` vs `beta4`):**
   - `beta0.25` relaxes the prior penalty, so it should give the lowest VAL reconstruction error and high active units, at the cost of a much larger KL divergence (worsening its true `beta=1` negative ELBO).
   - `beta4` (`beta`-VAE with strong regularisation) will aggressively push `q(z|x)` toward `N(0, I)`, causing partial posterior collapse (significantly fewer active units), tiny VAL KL, and noticeably blurrier reconstructions.
3. **KL warm-up (`warmup_off` vs `default` 10-epoch linear warm-up):**
   - Without KL warm-up (`warmup_off`), applying the full `beta = 1` penalty from epoch 1 lets the optimiser cheaply reduce loss early by driving `mu_k(x) -> 0` before the decoder learns useful filters, resulting in fewer active units than `default`.
4. **Expected winner under our VAL selection criterion:**
   - Selecting by lowest VAL negative ELBO (`beta = 1`) among non-collapsed models (`>= 16` active units), I expect **`default` (`z=64, beta=1.0, warm-up on`)** (or closely **`z128`**) to win.


## Study 2: Milestone 1 — Encoder Probes, Fine-Tuning & Supervised Baseline (4 Models)

- **Author:** Roger (Member D — Classification Lead)
- **Date written (before running the main classification runs):** 2026-12-07

### Predictions and Reasoning
1. **Expected ranking on VAL macro-F1 (highest to lowest):**
   - **Fine-tuned Encoder** (highest): starts from learned convolutional features of the `z=128` VAE encoder and adapts them end-to-end with cross-entropy loss under identical augmentation, step budget, and VAL early stopping.
   - **MLP Probe**: frozen `mu` (`R^128`) with a single hidden layer and non-linearity can capture non-linear class boundaries in latent space better than a purely linear hyperplane.
   - **Linear Probe**: frozen `mu` (`R^128`) with a single linear layer tests linear separability of unsupervised VAE features; classes with overlapping visual/latent structure may limit linear accuracy.
   - **Supervised Baseline**: identical encoder architecture trained from random initialisation with labels only may lag behind the fine-tuned encoder on this dataset scale (`11,388` TRAIN images at `64x64`) within the fixed step budget.
2. **Why `mu` is used instead of a sampled `z` for frozen probes:**
   - Using the posterior mean `mu` removes stochastic sampling noise (`eps ~ N(0, I)`) at inference/probing time, giving a deterministic representation of the encoder's map for each image.


## Study 3: Milestone 1 — Pretrained Reference (ImageNet ResNet-18)

- **Author:** Fady (Member E — Experiments and Reporting)
- **Date written (before running pretrained ResNet-18):** 2026-12-08

### Predictions and Reasoning
1. **Expected TEST performance vs `z128` classifiers (`m1_finetuned_enc_t01` / `m1_supervised_base_t01`):**
  - Fine-tuning an ImageNet-pretrained `ResNet-18` on the 10-class `TRAIN` split should achieve noticeably higher top-1 accuracy and macro-F1 on `TEST` than training a lightweight custom encoder from scratch or probing/fine-tuning a `64x64` VAE encoder, because `ResNet-18` starts with rich multi-scale visual representations learned on ImageNet.
2. **Input resolution impact:**
  - Resizing/upsampling `64x64` inputs to `224x224` with ImageNet normalisation should let `ResNet-18` preserve finer visual details than `64x64` alone, at higher compute cost per epoch.

## Study 4: Milestone 1 — 10% Label Efficiency Study (3 Seeds)

- **Author:** Fady (Member E — Experiments and Reporting)
- **Date written (before running 10% label-efficiency runs):** 2026-12-08

### Predictions and Reasoning
1. **Expected ranking at 10% labels (mean ± std across 3 seeds):**
  - **Fine-tuned encoder (`z128`)** or **MLP/Linear probe** on frozen `z128` latent means should outperform the **supervised baseline** (trained from random initialisation on only 10% of `TRAIN` labels), because unsupervised VAE representation learning helps reduce overfitting when labelled examples per class are scarce.
2. **Variance across seeds:**
  - With only 10% of training labels, I expect higher run-to-run standard deviation (`std`) across the 3 seeds compared to full-label training, especially for the supervised baseline trained from scratch.


## Study 5: Milestone 1, Latent Space Analysis (Member C)

**Author: Nourhan Alaa (Member C, Latent Analysis)

Date written (before running t-SNE/UMAP, traversals, interpolations): 2026-11-26 Predictions and Reasoning Flat-coated and curly-coated retriever will overlap the most in the latent space, because both are black dogs with a similar head shape. Dhole will sit close to the retrievers (brown dog-like body, similar poses and backgrounds). Terrapin and red-breasted merganser may partly overlap (water, mud and green backgrounds). Chain saw, water bottle and butternut squash will be more separated from the animal classes. Overall, classes will overlap a lot, because the VAE is trained only to reconstruct, so it groups images by colour, lighting and background, not by class. The most active latent dimensions will mostly encode global properties like brightness and background colour, not object identity.

## Study 3: Milestone 1, Why classes are confused with merganser (Member C)
**Author: Nourhan Alaa (Member C)
**Date written: 2026-11-27, before running the merganser example/colour analysis.
**Note: written AFTER seeing the kNN confusion matrix, so this is a hypothesis, not a blind prediction.
**Prediction and reasoning:

Images of chain saw, water bottle and crash helmet that kNN labels merganser will share a similar background (water, sky, blue/green tones) or similar overall colour with merganser images.
Merganser's mean colour/brightness will be close to the average over all VAL images, which would explain why it sits in a dense central region of the latent space.
If the colour statistics show no such link, the hypothesis is not supported.
