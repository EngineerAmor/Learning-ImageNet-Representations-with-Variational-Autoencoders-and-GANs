"""Milestone 2.5 — Synthetic Data Augmentation Study (Table 2.5 + Accuracy vs. Ratio plot).

Protocol (Project Brief p. 6):
  - Ratios: 0, 0.25, 0.5, and 1.0 generated images per labelled real image (equal numbers per class).
  - Models: Best classifier from M2.2 (with its chosen optimiser setting) AND Fine-tuned VAE encoder.
  - Label regimes: 10% of TRAIN (3 seeds, using ONLY the labelled 10% to fit class latent Gaussians!)
    and 100% of TRAIN.
  - Output: `results/table_2_5.csv` and `results/figures/m2_accuracy_vs_synthetic_ratio.png`.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from classifiers.m2_models import build_m2_classifier
from classifiers.models import EncoderClassifier
from classifiers.train import evaluate_classifier
from common.constants import DEFAULT_SEED, NUM_CLASSES
from common.data import (
    T12ImageDataset,
    build_or_load_10pct_subset,
    compute_train_channel_stats,
    get_shared_image_transforms,
    load_dataset_arrays,
)
from common.tracking import get_git_commit, get_gpu_name, set_seed, write_run_record
from generation.generate import fit_class_latent_gaussians, sample_class_conditional_images
from latent.analyze import encode_latent_means, load_selected_vae
from optimisers.run_optimiser_study import build_optimiser

RATIOS = (0.0, 0.25, 0.5, 1.0)
SEEDS_10PCT = (473, 474, 475)


def make_augmented_train_arrays(
    x_real_u8: np.ndarray,
    y_real_np: np.ndarray,
    ratio: float,
    vaegan,
    device: torch.device,
    seed: int,
    temp: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate equal-per-class VAE-GAN synthetic images to `x_real_u8` at `ratio`."""
    if ratio <= 0.0:
        return x_real_u8, y_real_np

    # Fit class latent Gaussians STRICTLY on the provided labelled real images (zero leakage at 10%!)
    x_real_t = torch.from_numpy(x_real_u8).permute(0, 3, 1, 2).float().div_(255.0)
    mu_real = encode_latent_means(vaegan, x_real_t, device=device)
    class_stats = fit_class_latent_gaussians(mu_real, y_real_np)

    n_syn_total = int(round(len(y_real_np) * ratio))
    per_cls = max(1, n_syn_total // NUM_CLASSES)
    syn_imgs_t, syn_y_t = sample_class_conditional_images(
        vaegan.decoder, class_stats, samples_per_class=per_cls, device=device, seed=seed, temp=temp
    )
    syn_u8 = (syn_imgs_t.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    syn_y = syn_y_t.numpy().astype(np.int64)
    return np.concatenate([x_real_u8, syn_u8], axis=0), np.concatenate([y_real_np, syn_y], axis=0)


def train_aug_run(
    *,
    run_id: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dl_tr: DataLoader,
    dl_va: DataLoader,
    dl_te: DataLoader | None,
    device: torch.device,
    max_steps: int,
    eval_every: int,
    patience: int,
    seed: int,
    member: str,
    config: dict,
    results_dir: Path,
) -> dict:
    set_seed(seed)
    model = model.to(device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps))
    criterion = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    step = 0
    best_f1 = -1.0
    best_state = None
    best_val = {}
    no_improve = 0
    tr_iter = itertools.cycle(dl_tr)

    while step < max_steps and no_improve < patience:
        model.train()
        xb, yb = next(tr_iter)
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        step += 1

        if step % eval_every == 0 or step == max_steps:
            vm = evaluate_classifier(model, dl_va, device)
            if float(vm["macro_f1"]) > best_f1 + 1e-6:
                best_f1 = float(vm["macro_f1"])
                best_val = {"top1_acc": vm["top1_acc"], "macro_f1": vm["macro_f1"], "best_step": step}
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_metrics = None
    if dl_te is not None:
        tm = evaluate_classifier(model, dl_te, device)
        test_metrics = {"top1_acc": tm["top1_acc"], "macro_f1": tm["macro_f1"]}

    rec = {
        "run_id": run_id,
        "status": "completed",
        "member": member,
        "commit_hash": get_git_commit(),
        "seed": seed,
        "gpu": get_gpu_name(device),
        "n_params": sum(p.numel() for p in model.parameters()),
        "config": config,
        "steps_completed": step,
        "time_s": time.perf_counter() - t0,
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if device.type == "cuda" else 0.0,
        "val_metrics": best_val,
        "test_metrics": test_metrics,
    }
    write_run_record(results_dir / "runs" / f"{run_id}.json", rec)
    return rec


def plot_accuracy_vs_ratio(rows: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, regime in zip(axes, ["10%", "100%"]):
        for model_label in sorted({r["model"] for r in rows if r["label_regime"] == regime}):
            sub = sorted([r for r in rows if r["label_regime"] == regime and r["model"] == model_label], key=lambda r: float(r["ratio"]))
            xs = [float(r["ratio"]) for r in sub]
            ys = [float(r["val_acc_mean"]) for r in sub]
            yerr = [float(r["val_acc_std"]) if r["val_acc_std"] else 0.0 for r in sub]
            ax.errorbar(xs, ys, yerr=yerr, marker="o", capsize=4, linewidth=1.9, label=model_label)
        ax.set_title(f"Label Regime: {regime} of TRAIN")
        ax.set_xlabel("Synthetic / Real Ratio")
        ax.set_ylabel("VAL Top-1 Accuracy")
        ax.set_xticks(list(RATIOS))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Milestone 2.5 — Accuracy vs. Synthetic Ratio (VAE-GAN Augmentation)", fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 2.5 — Synthetic Data Augmentation Study.")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--vae-checkpoint", type=Path, required=True, help="Selected M1 VAE checkpoint (for fine-tuned encoder)")
    p.add_argument("--vaegan-checkpoint", type=Path, required=True, help="Trained M2.4 VAE-GAN checkpoint (generator)")
    p.add_argument("--selected-optimiser", type=Path, default=repo_root / "results" / "selected_m2_optimiser.json")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--eval-test", action="store_true")
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt_meta = json.loads(args.selected_optimiser.read_text(encoding="utf-8"))
    best_model_name = opt_meta["model_name"]
    best_model_cfg = opt_meta["model_config"]
    best_opt_name = opt_meta["optimiser"]
    best_lr = float(opt_meta["lr"])
    best_hp = dict(opt_meta["hp"])

    vaegan = load_selected_vae(args.vaegan_checkpoint, device=dev)
    arrays = load_dataset_arrays(args.data, include_test=args.eval_test)
    x_tr_full, y_tr_full = arrays["x_train"], arrays["y_train"]
    x_va, y_va = arrays["x_val"], arrays["y_val"]
    tr_mean, tr_std = compute_train_channel_stats(x_tr_full)
    aug_cfg = {"random_horizontal_flip_p": 0.5, "random_crop_padding": 4, "color_jitter": [0.1, 0.1, 0.1, 0.02]}
    tf_tr = get_shared_image_transforms(True, tr_mean, tr_std, 64, aug_cfg)
    tf_va = get_shared_image_transforms(False, tr_mean, tr_std, 64)
    dl_va = DataLoader(T12ImageDataset(x_va, y_va, tf_va), batch_size=128, shuffle=False)
    dl_te = DataLoader(T12ImageDataset(arrays["x_test"], arrays["y_test"], tf_va), batch_size=128, shuffle=False) if args.eval_test else None

    idx_10 = build_or_load_10pct_subset(y_tr_full.tolist(), args.data.parent, fraction=0.10, seed=DEFAULT_SEED)
    x_tr_10, y_tr_10 = x_tr_full[idx_10], y_tr_full[idx_10]

    summary_rows: list[dict] = []
    for regime, xr, yr, seeds in [("10%", x_tr_10, y_tr_10, SEEDS_10PCT), ("100%", x_tr_full, y_tr_full, (DEFAULT_SEED,))]:
        for ratio in RATIOS:
            x_aug, y_aug = make_augmented_train_arrays(xr, yr, ratio, vaegan, dev, seed=DEFAULT_SEED)
            dl_tr = DataLoader(T12ImageDataset(x_aug, y_aug, tf_tr), batch_size=128, shuffle=True)

            for model_label in (best_model_name, "finetuned_vae_encoder"):
                v_accs, v_f1s, t_accs, t_f1s = [], [], [], []
                for s in seeds:
                    if model_label == best_model_name:
                        m = build_m2_classifier(best_model_name, best_model_cfg)
                        opt = build_optimiser(best_opt_name, m.parameters(), lr=best_lr, hp=best_hp)
                    else:
                        m = EncoderClassifier(latent_dim=vaegan.latent_dim, dropout=0.2)
                        m.load_vae_encoder_weights(args.vae_checkpoint, device=dev)
                        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)

                    rid = f"m2_aug_{model_label}_{regime.replace('%','pct')}_r{ratio:g}_s{s}"
                    rec = train_aug_run(
                        run_id=rid, model=m, optimizer=opt, dl_tr=dl_tr, dl_va=dl_va, dl_te=dl_te,
                        device=dev, max_steps=args.max_steps, eval_every=args.eval_every, patience=args.patience,
                        seed=s, member=args.member,
                        config={"model": model_label, "label_regime": regime, "ratio": ratio, "n_train_total": len(y_aug)},
                        results_dir=args.results_dir,
                    )
                    v_accs.append(float(rec["val_metrics"]["top1_acc"]))
                    v_f1s.append(float(rec["val_metrics"]["macro_f1"]))
                    if rec.get("test_metrics"):
                        t_accs.append(float(rec["test_metrics"]["top1_acc"]))
                        t_f1s.append(float(rec["test_metrics"]["macro_f1"]))

                summary_rows.append(
                    {
                        "model": model_label,
                        "label_regime": regime,
                        "ratio": f"{ratio:g}",
                        "n_real": len(yr),
                        "n_total": len(y_aug),
                        "val_acc_mean": f"{statistics.mean(v_accs):.4f}",
                        "val_acc_std": f"{statistics.stdev(v_accs):.4f}" if len(v_accs) > 1 else "",
                        "val_f1_mean": f"{statistics.mean(v_f1s):.4f}",
                        "val_f1_std": f"{statistics.stdev(v_f1s):.4f}" if len(v_f1s) > 1 else "",
                        "test_acc_mean": f"{statistics.mean(t_accs):.4f}" if t_accs else "",
                        "test_acc_std": f"{statistics.stdev(t_accs):.4f}" if len(t_accs) > 1 else "",
                        "test_f1_mean": f"{statistics.mean(t_f1s):.4f}" if t_f1s else "",
                        "test_f1_std": f"{statistics.stdev(t_f1s):.4f}" if len(t_f1s) > 1 else "",
                    }
                )

    fields = [
        "model", "label_regime", "ratio", "n_real", "n_total",
        "val_acc_mean", "val_acc_std", "val_f1_mean", "val_f1_std",
        "test_acc_mean", "test_acc_std", "test_f1_mean", "test_f1_std",
    ]
    with (args.results_dir / "table_2_5.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    plot_accuracy_vs_ratio(summary_rows, args.results_dir / "figures" / "m2_accuracy_vs_synthetic_ratio.png")
    print("M2.5 complete! Wrote table_2_5.csv and m2_accuracy_vs_synthetic_ratio.png.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
