#!/usr/bin/env python3
"""Single-shot TEST evaluator for Member D unified M1 classifiers.

Run ONLY ONCE after Member A releases the official 500-image TEST set.
Updates results/runs/m1_*_unified.json and regenerates results/table_1_3.csv.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
from src.vae.model import Encoder, VAE

LATENT_DIM = 128
NUM_CLASSES = 10


class FrozenMuProbe(nn.Module):
    def __init__(self, vae_encoder: Encoder, head: nn.Module) -> None:
        super().__init__()
        self.features = copy.deepcopy(vae_encoder.features)
        self.fc_mu = copy.deepcopy(vae_encoder.fc_mu)
        self.head = head

    def extract_mu(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.fc_mu(self.features(x).flatten(start_dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_mu(x))


class ConvTrunkClassifier(nn.Module):
    def __init__(self, features: nn.Sequential) -> None:
        super().__init__()
        self.features = copy.deepcopy(features)
        self.head = nn.Linear(256 * 4 * 4, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(start_dim=1))


def build_model(family: str) -> nn.Module:
    enc = Encoder(latent_dim=LATENT_DIM)
    if family == "linear_probe":
        return FrozenMuProbe(enc, nn.Linear(LATENT_DIM, NUM_CLASSES))
    if family == "mlp_probe":
        return FrozenMuProbe(
            enc,
            nn.Sequential(
                nn.Linear(LATENT_DIM, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, NUM_CLASSES),
            ),
        )
    if family in {"finetuned_encoder", "supervised_baseline"}:
        return ConvTrunkClassifier(enc.features)
    raise ValueError(f"Unknown model_family: {family}")


@torch.no_grad()
def evaluate_once(model: nn.Module, X_test: torch.Tensor, y_test: np.ndarray, device: torch.device, bs: int = 128) -> dict:
    model.eval().to(device)
    # Warm-up on dummy tensor of identical shape (never tunes on TEST)
    dummy = torch.zeros((min(bs, len(X_test)), 3, 64, 64), device=device)
    for _ in range(10):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(X_test), bs):
        xb = X_test[i:i + bs].to(device, non_blocking=True)
        preds.append(model(xb).argmax(dim=1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_pred = np.concatenate(preds)
    return {
        "n_test_samples": int(len(y_test)),
        "test_top1_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_inference_time_ms": round(elapsed_ms, 3),
        "test_ms_per_image": round(elapsed_ms / len(y_test), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-npz", type=Path, required=True, help="Path to official TEST .npz containing x and y")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Directory holding m1_*_unified_best.pt checkpoints")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(args.test_npz)
    x_key = "x" if "x" in npz.files else ("X" if "X" in npz.files else "x_test")
    y_key = "y" if "y" in npz.files else ("Y" if "Y" in npz.files else "y_test")
    X_raw = npz[x_key]
    if X_raw.ndim == 4 and X_raw.shape[-1] == 3:
        X_test = torch.from_numpy(X_raw).permute(0, 3, 1, 2).contiguous().float()
    else:
        X_test = torch.from_numpy(X_raw).contiguous().float()
    if X_test.max() > 1.5:
        X_test = X_test.div_(255.0)
    y_test = npz[y_key].astype(np.int64)

    run_ids = [
        "m1_linear_probe_unified",
        "m1_mlp_probe_unified",
        "m1_finetuned_enc_unified",
        "m1_supervised_base_unified",
    ]
    records = []
    for run_id in run_ids:
        json_path = REPO_DIR / "results/runs" / f"{run_id}.json"
        rec = json.loads(json_path.read_text())
        model = build_model(rec["model_family"])
        ckpt_path = args.ckpt_dir / f"{run_id}_best.pt"
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        rec["test_evaluation"] = evaluate_once(model, X_test, y_test, device, bs=args.batch_size)
        json_path.write_text(json.dumps(rec, indent=2))
        records.append(rec)
        te = rec["test_evaluation"]
        print(f"[{run_id}] TEST Acc={te['test_top1_accuracy']:.4f} | Macro-F1={te['test_macro_f1']:.4f} | Time={te['test_inference_time_ms']} ms")

    csv_path = REPO_DIR / "results/table_1_3.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "run_id", "model_family", "starts_from_vae", "init_l2_diff", "post_l2_diff",
            "trainable_params", "total_params", "best_step", "val_top1_acc", "val_macro_f1",
            "test_top1_acc", "test_macro_f1", "train_time_sec",
            "inf_e2e_ms_500imgs_bs128", "inf_e2e_ms_bs1", "inf_head_only_ms_500imgs"
        ])
        for r in records:
            te = r["test_evaluation"]
            w.writerow([
                r["run_id"], r["model_family"], r["vae_init_verification"]["starts_from_vae_weights"],
                r["vae_init_verification"]["init_weight_diff_l2"], r["vae_init_verification"]["post_train_weight_diff_l2"],
                r["parameters"]["trainable_params"], r["parameters"]["total_params"],
                r["training"]["best_step"], r["val_metrics"]["val_top1_accuracy"], r["val_metrics"]["val_macro_f1"],
                te["test_top1_accuracy"], te["test_macro_f1"], r["training"]["training_time_sec"],
                r["inference_time"]["end_to_end_ms_per_500_imgs_bs128"],
                r["inference_time"]["end_to_end_latency_ms_bs1"],
                r["inference_time"].get("head_only_ms_per_500_imgs", "N/A"),
            ])


if __name__ == "__main__":
    main()
