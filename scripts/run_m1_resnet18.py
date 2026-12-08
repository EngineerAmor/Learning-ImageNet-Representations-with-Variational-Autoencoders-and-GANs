"""Member E (Milestone 1): Fine-tune ImageNet-pretrained ResNet-18 on TRAIN, select on VAL,
optionally evaluate once on TEST, and write a compliant run record to results/runs/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CLASS_NAMES = [
    "terrapin",                # 0: n01667778
    "red-breasted merganser",  # 1: n01855032
    "flat-coated retriever",   # 2: n02099267
    "curly-coated retriever",  # 3: n02099429
    "dhole",                   # 4: n02115913
    "chain saw",               # 5: n03000684
    "crash helmet",            # 6: n03127747
    "harvester",               # 7: n03496892
    "water bottle",            # 8: n04557648
    "butternut squash",        # 9: n07717556
]


class ArraySplitDataset(Dataset):
    def __init__(self, x_uint8: np.ndarray, y_int64: np.ndarray, indices: np.ndarray, transform: transforms.Compose):
        self.x = x_uint8
        self.y = y_int64
        self.indices = indices.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        i = int(self.indices[idx])
        img = Image.fromarray(self.x[i], mode="RGB")
        label = int(self.y[i])
        return self.transform(img), label


class OfficialTestDataset(Dataset):
    """Loads untouched official TEST images from a directory + CSV (filename,label)."""

    def __init__(self, test_dir: Path, test_csv: Path, transform: transforms.Compose):
        self.test_dir = test_dir
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        with test_csv.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                fname = (row.get("filename") or row.get("path") or "").strip()
                lbl_raw = row.get("label")
                if lbl_raw is None or lbl_raw == "":
                    lbl_raw = row.get("train_label")
                if lbl_raw is None or lbl_raw == "":
                    lbl_raw = row.get("original_label")
                if not fname or lbl_raw is None or lbl_raw == "":
                    raise ValueError(f"Invalid TEST CSV row: {row}")
                self.samples.append((test_dir / fname, int(lbl_raw)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def compute_metrics_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> tuple[float, float, np.ndarray]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    top1 = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))
    return top1, macro_f1, cm


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int = 10):
    model.eval()
    preds_all = []
    targets_all = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(yb.numpy())
    y_pred = np.concatenate(preds_all) if preds_all else np.zeros((0,), dtype=np.int64)
    y_true = np.concatenate(targets_all) if targets_all else np.zeros((0,), dtype=np.int64)
    return compute_metrics_np(y_true, y_pred, num_classes=num_classes)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description="Member E: Fine-tune pretrained ResNet-18 on TRAIN, select on VAL.")
    p.add_argument("--data", type=Path, default=Path("results/data/dataset.npz"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--input-size", type=int, default=224, help="Input image spatial size (e.g. 224 or 64)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=473)
    p.add_argument("--test-dir", type=Path, default=None, help="Optional official TEST images directory")
    p.add_argument("--test-csv", type=Path, default=None, help="Optional official TEST ground-truth CSV")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    npz = np.load(args.data)
    x_all = npz["x"]
    y_all = npz["y"]
    train_idx = npz["train_idx"]
    val_idx = npz["val_idx"]

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_ds = ArraySplitDataset(x_all, y_all, train_idx, train_tf)
    val_ds = ArraySplitDataset(x_all, y_all, val_idx, eval_tf)

    pin = dev.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model = model.to(dev)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc, val_f1, _ = evaluate_loader(model, val_loader, dev, num_classes=len(CLASS_NAMES))
        print(f"[Epoch {ep:02d}/{args.epochs:02d}] val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = ep
            best_weights = copy.deepcopy(model.state_dict())

    elapsed_s = time.perf_counter() - t0
    peak_gpu_mb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0

    model.load_state_dict(best_weights)

    test_metrics = None
    if args.test_dir is not None and args.test_csv is not None:
        test_ds = OfficialTestDataset(args.test_dir, args.test_csv, eval_tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)
        test_acc, test_f1, test_cm = evaluate_loader(model, test_loader, dev, num_classes=len(CLASS_NAMES))
        test_metrics = {
            "test_top1_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "test_num_samples": int(len(test_ds)),
            "test_confusion_matrix": test_cm.tolist(),
        }

    runs_dir = args.results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": "m1_resnet18_pretrained",
        "milestone": "M1",
        "model_family": "pretrained_reference_resnet18",
        "pretrained_weights": "ResNet18_Weights.DEFAULT (ImageNet)",
        "member": "Fady (Member E)",
        "commit": get_git_commit(),
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "config": {
            "input_size": args.input_size,
            "input_shape": [3, args.input_size, args.input_size],
            "num_classes": len(CLASS_NAMES),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "augmentation": {"resize": args.input_size, "random_horizontal_flip_prob": 0.5},
        },
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "training_time_sec": round(elapsed_s, 3),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "val_top1_accuracy": round(best_val_acc, 4),
        "val_macro_f1": round(best_val_f1, 4),
        "test_evaluation": test_metrics,
    }

    out_json = runs_dir / "m1_resnet18_pretrained.json"
    out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
