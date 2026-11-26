"""Training and evaluation loops for T-T (80:20), 10-fold CV, and LOSO CV."""
from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (
    BATCH_SIZE,
    BETAS,
    DEFAULT_EPOCHS,
    LR,
    METADATA_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PAPER_ECG_BENCHMARKS,
    ROOT_DIR,
    RP_IMAGE_SIZE,
    SEED,
    ensure_output_dirs,
)
from .models import build_model
from .preprocessing import is_horizon_prepared, prepare_horizon_dataset


class RPImageDataset(Dataset):
    """Dataset of 224x224 ECG recurrence plot PNGs."""

    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        im = Image.open(ROOT_DIR / row["image"]).convert("RGB")
        if self.transform is not None:
            im = self.transform(im)
        return im, torch.tensor(int(row["label"]), dtype=torch.long)


def compute_metrics(
    y_true: List[int] | np.ndarray,
    y_pred: List[int] | np.ndarray,
    y_prob: List[float] | np.ndarray,
) -> Dict[str, float]:
    """Compute Accuracy, Sensitivity, Specificity, Precision, Paper AUC (Eq. 10), and ROC-AUC."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    paper_auc = 0.5 * (sens + spec)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else float("nan")
    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "paper_auc": paper_auc,
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _build_splits(
    df: pd.DataFrame,
    protocol: str,
    folds: int,
    seed: int,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    indices = np.arange(len(df))
    if protocol == "tt":
        tr_idx, te_idx = train_test_split(
            indices, test_size=0.2, stratify=df["label"].values, random_state=seed
        )
        return [("tt", tr_idx, te_idx)]
    if protocol == "10fold":
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return [(f"fold{i}", tr, te) for i, (tr, te) in enumerate(splitter.split(df, df["label"]), 1)]
    if protocol == "loso":
        groups = df["subject"].values
        if len(np.unique(groups)) < 2:
            raise RuntimeError("LOSO CV requires at least 2 subject groups.")
        splitter = LeaveOneGroupOut()
        splits = []
        for i, (tr, te) in enumerate(splitter.split(df, df["label"], groups), 1):
            held_out = str(df.iloc[te[0]]["subject"])
            splits.append((f"fold{i}_{held_out}", tr, te))
        return splits
    raise ValueError(f"Unsupported protocol '{protocol}'. Choose 'tt', '10fold', or 'loso'.")


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, List[int], List[int], List[float]]:
    model.eval()
    loss_sum = 0.0
    total = 0
    ys: List[int] = []
    preds: List[int] = []
    probs: List[float] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss_sum += loss.item() * len(yb)
            total += len(yb)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
            preds.extend((p >= 0.5).astype(int).tolist())
            ys.extend(yb.cpu().numpy().tolist())
    return loss_sum / max(total, 1), ys, preds, probs


def run_experiment(
    horizon: int,
    model_name: str,
    protocol: str,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    folds: int = 10,
    seed: int = SEED,
) -> Dict[str, object]:
    """Train and evaluate a CNN on ECG RPs for one (horizon, model, protocol) configuration."""
    ensure_output_dirs()
    if not is_horizon_prepared(horizon):
        print(f"[Train] Dataset for horizon={horizon}s not ready; preparing automatically...", flush=True)
        prepare_horizon_dataset(horizon)
    meta_path = METADATA_DIR / f"metadata_h{horizon}.csv"

    df = pd.read_csv(meta_path)
    splits = _build_splits(df, protocol=protocol, folds=folds, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 2 if os.name != "nt" else 0
    pin_memory = device.type == "cuda"

    tfm = transforms.Compose([
        transforms.Resize((RP_IMAGE_SIZE, RP_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(
        f"\n[Train] model={model_name} | horizon={horizon}s | protocol={protocol} | "
        f"epochs={epochs} | device={device} | workers={num_workers} | total_samples={len(df)}",
        flush=True,
    )

    fold_rows: List[Dict[str, object]] = []
    t_start = time.time()

    for split_idx, (split_tag, tr_idx, te_idx) in enumerate(splits, 1):
        torch.manual_seed(seed + split_idx)
        np.random.seed(seed + split_idx)

        full_train_df = df.iloc[tr_idx].copy()
        test_df = df.iloc[te_idx].copy()
        if full_train_df["label"].nunique() < 2 or test_df["label"].nunique() < 2:
            print(f"  [{split_tag}] skipped (single class in split)", flush=True)
            continue

        # Hold out 10% stratified validation split from train_df for best-checkpoint selection.
        sub_tr_idx, sub_val_idx = train_test_split(
            np.arange(len(full_train_df)),
            test_size=0.1,
            stratify=full_train_df["label"].values,
            random_state=seed + split_idx,
        )
        train_df = full_train_df.iloc[sub_tr_idx].copy()
        val_df = full_train_df.iloc[sub_val_idx].copy()

        train_loader = DataLoader(
            RPImageDataset(train_df, tfm),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            RPImageDataset(val_df, tfm),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            RPImageDataset(test_df, tfm),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        model = build_model(model_name).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=BETAS, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        criterion = nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 1

        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(yb)
            scheduler.step()

            val_loss, val_y, val_pred, _ = _evaluate_loader(model, val_loader, criterion, device)
            val_acc = float(accuracy_score(val_y, val_pred))
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(
                    f"  [{split_tag}] Epoch {epoch:2d}/{epochs} | "
                    f"train_loss={loss_sum / len(train_df):.4f} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}",
                    flush=True,
                )

        model.load_state_dict(best_state)
        _, ys, preds, probs = _evaluate_loader(model, test_loader, criterion, device)

        metrics = compute_metrics(ys, preds, probs)
        metrics["split"] = split_tag
        metrics["best_epoch"] = best_epoch
        metrics["best_val_acc"] = best_val_acc
        metrics["n_train"] = len(train_df)
        metrics["n_val"] = len(val_df)
        metrics["n_test"] = len(test_df)
        fold_rows.append(metrics)

        print(
            f"  [{split_tag}] (best_ep={best_epoch}) acc={metrics['accuracy']:.4f} "
            f"sens={metrics['sensitivity']:.4f} spec={metrics['specificity']:.4f} "
            f"prec={metrics['precision']:.4f} paper_AUC={metrics['paper_auc']:.4f} "
            f"roc_AUC={metrics['roc_auc']:.4f}",
            flush=True,
        )

        weight_path = MODELS_DIR / f"{model_name}_h{horizon}_{split_tag}.pth"
        torch.save(best_state, weight_path)

    if not fold_rows:
        raise RuntimeError(f"No valid splits evaluated for {model_name} h{horizon} {protocol}.")

    elapsed = time.time() - t_start
    folds_df = pd.DataFrame(fold_rows)
    folds_csv = METRICS_DIR / f"folds_{model_name}_h{horizon}_{protocol}.csv"
    folds_df.to_csv(folds_csv, index=False)

    metric_cols = ["accuracy", "sensitivity", "specificity", "precision", "paper_auc", "roc_auc"]
    summary_means = {col: float(folds_df[col].mean()) for col in metric_cols}
    summary_stds = {
        col: float(folds_df[col].std(ddof=1)) if len(folds_df) > 1 else 0.0
        for col in metric_cols
    }
    total_cm = {
        "tn": int(folds_df["tn"].sum()),
        "fp": int(folds_df["fp"].sum()),
        "fn": int(folds_df["fn"].sum()),
        "tp": int(folds_df["tp"].sum()),
    }

    paper_ref = PAPER_ECG_BENCHMARKS.get(model_name, {}).get(protocol, {}).get(horizon, {})

    summary = {
        "model": model_name,
        "horizon_sec": horizon,
        "protocol": protocol,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "n_splits": len(folds_df),
        "total_samples": len(df),
        "elapsed_sec": round(elapsed, 2),
        "mean": summary_means,
        "std": summary_stds,
        "confusion_matrix": total_cm,
        "paper_benchmark": paper_ref,
    }
    summary_json = METRICS_DIR / f"summary_{model_name}_h{horizon}_{protocol}.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[Summary] {model_name} | h={horizon}s | {protocol} ({elapsed:.1f}s)", flush=True)
    for col in metric_cols:
        ref_str = f" | Paper={paper_ref[col]:.4f}" if col in paper_ref else ""
        print(f"  {col:12s}: {summary_means[col]:.4f} ± {summary_stds[col]:.4f}{ref_str}", flush=True)
    print(f"  Saved weights -> {MODELS_DIR.relative_to(ROOT_DIR)}", flush=True)
    print(f"  Saved metrics -> {summary_json.relative_to(ROOT_DIR)}", flush=True)
    return summary
