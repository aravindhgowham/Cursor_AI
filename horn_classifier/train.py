import os
import argparse
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .data import build_dataloaders
from .model import HornCNN1D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Horn Sound Classifier")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--duration_sec", type=float, default=4.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="artifacts")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_accuracy(y_true: List[float], y_prob: List[float], threshold: float = 0.5) -> float:
    y_true_arr = np.asarray(y_true, dtype=np.float32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float32)
    y_pred = (y_prob_arr >= threshold).astype(np.float32)
    return float((y_pred == y_true_arr).mean())


def compute_auc(y_true: List[float], y_score: List[float]) -> float:
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    n = y_true_arr.shape[0]
    n_pos = int(y_true_arr.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score_arr, kind="mergesort")
    y_sorted = y_true_arr[order]
    scores_sorted = y_score_arr[order]

    ranks = np.arange(1, n + 1, dtype=np.float64)
    # Tie-average ranks
    unique_scores, first_idx, counts = np.unique(scores_sorted, return_index=True, return_counts=True)
    avg_ranks = ranks.copy()
    for start, count in zip(first_idx, counts):
        if count > 1:
            end = start + count
            avg = ranks[start:end].mean()
            avg_ranks[start:end] = avg

    sum_ranks_pos = float(avg_ranks[y_sorted == 1].sum())
    auc = (sum_ranks_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    return float(auc)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    all_preds: List[float] = []
    all_targets: List[float] = []

    for batch in tqdm(loader, desc="Train", leave=False):
        inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
        all_preds.extend(probs.tolist())
        all_targets.extend(targets.detach().cpu().numpy().ravel().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = compute_accuracy(all_targets, all_preds, threshold=0.5)
    epoch_auc = compute_auc(all_targets, all_preds)

    return {"loss": epoch_loss, "acc": epoch_acc, "auc": epoch_auc}


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds: List[float] = []
    all_targets: List[float] = []

    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Val", leave=False):
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            running_loss += loss.item() * inputs.size(0)
            probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
            all_preds.extend(probs.tolist())
            all_targets.extend(targets.detach().cpu().numpy().ravel().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = compute_accuracy(all_targets, all_preds, threshold=0.5)
    epoch_auc = compute_auc(all_targets, all_preds)

    return {"loss": epoch_loss, "acc": epoch_acc, "auc": epoch_auc}


class EarlyStopper:
    def __init__(self, patience: int = 8, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0

    def should_stop(self, metric_value: float) -> bool:
        if self.best is None or (metric_value < self.best - self.min_delta):
            self.best = metric_value
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter > self.patience


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    train_loader, val_loader = build_dataloaders(
        data_dir=args.data_dir,
        sample_rate=args.sample_rate,
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        augment=(not args.no_augment),
    )

    model = HornCNN1D(dropout_p=args.dropout)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_val = float("inf")
    best_path = os.path.join(args.save_dir, "best_model.pt")
    early_stopper = EarlyStopper(patience=8, min_delta=1e-4)

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_logs = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_logs = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Train: loss={train_logs['loss']:.4f}, acc={train_logs['acc']:.4f}, auc={train_logs['auc']:.4f} | "
            f"Val: loss={val_logs['loss']:.4f}, acc={val_logs['acc']:.4f}, auc={val_logs['auc']:.4f}"
        )

        # Save best by validation loss
        if val_logs["loss"] < best_val:
            best_val = val_logs["loss"]
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": best_val,
                "config": vars(args),
            }, best_path)
            print(f"Saved best model to: {best_path}")

        if early_stopper.should_stop(val_logs["loss"]):
            print("Early stopping triggered.")
            break

    print("Training complete.")


if __name__ == "__main__":
    main()