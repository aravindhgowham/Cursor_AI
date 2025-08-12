import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import (
    TrainState,
    class_weights_from_counts,
    compute_metrics,
    ensure_dir,
    load_config,
    save_json,
    set_seed,
    timestamp_dir,
)
from .dataset import WaveformDataset, collate_batch, WaveformAugmentor
from .model import HornWaveNet


def build_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    label_to_index = {k: int(v) for k, v in cfg["data"]["labels"].items()}
    train_ds = WaveformDataset(
        csv_path=cfg["data"]["train_csv"],
        label_to_index=label_to_index,
        target_length=cfg["data"]["target_length"],
        normalize=cfg["data"].get("normalize", True),
        standardize=cfg["data"].get("standardize", True),
        augment=cfg["data"].get("augment", True),
        augmentor=WaveformAugmentor(),
    )
    val_ds = WaveformDataset(
        csv_path=cfg["data"]["val_csv"],
        label_to_index=label_to_index,
        target_length=cfg["data"]["target_length"],
        normalize=cfg["data"].get("normalize", True),
        standardize=cfg["data"].get("standardize", True),
        augment=False,
        augmentor=None,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_batch,
    )
    return train_loader, val_loader, label_to_index


def build_model(cfg: Dict) -> torch.nn.Module:
    model = HornWaveNet(
        in_channels=cfg["model"].get("in_channels", 1),
        base_channels=cfg["model"].get("base_channels", 32),
        channel_multipliers=cfg["model"].get("channel_multipliers", [1, 2, 4, 8]),
        kernel_size=cfg["model"].get("kernel_size", 7),
        dropout=cfg["model"].get("dropout", 0.2),
        use_squeeze_excitation=cfg["model"].get("use_squeeze_excitation", True),
        use_temporal_attention=cfg["model"].get("use_temporal_attention", True),
        num_classes=cfg["model"].get("num_classes", 2),
    )
    return model


def build_optimizer(model: torch.nn.Module, cfg: Dict) -> torch.optim.Optimizer:
    lr = cfg["training"]["learning_rate"]
    wd = cfg["training"].get("weight_decay", 0.0)
    opt_name = cfg["training"].get("optimizer", "adamw").lower()
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict, steps_per_epoch: int):
    sched_cfg = cfg["training"].get("scheduler", {"name": None})
    name = (sched_cfg.get("name") or "").lower()
    if name == "cosine":
        total_epochs = cfg["training"]["num_epochs"]
        warmup_epochs = int(sched_cfg.get("warmup_epochs", 0))
        def lr_lambda(current_step: int):
            current_epoch = current_step / max(1, steps_per_epoch)
            if current_epoch < warmup_epochs:
                return (current_epoch + 1e-8) / max(1e-8, warmup_epochs)
            progress = (current_epoch - warmup_epochs) / max(1e-8, (total_epochs - warmup_epochs))
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1 + np.cos(np.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return None


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, grad_clip: float) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch in tqdm(loader, desc="train", leave=False):
        x, y, _ = batch
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(scaler is not None)):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    avg_loss = running_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def evaluate(model, loader, criterion, device) -> Tuple[float, Dict[str, float]]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_labels: List[int] = []
    all_prob_fail: List[float] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="val", leave=False):
            x, y, _ = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            running_loss += loss.item() * x.size(0)
            total += y.size(0)
            probs = torch.softmax(logits, dim=1)
            # Assume label 1 corresponds to 'fail'
            all_prob_fail.extend(probs[:, 1].detach().cpu().numpy().tolist())
            all_labels.extend(y.detach().cpu().numpy().tolist())
    avg_loss = running_loss / max(1, total)
    metric_dict = compute_metrics(all_labels, all_prob_fail)
    metric_dict["loss"] = avg_loss
    return avg_loss, metric_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D CNN horn waveform pass/fail classifier")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    train_loader, val_loader, label_to_index = build_dataloaders(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)

    class_weights = cfg["training"].get("class_weights")
    if class_weights is None:
        # optional: infer from training labels if needed
        class_weights_t = None
    else:
        class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = max(1, len(train_loader))
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)

    use_amp = bool(cfg["training"].get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = timestamp_dir(cfg["project"]["output_dir"], cfg["project"]["experiment_name"])
    ensure_dir(out_dir)
    save_json(os.path.join(out_dir, "label_to_index.json"), label_to_index)
    save_json(os.path.join(out_dir, "cfg_snapshot.json"), cfg)

    best_metric_name = cfg["training"].get("best_metric", "auroc")
    best_metric_value = -float("inf")
    early_patience = int(cfg["training"].get("early_stopping_patience", 8))
    epochs_since_improve = 0

    for epoch in range(cfg["training"]["num_epochs"]):
        print(f"Epoch {epoch+1}/{cfg['training']['num_epochs']}")
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            cfg["training"].get("gradient_clip_norm", 0.0),
        )
        if scheduler is not None:
            scheduler.step()

        val_loss, metrics_dict = evaluate(model, val_loader, criterion, device)
        log = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **metrics_dict,
            "lr": optimizer.param_groups[0]["lr"],
        }
        print(log)
        save_json(os.path.join(out_dir, f"epoch_{epoch+1:03d}.json"), log)

        metric_value = metrics_dict.get(best_metric_name, -float("inf"))
        improved = metric_value > best_metric_value
        if improved:
            best_metric_value = metric_value
            epochs_since_improve = 0
            best_path = os.path.join(out_dir, "best.ckpt")
            torch.save({"model_state_dict": model.state_dict()}, best_path)
            print(f"Saved best checkpoint to {best_path}")
        else:
            epochs_since_improve += 1

        if epochs_since_improve >= early_patience:
            print("Early stopping triggered.")
            break

    # Save final
    final_path = os.path.join(out_dir, "last.ckpt")
    torch.save({"model_state_dict": model.state_dict()}, final_path)
    print(f"Saved last checkpoint to {final_path}")


if __name__ == "__main__":
    main()