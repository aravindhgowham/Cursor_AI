import os
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import yaml
from sklearn import metrics
from scipy.io import wavfile
import torch


@dataclass
class TrainState:
    epoch_index: int
    global_step: int
    best_metric_value: float
    best_checkpoint_path: Optional[str]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def timestamp_dir(base_dir: str, experiment_name: str) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(base_dir, f"{experiment_name}-{ts}")
    ensure_dir(out_dir)
    return out_dir


def save_json(path: str, obj: Dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_waveform(file_path: str) -> np.ndarray:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".npy":
        arr = np.load(file_path)
        arr = np.asarray(arr).squeeze()
        return arr.astype(np.float32)
    if ext == ".wav":
        sr, data = wavfile.read(file_path)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)
        if data.ndim == 2:
            data = data.mean(axis=1)
        return data.astype(np.float32)
    if ext == ".csv":
        # Expect a single mono column; auto-detect first numeric column
        import pandas as pd
        df = pd.read_csv(file_path)
        for col in df.columns:
            try:
                arr = df[col].astype(np.float32).values
                return np.asarray(arr, dtype=np.float32)
            except Exception:
                continue
        raise ValueError(f"No numeric column found in CSV: {file_path}")
    raise ValueError(f"Unsupported file extension: {ext}")


def pad_or_truncate(wave: np.ndarray, target_length: int) -> np.ndarray:
    if wave.shape[0] == target_length:
        return wave
    if wave.shape[0] > target_length:
        return wave[:target_length]
    pad_len = target_length - wave.shape[0]
    return np.pad(wave, (0, pad_len), mode="constant")


def normalize_waveform(wave: np.ndarray, standardize: bool, normalize: bool) -> np.ndarray:
    w = wave.astype(np.float32)
    if normalize:
        max_abs = np.max(np.abs(w)) if np.max(np.abs(w)) > 0 else 1.0
        w = w / max_abs
    if standardize:
        mean = np.mean(w)
        std = np.std(w)
        std = std if std > 1e-8 else 1.0
        w = (w - mean) / std
    return w


def compute_metrics(y_true: List[int], y_prob_fail: List[float]) -> Dict[str, float]:
    y_true_np = np.asarray(y_true)
    y_prob_np = np.asarray(y_prob_fail)
    y_pred = (y_prob_np >= 0.5).astype(int)
    acc = metrics.accuracy_score(y_true_np, y_pred)
    try:
        auroc = metrics.roc_auc_score(y_true_np, y_prob_np)
    except Exception:
        auroc = float("nan")
    return {"accuracy": float(acc), "auroc": float(auroc)}


def class_weights_from_counts(counts: List[int]) -> torch.Tensor:
    # Inverse frequency weights
    total = float(sum(counts))
    weights = [total / (c if c > 0 else 1.0) for c in counts]
    weights_t = torch.tensor(weights, dtype=torch.float32)
    weights_t = weights_t / weights_t.sum() * len(weights)
    return weights_t