from typing import Callable, Dict, List, Optional, Tuple
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import load_waveform, pad_or_truncate, normalize_waveform


class WaveformAugmentor:
    def __init__(
        self,
        noise_prob: float = 0.5,
        noise_snr_db_range: Tuple[float, float] = (10.0, 30.0),
        gain_prob: float = 0.5,
        gain_db_range: Tuple[float, float] = (-6.0, 6.0),
        time_shift_prob: float = 0.5,
        max_shift_ratio: float = 0.1,
        dropout_prob: float = 0.3,
        dropout_max_fraction: float = 0.1,
    ) -> None:
        self.noise_prob = noise_prob
        self.noise_snr_db_range = noise_snr_db_range
        self.gain_prob = gain_prob
        self.gain_db_range = gain_db_range
        self.time_shift_prob = time_shift_prob
        self.max_shift_ratio = max_shift_ratio
        self.dropout_prob = dropout_prob
        self.dropout_max_fraction = dropout_max_fraction

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        w = wave.copy()
        if random.random() < self.noise_prob:
            w = self._add_noise(w)
        if random.random() < self.gain_prob:
            w = self._random_gain(w)
        if random.random() < self.time_shift_prob:
            w = self._time_shift(w)
        if random.random() < self.dropout_prob:
            w = self._random_dropout(w)
        return w

    def _add_noise(self, w: np.ndarray) -> np.ndarray:
        snr_db = random.uniform(*self.noise_snr_db_range)
        signal_power = np.mean(w**2) + 1e-8
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise = np.random.normal(0.0, np.sqrt(noise_power), size=w.shape).astype(np.float32)
        return w + noise

    def _random_gain(self, w: np.ndarray) -> np.ndarray:
        gain_db = random.uniform(*self.gain_db_range)
        gain = 10 ** (gain_db / 20.0)
        return (w * gain).astype(np.float32)

    def _time_shift(self, w: np.ndarray) -> np.ndarray:
        max_shift = int(len(w) * self.max_shift_ratio)
        if max_shift <= 0:
            return w
        shift = random.randint(-max_shift, max_shift)
        if shift == 0:
            return w
        if shift > 0:
            return np.pad(w, (shift, 0), mode="constant")[: len(w)]
        else:
            return np.pad(w, (0, -shift), mode="constant")[-shift:]

    def _random_dropout(self, w: np.ndarray) -> np.ndarray:
        max_drop = int(len(w) * self.dropout_max_fraction)
        if max_drop <= 0:
            return w
        drop_len = random.randint(1, max_drop)
        start = random.randint(0, len(w) - drop_len)
        w2 = w.copy()
        w2[start : start + drop_len] = 0.0
        return w2


class WaveformDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        label_to_index: Dict[str, int],
        target_length: int,
        normalize: bool = True,
        standardize: bool = True,
        augment: bool = True,
        augmentor: Optional[WaveformAugmentor] = None,
    ) -> None:
        super().__init__()
        self.df = pd.read_csv(csv_path)
        assert {"filepath", "label"}.issubset(
            set(self.df.columns)
        ), "CSV must contain 'filepath' and 'label' columns"
        self.label_to_index = label_to_index
        self.target_length = int(target_length)
        self.normalize = bool(normalize)
        self.standardize = bool(standardize)
        self.augment = bool(augment)
        self.augmentor = augmentor if augmentor is not None else WaveformAugmentor()

        # Materialize filepaths to absolute
        self.df["filepath"] = self.df["filepath"].apply(lambda p: os.path.abspath(p))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        file_path = row["filepath"]
        label_name = str(row["label"])  # e.g., 'pass' or 'fail'
        if label_name not in self.label_to_index:
            raise KeyError(f"Label {label_name} not found in label mapping {self.label_to_index}")
        label_index = int(self.label_to_index[label_name])

        wave = load_waveform(file_path)
        wave = pad_or_truncate(wave, self.target_length)
        wave = normalize_waveform(wave, standardize=self.standardize, normalize=self.normalize)
        if self.augment:
            wave = self.augmentor(wave)
        # Shape to (1, L)
        wave_t = torch.from_numpy(wave).float().unsqueeze(0)
        label_t = torch.tensor(label_index, dtype=torch.long)
        return wave_t, label_t, file_path


def collate_batch(batch: List):
    waves, labels, paths = zip(*batch)
    x = torch.stack(waves, dim=0)  # (B, 1, L)
    y = torch.stack(labels, dim=0)  # (B,)
    return x, y, list(paths)