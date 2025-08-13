import os
import glob
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .audio_utils import (
    load_audio_mono,
    augment_gain,
    augment_noise,
    augment_time_shift,
)


@dataclass
class DataConfig:
    data_dir: str
    sample_rate: int = 16000
    duration_sec: float = 4.0
    augment: bool = True
    time_shift_sec: float = 0.05
    noise_snr_db: float = 30.0
    gain_db_range: Tuple[float, float] = (-6.0, 6.0)


class HornAudioDataset(Dataset):
    def __init__(
        self,
        filepaths: List[str],
        labels: List[int],
        config: DataConfig,
        is_training: bool,
    ) -> None:
        assert len(filepaths) == len(labels)
        self.filepaths = filepaths
        self.labels = labels
        self.config = config
        self.is_training = is_training

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        path = self.filepaths[idx]
        label = self.labels[idx]
        waveform = load_audio_mono(
            path,
            target_sample_rate=self.config.sample_rate,
            duration_seconds=self.config.duration_sec,
            normalize=True,
        )

        if self.is_training and self.config.augment:
            if np.random.rand() < 0.5:
                waveform = augment_gain(waveform, *self.config.gain_db_range)
            if np.random.rand() < 0.25:
                waveform = augment_noise(waveform, snr_db=self.config.noise_snr_db)
            if np.random.rand() < 0.5 and self.config.time_shift_sec > 0:
                waveform = augment_time_shift(
                    waveform, self.config.time_shift_sec, self.config.sample_rate
                )

        waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)  # (1, T)
        label_tensor = torch.tensor([float(label)], dtype=torch.float32)  # single logit target
        return waveform_tensor, label_tensor


class FileLister:
    @staticmethod
    def list_files(data_dir: str) -> Tuple[List[str], List[int]]:
        pass_dir = os.path.join(data_dir, "pass")
        fail_dir = os.path.join(data_dir, "fail")
        pass_files = sorted(
            glob.glob(os.path.join(pass_dir, "**", "*.wav"), recursive=True)
        )
        fail_files = sorted(
            glob.glob(os.path.join(fail_dir, "**", "*.wav"), recursive=True)
        )
        filepaths = pass_files + fail_files
        labels = [1] * len(pass_files) + [0] * len(fail_files)
        return filepaths, labels


def stratified_split_indices(labels: List[int], test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed=random_state)
    labels_arr = np.asarray(labels)
    unique_classes = np.unique(labels_arr)
    train_indices: List[int] = []
    val_indices: List[int] = []
    for cls in unique_classes:
        cls_indices = np.where(labels_arr == cls)[0]
        rng.shuffle(cls_indices)
        num_val = max(1, int(round(len(cls_indices) * test_size))) if len(cls_indices) > 0 else 0
        val_indices.extend(cls_indices[:num_val].tolist())
        train_indices.extend(cls_indices[num_val:].tolist())
    # Shuffle combined indices for randomness
    train_indices = np.asarray(train_indices)
    val_indices = np.asarray(val_indices)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def build_dataloaders(
    data_dir: str,
    sample_rate: int = 16000,
    duration_sec: float = 4.0,
    batch_size: int = 32,
    num_workers: int = 4,
    val_ratio: float = 0.2,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    filepaths, labels = FileLister.list_files(data_dir)
    if len(filepaths) == 0:
        raise RuntimeError(f"No WAV files found under: {data_dir}")

    train_idx, val_idx = stratified_split_indices(labels, test_size=val_ratio, random_state=42)

    train_files = [filepaths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_files = [filepaths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    config = DataConfig(
        data_dir=data_dir,
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        augment=augment,
    )

    train_dataset = HornAudioDataset(train_files, train_labels, config, is_training=True)
    val_dataset = HornAudioDataset(val_files, val_labels, config, is_training=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader