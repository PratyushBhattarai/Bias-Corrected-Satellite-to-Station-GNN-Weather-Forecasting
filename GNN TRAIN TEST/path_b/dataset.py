# -*- coding: utf-8 -*-
"""Dataset for Person B (GNN & Training) — B4.

Sliding-window dataset for the STGCN:
    Input:  43 days × N nodes × 14 features
    Target:  7 days × N nodes × 2 targets (TARGET_IDX = [3, 4] = T2M_MAX, T2M_MIN)

Windows never cross train/val/test split boundaries.
All arrays are float32, normalized with the bundle's train-only stats.

Usage:
    from path_b.dataset import GNNDataset
    ds = GNNDataset(bundle, split="train")
    x, y = ds[0]  # x: (43, N, 14), y: (7, N, 2)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "T2M", "T2MWET", "TS", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
    "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS50M", "WS50M_MAX", "WS50M_MIN",
]
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]

INPUT_DAYS = 43
HORIZON_DAYS = 7
N_FEATURES = 14
N_TARGETS = 2


class GNNDataset(Dataset):
    """Sliding-window dataset over a validated bundle.

    Parameters
    ----------
    bundle : path_b.bundle.Bundle
        A validated bundle (from load_bundle()).
    split : str
        One of "train", "val", "test". Uses the manifest's split day counts.
    """

    def __init__(self, bundle, split="train"):
        self.bundle = bundle
        self.split = split
        self.n = bundle.n
        self.snapshots = bundle.snapshots  # (days, N, 14) float32
        self.mean = bundle.mean            # (14,)
        self.std = bundle.std              # (14,)

        # Split day counts from manifest
        manifest = bundle.manifest
        splits = manifest.get("splits", {})
        train_days = splits.get("train", {}).get("days", 60)
        val_days = splits.get("val", {}).get("days", 60)
        test_days = splits.get("test", {}).get("days", 60)

        # Split boundaries (contiguous day ranges)
        self.train_start = 0
        self.train_end = train_days
        self.val_start = train_days
        self.val_end = train_days + val_days
        self.test_start = train_days + val_days
        self.test_end = train_days + val_days + test_days

        # Select day range for this split
        if split == "train":
            self.day_start = self.train_start
            self.day_end = self.train_end
        elif split == "val":
            self.day_start = self.val_start
            self.day_end = self.val_end
        elif split == "test":
            self.day_start = self.test_start
            self.day_end = self.test_end
        else:
            raise ValueError(f"Unknown split: {split}")

        # Number of windows: days - input_days - horizon_days + 1
        self.n_days = self.day_end - self.day_start
        self.n_windows = max(0, self.n_days - INPUT_DAYS - HORIZON_DAYS + 1)

        # Precompute target indices for slicing
        self.target_idx = np.asarray(TARGET_IDX, dtype=np.int64)

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.n_windows:
            raise IndexError(f"Window index {idx} out of range [0, {self.n_windows})")

        # Absolute day index in the full snapshots array
        start_day = self.day_start + idx

        # Input: 43 days starting at start_day
        x = self.snapshots[start_day : start_day + INPUT_DAYS].astype(np.float32)

        # Target: 7 days after the input window
        target_start = start_day + INPUT_DAYS
        target_end = target_start + HORIZON_DAYS
        y = self.snapshots[target_start:target_end][:, :, self.target_idx].astype(np.float32)

        # x: (43, N, 14), y: (7, N, 2)
        return x, y

    def window_info(self, idx):
        """Return human-readable info about a window."""
        start_day = self.day_start + idx
        target_start = start_day + INPUT_DAYS
        target_end = target_start + HORIZON_DAYS
        return {
            "split": self.split,
            "input_start_day": int(start_day),
            "input_end_day": int(start_day + INPUT_DAYS - 1),
            "target_start_day": int(target_start),
            "target_end_day": int(target_end - 1),
            "x_shape": (INPUT_DAYS, self.n, N_FEATURES),
            "y_shape": (HORIZON_DAYS, self.n, N_TARGETS),
        }

    def get_split_stats(self):
        """Return split statistics for reporting."""
        return {
            "split": self.split,
            "days": int(self.n_days),
            "windows": int(self.n_windows),
            "input_days": INPUT_DAYS,
            "horizon_days": HORIZON_DAYS,
            "n_nodes": int(self.n),
            "n_features": N_FEATURES,
            "n_targets": N_TARGETS,
            "target_idx": list(self.target_idx),
            "target_names": TARGET_NAMES,
        }


def build_datasets(bundle):
    """Build train/val/test datasets from a bundle.

    Returns
    -------
    dict with keys "train", "val", "test" -> GNNDataset
    """
    return {
        "train": GNNDataset(bundle, split="train"),
        "val": GNNDataset(bundle, split="val"),
        "test": GNNDataset(bundle, split="test"),
    }
