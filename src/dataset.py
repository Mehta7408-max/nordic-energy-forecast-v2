"""
dataset.py — PyTorch Dataset for temporal graph sequences.

Converts raw graph snapshots into sequences that the GNN+Transformer
model can consume.

Each sample = a sequence of graph snapshots (e.g. 168 hours = 1 week)
Label = the next hour's prices for all zones.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Optional

from configs.settings import TEMPORAL_CONFIG


class NordicGraphSequenceDataset(Dataset):
    """
    Dataset that provides temporal sequences of graph snapshots.

    Each item returns:
    - node_features_seq:  (seq_len, num_zones, num_features)  — node features over time
    - edge_index:         (2, num_edges)                      — graph structure (constant)
    - edge_features_seq:  (seq_len, num_edges, edge_dim)      — edge features over time
    - static_features:    (num_zones, static_dim)              — static zone attributes
    - targets:            (num_zones,)                         — next-hour prices
    """

    def __init__(
        self,
        snapshots: List[dict],
        static_features: np.ndarray,
        seq_length: int = TEMPORAL_CONFIG["seq_length"],
        normalize: bool = True,
    ):
        """
        Args:
            snapshots: list of graph snapshot dicts from feature_engineering
            static_features: static node features from knowledge graph
            seq_length: how many hours of history per sample
            normalize: whether to z-score normalize features
        """
        self.seq_length = seq_length
        self.static_features = torch.tensor(static_features, dtype=torch.float32)

        # Extract arrays from snapshots
        self.all_node_features = np.array([s["node_features"] for s in snapshots])
        self.all_edge_features = np.array([s["edge_features"] for s in snapshots])
        self.all_targets = np.array([s["targets"] for s in snapshots])
        self.edge_index = torch.tensor(snapshots[0]["edge_index"], dtype=torch.long)
        self.hours = [s["hour_utc"] for s in snapshots]

        # Normalize features
        self.node_mean = None
        self.node_std = None
        self.target_mean = None
        self.target_std = None

        if normalize and len(snapshots) > seq_length:
            self._compute_normalization()

        # Valid indices: need seq_length history + 1 for target
        self.valid_indices = list(range(seq_length, len(snapshots) - 1))

    def _compute_normalization(self):
        """Compute z-score normalization parameters from training data."""
        # Reshape to (total_samples, features) for stats
        flat = self.all_node_features.reshape(-1, self.all_node_features.shape[-1])
        self.node_mean = flat.mean(axis=0).astype(np.float32)
        self.node_std = flat.std(axis=0).astype(np.float32)
        self.node_std[self.node_std < 1e-8] = 1.0  # avoid division by zero

        flat_targets = self.all_targets.flatten()
        flat_targets = flat_targets[~np.isnan(flat_targets)]
        self.target_mean = float(flat_targets.mean())
        self.target_std = float(flat_targets.std())
        if self.target_std < 1e-8:
            self.target_std = 1.0

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        if self.node_mean is not None:
            return (features - self.node_mean) / self.node_std
        return features

    def _normalize_targets(self, targets: np.ndarray) -> np.ndarray:
        if self.target_mean is not None:
            return (targets - self.target_mean) / self.target_std
        return targets

    def denormalize_targets(self, targets: np.ndarray) -> np.ndarray:
        """Convert normalized targets back to original scale."""
        if self.target_mean is not None:
            return targets * self.target_std + self.target_mean
        return targets

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int):
        t = self.valid_indices[idx]

        # Sequence of node features: (seq_len, num_zones, num_features)
        node_seq = self.all_node_features[t - self.seq_length : t]
        node_seq = np.stack([self._normalize_features(f) for f in node_seq])

        # Sequence of edge features: (seq_len, num_edges, edge_dim)
        edge_seq = self.all_edge_features[t - self.seq_length : t]

        # Target: next hour's prices for all zones
        target = self.all_targets[t]
        target = self._normalize_targets(target)

        return {
            "node_features_seq": torch.tensor(node_seq, dtype=torch.float32),
            "edge_index": self.edge_index,
            "edge_features_seq": torch.tensor(edge_seq, dtype=torch.float32),
            "static_features": self.static_features,
            "targets": torch.tensor(target, dtype=torch.float32),
        }


def create_datasets(
    snapshots: List[dict],
    static_features: np.ndarray,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seq_length: int = TEMPORAL_CONFIG["seq_length"],
) -> tuple:
    """
    Split snapshots chronologically into train/val/test datasets.

    IMPORTANT: No shuffle! Time series must be split chronologically.
    """
    n = len(snapshots)
    test_start = int(n * (1 - test_ratio))
    val_start = int(n * (1 - test_ratio - val_ratio))

    train_snaps = snapshots[:val_start]
    val_snaps = snapshots[:test_start]   # val uses train+val data for normalization
    test_snaps = snapshots                # test uses all data for normalization

    print(f"\n📊 Dataset split:")
    print(f"  Train snapshots: {len(train_snaps)} ({val_start} hours)")
    print(f"  Val boundary:    hour {val_start}")
    print(f"  Test boundary:   hour {test_start}")
    print(f"  Total snapshots: {n}")
    print(f"  Sequence length: {seq_length}")

    train_ds = NordicGraphSequenceDataset(train_snaps, static_features, seq_length)
    val_ds = NordicGraphSequenceDataset(val_snaps, static_features, seq_length)
    test_ds = NordicGraphSequenceDataset(test_snaps, static_features, seq_length)

    # Override val/test indices to only use their time ranges
    val_ds.valid_indices = [i for i in val_ds.valid_indices if val_start <= i < test_start]
    test_ds.valid_indices = [i for i in test_ds.valid_indices if i >= test_start]

    # Copy normalization from training set
    val_ds.node_mean = train_ds.node_mean
    val_ds.node_std = train_ds.node_std
    val_ds.target_mean = train_ds.target_mean
    val_ds.target_std = train_ds.target_std
    test_ds.node_mean = train_ds.node_mean
    test_ds.node_std = train_ds.node_std
    test_ds.target_mean = train_ds.target_mean
    test_ds.target_std = train_ds.target_std

    print(f"  Train samples: {len(train_ds)}")
    print(f"  Val samples:   {len(val_ds)}")
    print(f"  Test samples:  {len(test_ds)}")

    return train_ds, val_ds, test_ds
