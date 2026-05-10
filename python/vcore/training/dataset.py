from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["SequenceDataset", "WindowBatch"]


@dataclass(slots=True, frozen=True)
class WindowBatch:
    features: np.ndarray
    targets: np.ndarray


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, sequence, features]")
        if targets.ndim != 1:
            raise ValueError("targets must be one-dimensional")
        if features.shape[0] != targets.shape[0]:
            raise ValueError("features and targets must have matching batch dimensions")
        self._features = np.ascontiguousarray(features, dtype=np.float32)
        self._targets = np.ascontiguousarray(targets, dtype=np.float32)

    def __len__(self) -> int:
        return int(self._targets.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature = torch.from_numpy(self._features[index])
        target = torch.tensor(self._targets[index], dtype=torch.float32)
        return feature, target
