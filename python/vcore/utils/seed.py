from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch

__all__ = ["SeedState", "seed_everything"]


@dataclass(slots=True, frozen=True)
class SeedState:
    seed: int
    deterministic_algorithms: bool = True


def seed_everything(seed: int, *, deterministic_algorithms: bool = True) -> SeedState:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return SeedState(seed=seed, deterministic_algorithms=deterministic_algorithms)
