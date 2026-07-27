"""Deterministic seeding across python/numpy/torch for reproducible runs."""
from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """Fix all relevant RNGs so benchmark runs are repeatable."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
