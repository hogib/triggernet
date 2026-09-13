"""Seeding, in one place.

Not a runnable script -- imported only. Vendored from `ratemap`'s siblings.

Results are reported per seed and pooled, so which RNGs are seeded is part of
what a reported number means.
"""
import random

import numpy as np
import torch


def seed_everything(seed: int):
    """Seeds Python's random, NumPy, and PyTorch RNGs.

    Args:
        seed: Seed value applied to all three RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
