"""Seeding for reproducible runs.

The 45k/5k data split is fixed by the committed split file and does NOT depend
on this seed. This seed controls model init, data order, augmentation and
Mixup/CutMix sampling.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive random/numpy seeds from the torch seed
    PyTorch already assigns each worker (itself derived from the loader generator)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Generator for DataLoader shuffling / worker seeds."""
    return torch.Generator().manual_seed(seed)
