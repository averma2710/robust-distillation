"""Glue between Arya's datasets/ package and the training code.

All loaders here yield [0, 1] images (normalize=False); models normalize
internally. The 45k/5k split comes from the committed split file.
"""

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from utils.seed import make_generator, seed_worker

FAKE_DATA_SEED = 1234  # fake data is fixed, independent of --seed


def fake_dataset(n: int, num_classes: int = 100, offset: int = 0) -> TensorDataset:
    """Random [0, 1] images + labels, for smoke tests without downloading CIFAR."""
    g = torch.Generator().manual_seed(FAKE_DATA_SEED + offset)
    x = torch.rand(n, 3, 32, 32, generator=g)
    y = torch.randint(0, num_classes, (n,), generator=g)
    return TensorDataset(x, y)


def subset_indices(n: int, frac: float, subset_seed: int) -> torch.Tensor:
    """Fixed random subset of the training set for data-fraction trend-line runs.
    Depends only on subset_seed, so every training seed sees the same subset."""
    k = max(1, int(round(n * frac)))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(subset_seed))
    return perm[:k].sort().values


def train_val_datasets(
    data_dir: str,
    fake: bool = False,
    strong_aug: bool = True,
    augment: bool = True,
    data_frac: float = 1.0,
    subset_seed: int = 0,
) -> Tuple[Dataset, Dataset]:
    """augment=False gives the un-augmented train images (for precomputing teacher features)."""
    if fake:
        train_ds, val_ds = fake_dataset(256), fake_dataset(128, offset=1)
    else:
        from datasets.cifar import DualViewCIFAR100, get_cifar100_datasets

        train_ds, val_ds, _ = get_cifar100_datasets(
            data_dir=data_dir, normalize=False, strong_aug=strong_aug
        )
        if not augment:
            train_ds = DualViewCIFAR100(
                train_ds.base_dataset, train_ds.indices, is_train=False, normalize=False
            )
    if data_frac < 1.0:
        train_ds = Subset(train_ds, subset_indices(len(train_ds), data_frac, subset_seed).tolist())
    return train_ds, val_ds


def test_dataset(data_dir: str, fake: bool = False) -> Dataset:
    if fake:
        return fake_dataset(128, offset=2)
    from datasets.cifar import get_cifar100_datasets

    return get_cifar100_datasets(data_dir=data_dir, normalize=False)[2]


def make_loader(
    ds: Dataset,
    batch_size: int,
    train: bool,
    num_workers: int,
    seed: int = 0,
) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train and len(ds) > batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        # Not persistent: workers are re-created each epoch with seeds drawn from
        # the (re-seeded per epoch) generator, so a resumed run sees the same data.
        persistent_workers=False,
        generator=make_generator(seed) if train else None,
        worker_init_fn=seed_worker,
    )
