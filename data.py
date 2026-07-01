"""CIFAR-10 (known) + CIFAR-100 / SVHN (unknown) loaders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

UnknownName = Literal["cifar100", "svhn"]


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader        # CIFAR-10 test (closed-set eval)
    unknown: DataLoader    # CIFAR-100 test or SVHN test (open-set negatives)


def _train_tf() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def _eval_tf() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def _unknown_ds(name: UnknownName, root: str) -> Dataset:
    tf = _eval_tf()
    if name == "cifar100":
        return datasets.CIFAR100(root, train=False, download=True, transform=tf)
    if name == "svhn":
        return datasets.SVHN(root, split="test", download=True, transform=tf)
    raise ValueError(f"unknown dataset: {name}")


def build_loaders(
    root: str = "./data",
    unknown: UnknownName = "cifar100",
    batch_size: int = 128,
    num_workers: int = 2,
    unknown_cap: int | None = 10_000,
    train_cap: int | None = None,
    val_cap: int | None = None,
) -> Loaders:
    train_ds: Dataset = datasets.CIFAR10(root, train=True, download=True, transform=_train_tf())
    val_ds: Dataset = datasets.CIFAR10(root, train=False, download=True, transform=_eval_tf())
    unk_ds: Dataset = _unknown_ds(unknown, root)

    def _cap(ds: Dataset, n: int | None, seed: int) -> Dataset:
        if n is None or len(ds) <= n:
            return ds
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(ds), generator=g)[:n].tolist()
        return Subset(ds, idx)

    train_ds = _cap(train_ds, train_cap, seed=1)
    val_ds = _cap(val_ds, val_cap, seed=2)
    unk_ds = _cap(unk_ds, unknown_cap, seed=0)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return Loaders(
        train=DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        val=DataLoader(val_ds, shuffle=False, **common),
        unknown=DataLoader(unk_ds, shuffle=False, **common),
    )


def train_eval_loader(root: str = "./data", batch_size: int = 256, num_workers: int = 2,
                      train_cap: int | None = None) -> DataLoader:
    """CIFAR-10 train set with the *eval* transform — used to compute centroids."""
    ds: Dataset = datasets.CIFAR10(root, train=True, download=True, transform=_eval_tf())
    if train_cap is not None and len(ds) > train_cap:
        g = torch.Generator().manual_seed(1)  # same seed as build_loaders for consistency
        idx = torch.randperm(len(ds), generator=g)[:train_cap].tolist()
        ds = Subset(ds, idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
