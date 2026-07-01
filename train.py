"""Closed-set training on CIFAR-10."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .data import Loaders
from .model import CifarResNet18


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.05
    ckpt_path: str = "artifacts/model.pt"


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def train(loaders: Loaders, cfg: TrainConfig, device: torch.device) -> CifarResNet18:
    model = CifarResNet18(num_classes=10, pretrained=True).to(device)
    opt = SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
              weight_decay=cfg.weight_decay, nesterov=True)
    sched = CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_acc = 0.0
    os.makedirs(os.path.dirname(cfg.ckpt_path), exist_ok=True)

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        bar = tqdm(loaders.train, desc=f"epoch {epoch + 1}/{cfg.epochs}", leave=False)
        for x, y in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            bar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()

        acc = evaluate_accuracy(model, loaders.val, device)
        print(f"[epoch {epoch + 1}] train_loss={running / len(loaders.train.dataset):.4f}  val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"state_dict": model.state_dict(), "val_acc": acc}, cfg.ckpt_path)

    print(f"best closed-set val accuracy: {best_acc:.4f}  (saved to {cfg.ckpt_path})")
    return model


def load_checkpoint(path: str, device: torch.device) -> CifarResNet18:
    model = CifarResNet18(num_classes=10, pretrained=False).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
