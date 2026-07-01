"""Open-set scoring: softmax confidence + feature-distance fusion.

Fused score (higher = more "known"):
    s = alpha * softmax_max  +  beta * cos(feat, nearest_centroid)

Both terms live in [0, 1] after the transformations below, so alpha + beta
sweeps a convex combination without per-term scale issues.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import CifarResNet18


@dataclass
class Embeddings:
    feats: np.ndarray         # (N, D), L2-normalized
    logits: np.ndarray        # (N, K)
    labels: np.ndarray | None  # (N,) or None for unknown set


@torch.no_grad()
def extract(model: CifarResNet18, loader: DataLoader, device: torch.device,
            has_labels: bool = True) -> Embeddings:
    model.eval()
    all_f, all_l, all_y = [], [], []
    for batch in tqdm(loader, desc="extracting", leave=False):
        if has_labels:
            x, y = batch
            all_y.append(y.numpy())
        else:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
        x = x.to(device, non_blocking=True)
        logits, feats = model.forward_with_features(x)
        feats = F.normalize(feats, dim=1)
        all_f.append(feats.cpu().numpy())
        all_l.append(logits.cpu().numpy())
    return Embeddings(
        feats=np.concatenate(all_f, axis=0),
        logits=np.concatenate(all_l, axis=0),
        labels=np.concatenate(all_y, axis=0) if all_y else None,
    )


def compute_centroids(feats: np.ndarray, labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Return (K, D) L2-normalized class centroids from training embeddings."""
    d = feats.shape[1]
    centroids = np.zeros((num_classes, d), dtype=np.float32)
    for c in range(num_classes):
        mask = labels == c
        if not mask.any():
            continue
        m = feats[mask].mean(axis=0)
        centroids[c] = m / (np.linalg.norm(m) + 1e-12)
    return centroids


def softmax_confidence(logits: np.ndarray) -> np.ndarray:
    """Max softmax probability per row, in [0, 1]."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p.max(axis=1)


def distance_score(feats: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (similarity_to_nearest_centroid_in_[0,1], nearest_class_idx).

    Cosine similarity is in [-1, 1]; we map to [0, 1] for clean fusion.
    """
    sim = feats @ centroids.T                       # (N, K)
    nearest = sim.argmax(axis=1)
    s = sim.max(axis=1)
    s01 = (s + 1.0) * 0.5
    return s01.astype(np.float32), nearest.astype(np.int64)


def fuse(softmax_conf: np.ndarray, dist_sim: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return alpha * softmax_conf + beta * dist_sim


def save_embeddings(path: str, emb: Embeddings) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, feats=emb.feats, logits=emb.logits,
             labels=(emb.labels if emb.labels is not None else np.array([])))


def load_embeddings(path: str) -> Embeddings:
    z = np.load(path)
    labels = z["labels"]
    return Embeddings(feats=z["feats"], logits=z["logits"],
                      labels=labels if labels.size else None)
