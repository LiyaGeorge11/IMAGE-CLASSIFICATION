"""Open-set evaluation: AUROC, closed/open-set accuracy, F1, and plots."""

from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from .openset import Embeddings, compute_centroids, distance_score, fuse, softmax_confidence


@dataclass
class ScoredSet:
    """Per-sample scores for one (known or unknown) split."""
    softmax: np.ndarray         # (N,)
    distance: np.ndarray        # (N,)
    pred_class: np.ndarray      # (N,) softmax argmax
    nearest_centroid: np.ndarray  # (N,)
    labels: np.ndarray | None   # (N,) or None for unknown


def score_split(emb: Embeddings, centroids: np.ndarray) -> ScoredSet:
    sm = softmax_confidence(emb.logits)
    dist, nearest = distance_score(emb.feats, centroids)
    pred = emb.logits.argmax(axis=1)
    return ScoredSet(softmax=sm, distance=dist, pred_class=pred,
                     nearest_centroid=nearest, labels=emb.labels)


def closed_set_accuracy(known: ScoredSet) -> float:
    assert known.labels is not None
    return float((known.pred_class == known.labels).mean())


def _fused(known: ScoredSet, unknown: ScoredSet, alpha: float, beta: float):
    s_k = fuse(known.softmax, known.distance, alpha, beta)
    s_u = fuse(unknown.softmax, unknown.distance, alpha, beta)
    return s_k, s_u


def auroc(known: ScoredSet, unknown: ScoredSet, alpha: float, beta: float) -> float:
    s_k, s_u = _fused(known, unknown, alpha, beta)
    y = np.concatenate([np.ones_like(s_k), np.zeros_like(s_u)])
    s = np.concatenate([s_k, s_u])
    return float(roc_auc_score(y, s))


def open_set_metrics(known: ScoredSet, unknown: ScoredSet,
                     alpha: float, beta: float, threshold: float) -> dict:
    """K+1 metrics at a chosen threshold. Unknown class = -1.

    A known sample is correct if it is *accepted* (score >= tau) and predicted
    to the right class; an unknown sample is correct if it is *rejected*.
    """
    s_k, s_u = _fused(known, unknown, alpha, beta)
    assert known.labels is not None

    pred_k = np.where(s_k >= threshold, known.pred_class, -1)
    pred_u = np.where(s_u >= threshold, unknown.pred_class, -1)

    n_k = known.labels.shape[0]
    n_u = s_u.shape[0]
    correct_k = (pred_k == known.labels).sum()
    correct_u = (pred_u == -1).sum()
    open_acc = (correct_k + correct_u) / (n_k + n_u)

    y_true = np.concatenate([known.labels, np.full(n_u, -1)])
    y_pred = np.concatenate([pred_k, pred_u])
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(10)) + [-1],
                        average="macro", zero_division=0)
    binary_f1 = f1_score(
        np.concatenate([np.ones(n_k), np.zeros(n_u)]),
        np.concatenate([(pred_k != -1).astype(int), (pred_u != -1).astype(int)]),
        zero_division=0,
    )

    return {
        "open_set_accuracy": float(open_acc),
        "tpr_known_accepted": float((pred_k != -1).mean()),
        "fpr_unknown_accepted": float((pred_u != -1).mean()),
        "macro_f1_K_plus_1": float(macro_f1),
        "binary_f1_known_vs_unknown": float(binary_f1),
    }


def tune_threshold_for_target_tpr(known: ScoredSet, unknown: ScoredSet,
                                  alpha: float, beta: float,
                                  target_tpr: float = 0.95) -> float:
    """Pick the largest threshold that still accepts >= target_tpr of known."""
    s_k, _ = _fused(known, unknown, alpha, beta)
    s_sorted = np.sort(s_k)
    # We want TPR = P(s_k >= tau) >= target_tpr  =>  tau <= s_k_quantile(1-target_tpr)
    idx = max(0, int((1.0 - target_tpr) * len(s_sorted)) - 1)
    return float(s_sorted[idx])


def tune_alpha_beta(known: ScoredSet, unknown: ScoredSet,
                    grid: int = 21) -> tuple[float, float, float]:
    """Grid-search alpha in [0, 1] with beta = 1 - alpha. Returns (alpha, beta, auroc)."""
    best = (-1.0, -1.0, -1.0)
    for a in np.linspace(0.0, 1.0, grid):
        b = 1.0 - a
        score = auroc(known, unknown, float(a), float(b))
        if score > best[2]:
            best = (float(a), float(b), float(score))
    return best


# ---------- plots ----------------------------------------------------------

def plot_roc(known: ScoredSet, unknown: ScoredSet, alpha: float, beta: float,
             out_path: str, label_extra: str = "") -> float:
    s_k, s_u = _fused(known, unknown, alpha, beta)
    y = np.concatenate([np.ones_like(s_k), np.zeros_like(s_u)])
    s = np.concatenate([s_k, s_u])
    fpr, tpr, _ = roc_curve(y, s)
    auc = float(roc_auc_score(y, s))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC={auc:.3f}  {label_extra}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate (unknown accepted)")
    plt.ylabel("True Positive Rate (known accepted)")
    plt.title(f"ROC  α={alpha:.2f}, β={beta:.2f}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return auc


def plot_threshold_vs_accuracy(known: ScoredSet, unknown: ScoredSet,
                               alpha: float, beta: float, out_path: str,
                               points: int = 101) -> None:
    s_k, s_u = _fused(known, unknown, alpha, beta)
    lo = float(min(s_k.min(), s_u.min()))
    hi = float(max(s_k.max(), s_u.max()))
    taus = np.linspace(lo, hi, points)
    open_accs, f1s, tprs, fprs = [], [], [], []
    for tau in taus:
        m = open_set_metrics(known, unknown, alpha, beta, float(tau))
        open_accs.append(m["open_set_accuracy"])
        f1s.append(m["macro_f1_K_plus_1"])
        tprs.append(m["tpr_known_accepted"])
        fprs.append(m["fpr_unknown_accepted"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(taus, open_accs, label="open-set accuracy")
    plt.plot(taus, f1s, label="macro F1 (K+1)")
    plt.plot(taus, tprs, label="TPR (known accepted)", linestyle="--")
    plt.plot(taus, fprs, label="FPR (unknown accepted)", linestyle="--")
    plt.xlabel("threshold τ")
    plt.ylabel("metric")
    plt.title(f"Threshold sweep  α={alpha:.2f}, β={beta:.2f}")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def failure_cases(known: ScoredSet, unknown: ScoredSet,
                  alpha: float, beta: float, threshold: float, top_n: int = 20) -> dict:
    """Surface hard cases for qualitative analysis."""
    s_k, s_u = _fused(known, unknown, alpha, beta)
    assert known.labels is not None

    rejected_known = np.argsort(s_k)[:top_n]                # known but lowest score
    accepted_unknown = np.argsort(-s_u)[:top_n]             # unknown but highest score
    misclassified_known = np.where(
        (s_k >= threshold) & (known.pred_class != known.labels)
    )[0][:top_n]
    return {
        "rejected_known_idx": rejected_known.tolist(),
        "accepted_unknown_idx": accepted_unknown.tolist(),
        "misclassified_known_idx": misclassified_known.tolist(),
    }
