"""End-to-end pipeline for lightweight open-set classification.

Subcommands
-----------
    train       Train ResNet18 on CIFAR-10 (closed-set)
    features    Extract embeddings + class centroids
    tune        Grid-search α, β on (known, unknown) embeddings
    eval        Report closed-set acc, AUROC, open-set acc, F1 at τ
    plot        ROC + threshold-vs-accuracy curves
    all         train -> features -> tune -> eval -> plot

Example
-------
    python main.py all --unknown cifar100 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from src.data import build_loaders, train_eval_loader
from src.evaluate import (
    auroc,
    closed_set_accuracy,
    failure_cases,
    open_set_metrics,
    plot_roc,
    plot_threshold_vs_accuracy,
    score_split,
    tune_alpha_beta,
    tune_threshold_for_target_tpr,
)
from src.openset import (
    compute_centroids,
    extract,
    load_embeddings,
    save_embeddings,
)
from src.train import TrainConfig, load_checkpoint, train


ART = "artifacts"
CKPT = f"{ART}/model.pt"
EMB_TRAIN = f"{ART}/emb_train.npz"
EMB_KNOWN = f"{ART}/emb_known.npz"
EMB_UNKNOWN = f"{ART}/emb_unknown.npz"
CENTROIDS = f"{ART}/centroids.npy"
RESULTS = f"{ART}/results.json"
PLOTS = f"{ART}/plots"


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _caps(args: argparse.Namespace) -> dict:
    return dict(
        train_cap=getattr(args, "train_cap", None),
        val_cap=getattr(args, "val_cap", None),
        unknown_cap=getattr(args, "unknown_cap", 10_000),
    )


def cmd_train(args: argparse.Namespace) -> None:
    device = _device()
    print(f"device: {device}")
    loaders = build_loaders(unknown=args.unknown, batch_size=args.batch_size,
                            num_workers=args.workers, **_caps(args))
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, ckpt_path=CKPT)
    train(loaders, cfg, device)


def cmd_features(args: argparse.Namespace) -> None:
    device = _device()
    model = load_checkpoint(CKPT, device)
    loaders = build_loaders(unknown=args.unknown, batch_size=args.batch_size,
                            num_workers=args.workers, **_caps(args))
    tr_loader = train_eval_loader(batch_size=args.batch_size, num_workers=args.workers,
                                  train_cap=getattr(args, "train_cap", None))

    print("extracting train embeddings (for centroids)...")
    emb_tr = extract(model, tr_loader, device, has_labels=True)
    save_embeddings(EMB_TRAIN, emb_tr)

    print("extracting known-test embeddings...")
    emb_k = extract(model, loaders.val, device, has_labels=True)
    save_embeddings(EMB_KNOWN, emb_k)

    print("extracting unknown embeddings...")
    emb_u = extract(model, loaders.unknown, device, has_labels=False)
    save_embeddings(EMB_UNKNOWN, emb_u)

    assert emb_tr.labels is not None
    centroids = compute_centroids(emb_tr.feats, emb_tr.labels, num_classes=10)
    np.save(CENTROIDS, centroids)
    print(f"saved centroids: {centroids.shape} -> {CENTROIDS}")


def _load_scored():
    emb_k = load_embeddings(EMB_KNOWN)
    emb_u = load_embeddings(EMB_UNKNOWN)
    centroids = np.load(CENTROIDS)
    return score_split(emb_k, centroids), score_split(emb_u, centroids)


def cmd_tune(args: argparse.Namespace) -> None:
    known, unknown = _load_scored()
    a, b, auc = tune_alpha_beta(known, unknown, grid=args.grid)
    print(f"best  α={a:.2f}  β={b:.2f}  AUROC={auc:.4f}")
    os.makedirs(ART, exist_ok=True)
    with open(f"{ART}/alpha_beta.json", "w") as f:
        json.dump({"alpha": a, "beta": b, "auroc": auc}, f, indent=2)


def _read_alpha_beta(args: argparse.Namespace) -> tuple[float, float]:
    if args.alpha is not None and args.beta is not None:
        return args.alpha, args.beta
    path = f"{ART}/alpha_beta.json"
    if os.path.exists(path):
        with open(path) as f:
            ab = json.load(f)
        return float(ab["alpha"]), float(ab["beta"])
    return 0.5, 0.5  # sensible fallback if tune was skipped


def cmd_eval(args: argparse.Namespace) -> None:
    known, unknown = _load_scored()
    alpha, beta = _read_alpha_beta(args)

    closed = closed_set_accuracy(known)

    baselines = {
        "softmax_only":  (1.0, 0.0),
        "distance_only": (0.0, 1.0),
        "fusion":        (alpha, beta),
    }
    results: dict = {"closed_set_accuracy": closed, "methods": {}}

    for name, (a, b) in baselines.items():
        auc = auroc(known, unknown, a, b)
        tau = tune_threshold_for_target_tpr(known, unknown, a, b,
                                            target_tpr=args.target_tpr)
        m = open_set_metrics(known, unknown, a, b, tau)
        results["methods"][name] = {"alpha": a, "beta": b, "threshold": tau,
                                    "auroc": auc, **m}
        print(f"{name:14s}  α={a:.2f} β={b:.2f}  τ={tau:.3f}  "
              f"AUROC={auc:.4f}  open_acc={m['open_set_accuracy']:.4f}  "
              f"F1(K+1)={m['macro_f1_K_plus_1']:.4f}")

    fails = failure_cases(known, unknown, alpha, beta,
                          threshold=results["methods"]["fusion"]["threshold"])
    results["failure_cases_fusion"] = fails

    os.makedirs(ART, exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nclosed-set accuracy: {closed:.4f}")
    print(f"results -> {RESULTS}")


def cmd_plot(args: argparse.Namespace) -> None:
    known, unknown = _load_scored()
    alpha, beta = _read_alpha_beta(args)
    os.makedirs(PLOTS, exist_ok=True)

    plot_roc(known, unknown, 1.0, 0.0, f"{PLOTS}/roc_softmax.png", "softmax-only")
    plot_roc(known, unknown, 0.0, 1.0, f"{PLOTS}/roc_distance.png", "distance-only")
    plot_roc(known, unknown, alpha, beta, f"{PLOTS}/roc_fusion.png", "fusion")
    plot_threshold_vs_accuracy(known, unknown, alpha, beta,
                               f"{PLOTS}/threshold_vs_accuracy.png")
    print(f"plots -> {PLOTS}/")


def cmd_all(args: argparse.Namespace) -> None:
    cmd_train(args)
    cmd_features(args)
    cmd_tune(args)
    cmd_eval(args)
    cmd_plot(args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--unknown", choices=["cifar100", "svhn"], default="cifar100")
        sp.add_argument("--batch-size", type=int, default=128)
        sp.add_argument("--workers", type=int, default=2)
        sp.add_argument("--train-cap", type=int, default=None,
                        help="cap training set size (smoke tests)")
        sp.add_argument("--val-cap", type=int, default=None,
                        help="cap CIFAR-10 test size (smoke tests)")
        sp.add_argument("--unknown-cap", type=int, default=10_000,
                        help="cap unknown set size for fair eval")

    for name, fn in [("train", cmd_train), ("features", cmd_features),
                     ("tune", cmd_tune), ("eval", cmd_eval),
                     ("plot", cmd_plot), ("all", cmd_all)]:
        sp = sub.add_parser(name)
        add_common(sp)
        sp.set_defaults(func=fn)

        if name in ("train", "all"):
            sp.add_argument("--epochs", type=int, default=30)
            sp.add_argument("--lr", type=float, default=0.02)
        if name in ("tune", "all"):
            sp.add_argument("--grid", type=int, default=21)
        if name in ("eval", "plot", "all"):
            sp.add_argument("--alpha", type=float, default=None)
            sp.add_argument("--beta", type=float, default=None)
            sp.add_argument("--target-tpr", type=float, default=0.95)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
