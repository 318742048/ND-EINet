"""Entry point for ND-EINet cross-validation experiments.

Usage (from the ND-EINet directory)::

    python run.py --dataset SEED   --method loso
    python run.py --dataset FACED  --method nfold
    python run.py --dataset THU_EP --method nfold

All model / loss / training defaults are set in ``research/config_seed.py``,
``research/config_faced.py`` and ``research/config_thu_ep.py``.  Data loading
uses fixed rPSD features with per-subject z-score.
"""
import argparse
from datetime import datetime

import numpy as np

from prepare_eeg import (
    load_subject_data,
    create_dataloaders,
    set_seed,
    init_run_log,
    log_fold,
    log_dataset_summary,
)
from research.config import load as load_config
from research.model import create_model
from trainer.train import Trainer


def parse_args():
    p = argparse.ArgumentParser()
    # Split / data entry (2)
    p.add_argument("--dataset", default="SEED", choices=["SEED", "FACED", "THU_EP"])
    p.add_argument("--method", default="loso", choices=["loso", "nfold"])
    # Training / running (6)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--per_subject_samples", type=int, default=16)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--epochs", type=int, default=10,
                   help="training epochs (default: 10)")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--split-seed", type=int, default=42)
    # Output / diagnostics (4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-ckpt", action="store_true", default=False)
    p.add_argument("--save-confusion-matrix", action="store_true", default=False)
    p.add_argument("--diagnostics", action="store_true", default=False)
    return p.parse_args()


def _run_dataset(args):
    data_list, label_list, _metadata = load_subject_data(dataset=args.dataset)

    folds = create_dataloaders(
        data_list, label_list,
        batch_size=args.batch_size // args.per_subject_samples,
        per_subject_samples=args.per_subject_samples,
        method=args.method,
        split_seed=args.split_seed,
    )

    fold_accs, fold_f1s, fold_val_accs = [], [], []
    fold_macro_f1s, fold_bal_accs = [], []
    fold_recall_0s, fold_recall_1s, fold_pos_rates = [], [], []
    fold_roc_aucs, fold_pr_aucs = [], []
    fold_best_dts, fold_final_dts = [], []
    fold_results = []
    num_params = 0

    for fold_i, (train_ld, val_ld, test_ld, n_classes) in enumerate(folds):
        args.fold = fold_i
        bundle = create_model(n_classes, args.dataset, epochs=args.epochs)
        if fold_i == 0:
            init_run_log(bundle.config, args)
        trainer = Trainer(bundle, args)
        trainer.train(train_ld, val_ld)

        # Fixed decision threshold 0.5; no validation threshold search.
        acc, f1 = trainer.test(test_ld, decision_threshold=0.5)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        fold_val_accs.append(trainer.result.get("val_acc", 0.0))
        fold_macro_f1s.append(trainer.result.get("test_macro_f1", 0.0))
        fold_bal_accs.append(trainer.result.get("test_balanced_acc", 0.0))
        fold_recall_0s.append(trainer.result.get("test_recall_0", 0.0))
        fold_recall_1s.append(trainer.result.get("test_recall_1", 0.0))
        fold_pos_rates.append(trainer.result.get("test_positive_rate", 0.0))
        fold_roc_aucs.append(trainer.result.get("test_roc_auc", float("nan")))
        fold_pr_aucs.append(trainer.result.get("test_pr_auc", float("nan")))
        fold_best_dts.append(trainer.result.get("best_dt", float("nan")))
        fold_final_dts.append(trainer.result.get("final_dt", float("nan")))

        fold_results.append(dict(trainer.result))
        log_fold(args.dataset, fold_i, fold_results[-1])

        num_params = sum(p.numel() for p in bundle.model.parameters())
        print(f"[{args.dataset}] Fold {fold_i + 1}: "
              f"test_acc={acc:.4f}  test_f1={f1:.4f}")

    r = {
        "avg_acc": float(np.mean(fold_accs)),
        "avg_f1": float(np.mean(fold_f1s)),
        "avg_val_acc": float(np.mean(fold_val_accs)),
        "avg_macro_f1": float(np.mean(fold_macro_f1s)),
        "avg_balanced_acc": float(np.mean(fold_bal_accs)),
        "avg_recall_0": float(np.mean(fold_recall_0s)),
        "avg_recall_1": float(np.mean(fold_recall_1s)),
        "avg_positive_rate": float(np.mean(fold_pos_rates)),
        "avg_roc_auc": float(np.nanmean(fold_roc_aucs)),
        "avg_pr_auc": float(np.nanmean(fold_pr_aucs)),
        "avg_decision_threshold": 0.5,
        "avg_best_dt": float(np.nanmean(fold_best_dts)),
        "std_best_dt": float(np.nanstd(fold_best_dts)),
        "min_best_dt": float(np.nanmin(fold_best_dts)),
        "max_best_dt": float(np.nanmax(fold_best_dts)),
        "avg_final_dt": float(np.nanmean(fold_final_dts)),
        "std_acc": float(np.std(fold_accs)),
        "std_f1": float(np.std(fold_f1s)),
        "num_params": num_params,
        "n_folds": len(fold_accs),
        "fold_results": fold_results,
    }
    cms = [fr.get("test_confusion_matrix") for fr in fold_results]
    cms = [cm for cm in cms if cm is not None]
    if cms:
        r["confusion_matrix"] = np.sum(np.asarray(cms, dtype=np.int64), axis=0)
    log_dataset_summary(args.dataset, r)
    return r


def _save_confusion_matrix(cm, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=np.int64)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float),
                       where=row_sum != 0) * 100

    stem = f"confusion_matrix_{args.dataset}_config_{args.run_time}"
    out_dir = "logs/figures"
    import os
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, stem + ".png")
    npy_path = os.path.join(out_dir, stem + ".npy")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    labels = ["Negative", "Positive"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{args.dataset}")
    for i in range(2):
        for j in range(2):
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, f"{cm[i, j]}\n{cm_pct[i, j]:.1f}%",
                    ha="center", va="center", color=color, fontsize=11)
    fig.colorbar(image, ax=ax, label="Row-normalized (%)")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    np.save(npy_path, cm)
    print(f"Confusion matrix counts:\n{cm}")
    print(f"Saved confusion matrix: {png_path}")
    return png_path


def main():
    args = parse_args()
    set_seed(args.seed)
    args.run_time = datetime.now().strftime("%Y-%m-%d_%H_%M_%S_%f") + f"_{args.dataset}"

    r = _run_dataset(args)

    print("\n" + "=" * 70)
    print(f"{'Dataset':<20} {'Avg Acc':>10} {'Avg F1':>10} {'Std Acc':>10} {'Std F1':>10}")
    print("-" * 70)
    print(f"{args.dataset:<20} {r['avg_acc']:10.4f} {r['avg_f1']:10.4f} "
          f"{r['std_acc']:10.4f} {r['std_f1']:10.4f}")
    print(f"Macro-F1={r['avg_macro_f1']:.4f}  Balanced-Acc={r['avg_balanced_acc']:.4f}  "
          f"Recall-0={r['avg_recall_0']:.4f}  Recall-1={r['avg_recall_1']:.4f}  "
          f"Pred-Positive={r['avg_positive_rate']:.4f}")
    print(f"ROC-AUC={r['avg_roc_auc']:.4f}  PR-AUC={r['avg_pr_auc']:.4f}")
    if args.save_confusion_matrix and "confusion_matrix" in r:
        _save_confusion_matrix(r["confusion_matrix"], args)


if __name__ == "__main__":
    main()
