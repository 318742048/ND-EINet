"""Runtime utilities for ND-EINet training.

Features are rPSD arrays produced by ``data/prepare_data.py``; per-subject
z-score is applied at load time.  Cross-validation methods: ``loso``, ``nfold``.

Processed feature directories follow the naming
``data_rPSD_<DATASET>_seg<window>_step<step>``.
"""
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PACKAGE_ROOT, 'data', 'processed')
N_FOLDS = 10
SEED = 42

# Default window / step in seconds.
WINDOW = 20
STEP = 4

# Feature directory names produced by ``data/prepare_data.py``.
_DIR_MAP = {
    'SEED': f'data_rPSD_SEED_seg{WINDOW}_step{STEP}',
    'FACED': f'data_rPSD_FACED_seg{WINDOW}_step{STEP}',
    'THU_EP': f'data_rPSD_THU_EP_seg{WINDOW}_step{STEP}',
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class ModelBundle:
    model: nn.Module
    criterion: nn.Module
    optimizer: torch.optim.Optimizer
    config: dict
    scheduler: object = None


def load_subject_data(dataset="SEED"):
    """Load subjects from the processed rPSD directory (zscore applied)."""
    from data.data_reader import load_pkl_dataset

    dir_name = _DIR_MAP[dataset]
    return load_pkl_dataset(data_root=DATA_ROOT, dir_name=dir_name)


def create_dataloaders(subject_data, subject_labels, batch_size,
                       per_subject_samples=16, method="loso",
                       num_workers=0, pin_memory=True, split_seed=SEED):
    """Cross-validation DataLoader generator.

    method: ``loso`` (leave-one-subject-out) or ``nfold`` (10-fold).
    Yields ``(train_loader, val_loader, test_loader, n_classes)`` per fold.
    """
    from data.eeg_loader import create_loso_dataloaders, create_nfold_dataloaders

    if method == "loso":
        n_subs = len(subject_data)
        for i in range(n_subs):
            yield create_loso_dataloaders(
                subject_data, subject_labels, test_idx=i,
                batch_size=batch_size,
                per_subject_samples=per_subject_samples,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
    elif method == "nfold":
        yield from create_nfold_dataloaders(
            subject_data, subject_labels,
            n_folds=N_FOLDS,
            batch_size=batch_size,
            per_subject_samples=per_subject_samples,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=split_seed,
        )
    else:
        raise ValueError(f"Unknown method: {method}. Choose 'loso' or 'nfold'.")


# --------------------------------------------------------------------------
# Logging utilities
# --------------------------------------------------------------------------
_LOG_DIR = os.path.join(PACKAGE_ROOT, "logs")
_LOG_PATH = os.path.join(_LOG_DIR, "results.txt")
_init_done = False


def _append(lines):
    os.makedirs(_LOG_DIR, exist_ok=True)
    with open(_LOG_PATH, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def init_run_log(config, args=None):
    global _init_done
    if _init_done:
        return
    _init_done = True

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = ["=" * 70, f"Timestamp: {timestamp}", "Configuration:"]
    config_keys = sorted(config)
    for i in range(0, len(config_keys), 8):
        batch = config_keys[i:i + 8]
        lines.append("  " + "  ".join(f"{k}: {config[k]}" for k in batch))
    if args is not None:
        lines.append("Arguments:")
        for key, value in vars(args).items():
            lines.append(f"  {key}: {value}")
    _append(lines)


def log_fold(ds_name, fold_i, result):
    lines = []
    if fold_i == 0:
        lines.append("-" * 70)
        lines.append(f"{ds_name} folds:")
        header = (f"  {'Fold':>4}  {'epoch':>5}  {'train_acc':>9}  {'train_loss':>10}  "
                  f"{'val_acc':>7}  {'val_loss':>8}  {'test_acc':>8}  {'test_f1':>7}")
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))

    fr = result
    lines.append(
        f"  {fold_i + 1:4d}  {fr.get('epoch', 0):5d}  "
        f"{fr.get('train_acc', 0):9.4f}  {fr.get('train_loss', 0):10.4f}  "
        f"{fr.get('val_acc', 0):7.4f}  {fr.get('val_loss', 0):8.4f}  "
        f"{fr.get('test_acc', 0):8.4f}  {fr.get('test_f1', 0):7.4f}"
    )
    _append(lines)


def log_dataset_summary(ds_name, result):
    lines = [
        "-" * 70,
        f"  {ds_name} avg: test_acc={result['avg_acc']:.4f}  "
        f"test_f1={result['avg_f1']:.4f}  std_acc={result['std_acc']:.4f}  "
        f"std_f1={result['std_f1']:.4f}  val_acc={result['avg_val_acc']:.4f}",
        f"  balance: macro_f1={result.get('avg_macro_f1', 0):.4f}  "
        f"balanced_acc={result.get('avg_balanced_acc', 0):.4f}  "
        f"recall_0={result.get('avg_recall_0', 0):.4f}  "
        f"recall_1={result.get('avg_recall_1', 0):.4f}  "
        f"positive_rate={result.get('avg_positive_rate', 0):.4f}",
        f"  probability: roc_auc={result.get('avg_roc_auc', 0):.4f}  "
        f"pr_auc={result.get('avg_pr_auc', 0):.4f}  "
        f"threshold={result.get('avg_decision_threshold', 0.5):.4f}",
    ]
    if 'avg_best_dt' in result:
        lines.append(
            f"  learned_dt: best={result['avg_best_dt']:.6f}+-{result['std_best_dt']:.6f}  "
            f"range=[{result['min_best_dt']:.6f}, {result['max_best_dt']:.6f}]  "
            f"final={result['avg_final_dt']:.6f}"
        )
    lines.append(f"  num_params: {result.get('num_params', 0)}")
    lines.append("=" * 70)
    lines.append("")
    lines.append("")
    _append(lines)
