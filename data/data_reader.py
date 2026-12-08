"""Load pre-computed rPSD feature pickles produced by ``data/prepare_data.py``.

Per-subject z-score normalization is applied at load time.
"""
import os
import pickle

import numpy as np


def normalize_per_subject(features):
    """Per-subject z-score over all samples (axis 0), fixed default."""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (features - mean) / std


def load_pkl_dataset(data_root, dir_name):
    """Load ``sub0.pkl``, ``sub1.pkl`` ... from one processed feature directory.

    Returns ``(data_list, label_list, metadata)``.  Each pkl contains
    ``{'data': [...], 'label': [...]}`` as produced by the preprocessing step.
    """
    pkl_dir = os.path.join(data_root, dir_name)

    data_list, label_list, trial_groups = [], [], []
    sub_idx = 0
    while True:
        fpath = os.path.join(pkl_dir, f'sub{sub_idx}.pkl')
        if not os.path.exists(fpath):
            break
        with open(fpath, 'rb') as f:
            d = pickle.load(f)

        trial_windows = [np.asarray(t, dtype=np.float32) for t in d['data']]
        trial_labels = [np.asarray(l, dtype=np.int64) for l in d['label']]

        feat_i = np.concatenate(trial_windows, axis=0)
        lab_i = np.concatenate(trial_labels, axis=0)
        trial_groups.append(np.concatenate([
            np.full(len(t), j, dtype=np.int64)
            for j, t in enumerate(trial_windows)
        ]))
        feat_i = normalize_per_subject(feat_i)

        data_list.append(feat_i)
        label_list.append(lab_i)
        sub_idx += 1

    metadata = {
        'dir_name': dir_name,
        'trial_groups': trial_groups,
    }
    print(f'Loaded {len(data_list)} subjects from {pkl_dir}, normalize=zscore')
    return data_list, label_list, metadata
