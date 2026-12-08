"""Generate ND-EINet rPSD features for SEED, FACED or THU-EP.

Processing parameters: dataset, window and step (both in seconds).  Other
settings follow the configuration described in README.md.

Usage (from the ND-EINet directory)::

    python -m data.prepare_data --dataset SEED   --window 20 --step 4
    python -m data.prepare_data --dataset FACED  --window 20 --step 4
    python -m data.prepare_data --dataset THU_EP --window 20 --step 4

Raw data is read from ``data/raw/<DATASET>/`` by default; generated features
are written to ``data/processed/data_rPSD_<DATASET>_seg<window>_step<step>/``.
"""

import argparse
import os
import pickle

import numpy as np

from .feature_extraction import extract_rpsd, sliding_windows
from .raw_data_reader import (
    FACED_SAMPLE_RATE,
    SEED_SAMPLE_RATE,
    THU_EP_SAMPLE_RATE,
    load_faced_raw,
    load_seed_raw,
    load_thu_ep_raw,
)

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW_ROOT = os.path.join(PACKAGE_ROOT, 'data', 'raw')
DEFAULT_PROCESSED_ROOT = os.path.join(PACKAGE_ROOT, 'data', 'processed')
FEATURE_NAME = 'rPSD'


# ---------------------------------------------------------------------------
# Fixed per-dataset configuration (not exposed on the command line)
# ---------------------------------------------------------------------------

DATASET_CONFIG = {
    'SEED': {
        'fs': SEED_SAMPLE_RATE,
        'sub_window': 2,       # seconds; gives 36 sub-windows per 20-s window
        'sub_overlap': 0.75,   # sub-window step = 0.5 s
    },
    'FACED': {
        'fs': FACED_SAMPLE_RATE,
        'sub_window': 4,       # seconds; gives 16 sub-windows per 20-s window
        'sub_overlap': 0.75,   # sub-window step = 1 s
    },
    'THU_EP': {
        'fs': THU_EP_SAMPLE_RATE,
        'sub_window': 2,       # seconds
        'sub_overlap': 0.75,   # sub-window step = 0.5 s
    },
}


def output_dir_name(dataset, window, step):
    """Feature directory name: feature name + dataset + window + step only."""
    return f'data_{FEATURE_NAME}_{dataset}_seg{window}_step{step}'


def prepare_subject(trials, labels, fs, sub_window, sub_overlap, window, step):
    """Build rPSD features for one subject.

    Args:
        trials: list of ``(n_samples, n_channels)`` arrays.
        labels: one scalar label per trial.
        fs: sampling rate in Hz.
        sub_window, sub_overlap: fixed sub-segmentation (seconds, fraction).
        window, step: outer sliding window and step (seconds).

    Returns:
        (features, label_arrays) where each feature array has shape
        ``(n_windows, n_sub_windows, n_channels, 7)``.
    """
    window_len = int(window * fs)
    # Derive the step from an overlap fraction as int(window_len * (1 - overlap)),
    # which yields 799 samples at 200 Hz for a 20 s window / 4 s step.
    overlap = 1 - step / window
    step_len = int(window_len * (1 - overlap))
    sub_len = int(sub_window * fs)
    sub_step = int(sub_len * (1 - sub_overlap))

    features, label_arrays = [], []
    for trial, label in zip(trials, labels):
        # Outer windows are taken inside a trial; windows never cross trials.
        outer = sliding_windows(trial, window_len, step_len)
        sub = np.stack([sliding_windows(w, sub_len, sub_step) for w in outer])
        rpsd = extract_rpsd(sub, fs)              # (n_outer, n_sub, C, 7)
        features.append(rpsd)
        label_arrays.append(np.repeat(label, outer.shape[0]))

    assert len(features) == len(label_arrays)
    return features, label_arrays


def save_subject(features, labels, save_dir, subject_id):
    os.makedirs(save_dir, exist_ok=True)
    out_file = os.path.join(save_dir, f'sub{subject_id}.pkl')
    with open(out_file, 'wb') as f:
        pickle.dump({'data': features, 'label': labels}, f)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Prepare ND-EINet rPSD features (SEED / FACED / THU-EP).'
    )
    parser.add_argument('--dataset', required=True, choices=['SEED', 'FACED', 'THU_EP'],
                        help='dataset to prepare')
    parser.add_argument('--window', type=int, default=20,
                        help='outer sliding window length in seconds (default: 20)')
    parser.add_argument('--step', type=int, default=4,
                        help='outer sliding window step in seconds (default: 4)')
    # Path overrides only; they do not change any processing choice.
    parser.add_argument('--data-root', default=None,
                        help='raw data root (default: data/raw/<DATASET>)')
    parser.add_argument('--output-root', default=DEFAULT_PROCESSED_ROOT,
                        help=f'output root (default: {DEFAULT_PROCESSED_ROOT})')
    args = parser.parse_args()
    if args.window <= 0 or args.step <= 0:
        parser.error('--window and --step must be positive integers')
    return args


def main():
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]
    raw_root = args.data_root or os.path.join(DEFAULT_RAW_ROOT, args.dataset)

    if args.dataset == 'SEED':
        subject_data = load_seed_raw(raw_root)
    elif args.dataset == 'FACED':
        subject_data = load_faced_raw(raw_root)
    else:
        subject_data = load_thu_ep_raw(raw_root)

    save_dir = os.path.join(
        args.output_root, output_dir_name(args.dataset, args.window, args.step)
    )
    total_windows = 0
    for sub_id in sorted(subject_data):
        info = subject_data[sub_id]
        features, labels = prepare_subject(
            info['data'], info['label'],
            fs=cfg['fs'],
            sub_window=cfg['sub_window'],
            sub_overlap=cfg['sub_overlap'],
            window=args.window,
            step=args.step,
        )
        save_subject(features, labels, save_dir, sub_id)
        total_windows += sum(len(arr) for arr in labels)

    print(f'Done: dataset={args.dataset}, feature={FEATURE_NAME}, '
          f'window={args.window}s, step={args.step}s')
    print(f'Subjects={len(subject_data)}, windows={total_windows}, '
          f'output={save_dir}')


if __name__ == '__main__':
    main()
