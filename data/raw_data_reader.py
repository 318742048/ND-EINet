"""Raw EEG readers for SEED, FACED and THU-EP.

Dataset-specific constants (channel order, sampling rate, label rule) are
defined here.

Input layout expected under ``data_root``:

* SEED  -- the official ``Preprocessed_EEG`` folder: ``label.mat`` plus
  ``<subject>_<date>.mat`` files.
* FACED -- the dataset root containing ``Processed_data/`` (``sub000.pkl`` ...)
  and ``After_remarks/`` (``sub000/After_remarks.mat`` ...).
* THU-EP -- the dataset root containing ``EEG data/`` (``sub_1.mat`` ...),
  ``Ratings/ratings.mat`` and ``Others/label.mat`` (channel names).

Every returned value has the same shape:

    {"data": [trial_0, trial_1, ...], "label": [y_0, y_1, ...]}

where each ``trial`` is a 2-D array of shape ``(n_samples, n_channels)`` and
each ``y`` is the scalar trial label (0 or 1).
"""

import glob
import os
import pickle
import re

import h5py
import numpy as np
import scipy.io as sio


# ---------------------------------------------------------------------------
# Fixed dataset constants
# ---------------------------------------------------------------------------

SEED_CHANNEL_ORDER = [
    'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6',
    'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5',
    'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2',
    'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5',
    'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2',
]
SEED_SAMPLE_RATE = 200
SEED_SESSIONS = [1]

FACED_CHANNEL_ORDER = [
    'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5',
    'FC6', 'Cz', 'C3', 'C4', 'T7', 'T8', 'A1', 'A2', 'CP1', 'CP2', 'CP5',
    'CP6', 'Pz', 'P3', 'P4', 'P7', 'P8', 'PO3', 'PO4', 'Oz', 'O1', 'O2',
]
FACED_SAMPLE_RATE = 250
FACED_SCORE_INDEX = 8
FACED_SCORE_THRESHOLD = 3    # score <= 3 -> 0, score > 3 -> 1

THU_EP_CHANNEL_ORDER = [
    'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5',
    'FC6', 'Cz', 'C3', 'C4', 'T7', 'T8', 'A1', 'A2', 'CP1', 'CP2', 'CP5',
    'CP6', 'Pz', 'P3', 'P4', 'P7', 'P8', 'PO3', 'PO4', 'Oz', 'O1', 'O2',
]
THU_EP_SAMPLE_RATE = 250
THU_EP_SUBJECTS = 80
THU_EP_TRIALS = 28

# Seven frequency bands (Hz) used by rPSD.
FILTER_BANK = [[1, 4], [4, 8], [8, 12], [12, 16], [16, 20], [20, 28], [30, 45]]


def _trial_key_number(key):
    """Extract the trailing trial index from a SEED key (e.g. ``djc_eeg10``)."""
    match = re.search(r'(\d+)$', key)
    return int(match.group(1)) if match else 0


def _reorder_channel(trials, original_order, target_order):
    """Return channel-reordered copies of ``trials``."""
    idx = [original_order.index(ch) for ch in target_order]
    return [trial[idx, :] for trial in trials]


# ---------------------------------------------------------------------------
# SEED
# ---------------------------------------------------------------------------

def _load_seed_session(filepath, loading_key='eeg'):
    mat = sio.loadmat(filepath, verify_compressed_data_integrity=False)
    keys = sorted((k for k in mat.keys() if loading_key in k),
                  key=_trial_key_number)
    session = []
    for k in keys:
        trial = mat[k]
        if trial.ndim == 3:
            trial = trial.transpose(1, 0, 2)
        else:
            trial = trial.transpose(1, 0)
        session.append(trial)
    return session


def load_seed_raw(data_root, sessions=None, loading_key='eeg'):
    """Load SEED session 1 (default) as 2-class data.

    Labels: ``label.mat`` values are shifted by +1 ({-1, 0, 1} -> {0, 1, 2});
    the neutral class (now 1) is dropped; positive (2) -> 1, negative (0) -> 0.
    Subjects are re-indexed from 0.
    """
    if sessions is None:
        sessions = SEED_SESSIONS

    label_mat = sio.loadmat(os.path.join(data_root, 'label.mat'))['label']
    label_mat = np.squeeze(label_mat + 1)

    session_files = [
        f for f in sorted(glob.glob(os.path.join(data_root, '*.mat')))
        if 'label' not in os.path.basename(f)
    ]

    by_subject = {}
    for fp in session_files:
        sid = int(os.path.basename(fp).split('_')[0])
        by_subject.setdefault(sid, []).append(fp)
    for sid in by_subject:
        by_subject[sid].sort()

    result = {}
    for sid in sorted(by_subject):
        files = by_subject[sid]
        selected = [files[s - 1] for s in sessions if s - 1 < len(files)]

        trials, labels = [], []
        for fp in selected:
            session = _load_seed_session(fp, loading_key)
            if loading_key == 'eeg':
                temp = [item.transpose(1, 0) for item in session]
                temp = _reorder_channel(temp, SEED_CHANNEL_ORDER, SEED_CHANNEL_ORDER)
                session = [item.transpose(1, 0) for item in temp]

            keep = np.delete(np.arange(label_mat.shape[-1]),
                             np.where(label_mat == 1)[0])
            trials.extend(session[idx] for idx in keep)
            selected = np.where(np.array([label_mat[idx] for idx in keep]) == 2,
                                1, 0)
            labels.extend(selected.tolist())

        result[sid - 1] = {'data': trials, 'label': labels}

    print(f'SEED loaded: {len(result)} subjects, sessions={sessions}, '
          f'key={loading_key}, num_class=2')
    return result


# ---------------------------------------------------------------------------
# FACED
# ---------------------------------------------------------------------------

def _load_faced_trials(subject_path):
    with open(subject_path, 'rb') as f:
        data = pickle.load(f)
    data = data.transpose(2, 1, 0)
    data = np.moveaxis(data, [-1, 0], [0, -1])
    data = np.asarray(_reorder_channel(list(data), FACED_CHANNEL_ORDER,
                                       FACED_CHANNEL_ORDER))
    data = np.moveaxis(data, -1, 1)
    return list(data)


def _load_faced_labels(rating_path, score_index=FACED_SCORE_INDEX):
    """Read score[8] and sort by video ID, matching Processed_data order."""
    mat = sio.loadmat(rating_path)
    records = mat['After_remark']
    by_video = {}
    for i in range(records.shape[0]):
        record = records[i, 0]
        vid = int(np.squeeze(record['vid']))
        score = float(np.squeeze(record['score'])[score_index])
        by_video[vid] = score

    expected = list(range(1, records.shape[0] + 1))
    if sorted(by_video) != expected:
        raise ValueError(f'FACED ratings: expected video IDs {expected}, '
                         f'got {sorted(by_video)}')

    score = np.array([by_video[vid] for vid in expected])
    return np.where(score <= FACED_SCORE_THRESHOLD, 0, 1)


def load_faced_raw(data_root):
    """Load all available FACED subjects as 2-class score[8] (Valence) data."""
    result = {}
    for sub in range(123):
        sub_code = f'sub{str(sub).zfill(3)}'
        subject_path = os.path.join(data_root, 'Processed_data', sub_code + '.pkl')
        rating_path = os.path.join(data_root, 'After_remarks', sub_code,
                                   'After_remarks.mat')
        if not os.path.exists(subject_path) or not os.path.exists(rating_path):
            continue

        trials = _load_faced_trials(subject_path)
        label = _load_faced_labels(rating_path)
        result[sub] = {'data': trials, 'label': label.tolist()}

    print(f'FACED loaded: {len(result)} subjects, score[{FACED_SCORE_INDEX}], '
          f'num_class=2')
    return result


# ---------------------------------------------------------------------------
# THU-EP
# ---------------------------------------------------------------------------

def _load_thu_ep_data(subject_path):
    with h5py.File(subject_path, 'r') as f:
        return f['data'][..., 5]


def load_thu_ep_raw(data_root, n_subjects=THU_EP_SUBJECTS):
    """Load THU-EP subjects as 2-class valence data.

    Trials are returned in ``(n_samples, n_channels)`` order; labels use the
    valence ratings (index 9 of ``ratings.mat``) with a threshold of 3.
    """
    if not 1 <= n_subjects <= THU_EP_SUBJECTS:
        raise ValueError(f'THU-EP requires 1 to {THU_EP_SUBJECTS} subjects')

    channel_path = os.path.join(data_root, 'Others', 'label.mat')
    with h5py.File(channel_path, 'r') as f:
        channel_names = [
            ''.join(chr(int(code)) for code in f[ref][()].ravel())
            for ref in f['label'][()].ravel()
        ]
    if channel_names != THU_EP_CHANNEL_ORDER:
        raise ValueError(f'{channel_path}: unexpected THU-EP channel order')

    rating_path = os.path.join(data_root, 'Ratings', 'ratings.mat')
    with h5py.File(rating_path, 'r') as f:
        ratings = f['ratings']
        if ratings.shape != (12, THU_EP_TRIALS, THU_EP_SUBJECTS):
            raise ValueError(f'{rating_path}: unexpected ratings shape {ratings.shape}')
        valence = ratings[9, :, :n_subjects]
    if not np.all(np.isfinite(valence) & (valence >= 0) & (valence <= 7)):
        raise ValueError(f'{rating_path}: expected finite valence scores in [0, 7]')

    expected_shape = (30 * THU_EP_SAMPLE_RATE, len(channel_names), THU_EP_TRIALS)
    result = {}
    for sub in range(n_subjects):
        subject_path = os.path.join(data_root, 'EEG data', f'sub_{sub + 1}.mat')
        signal = _load_thu_ep_data(subject_path)
        if signal.shape != expected_shape:
            raise ValueError(f'{subject_path}: expected {expected_shape}, got {signal.shape}')
        if not np.isfinite(signal).all():
            raise ValueError(f'{subject_path}: EEG contains non-finite values')
        result[sub] = {
            'data': list(np.moveaxis(signal, -1, 0)),
            'label': (valence[:, sub] > 3).astype(np.int64).tolist(),
        }

    print(f'THU-EP loaded: {len(result)} subjects, valence, num_class=2')
    return result
