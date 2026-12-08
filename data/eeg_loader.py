"""Cross-validation DataLoader factories.

Two schemes are available:
  * ``loso``  -- leave-one-subject-out;
  * ``nfold`` -- 10-fold subject-disjoint cross-validation.

Training batches are drawn with a subject-balanced sampler.
"""
import bisect
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, ConcatDataset


class EEGDataset(Dataset):
    """Single-subject dataset, returns ``(feature, (label, sub_id))``."""

    def __init__(self, features, labels, sub_id):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.sub_id = sub_id
        self.sub_id_tensor = torch.tensor(sub_id)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.features[idx], (self.labels[idx], self.sub_id_tensor))


class ConcatEEGDataset(ConcatDataset):
    """Concatenate EEGDatasets while keeping the ``(feature, (label, sub_id))`` format."""

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        sample_idx = idx - (self.cumulative_sizes[dataset_idx - 1] if dataset_idx > 0 else 0)
        return self.datasets[dataset_idx][sample_idx]


class SubjectBalancedBatchSampler(Sampler):
    """Draw N subjects per batch with K samples each."""

    def __init__(self, dataset, subjects_per_batch, samples_per_subject,
                 drop_last=False, seed=None):
        super().__init__()
        if subjects_per_batch * samples_per_subject == 0:
            raise ValueError("subjects_per_batch and samples_per_subject must be > 0")

        self.sub_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            _, (_, sub_id) = dataset[idx]
            sid = sub_id.item() if torch.is_tensor(sub_id) else sub_id
            self.sub_to_indices[sid].append(idx)

        self.subjects_per_batch = subjects_per_batch
        self.samples_per_subject = samples_per_subject
        self.subject_list = list(self.sub_to_indices.keys())
        self.drop_last = drop_last
        self.full_size = subjects_per_batch * samples_per_subject
        self.seed = seed
        self.epoch = 0
        self._planned_batches = None

    def _build_batches(self):
        rng = random if self.seed is None else random.Random(self.seed + self.epoch)
        indices_dict = {}
        for sub in self.subject_list:
            idx_list = list(self.sub_to_indices[sub])
            rng.shuffle(idx_list)
            indices_dict[sub] = idx_list

        available_subjects = list(self.subject_list)
        all_batches = []

        while len(available_subjects) >= self.subjects_per_batch:
            selected_subs = rng.sample(available_subjects, self.subjects_per_batch)
            batch = []

            for sub in selected_subs:
                pool = indices_dict[sub]
                batch.extend(pool[:self.samples_per_subject])
                indices_dict[sub] = pool[self.samples_per_subject:]

                remaining = len(indices_dict[sub])
                if remaining < self.samples_per_subject:
                    if self.drop_last or remaining == 0:
                        available_subjects.remove(sub)

            if len(batch) > 0:
                rng.shuffle(batch)
                all_batches.append(batch)

        return all_batches

    def _get_plan(self):
        if self._planned_batches is None:
            self._planned_batches = self._build_batches()
        return self._planned_batches

    def __iter__(self):
        batches = self._get_plan()
        self._planned_batches = None
        self.epoch += 1
        yield from batches

    def __len__(self):
        return len(self._get_plan())


def _balanced_cyclic_loso_split(n_subjects, test_idx, train_ratio):
    """Deterministic, subject-disjoint LOSO train/validation IDs.

    Validation subjects are spread around the subject-index circle so that
    across a full LOSO cycle each subject appears in validation equally often.
    For SEED (15 subjects, 3 validation subjects) the offsets are 1, 6, 11.
    """
    if n_subjects < 3:
        raise ValueError("LOSO requires at least three subjects")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= test_idx < n_subjects:
        raise IndexError("test_idx is outside the subject range")

    n_remaining = n_subjects - 1
    n_train = int(n_remaining * train_ratio)
    n_val = n_remaining - n_train
    if n_train < 1 or n_val < 1:
        raise ValueError("train_ratio leaves an empty train or validation split")

    offsets = [1 + (k * n_subjects) // n_val for k in range(n_val)]
    val_ids = [int((test_idx + offset) % n_subjects) for offset in offsets]
    remaining = [i for i in range(n_subjects) if i != test_idx]
    train_ids = [i for i in remaining if i not in set(val_ids)]
    return train_ids, val_ids


def create_loso_dataloaders(subject_data, subject_labels, test_idx, batch_size,
                            per_subject_samples=4, num_workers=0,
                            pin_memory=True, train_ratio=0.8):
    """Leave-one-subject-out loader factory.

    Returns ``(train_loader, val_loader, test_loader, n_classes)``.  The split
    is deterministic and does not depend on any random seed.
    """
    train_ids, val_ids = _balanced_cyclic_loso_split(
        len(subject_data), test_idx, train_ratio
    )

    train_datasets = [EEGDataset(subject_data[i], subject_labels[i], i)
                      for i in train_ids]
    val_datasets = [EEGDataset(subject_data[i], subject_labels[i], i)
                    for i in val_ids]
    test_dataset = EEGDataset(subject_data[test_idx], subject_labels[test_idx], test_idx)

    train_dataset = ConcatEEGDataset(train_datasets)
    val_dataset = ConcatEEGDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    all_labels = np.concatenate(subject_labels)
    n_classes = len(np.unique(all_labels))

    train_sampler = SubjectBalancedBatchSampler(
        train_dataset, subjects_per_batch=batch_size,
        samples_per_subject=per_subject_samples, drop_last=False,
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    train_loader.subject_ids = tuple(train_ids)

    eval_batch_size = batch_size * per_subject_samples
    val_loader = DataLoader(
        val_dataset, batch_size=eval_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader.subject_ids = tuple(val_ids)

    test_loader = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader.subject_ids = (test_idx,)

    return train_loader, val_loader, test_loader, n_classes


def create_nfold_dataloaders(subject_data, subject_labels, batch_size,
                             n_folds=10, per_subject_samples=4,
                             num_workers=0, pin_memory=True, seed=42):
    """10-fold subject-disjoint cross-validation loader factory.

    Each fold holds out ~10% of subjects for testing; the remaining subjects
    are split 9:1 into train/validation.  Yields
    ``(train_loader, val_loader, test_loader, n_classes)`` per fold.
    """
    n_subs = len(subject_data)
    all_labels = np.concatenate(subject_labels)
    n_classes = len(np.unique(all_labels))
    all_ids = list(range(n_subs))

    random.seed(seed)
    random.shuffle(all_ids)

    # Use floor so the final fold is never empty for small cohorts.
    test_count = max(1, int(n_subs * 0.1))
    fold_sizes = [test_count] * (n_folds - 1) + [n_subs - test_count * (n_folds - 1)]

    folds_ids = []
    start = 0
    for size in fold_sizes:
        folds_ids.append(all_ids[start:start + size])
        start += size

    for i in range(n_folds):
        test_ids = folds_ids[i]
        remaining = [sid for j, fold in enumerate(folds_ids) if j != i for sid in fold]

        random.seed(seed + i)
        random.shuffle(remaining)
        train_split = round(len(remaining) * 0.9)
        train_ids = remaining[:train_split]
        val_ids = remaining[train_split:]

        train_datasets = [EEGDataset(subject_data[idx], subject_labels[idx], idx)
                          for idx in train_ids]
        val_datasets = [EEGDataset(subject_data[idx], subject_labels[idx], idx)
                        for idx in val_ids]
        test_datasets = [EEGDataset(subject_data[idx], subject_labels[idx], idx)
                         for idx in test_ids]

        train_dataset = ConcatEEGDataset(train_datasets)
        val_dataset = ConcatEEGDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]
        test_dataset = ConcatEEGDataset(test_datasets) if len(test_datasets) > 1 else test_datasets[0]

        train_sampler = SubjectBalancedBatchSampler(
            train_dataset, subjects_per_batch=batch_size,
            samples_per_subject=per_subject_samples, drop_last=False,
        )
        train_loader = DataLoader(
            train_dataset, batch_sampler=train_sampler,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        eval_batch_size = batch_size * per_subject_samples
        val_loader = DataLoader(
            val_dataset, batch_size=eval_batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_dataset, batch_size=eval_batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        yield train_loader, val_loader, test_loader, n_classes
