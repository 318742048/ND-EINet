# ND-EINet

ND-EINet is an EEG emotion recognition network combining AGSE graph convolution, Mamba temporal modeling, and Wilson–Cowan physics-informed constraints.

Required environment: Python 3.12.7 and PyTorch 2.4.1. The full pinned versions are listed in `environment.yml`.

## Environment

This project uses conda with Python 3.12.7. All dependencies are pinned in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate nd-einet
python -c "import torch, numpy, scipy, sklearn, einops, tensorboardX, tqdm, matplotlib; print('environment ok')"
```

| Dependency | Pinned version |
|---|---|
| Python | 3.12.7 |
| pip | 24.2 |
| numpy | 1.26.4 |
| scipy | 1.13.1 |
| scikit-learn | 1.5.2 |
| matplotlib | 3.9.2 |
| torch | 2.4.1 |
| einops | 0.8.0 |
| tensorboardX | 2.6.2.2 |
| protobuf | 4.25.3 |
| tqdm | 4.66.5 |

## Usage

### 1. Data preprocessing

Place the SEED raw EEG data under `data/raw/SEED/`, then run:

```bash
python -m data.prepare_data --dataset SEED --window 20 --step 4
```

Processed features are written to `data/processed/`, in a directory named `data_rPSD_<DATASET>_seg<window>_step<step>/`.

### 2. Training and evaluation

```bash
python run.py --dataset SEED --method loso
```

## Arguments

### `data/prepare_data.py`

| Argument | Description | Default |
|---|---|---|
| `--dataset` | Dataset, `SEED` or `FACED` | required |
| `--window` | Window length in seconds | 20 |
| `--step` | Window step in seconds | 4 |
| `--data-root` | Root directory of raw data | `data/raw/` |
| `--output-root` | Output directory for features | `data/processed/` |

### `run.py`

| Argument | Description | Default |
|---|---|---|
| `--dataset` | Dataset, `SEED`, `FACED`, or `THU_EP` | `SEED` |
| `--method` | Split scheme, `loso` or `nfold` | `loso` |
| `--batch_size` | Number of subjects per batch | 128 |
| `--per_subject_samples` | Number of samples per subject | 16 |
| `--patience` | Early-stopping patience | 5 |
| `--epochs` | Training epochs | 10 |
| `--grad-clip-norm` | Gradient clipping norm | 1.0 |
| `--seed` | Training random seed | 2025 |
| `--split-seed` | Split random seed | 42 |
| `--device` | Device | `cuda` |
| `--save-ckpt` | Save checkpoints | off |
| `--save-confusion-matrix` | Save the confusion matrix | off |
| `--diagnostics` | Record training diagnostics | off |

## License

MIT License. See [LICENSE](LICENSE).
