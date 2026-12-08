"""SEED configuration for ND-EINet.

This file holds all dataset-specific settings; constants shared across
datasets are defined in ``model.py``.
"""

DATASET_NAME = 'SEED'

# --- network dimensions that differ between datasets -----------------------
NUM_NODES = 62
IN_FEATURES = 7
ATTENTION_SCALE_DIM = 62
DECODER_HIDDEN = 64

# --- losses -----------------------------------------------------------------
LAMBDA_PHYS = 0.3
LAMBDA_SMOOTH = 0.0
WARMUP_EPOCHS = 0
PHYS_DELAY_EPOCHS = 0
PHYS_DENOM_MIN = None

# --- Wilson-Cowan physical constants ----------------------------------------
DT = 0.5
TAU_E = 8.0
TAU_I = 8.0
W_EE = 16.0
W_EI = 12.0
W_IE = 15.0
W_II = 3.0
A_SIGMA = 1.3
