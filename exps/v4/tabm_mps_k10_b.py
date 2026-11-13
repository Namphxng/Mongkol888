"""v4: exps/v4/tabm_mps.py with 10 folds x fold seeds 5-9 (more rows per network, more averaging)."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "tabm"
DEVICE = "gpu"
PARAMS = dict(device="mps")
CATEGORICAL = CAT_COLS
FOLD_SEEDS = tuple(range(5, 10))
N_FOLDS = 10
