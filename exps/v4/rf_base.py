"""v4 other-model member: sklearn rf on the 78 v3 features (codes as numbers / native cats for hgb)."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "rf"
DEVICE = "cpu"
PARAMS = {}
CATEGORICAL = CAT_COLS
FOLD_SEEDS = tuple(range(10))
