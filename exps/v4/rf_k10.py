"""v4: RandomForest, 10 folds x 10 fold seeds, larger leaves-per-split budget (min leaf 20, max_features 0.5)."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "rf"
DEVICE = "cpu"
PARAMS = dict(n_estimators=800, min_samples_leaf=20, max_features=0.5)
CATEGORICAL = CAT_COLS
FOLD_SEEDS = tuple(range(10))
N_FOLDS = 10
