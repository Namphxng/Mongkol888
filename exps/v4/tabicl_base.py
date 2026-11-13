"""v4 Step 1: TabICL (v2 checkpoint) on the 78 v3 features, fold seed 0 only; each fold's training rows split
into 3 disjoint contexts of about 18k rows whose predictions are averaged (PLAN.md Step 1, context bagging)."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "tabicl"
DEVICE = "cpu"
PARAMS = dict(n_estimators=1, contexts=3)
CATEGORICAL = CAT_COLS
FOLD_SEEDS = (0,)
