"""v4: exps/e3_lgb_dae1_b.py with 20 folds x 5 fold seeds (each model trained on 95% of the rows); LightGBM rand0 + dae1 components (e051)."""
from exps.e3_lgb_dae1_b import *  # noqa: F401,F403
from exps.e3_lgb_dae1_b import build_features  # noqa: F401

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 20
