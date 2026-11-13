"""v4: exps/e3_lgb_dae1_c.py with 20 folds x 5 fold seeds (each model trained on 95% of the rows); LightGBM rand7 + dae1 components (e052)."""
from exps.e3_lgb_dae1_c import *  # noqa: F401,F403
from exps.e3_lgb_dae1_c import build_features  # noqa: F401

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 20
