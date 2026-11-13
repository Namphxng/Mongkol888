"""v4: exps/e5_lgb_rand0.py with 20 folds x 5 fold seeds (each model trained on 95% of the rows); LightGBM random setting 0 (e055)."""
from exps.e5_lgb_rand0 import *  # noqa: F401,F403
from exps.e5_lgb_rand0 import build_features  # noqa: F401

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 20
