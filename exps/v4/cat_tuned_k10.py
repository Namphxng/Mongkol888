"""v4: exps/e5_old_cat_tuned.py with 10 folds x 3 fold seeds (each model trained on 90% of the rows)."""
from exps.e5_old_cat_tuned import *  # noqa: F401,F403
from exps.e5_old_cat_tuned import build_features  # noqa: F401

FOLD_SEEDS = (0, 1, 2)
N_FOLDS = 10
