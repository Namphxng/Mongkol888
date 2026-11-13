"""v4: exps/e5_old_lgb_tuned2_te.py with 10 folds x 5 fold seeds (each model trained on 90% of the rows)."""
from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exps.e5_old_lgb_tuned2_te import build_features  # noqa: F401

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 10
