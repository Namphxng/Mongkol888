"""v4 Step 4.4 (imbalance): e048 settings (tuned LightGBM + TE six combos) with LightGBM class weighting
(is_unbalance), 10 fold seeds, paired with e048."""
from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exps.e5_old_lgb_tuned2_te import PARAMS, build_features  # noqa: F401

FOLD_SEEDS = tuple(range(10))
PARAMS = dict(PARAMS, is_unbalance=True)
