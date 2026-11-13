"""v4 Step 4.4 (imbalance): e001 baseline LightGBM with is_unbalance, early stopping on AUC (class weighting
inflates the probabilities, so log-loss stopping halts at round 1), fold seeds 0-2; paired with lgb_base_aucstop."""
from exps.v4.lgb_base_aucstop import *  # noqa: F401,F403
from exps.v4.lgb_base_aucstop import PARAMS, build_features  # noqa: F401

PARAMS = dict(PARAMS, is_unbalance=True)
