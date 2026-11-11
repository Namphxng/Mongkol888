"""Seed-bagged copy (BAG = 3) of exps/e5_old_lgb_tuned2_te.py. E5 inherited member, re-scored honestly: the same LightGBM + in-fold target encoding of the six old combinations."""
from exp_base import CAT_COLS, LGB_BASE, SEL53, TE6, old_params, sel53_features  # noqa: F401

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = dict(LGB_BASE, **old_params("best_lgb_params_sel"), learning_rate=0.01)
ES_ROUNDS = 300
CATEGORICAL = [c for c in CAT_COLS if c in SEL53]
TARGET_ENCODE = TE6
TE_SMOOTHING = 30


def build_features(train, test):
    return sel53_features(train, test)

BAG = 3
