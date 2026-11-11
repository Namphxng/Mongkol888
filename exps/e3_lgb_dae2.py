"""E3 DAE-feature GBM: LightGBM (baseline settings) on 78 v3 features + 64 dae2 components."""
from exp_base import CAT_COLS, LGB_BASE, with_dae  # noqa: F401

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = dict(LGB_BASE)
ES_ROUNDS = 300
CATEGORICAL = CAT_COLS


def build_features(train, test):
    return with_dae(train, test, "dae2", base="v3")
