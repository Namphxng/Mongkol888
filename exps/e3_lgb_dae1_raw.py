"""E3 DAE-feature GBM: LightGBM (baseline settings) on the 25 raw columns + 64 dae1 components, no engineered features."""
from exp_base import CAT_COLS, LGB_BASE, with_dae  # noqa: F401

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = dict(LGB_BASE)
ES_ROUNDS = 300
CATEGORICAL = CAT_COLS


def build_features(train, test):
    return with_dae(train, test, "dae1", base="raw")
