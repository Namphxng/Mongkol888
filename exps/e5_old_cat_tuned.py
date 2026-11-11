"""E5 inherited member, re-scored honestly: old tuned CatBoost (best_cat_params, CPU) on the 53 selected features, lr 0.03."""
from exp_base import CAT_COLS, LGB_BASE, SEL53, TE6, old_params, sel53_features  # noqa: F401

MODEL = "cat"
DEVICE = "cpu"
PARAMS = dict(old_params("best_cat_params"), learning_rate=0.03, eval_metric="AUC")
ES_ROUNDS = 300
CATEGORICAL = [c for c in CAT_COLS if c in SEL53]
TARGET_ENCODE = []
TE_SMOOTHING = 30


def build_features(train, test):
    return sel53_features(train, test)
