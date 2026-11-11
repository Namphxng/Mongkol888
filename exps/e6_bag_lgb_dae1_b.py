"""Seed-bagged copy (BAG = 3) of exps/e3_lgb_dae1_b.py. E3 DAE-feature GBM: LightGBM (random setting 0, the best random LightGBM) on 78 v3 features + 64 dae1 components."""
from exp_base import CAT_COLS, LGB_BASE, with_dae  # noqa: F401

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_child_samples": 100,
    "feature_fraction": 0.546,
    "bagging_fraction": 0.707,
    "bagging_freq": 1,
    "lambda_l2": 45.02,
    "min_gain_to_split": 0.5,
    "path_smooth": 0.0,
    "max_depth": -1,
    "cat_smooth": 50,
    "cat_l2": 20,
    "min_data_per_group": 200,
    "max_cat_to_onehot": 8
}
ES_ROUNDS = 200
CATEGORICAL = CAT_COLS


def build_features(train, test):
    return with_dae(train, test, "dae1", base="v3")

BAG = 3
