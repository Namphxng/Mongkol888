"""Seed-bagged copy (BAG = 3) of exps/e3_lgb_dae1_c.py. E3 DAE-feature GBM: LightGBM (random setting 7) on 78 v3 features + 64 dae1 components."""
from exp_base import CAT_COLS, with_dae  # noqa: F401

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_child_samples": 400,
    "feature_fraction": 0.377,
    "bagging_fraction": 0.624,
    "bagging_freq": 1,
    "lambda_l2": 1.85,
    "min_gain_to_split": 0.0,
    "path_smooth": 20.0,
    "max_depth": 8,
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
