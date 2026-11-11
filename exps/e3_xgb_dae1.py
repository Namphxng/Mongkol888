"""E3 DAE-feature GBM: XGBoost GPU (random setting 2, the best random XGBoost) on 78 v3 features + 64 dae1 components."""
from exp_base import CAT_COLS, LGB_BASE, with_dae  # noqa: F401

MODEL = "xgb"
DEVICE = "gpu"
PARAMS = {
    "device": "cuda",
    "tree_method": "hist",
    "learning_rate": 0.02,
    "nthread": 4,
    "max_depth": 5,
    "min_child_weight": 50.0,
    "subsample": 0.738,
    "colsample_bytree": 0.538,
    "colsample_bylevel": 0.831,
    "reg_lambda": 0.39,
    "reg_alpha": 1.0,
    "gamma": 1.0,
    "max_cat_to_onehot": 8
}
ES_ROUNDS = 200
CATEGORICAL = CAT_COLS


def build_features(train, test):
    return with_dae(train, test, "dae1", base="v3")
