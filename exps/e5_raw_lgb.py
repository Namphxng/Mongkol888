"""E5 wide ensemble, raw-feature view: LightGBM on the 25 raw columns only (code columns as categories).

Why: in the first nested blend the AiHack raw-feature models (a different feature view from the engineered v3
set) took 14% of the weight. This rebuilds that view under the honest v3 harness."""
from exp_base import CAT_COLS

MODEL = "lgb"
DEVICE = "cpu"
PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 19,
          "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.77, "bagging_freq": 1,
          "lambda_l2": 3.0, "min_gain_to_split": 0.18, "cat_smooth": 10, "cat_l2": 30, "min_data_per_group": 100,
          "max_cat_to_onehot": 8}
ES_ROUNDS = 200
CATEGORICAL = CAT_COLS


def build_features(train, test):
    cols = [c for c in train.columns if c != "ID"]
    return train[cols].copy(), test[cols].copy()
