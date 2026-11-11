"""E5 wide ensemble, raw-feature view: LightGBM on the 25 raw columns with code columns left as plain numbers
(coarser splits than categorical ones; AiHack e033 used this view)."""
MODEL = "lgb"
DEVICE = "cpu"
PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15,
          "min_child_samples": 100, "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 10.0}
ES_ROUNDS = 200
CATEGORICAL = []


def build_features(train, test):
    cols = [c for c in train.columns if c != "ID"]
    return train[cols].copy(), test[cols].copy()
