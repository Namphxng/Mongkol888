"""E5 wide ensemble, raw-feature view: CatBoost (GPU) on the 25 raw columns, code columns as categories
(AiHack e023 used this view with tuned settings; these are its settings at a GPU-friendly learning rate)."""
from exp_base import CAT_COLS

MODEL = "cat"
DEVICE = "gpu"
PARAMS = {"task_type": "GPU", "learning_rate": 0.05, "eval_metric": "Logloss", "thread_count": 4, "depth": 6,
          "l2_leaf_reg": 34.15, "random_strength": 1.12, "bagging_temperature": 1.04, "border_count": 32,
          "one_hot_max_size": 9}
ES_ROUNDS = 200
CATEGORICAL = CAT_COLS


def build_features(train, test):
    cols = [c for c in train.columns if c != "ID"]
    return train[cols].copy(), test[cols].copy()
