"""E3 DAE-feature GBM: CatBoost GPU (random setting 1) on 78 v3 features + 64 dae1 components."""
from exp_base import CAT_COLS, with_dae  # noqa: F401

MODEL = "cat"
DEVICE = "gpu"
PARAMS = {
    "task_type": "GPU",
    "learning_rate": 0.05,
    "eval_metric": "Logloss",
    "thread_count": 4,
    "depth": 6,
    "l2_leaf_reg": 4.55,
    "random_strength": 3.06,
    "bagging_temperature": 0.01,
    "border_count": 64,
    "one_hot_max_size": 10
}
ES_ROUNDS = 200
CATEGORICAL = CAT_COLS


def build_features(train, test):
    return with_dae(train, test, "dae1", base="v3")
