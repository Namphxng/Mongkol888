"""E0 baseline: untuned LightGBM on all 78 v3 features.

Settings match the old setup-A run `lgb_clean` (Hacker/src/experiment.py, model "lgb", FEAT=v3): same
parameters, same fold seeds, early stopping on log-loss with patience 300. The difference is honest early
stopping (a slice of the training fold, then refit at 1.1x rounds) instead of stopping on the scored fold.
Old peek CV 0.65458; measured honest equivalent 0.65430 (Hacker/oof/honest). Target: about 0.6543 +/- 0.001.
"""
from features import CAT_COLS, TARGET, build  # src/features.py, copied unchanged from Hacker/src

MODEL = "lgb"
PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.01,
    "num_leaves": 15,
    "min_child_samples": 100,
    "feature_fraction": 0.4,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "cat_smooth": 50,
    "cat_l2": 20,
    "min_data_per_group": 200,
    "max_cat_to_onehot": 8,
}
ES_ROUNDS = 300
TARGET_ENCODE = []
CATEGORICAL = CAT_COLS
BAG = 1


def build_features(train, test):
    """train: training rows WITHOUT the target column; test: test rows. Return (X_train, X_test)."""
    train = train.assign(**{TARGET: 0})  # features.build expects the column; it is never used
    X, _, Xt = build(train, test, "v3")
    return X, Xt
