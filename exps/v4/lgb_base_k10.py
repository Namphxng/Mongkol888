"""v4: e001 baseline LightGBM with 10 folds x 5 fold seeds (50 fold models, each trained on 90% of the rows)."""
from experiment import BAG, CATEGORICAL, ES_ROUNDS, MODEL, PARAMS, TARGET_ENCODE, build_features  # noqa: F401

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 10
