"""v4: e001 baseline LightGBM averaged over 10 fold seeds (50 fold models per test row, 10 OOF models per train row)."""
from experiment import BAG, CATEGORICAL, ES_ROUNDS, MODEL, PARAMS, TARGET_ENCODE, build_features  # noqa: F401

FOLD_SEEDS = tuple(range(10))
