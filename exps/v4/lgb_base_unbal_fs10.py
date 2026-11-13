"""v4 Step 4.4 (imbalance), as PLAN states it: e001/e042 baseline LightGBM with is_unbalance, 10 fold seeds,
paired with e044 (the same baseline over the same 10 fold seeds)."""
from experiment import BAG, CATEGORICAL, ES_ROUNDS, MODEL, PARAMS, TARGET_ENCODE, build_features  # noqa: F401

FOLD_SEEDS = tuple(range(10))
PARAMS = dict(PARAMS, is_unbalance=True)
