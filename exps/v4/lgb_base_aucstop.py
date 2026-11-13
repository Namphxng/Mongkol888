"""v4 Step 4.4 control: e001 baseline LightGBM with early stopping on AUC instead of log-loss, fold seeds 0-2
(the paired reference for lgb_base_unbal_aucstop)."""
from experiment import BAG, CATEGORICAL, ES_ROUNDS, MODEL, PARAMS, TARGET_ENCODE, build_features  # noqa: F401

FOLD_SEEDS = (0, 1, 2)
PARAMS = dict(PARAMS, metric="auc")
