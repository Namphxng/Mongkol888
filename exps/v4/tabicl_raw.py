"""v4: TabICL (v2 checkpoint) on the 25 raw columns, the view that added to C06 in AiHackv2 (e162, 0.65198 with
8 views on a whole-fold context); here 3 contexts of about 18k rows x 4 views per fold (Mac memory), fold seed 0."""
from exp_base import raw_features as build_features  # noqa: F401
from exp_base import CAT_COLS

MODEL = "tabicl"
DEVICE = "cpu"
PARAMS = dict(n_estimators=4, contexts=3)
CATEGORICAL = [c for c in CAT_COLS if c != "ID"]
FOLD_SEEDS = (0,)
