"""v4 Step 2 (AutoML-style neural member): TabM (pytabkit, tuned defaults) on the 78 v3 features."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "tabm"
DEVICE = "cpu"
PARAMS = {}
CATEGORICAL = CAT_COLS
