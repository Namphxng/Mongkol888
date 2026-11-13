"""v4 Step 2 (AutoML-style neural member): RealMLP (pytabkit, tuned defaults) on the 78 v3 features."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "realmlp"
DEVICE = "cpu"
PARAMS = {}
CATEGORICAL = CAT_COLS
