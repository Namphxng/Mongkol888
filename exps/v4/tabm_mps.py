"""v4 neural member: TabM (pytabkit D defaults) on the 78 v3 features, on the Mac's GPU (MPS)."""
from exp_base import CAT_COLS, build_features  # noqa: F401

MODEL = "tabm"
DEVICE = "gpu"
PARAMS = dict(device="mps")
CATEGORICAL = CAT_COLS
