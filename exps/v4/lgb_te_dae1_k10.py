"""v4: tuned LightGBM + TE six combos (e033 settings) with the 64 dae1 components added; 10 folds x 5 fold seeds."""
import numpy as np
import pandas as pd

from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exp_base import with_dae, SEL53

FOLD_SEEDS = tuple(range(5))
N_FOLDS = 10


def build_features(train, test):
    X, Xt = with_dae(train, test, "dae1", base="v3")
    keep = SEL53 + [c for c in X.columns if c.startswith("dae1_pc")]
    return X[keep], Xt[keep]
