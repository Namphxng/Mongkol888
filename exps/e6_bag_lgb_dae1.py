"""Seed-bagged copy (BAG = 3) of exps/e3_lgb_dae1.py. E3 (a): baseline LightGBM (e001 settings, 78 v3 features) + the first 64 principal components of the
activations of DAE "dae1" (src/dae.py; label-free, fitted on train + test)."""
from pathlib import Path

import numpy as np
import pandas as pd

from exp_base import CAT_COLS, LGB_BASE  # noqa: F401
from exp_base import build_features as base_features

DAE = "dae1"
MODEL = "lgb"
DEVICE = "cpu"
PARAMS = dict(LGB_BASE)
ES_ROUNDS = 300
CATEGORICAL = CAT_COLS


def build_features(train, test):
    X, Xt = base_features(train, test)
    pcs = np.load(Path(__file__).resolve().parents[1] / "cache" / f"dae_{DAE}_pca.npy")
    cols = [f"{DAE}_pc{i}" for i in range(pcs.shape[1])]
    n = len(X)
    X = pd.concat([X.reset_index(drop=True), pd.DataFrame(pcs[:n], columns=cols)], axis=1)
    Xt = pd.concat([Xt.reset_index(drop=True), pd.DataFrame(pcs[n:], columns=cols)], axis=1)
    return X, Xt

BAG = 3
