"""v4 member: v2's scorecard logistic regression (lr_C0.02_b20): the 78 v3 features cut into 20 quantile bins
(label-free, train + test), one-hot, C 0.02. 10 folds x 10 fold seeds: it is fast."""
import numpy as np
import pandas as pd

from exp_base import CAT_COLS
from exp_base import build_features as base_features

MODEL = "logreg"
PARAMS = dict(C=0.02)
N_FOLDS = 10
FOLD_SEEDS = tuple(range(10))
NB = 20


def build_features(train, test):
    X, Xt = base_features(train, test)
    al = pd.concat([X, Xt], ignore_index=True)
    B = pd.DataFrame(index=al.index)
    for c in al.columns:
        v = al[c]
        if c in CAT_COLS or v.nunique() <= NB:
            B[c] = v.astype(str)
        else:
            q = np.unique(np.nanquantile(v, np.linspace(0, 1, NB + 1)[1:-1]))
            B[c] = np.where(v.isna(), -1, np.searchsorted(q, v.values, side="right")).astype(str)
    return B.iloc[:len(X)].reset_index(drop=True), B.iloc[len(X):].reset_index(drop=True)


CATEGORICAL = None  # every column is an object-dtype bin code
