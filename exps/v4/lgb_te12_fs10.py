"""v4 Step 4 (EDA segments): tuned LightGBM + TE (e048 settings) with six more target-encoded pairs, the top
pairwise segments of the EDA scan (found on fold seeds 0-1, confirmed on seed 2); 10 fold seeds, paired with e048.
Binned money columns are encoded as decile codes added to the features."""
import pandas as pd

from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exp_base import TE6, sel53_features, build_features as base_features

FOLD_SEEDS = tuple(range(10))
TARGET_ENCODE = TE6 + [
    ("Residence Type", "Declared Number of Borrowings"),
    ("Residence Ownership Status", "Declared Number of Borrowings"),
    ("Company Size Category", "Business Entity Type"),
    ("Application Channel", "Residence Type"),
    ("Residence Type", "inc_c_bor_q"),
    ("Insurance Type", "inc_clean_q"),
]


def build_features(train, test):
    X, Xt = sel53_features(train, test)
    F, Ft = base_features(train, test)
    al = pd.concat([F, Ft], ignore_index=True)
    for c in ("inc_c_bor", "inc_clean"):
        q = pd.qcut(al[c].rank(method="first"), 10, labels=False).fillna(-1).astype(int)  # label-free deciles; -1 = missing
        X[c + "_q"], Xt[c + "_q"] = q.iloc[:len(F)].values, q.iloc[len(F):].values
    return X, Xt
