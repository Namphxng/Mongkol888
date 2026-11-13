"""v4 Step 4.2 (EDA segments, three-way): e048 settings plus six target-encoded triples, the top three-way
segments of the EDA scan whose gain over their best pair was found on fold seeds 0-1 and confirmed on seed 2;
binned columns are label-free quintile codes added to the features. 10 fold seeds, paired with e048."""
import pandas as pd

from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exp_base import TE6, sel53_features, build_features as base_features

FOLD_SEEDS = tuple(range(10))
TARGET_ENCODE = TE6 + [
    ("Insurance Type", "inc_clean_q5", "inc_c_bor_q5"),
    ("Marital Status", "Business Entity Type", "rent_clean_q5"),
    ("Marital Status", "Industry Category", "Business Entity Type"),
    ("Residence Ownership Status", "Declared Number of Borrowings", "age_years_q5"),
    ("Company Size Category", "Business Entity Type", "Residence Type"),
    ("Insurance Type", "Declared Number of Borrowings", "inc_c_bor_q5"),
]


def build_features(train, test):
    X, Xt = sel53_features(train, test)
    F, Ft = base_features(train, test)
    al = pd.concat([F, Ft], ignore_index=True)
    for c in ("inc_clean", "inc_c_bor", "rent_clean", "age_years"):
        q = pd.qcut(al[c].rank(method="first"), 5, labels=False).fillna(-1).astype(int)  # -1 = missing
        X[c + "_q5"], Xt[c + "_q5"] = q.iloc[:len(F)].values, q.iloc[len(F):].values
    for c in ("Marital Status", "Industry Category", "Business Entity Type", "Company Size Category",
              "Residence Type", "Residence Ownership Status", "Insurance Type", "Declared Number of Borrowings"):
        if c not in X:   # a triple column the 53-feature set dropped: carried only as a key, as codes
            X[c], Xt[c] = F[c].values, Ft[c].values
    return X, Xt
