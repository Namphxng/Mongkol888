"""Shared pieces for experiment files: the 78 v3 features (PLAN.md feature rule) and the baseline LightGBM settings."""
from features import CAT_COLS, TARGET, build  # noqa: F401

LGB_BASE = {
    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.01, "num_leaves": 15,
    "min_child_samples": 100, "feature_fraction": 0.4, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 10, "cat_smooth": 50, "cat_l2": 20, "min_data_per_group": 200, "max_cat_to_onehot": 8,
}


def build_features(train, test):
    """All 78 v3 features. train comes WITHOUT the target column."""
    train = train.assign(**{TARGET: 0})  # features.build expects the column; it is never used
    X, _, Xt = build(train, test, "v3")
    return X, Xt


# the 53 features kept by the old null-importance selection (Hacker/params/feature_rank.csv); used only to
# re-score the inherited tuned members honestly, never for new families (PLAN.md feature rule)
SEL53 = [
    'Declared Number of Borrowings', 'Business Entity Type', 'Residence Ownership Status', 'bor_round',
    'Marital Status', 'Application Channel', 'Driver Licence Number Available',
    'Home Phone Number Available', 'phones', 'Employment Type Category', 'Residence Type', 'Insurance Type',
    'age_years', 'Age (in months)', 'res_mod12', 'Desired Credit Limit', 'Insura_Busine_freq', 'inc_clean',
    'Age (in months)_freq', 'inc_c_bor', 'bor_per_loan', 'bor_inc', 'Number of Dependent Children',
    'Company Size Category', 'Reside_Reside_freq', 'Gender', 'Declared Annual Income',
    'Declared Borrowing Amount', 'inc_c_cap', 'res_eq_age', 'lim_bor', 'rent_clean', 'sig_count',
    'Number of Dependents', 'Payday', 'inc_round100k', 'Applic_Gender_freq', 'age_at_move', 'totdebt_inc',
    'inc_c_lim', 'Declared Annual Income_freq', 'Industry Category', 'Declared Borrowing Amount_freq',
    'Desired Credit Limit_freq', 'Employ_Compan_freq', 'lim_inc', 'Residence Period (in months)',
    'Occupation Category', 'Residence Period (in months)_freq', 'dow', 'month', 'birth_month',
    'kids_minus_dep',
]
# the six target-encoded combinations of the old TE runs (Hacker/src/experiment.py TE_GROUPS)
TE6 = [
    ("Occupation Category", "Industry Category", "Employment Type Category", "Insurance Type",
     "Company Size Category", "Business Entity Type"),
    ("Industry Category", "Company Size Category", "Business Entity Type", "Payday", "Insurance Type"),
    ("Occupation Category", "Industry Category"),
    ("Residence Type", "Residence Ownership Status", "Marital Status", "Gender"),
    ("Application Channel", "age_years", "Gender"),
    ("Declared Number of Borrowings", "Desired Credit Limit", "Application Channel"),
]


def sel53_features(train, test):
    X, Xt = build_features(train, test)
    return X[SEL53], Xt[SEL53]


def old_params(name):
    """Tuned settings from Hacker/params/<name>.json, without the bookkeeping keys."""
    import json
    from pathlib import Path
    p = json.loads((Path(__file__).resolve().parents[1] / "v2" / "params" / f"{name}.json").read_text())
    p.pop("iters", None)
    p.pop("auc", None)
    return p


def raw_features(train, test):
    """The 25 raw columns (no ID)."""
    cols = [c for c in train.columns if c != "ID"]
    return train[cols].copy(), test[cols].copy()


def with_dae(train, test, dae, base="v3", n_pcs=64):
    """Base features plus the first n_pcs principal components of a DAE's activations (label-free; src/dae.py)."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    X, Xt = (build_features if base == "v3" else raw_features)(train, test)
    pcs = np.load(Path(__file__).resolve().parents[1] / "cache" / f"dae_{dae}_pca.npy")[:, :n_pcs]
    cols = [f"{dae}_pc{i}" for i in range(pcs.shape[1])]
    n = len(X)
    X = pd.concat([X.reset_index(drop=True), pd.DataFrame(pcs[:n], columns=cols)], axis=1)
    Xt = pd.concat([Xt.reset_index(drop=True), pd.DataFrame(pcs[n:], columns=cols)], axis=1)
    return X, Xt
