"""Paths, column constants and loaders for the AIFUL default-prediction competition."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SUB_DIR = ROOT / "data" / "submissions"
MODEL_DIR = ROOT / "models"

ID_COL = "ID"
TARGET = "12-Month Default Flag"
# Integer-coded nominal columns (see data_dictionary_customers.xlsx); everything else is numeric.
CAT_COLS = [
    "Application Channel",
    "Occupation Category",
    "Industry Category",
    "Employment Type Category",
    "Insurance Type",
    "Company Size Category",
    "Business Entity Type",
    "Residence Type",
    "Residence Ownership Status",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise ratios. Nothing is fitted, so train and test get identical treatment with no leakage."""
    d = df.copy()
    income = d["Declared Annual Income"].clip(lower=1)
    borrow = d["Declared Borrowing Amount"]
    limit = d["Desired Credit Limit"]
    d["borrow_to_income"] = borrow / income
    d["limit_to_income"] = limit / income
    d["rent_to_income"] = d["Rent Burden"] * 12 / income
    d["debt_plus_limit_to_income"] = (borrow + limit) / income
    d["borrow_per_loan"] = borrow / d["Declared Number of Borrowings"].clip(lower=1)
    d["limit_to_borrow"] = limit / (borrow + 1)
    d["income_per_dependent"] = d["Declared Annual Income"] / (d["Number of Dependents"] + 1)
    d["other_dependents"] = d["Number of Dependents"] - d["Number of Dependent Children"]
    d["residence_to_age"] = d["Residence Period (in months)"] / d["Age (in months)"]
    d["contacts_provided"] = d[[
        "Home Phone Number Available", "Mobile Phone Number Available",
        "Employer Phone Number Available", "Driver Licence Number Available",
    ]].sum(axis=1)
    return d


# Numeric columns that get a count feature: how often each value occurs across train + test.
COUNT_COLS = [
    "Age (in months)", "Residence Period (in months)", "Declared Annual Income", "Payday",
    "Declared Number of Borrowings", "Declared Borrowing Amount", "Desired Credit Limit", "Rent Burden",
    "Number of Dependents", "Number of Dependent Children",
]
TRAIN_CSV, TEST_CSV = "train_dataset.csv", "test_without_gt.csv"


def _load(name: str) -> pd.DataFrame:
    """Counts use train + test features (never the target), so test rows sharpen the frequency estimates."""
    both = pd.concat([pd.read_csv(RAW_DIR / TRAIN_CSV), pd.read_csv(RAW_DIR / TEST_CSV)])
    d = add_features(pd.read_csv(RAW_DIR / name))
    for c in COUNT_COLS:
        d[f"cnt_{c}"] = d[c].map(both[c].value_counts())
    return d


def load_train() -> pd.DataFrame:
    return _load(TRAIN_CSV)


def load_test() -> pd.DataFrame:
    return _load(TEST_CSV)


def load_submission_template() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "submission_template_for_test.csv")


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID_COL, TARGET)]
