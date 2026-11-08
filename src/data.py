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
# Category pairs whose combined value gets a count feature.
COMBO_PAIRS = [
    ("Occupation Category", "Industry Category"), ("Employment Type Category", "Company Size Category"),
    ("Residence Type", "Residence Ownership Status"), ("Application Channel", "Occupation Category"),
]
TRAIN_CSV, TEST_CSV = "train_dataset.csv", "test_without_gt.csv"
# ID = "2" + 4-digit day number + 4-digit sequence within the day. Day 1185..1549 spans one year (FY2018);
# this origin (+2 days vs counting from 2015-01-01) scored best in CV among offsets -1..+2.
DATE_ORIGIN = pd.Timestamp("2015-01-02")


def clean_money(df: pd.DataFrame) -> pd.DataFrame:
    """Fix unit-entry mistakes: rent over ¥1m was typed in thousands, income over ¥100m in units of ¥10,000."""
    d = df.copy()
    d["rent_fixed"] = (d["Rent Burden"] > 1_000_000).astype(int)
    d["income_fixed"] = (d["Declared Annual Income"] > 100_000_000).astype(int)
    d.loc[d["rent_fixed"] == 1, "Rent Burden"] //= 1000
    d.loc[d["income_fixed"] == 1, "Declared Annual Income"] //= 10_000
    d["income_tiny"] = (d["Declared Annual Income"] < 500_000).astype(int)
    return d


def date_features(df: pd.DataFrame, all_ids: pd.Series) -> pd.DataFrame:
    """Application date and order within the day, decoded from the ID; all_ids (train + test) gives daily volume."""
    day, seq = df[ID_COL] // 10_000 % 10_000, df[ID_COL] % 10_000
    date = DATE_ORIGIN + pd.to_timedelta(day, "D")
    dom, dim = date.dt.day, date.dt.days_in_month
    volume = day.map((all_ids // 10_000 % 10_000).value_counts())
    return pd.DataFrame({
        "app_day": day, "weekday": day % 7, "seq_in_day": seq, "daily_volume": volume, "seq_frac": seq / volume,
        "dom": dom, "month": date.dt.month,
        "days_to_payday": (df["Payday"] - dom) % dim, "days_since_payday": (dom - df["Payday"]) % dim,
        "birth_month": (date.dt.month - 1 - df["Age (in months)"] % 12) % 12,
    }, index=df.index)


def _load(name: str) -> pd.DataFrame:
    """Counts and daily volume use train + test features (never the target), so test rows sharpen the estimates."""
    both = pd.concat([pd.read_csv(RAW_DIR / TRAIN_CSV), pd.read_csv(RAW_DIR / TEST_CSV)])
    raw = pd.read_csv(RAW_DIR / name)
    d = add_features(clean_money(raw))
    for c in COUNT_COLS:
        d[f"cnt_{c}"] = raw[c].map(both[c].value_counts())
    d["age_at_move_in"] = d["Age (in months)"] - d["Residence Period (in months)"]
    d = pd.concat([d, date_features(raw, both[ID_COL])], axis=1)
    for a, b in COMBO_PAIRS:
        key = lambda x: x[a].astype(str) + "_" + x[b].astype(str)
        d[f"cnt_{a[:8]}_{b[:8]}"] = key(raw).map(key(both).value_counts())
    return d


def load_train() -> pd.DataFrame:
    return _load(TRAIN_CSV)


def load_test() -> pd.DataFrame:
    return _load(TEST_CSV)


def load_submission_template() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "submission_template_for_test.csv")


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID_COL, TARGET)]
