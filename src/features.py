"""Shared data loading and feature engineering for the AIFUL 12-month default model."""
import paths  # noqa: F401  (switches to the project root)
import numpy as np
import pandas as pd

TARGET = "12-Month Default Flag"
CAT_COLS = [
    "Application Channel", "Gender", "Marital Status", "Occupation Category",
    "Industry Category", "Employment Type Category", "Insurance Type",
    "Company Size Category", "Business Entity Type", "Residence Type",
    "Residence Ownership Status",
]


def load():
    tr = pd.read_csv("data/train_dataset.csv")
    te = pd.read_csv("data/test_without_gt.csv")
    return tr, te


def build(tr, te, level="full"):
    """Return (X_train, y, X_test). Features are computed on train+test together
    (only unsupervised stats such as counts; no target is used here)."""
    y = tr[TARGET].values
    al = pd.concat([tr.drop(columns=[TARGET]), te], ignore_index=True)
    f = al.drop(columns=["ID"]).copy()
    if level == "raw":
        return f.iloc[: len(tr)].reset_index(drop=True), y, f.iloc[len(tr):].reset_index(drop=True)

    inc = al["Declared Annual Income"].astype(float)
    bor = al["Declared Borrowing Amount"].astype(float)
    lim = al["Desired Credit Limit"].astype(float)
    rent = al["Rent Burden"].astype(float)
    age = al["Age (in months)"].astype(float)
    res = al["Residence Period (in months)"].astype(float)
    nb = al["Declared Number of Borrowings"].astype(float)
    dep = al["Number of Dependents"].astype(float)

    # ID encodes application day + sequence number within the day
    day = al["ID"] // 10000
    seq = al["ID"] % 10000
    f["day"] = day - day.min()
    f["dow"] = day % 7
    f["seq"] = seq
    day_n = day.map(day.value_counts())
    f["day_count"] = day_n
    f["seq_frac"] = seq / day.map(al.groupby(day)["ID"].apply(lambda s: (s % 10000).max()))
    # day part is a SAS date (days since 1960-01-01): 21185 = 2018-01-01
    date = pd.to_datetime("1960-01-01") + pd.to_timedelta(day, unit="D")
    f["month"] = date.dt.month.values
    dom = date.dt.day.values
    dim = date.dt.days_in_month.values
    pay = al["Payday"].clip(1, 31).values
    f["dom"] = dom
    f["days_to_payday"] = (pay - dom) % dim
    f["days_since_payday"] = (dom - pay) % dim
    f["birth_month"] = ((date.dt.month.values - 1 - al["Age (in months)"].values) % 12)

    # cleaned money values: undo likely unit-entry mistakes
    inc_c = inc.where(inc < 1e8, inc / 10000)
    rent_c = rent.where(~rent.between(1, 9999), rent * 10)
    rent_c = rent_c.where(rent_c < 1e6, np.nan)
    bor_c = bor.where(bor < 1e8, bor / 10000)
    f["inc_clean"] = inc_c
    f["rent_clean"] = rent_c
    f["inc_c_bor"] = bor_c / inc_c.replace(0, np.nan)
    f["inc_c_lim"] = lim / inc_c.replace(0, np.nan)
    f["inc_c_rent"] = rent_c * 12 / inc_c.replace(0, np.nan)
    f["inc_c_debt"] = (bor_c + lim + rent_c.fillna(0) * 12) / inc_c.replace(0, np.nan)
    f["inc_c_cap"] = inc_c / 3 - bor_c - lim  # room under Japan's 1/3-of-income lending cap
    f["age_years"] = (age // 12).astype(int)

    # ratios
    inc_safe = inc.replace(0, np.nan)
    f["bor_inc"] = bor / inc_safe
    f["lim_inc"] = lim / inc_safe
    f["totdebt_inc"] = (bor + lim) / inc_safe
    f["rent_inc"] = rent * 12 / inc_safe
    f["bor_per_loan"] = bor / nb.replace(0, np.nan)
    f["lim_bor"] = lim / bor.replace(0, np.nan)
    f["res_age"] = res / age
    f["age_at_move"] = age - res
    f["inc_per_dep"] = inc / (dep + 1)
    f["disposable"] = inc / 12 - rent - bor * 0.03
    f["kids_minus_dep"] = dep - al["Number of Dependent Children"]
    f["phones"] = al[["Home Phone Number Available", "Mobile Phone Number Available",
                      "Employer Phone Number Available", "Driver Licence Number Available"]].sum(axis=1)

    # data-entry quality flags (round numbers, implausible magnitudes)
    f["inc_round100k"] = (inc % 100000 == 0).astype(int)
    f["inc_round1m"] = (inc % 1000000 == 0).astype(int)
    f["inc_zero"] = (inc == 0).astype(int)
    f["inc_huge"] = (inc > 3e7).astype(int)
    f["inc_tiny"] = ((inc > 0) & (inc < 5e5)).astype(int)
    f["bor_round"] = (bor % 100000 == 0).astype(int)
    f["rent_round"] = (rent % 10000 == 0).astype(int)
    f["rent_huge"] = (rent > 5e5).astype(int)
    f["res_eq_age"] = (res >= age - 12).astype(int)
    f["res_mod12"] = (res % 12 == 0).astype(int)
    f["age_mod12"] = (age % 12).astype(int)

    # frequency encodings (how common the exact value is)
    for c in ["Declared Annual Income", "Declared Borrowing Amount", "Desired Credit Limit",
              "Rent Burden", "Residence Period (in months)", "Age (in months)"]:
        f[c + "_freq"] = al[c].map(al[c].value_counts())

    # category combos as frequency
    combos = [
        ("Occupation Category", "Industry Category"),
        ("Employment Type Category", "Company Size Category"),
        ("Residence Type", "Residence Ownership Status"),
        ("Application Channel", "Gender"),
        ("Insurance Type", "Business Entity Type"),
    ]
    for a, b in combos:
        k = al[a].astype(str) + "_" + al[b].astype(str)
        f[f"{a[:6]}_{b[:6]}_freq"] = k.map(k.value_counts())

    # profile duplicates: same applicant-like signature appearing multiple times
    sig_cols = ["Gender", "Marital Status", "Occupation Category", "Industry Category",
                "Employment Type Category", "Company Size Category", "Declared Annual Income",
                "Residence Type", "Payday"]
    sig = al[sig_cols].astype(str).agg("|".join, axis=1)
    f["sig_count"] = sig.map(sig.value_counts())
    if level == "v3":
        return f.iloc[: len(tr)].reset_index(drop=True), y, f.iloc[len(tr):].reset_index(drop=True)

    # v4: rarity of whole profiles + consistency between related answers
    profiles = {
        "job": ["Occupation Category", "Industry Category", "Employment Type Category",
                "Insurance Type", "Company Size Category", "Business Entity Type"],
        "home": ["Residence Type", "Residence Ownership Status"],
        "family": ["Gender", "Marital Status", "Number of Dependents", "Number of Dependent Children"],
        "contact": ["Home Phone Number Available", "Mobile Phone Number Available",
                    "Employer Phone Number Available", "Driver Licence Number Available"],
        "loan": ["Declared Number of Borrowings", "Declared Borrowing Amount", "Desired Credit Limit"],
    }
    for n, cols in profiles.items():
        k = al[cols].astype(str).agg("|".join, axis=1)
        f[f"prof_{n}_freq"] = k.map(k.value_counts())
    k = (al["Residence Type"].astype(str) + "|" + (rent > 0).astype(str) + "|" +
         (al["Age (in months)"] // 60).astype(str))
    f["prof_homeage_freq"] = k.map(k.value_counts())
    emp, ins = al["Employment Type Category"], al["Insurance Type"]
    f["emp_no_social_ins"] = (emp.isin([1, 3, 7]) & (ins != 1)).astype(int)
    f["owner_pays_rent"] = (al["Residence Type"].isin([1, 2]) & (rent > 0)).astype(int)
    f["renter_no_rent"] = (al["Residence Type"].isin([3, 4, 5]) & (rent == 0)).astype(int)
    f["single_with_kids"] = ((al["Marital Status"] == 1) & (al["Number of Dependent Children"] > 0)).astype(int)
    f["married_no_dep"] = ((al["Marital Status"] == 2) & (dep == 0)).astype(int)
    f["young_owner"] = ((age < 360) & al["Residence Ownership Status"].isin([1, 2])).astype(int)
    f["loans_no_amount"] = ((nb > 0) & (bor == 0)).astype(int)
    f["amount_no_loans"] = ((nb == 0) & (bor > 0)).astype(int)
    # where the applicant sits relative to peers of similar age / job
    for grp_name, grp in [("ageyr", al["Age (in months)"] // 12),
                          ("occ", al["Occupation Category"]),
                          ("size", al["Company Size Category"])]:
        med = inc_c.groupby(grp).transform("median")
        f[f"inc_vs_{grp_name}"] = inc_c / med.replace(0, np.nan)
    f["lim_vs_inc_peers"] = lim / lim.groupby(pd.qcut(inc_c, 20, duplicates="drop")).transform("median")

    Xtr = f.iloc[: len(tr)].reset_index(drop=True)
    Xte = f.iloc[len(tr):].reset_index(drop=True)
    return Xtr, y, Xte
