import numpy as np
import pandas as pd

from src.data import RAW_DIR, TARGET, add_features
from src.predict import to_submission


def test_features_stay_finite_for_zero_income_and_zero_loans():
    row = pd.read_csv(RAW_DIR / "test_without_gt.csv", nrows=1)
    row[["Declared Annual Income", "Declared Borrowing Amount", "Declared Number of Borrowings"]] = 0
    new = add_features(row).drop(columns=row.columns)
    assert np.isfinite(new.to_numpy(dtype=float)).all()


def test_submission_follows_template_order_not_test_order():
    template = pd.DataFrame({"ID": [3, 1, 2], TARGET: 0.0})
    ids = pd.Series([1, 2, 3])
    out = to_submission(template, ids, np.array([0.1, 0.2, 0.3]))
    assert out["ID"].tolist() == [3, 1, 2]
    assert out[TARGET].tolist() == [0.3, 0.1, 0.2]


def test_count_features_cover_every_train_and_test_row():
    from src.data import COUNT_COLS, load_test, load_train
    for df in (load_train(), load_test()):
        counts = df[[f"cnt_{c}" for c in COUNT_COLS]]
        assert counts.notna().all().all() and (counts >= 1).all().all()
