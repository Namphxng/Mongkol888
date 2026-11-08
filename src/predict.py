"""Average each model's fold predictions on test and write one submission per model plus an ensemble.

Usage: python -m src.predict              # all models
       python -m src.predict lgbm xgb     # a subset (ensemble = mean of these)
"""
import sys

import joblib
import numpy as np
import pandas as pd

from src.data import ID_COL, MODEL_DIR, SUB_DIR, TARGET, feature_cols, load_submission_template, load_test
from src.models import MODELS, STACK_PATH, WEIGHTS, stack_features


def to_submission(template: pd.DataFrame, ids: pd.Series, preds: np.ndarray) -> pd.DataFrame:
    """Align predictions to the template by ID so its row order is preserved."""
    out = template.copy()
    out[TARGET] = template[ID_COL].map(pd.Series(preds, index=ids.values))
    assert out[TARGET].notna().all(), "some template IDs have no prediction"
    return out


def main(names: list[str]) -> None:
    test = load_test()
    template = load_submission_template()
    X = test[feature_cols(test)]
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    all_preds = []
    for name in names:
        paths = sorted((MODEL_DIR / name).glob("fold*.joblib"))
        assert paths, f"no saved models for {name!r}; run `python -m src.train {name}` first"
        preds = np.mean([joblib.load(p).predict_proba(X)[:, 1] for p in paths], axis=0)
        all_preds.append(preds)
        to_submission(template, test[ID_COL], preds).to_csv(SUB_DIR / f"submission_{name}.csv", index=False)
        print(f"wrote submission_{name}.csv (mean of {len(paths)} fold/seed models)")

    ensemble = np.average(all_preds, axis=0, weights=[WEIGHTS[n] for n in names])
    to_submission(template, test[ID_COL], ensemble).to_csv(SUB_DIR / "submission_ensemble.csv", index=False)
    print(f"wrote submission_ensemble.csv (weighted {', '.join(f'{n}×{WEIGHTS[n]}' for n in names)})")

    if set(MODELS) <= set(names) and STACK_PATH.exists():
        stack = joblib.load(STACK_PATH).predict_proba(stack_features(pd.DataFrame(dict(zip(names, all_preds)))))[:, 1]
        to_submission(template, test[ID_COL], stack).to_csv(SUB_DIR / "submission_stack.csv", index=False)
        print("wrote submission_stack.csv (logistic regression on all models' predictions)")


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
