"""5-fold CV training. Saves every fold model and the out-of-fold predictions.

Usage: python -m src.train              # all models
       python -m src.train lgbm xgb     # a subset
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import ID_COL, MODEL_DIR, TARGET, feature_cols, load_train
from src.models import MODELS, SEED, WEIGHTS, build, fit

N_FOLDS = 5
N_SEEDS = 3  # models per fold, each with a different random seed; their predictions are averaged


def main(names: list[str]) -> None:
    train = load_train()
    X, y = train[feature_cols(train)], train[TARGET]
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y))

    MODEL_DIR.mkdir(exist_ok=True)
    oof_path = MODEL_DIR / "oof.csv"
    # Keep other models' OOF columns so the ensemble score covers everything trained so far.
    oof = pd.read_csv(oof_path) if oof_path.exists() else train[[ID_COL]].copy()

    for name in names:
        # predict.py loads every file matching this pattern, so stale ones from older runs must go.
        for old in MODEL_DIR.glob(f"{name}_fold*.joblib"):
            old.unlink()
        pred = np.zeros(len(train))
        for i, (tr, va) in enumerate(folds):
            for k in range(N_SEEDS):
                model = fit(name, build(name, SEED + k), X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
                pred[va] += model.predict_proba(X.iloc[va])[:, 1] / N_SEEDS
                joblib.dump(model, MODEL_DIR / f"{name}_fold{i}_seed{k}.joblib")
            print(f"{name} fold {i}: AUC {roc_auc_score(y.iloc[va], pred[va]):.5f}")
        oof[name] = pred
    oof.to_csv(oof_path, index=False)

    print("\nOOF AUC")
    model_cols = [c for c in oof.columns if c != ID_COL]
    for c in model_cols:
        print(f"  {c:<10} {roc_auc_score(y, oof[c]):.5f}")
    blend = np.average(oof[model_cols], axis=1, weights=[WEIGHTS[c] for c in model_cols])
    print(f"  {'ensemble':<10} {roc_auc_score(y, blend):.5f}")


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
