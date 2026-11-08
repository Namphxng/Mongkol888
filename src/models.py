"""Model definitions. Add a model by adding a branch to build() (and to fit() if it needs eval data)."""
import lightgbm as lgb
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from xgboost import XGBClassifier

from src.data import CAT_COLS, MODEL_DIR

SEED = 42
MODELS = ["logreg", "lgbm", "xgb", "catboost"]
# Ensemble weights, picked by greedy selection on OOF predictions. logreg adds nothing once the boosters are in.
WEIGHTS = {"logreg": 0, "lgbm": 3, "xgb": 1, "catboost": 1}
STACK_PATH = MODEL_DIR / "stack_logreg.joblib"


def stack_features(preds: pd.DataFrame):
    """Logits of each model's probability, in MODELS order: the stack meta-model's input."""
    return logit(preds[MODELS].clip(1e-6, 1 - 1e-6))


def build(name: str, seed: int = SEED):
    if name == "logreg":
        pre = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
            # Quantile scaling: money columns have extreme outliers (e.g. ¥94.8bn income) that wreck plain z-scores.
            remainder=QuantileTransformer(output_distribution="normal", random_state=seed),
        )
        return make_pipeline(pre, LogisticRegression(C=0.1, max_iter=2000))
    if name == "lgbm":
        return lgb.LGBMClassifier(
            # Wide trees but heavy regularisation: beat both smaller trees and extra_trees in CV.
            n_estimators=5000, learning_rate=0.01, num_leaves=63, min_child_samples=1000,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=30.0,
            random_state=seed, verbose=-1,
        )
    if name == "xgb":
        # Optuna (40 trials), re-checked on unseen fold seeds: +0.0007 over depth 5 / lambda 10.
        return XGBClassifier(
            n_estimators=8000, learning_rate=0.01, max_depth=4, min_child_weight=15.9,
            subsample=0.535, colsample_bytree=0.489, colsample_bynode=0.859, reg_lambda=0.478, reg_alpha=12.66,
            gamma=2.39, max_bin=128, tree_method="hist",
            eval_metric="auc", early_stopping_rounds=300, random_state=seed,
        )
    if name == "catboost":
        # Optuna (25 trials), re-checked on unseen fold seeds: +0.0019 over depth 6 / l2 10.
        return CatBoostClassifier(
            iterations=8000, learning_rate=0.03, depth=6, l2_leaf_reg=64.8, random_strength=6.15,
            bootstrap_type="Bayesian", bagging_temperature=0.91, border_count=254, one_hot_max_size=2, rsm=0.58,
            eval_metric="AUC", early_stopping_rounds=300, cat_features=CAT_COLS, random_seed=seed, verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def fit(name: str, model, X_tr, y_tr, X_va, y_va):
    """Fit with early stopping on the validation fold for the boosters."""
    if name == "logreg":
        return model.fit(X_tr, y_tr)
    if name == "lgbm":
        return model.fit(
            X_tr, y_tr, eval_X=X_va, eval_y=y_va, eval_metric="auc",
            categorical_feature=CAT_COLS, callbacks=[lgb.early_stopping(200, verbose=False)],
        )
    return model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
