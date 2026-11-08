# Mongkol888

Predicting 12-month loan default for AIFUL applicants (2018 originations), using only information available at application time. Binary classification, scored on **ROC AUC**.

- Train: 68,546 accounts, 25 features, ~9.7% default rate
- Test: 137,091 accounts, target withheld
- All features are integer-coded, with no missing values

This README describes the current version (**v6**). For earlier versions, every experiment tried and the ideas still open, see [EXPERIMENTS.md](EXPERIMENTS.md).

## Results (v6, 5-fold stratified CV, out-of-fold AUC)

| Model | CV AUC | Submission file |
|---|---|---|
| Logistic regression | 0.6375 | `submission_logreg.csv` |
| LightGBM | **0.6539** | `submission_lgbm.csv` |
| XGBoost | 0.6519 | `submission_xgb.csv` |
| CatBoost | 0.6511 | `submission_catboost.csv` |
| **Ensemble** (LightGBM×3, XGBoost×1, CatBoost×1) | **0.6544** | `submission_ensemble.csv` ← submit |
| **Stack** (logistic regression on the four models' OOF logits) | 0.6542 | `submission_stack.csv` ← submit |

The ensemble and the stack are tied within noise: a different fold split moves a single model by about ±0.001. Public leaderboard: stack 0.65160, ensemble 0.65140, 0.002–0.003 below CV. That is lower than v4's 0.65186, but within public-leaderboard noise (see [EXPERIMENTS.md](EXPERIMENTS.md#public-leaderboard)).

## Setup

macOS needs the OpenMP runtime for LightGBM/XGBoost: `brew install libomp`.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the competition files in `data/raw/` (they are gitignored and never committed):

```
data/raw/train_dataset.csv
data/raw/test_without_gt.csv
data/raw/submission_template_for_test.csv
data/raw/data_dictionary_customers.xlsx
```

## Usage

```
python -m src.train                  # train all models: 5 folds × 3 seeds each, prints fold + OOF AUC, fits the stack
python -m src.train lgbm xgb         # train a subset (the stack is refitted only when all four are in oof.csv)
python -m src.predict                # write one submission per model + the ensemble + the stack
python -m src.predict lgbm xgb catboost   # ensemble only these (overwrites submission_ensemble.csv; no stack)
python -m pytest tests/
```

Training all four models takes about 10 minutes on an M-series laptop, or about a third of that with `N_SEEDS = 1` in `src/train.py`.

**`src.predict` overwrites the files in `data/submissions/`.** Copy any file you have submitted before retraining.

Outputs:
- `models/{model}/fold{i}_seed{k}.joblib`: the trained models, one folder per model type with 15 files each. Retraining a model deletes its old files first, because `predict.py` averages every file in the folder.
- `models/oof.csv`: out-of-fold predictions per model, used for the CV, ensemble and stack scores
- `models/stack_logreg.joblib`: the stack meta-model. Its printed AUC comes from a fresh CV over the OOF rows, so it is never scored on rows it was fitted on.
- `data/submissions/submission_{model}.csv`: test predictions in the template format, rows aligned to the template by `ID`

## Layout

```
src/
  data.py      paths, column constants, feature engineering, CSV loaders
  models.py    model definitions (build), how each is fitted (fit), ensemble weights, stack inputs
  train.py     5-fold CV loop: saves fold models + OOF predictions, prints AUCs, fits the stack
  predict.py   averages fold models on test, writes per-model, ensemble and stack submissions
tests/         feature, date-decoding and submission-alignment tests
data/raw/      competition files (gitignored)
data/submissions/  generated submissions (gitignored)
models/        trained models (gitignored)
EXPERIMENTS.md history of versions and experiments
```

## Features (63, built in `src/data.py`)

- **The 25 raw columns**, with money mistakes fixed (`clean_money`). Rent over ¥1m was typed in thousands, so it is divided by 1,000. Income over ¥100m is in units of ¥10,000, so it is divided by 10,000. Flags `rent_fixed`, `income_fixed` and `income_tiny` (income under ¥500k) mark these rows.
- **Ratios** (`add_features`): borrowing / income, desired limit / income, annual rent / income, (borrowing + limit) / income, borrowing per loan, limit / borrowing, income per dependent, non-child dependents, residence period / age, number of contact numbers or IDs provided.
- **Counts**: how often each value of 10 numeric columns appears across train + test, and how often four category pairs appear together (e.g. occupation × industry). They use test features but never the target.
- **Date from the ID** (`date_features`). The ID is `2` + a 4-digit day number + a 4-digit order within that day, and day 1185 is 2018-04-01, the first day of FY2018. Derived columns: day number, weekday, order within the day and its share of that day's volume, daily application volume, day of month, month, days to and since the applicant's payday, birth month.
- **Age at move-in**: age minus residence period, in months.

Everything is row-wise or counted over train + test features, so nothing is fitted on the target outside a fold.

## Models (`src/models.py`)

All three boosters do best with heavy regularisation, because the signal is weak.

| Model | Key settings |
|---|---|
| LightGBM | 63 leaves, min_child_samples 1000, colsample 0.3, lambda 30, subsample 0.8, lr 0.01, early stopping 200 |
| XGBoost | depth 4, min_child_weight 15.9, subsample 0.535, colsample 0.489 per tree / 0.859 per node, L1 12.66, L2 0.48, gamma 2.39, max_bin 128, lr 0.01, early stopping 300 |
| CatBoost | depth 6, l2 64.8, random strength 6.15, Bayesian bagging temperature 0.91, rsm 0.58, 254 borders, lr 0.03, early stopping 300 |
| Logistic regression | one-hot categories, quantile-scaled numerics (plain z-scores break on outliers), C 0.1 |

- **Categorical columns**: Application Channel, Occupation, Industry, Employment Type, Insurance Type, Company Size, Business Entity Type, Residence Type and Residence Ownership Status are nominal codes. They go to LightGBM and CatBoost as native categoricals and to logistic regression as one-hot columns. XGBoost uses them as plain integers.
- **Ensemble**: weighted mean of probabilities, LightGBM×3, XGBoost×1, CatBoost×1, logistic regression×0 (`WEIGHTS`).
- **Stack**: logistic regression on the logits of all four models' predictions (`stack_features`). It gives logistic regression a small weight, which the ensemble does not.
- **Adding a model**: add a branch to `build()`, add its name to `MODELS` and `WEIGHTS`, and add it to `fit()` if it needs a validation set.

## Caveats

- **Early stopping** runs on each fold's validation split, so OOF AUC is slightly optimistic, usually by a few ten-thousandths.
- **The ensemble weights** were chosen on the same OOF predictions they are scored on.
- **Leakage**: each fold's preprocessing (one-hot, scaling) is fitted on that fold's training rows only. Train and test share no IDs.
- **`requirements.txt` is unpinned.** The saved models only load reliably with the library versions that trained them, and newer versions may shift scores slightly.
