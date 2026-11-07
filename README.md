# Mongkol888

Predicting 12-month loan default for AIFUL applicants (2018 originations), using only information available at application time. Binary classification, scored on **ROC AUC**.

- Train: 68,546 accounts, 25 features, ~9.7% default rate
- Test: 137,091 accounts, target withheld
- All features are integer-coded, with no missing values

## Results (5-fold stratified CV, out-of-fold AUC)

| Model | v1 (raw features) | v2 (features + regularisation) | v3 (v2 + 3-seed averaging) | v4 (current: counts + retuned + weighted) | Submission file |
|---|---|---|---|---|---|
| Logistic regression | 0.6307 | 0.6371 | 0.6373 | 0.6386 | `submission_logreg.csv` |
| LightGBM | 0.6499 | 0.6510 | 0.6511 | **0.6528** | `submission_lgbm.csv` |
| XGBoost | 0.6503 | 0.6494 | 0.6498 | 0.6512 | `submission_xgb.csv` |
| CatBoost | 0.6468 | 0.6483 | 0.6489 | 0.6501 | `submission_catboost.csv` |
| **Ensemble** | 0.6512 | 0.6520 | 0.6519 | **0.6535** | `submission_ensemble.csv` |
| **Stack** (logistic regression on all four models' OOF logits) | | | | **0.6535** | `submission_stack.csv` ← submit this |

- **v4** adds count features (how often each numeric value appears across train + test), retunes LightGBM to wider but more regularised trees (63 leaves, min_child_samples=1000, colsample 0.3, lambda 30, lr 0.01), halves XGBoost's learning rate, and weights the ensemble LightGBM×3, XGBoost×1, CatBoost×1 (logistic regression ×0), as picked by greedy selection on OOF predictions. The weights were chosen on the same OOF they are scored on, so the ensemble number is slightly optimistic.

- **v2** added ratio features, stronger tree regularisation, and quantile scaling for logistic regression (details below).
- **v3** trains each fold with 3 random seeds and averages them. That lifts every individual model a little but leaves the ensemble unchanged, because averaging four models already removes most of the seed-to-seed randomness. It's kept because it makes the submission less dependent on one lucky or unlucky seed. Set `N_SEEDS = 1` in `src/train.py` to train 3× faster for about the same ensemble score.

The scores are noisy: re-splitting the folds with a different seed moves a single model's AUC by up to about 0.0015, so differences under about 0.001 aren't meaningful.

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
python -m src.train                  # train all models: 5 folds × 3 seeds each, prints fold + OOF AUC
python -m src.train lgbm xgb         # train a subset
python -m src.predict                # write one submission per model + the ensemble
python -m src.predict lgbm xgb catboost   # ensemble only these (overwrites submission_ensemble.csv)
python -m pytest tests/
```

Training all four models takes about 8 minutes on an M-series laptop (the lower learning rates need more trees), or about a third of that with `N_SEEDS = 1`.

Outputs:
- `models/{model}/fold{i}_seed{k}.joblib`: the trained models, one folder per model type with 15 files each (joblib-pickled estimators). Retraining a model deletes its old files first, because `predict.py` averages every file that matches the pattern.
- `models/oof.csv`: out-of-fold predictions per model, used for the CV and ensemble scores
- `models/stack_logreg.joblib`: the stack meta-model, fitted on `oof.csv` at the end of a full `src.train` run (it needs all four models' OOF columns). Its printed AUC comes from a fresh CV over the OOF rows.
- `data/submissions/submission_{model}.csv`: test predictions in the template format, rows aligned to the template by `ID`. `submission_stack.csv` is written only when all four models are predicted.

## Layout

```
src/
  data.py      paths, column constants (ID, target, categorical columns), CSV loaders
  models.py    model definitions (build) and how each is fitted (fit)
  train.py     5-fold CV loop: saves fold models + OOF predictions, prints AUCs
  predict.py   averages fold models on test, writes submissions
tests/         submission-alignment test
data/raw/      competition files (gitignored)
data/submissions/  generated submissions (gitignored)
models/        trained models (gitignored)
```

## Modeling notes

- **Units**: the money columns are in plain yen (median income ¥3,000,000), even though the data dictionary says income is in units of ¥10,000. There are extreme outliers, such as an income of ¥94.8bn and a rent of ¥700m.
- **Engineered features** (`add_features` in `src/data.py`): borrowing / income, desired limit / income, annual rent / income, (borrowing + limit) / income, borrowing per loan, limit / borrowing, income per dependent, non-child dependents, residence period / age, and the number of contact numbers or IDs provided. They are row-wise, so nothing is fitted and they can't leak between train and test.
- **Regularisation**: tree models do better when they're forced to be simpler, because the signal is weak. LightGBM now uses min_child_samples=500, colsample_bytree=0.5 and reg_lambda=10, with matching settings for XGBoost and CatBoost (l2_leaf_reg=10). In a 2-seed LightGBM ablation, neither the features nor the regularisation helped on its own, but together they added about 0.001.
- **Logistic regression** scales numeric columns with a quantile transform, because plain z-scores break on the outliers. That change is worth +0.006.
- **Ensembling**: the three tree models' predictions are 94–96% rank-correlated, so averaging adds only about 0.001. Rank-averaging and dropping logistic regression both score the same as the plain mean, within 0.0002.
- **Categorical columns**: Application Channel, Occupation, Industry, Employment Type, Insurance Type, Company Size, Business Entity Type, Residence Type and Residence Ownership Status are nominal codes. They go to LightGBM and CatBoost as native categoricals and to logistic regression as one-hot columns. XGBoost uses them as plain integers.
- **Leakage**: each fold's preprocessing (one-hot, scaling) is fitted on that fold's training rows only. Train and test share no IDs.
- **Early stopping** runs on each fold's validation split, so OOF AUC is slightly optimistic, usually by a few ten-thousandths.
- **Adding a model**: add a branch to `build()` in `src/models.py` and add its name to `MODELS`. If it needs a validation set to fit, also add it to `fit()`.

## Tried and rejected

Each was tested with LightGBM over 2 fold seeds and gave no gain beyond noise:
- Category-frequency encoding
- Flags for round declared amounts (income, borrowing or limit that are exact multiples of ¥100k or ¥1m)
- Income relative to the median income of the same occupation, employment type, industry, company size or age band
- Ensemble variants: rank-averaging, and dropping logistic regression
- An Optuna search over LightGBM settings, stopped after 7 of 40 trials. The best trial beat the current settings by 0.0004, which is noise.
- (v4 round) Smaller trees (4–15 leaves) and LightGBM `extra_trees`: −0.001 to −0.005
- (v4 round) In-fold target encoding of pairs of category columns: −0.003
- (v4 round) Pseudo-labelling with confident test predictions: −0.016 to −0.020. The model is too weak for its confident tails to be trustworthy labels.
- (v4 round) CatBoost depth 4 or 8, or rsm 0.5 with Bernoulli subsampling: no better than depth 6
- (v4 round) XGBoost depth 7 or lossguide with 63 leaves: same as depth 5
- (v4 round) ID or file row order as a feature, and exact-duplicate applicants between train and test: no signal or none present
- (v5 round) Full 40-trial Optuna search over 9 LightGBM settings (lr 0.03, fold seed 42), with the top 3 re-checked at lr 0.01 on unseen fold seeds 7, 99 and 123. Current settings 0.6528; best candidate 0.6528, others 0.6525 and 0.6521. The current settings are already at the optimum.
- (v5 round) Stacking on `models/oof.csv`: logistic regression on logits 0.6535 (same as the weighted blend); LightGBM on OOF plus raw features 0.6514
- (v5 round) In-fold target encoding of single columns (the category columns plus income, borrowing, limit, payday and age): −0.0016
- (v5 round) Capping extreme income, rent and borrowing (−0.0002) or setting them to missing (−0.0001): noise

Leaderboard (public): `submission_ensemble.csv` 0.65174 and `submission_stack.csv` 0.65186. The two rank test rows 99.8% the same, so the 0.0001 gap is noise; both sit within public-leaderboard noise of their 0.6535 OOF.

## Ideas not yet tried

- A neural network (an MLP with category embeddings) as a more diverse ensemble member. All three boosters are 94–96% rank-correlated, so a different model family is the likeliest remaining source of ensemble gain.
