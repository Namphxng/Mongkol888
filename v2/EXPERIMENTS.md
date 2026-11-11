# Experiment log

What was tried, in order, and how much each step changed the score.

**How to read the numbers**
- **CV AUC:** out-of-fold AUC from repeated stratified 5-fold cross-validation on the 68,546 training rows. This is the number used to pick models.
- **Noise:** a different CV split or seed set moves a single model by about ±0.0005–0.001. Gains smaller than that are treated as "no change".
- **Fair comparisons:** where possible, a change is compared against a baseline run on the **same seeds**, so the split noise cancels out.
- **Public LB:** about 0.003–0.004 below CV for every file submitted so far.
- **Version numbers** (01, B1, F2 …) match the files in `submissions/all/` and the rows in `submissions/INDEX.csv`.

## Public leaderboard results so far

| File | CV AUC | Public LB | Gap |
|---|---|---|---|
| 01_lgb_full.csv | 0.65437 | 0.65108 | −0.0033 |
| 11_lgb_clean.csv | 0.65458 | 0.65082 | −0.0038 |
| B1_blend_lgb_cat_lr.csv | 0.65524 | 0.65146 | −0.0038 |
| B2_blend7_tuned.csv | 0.65588 | 0.65172 | −0.0042 |
| B3_blend_tuned_seeds.csv | 0.65680 | 0.65232 | −0.0045 |
| B6_blend_all_tuned.csv | 0.65775 | 0.65247 | −0.0053 |
| 15_lgb_tuned_v3.csv | 0.65498 | 0.65156 | −0.0034 |
| 21_cat_sel.csv | 0.65272 | 0.64916 | −0.0036 |
| 22_lgb_tuned_sel_3s.csv | 0.65574 | 0.65182 | −0.0039 |
| 37_cat_tuned_sel_5s.csv | 0.65600 | 0.65011 | −0.0059 |
| 54_cat_tuned_sel_v4x_full.csv | 0.65648 | 0.64950 | −0.0070 |
| F4_final_blend.csv | 0.65797 | 0.65237 | −0.0056 |
| H1_F4_cvfolds.csv (= F5) | 0.65797 | 0.65256 | −0.0054 |
| H2_F4_mix.csv | 0.65797 | **0.65257** | −0.0054 |

### Why F4 lost more than earlier files: the full-data refit (holdout check)

Each model was trained on 4/5 of train (inner 5-fold CV, early stopping, optional refit) and scored on the untouched 1/5 (`HOLDOUT=k OUT=<dir>` in `src/experiment.py`), 5 outer folds × 2 seeds:

| Model | Inner CV | Holdout, fold models | Holdout, full refit | Refit effect |
|---|---|---|---|---|
| tuned LGB | 0.65293 | 0.65240 | 0.65233 | −0.0001 |
| tuned LGB + TE | 0.65196 | 0.65181 | 0.65063 | −0.0012 |
| LGB tuned on TE | 0.65231 | 0.65198 | 0.65132 | −0.0007 |
| tuned CatBoost | 0.65241 | 0.65205 | 0.65104 | −0.0010 |
| tuned CatBoost2 + v4 | 0.65218 | 0.65225 | 0.65196 | −0.0003 |
| tuned XGB | 0.65230 | 0.65207 | 0.65260 | +0.0005 |
| tuned XGB + TE | 0.65120 | 0.65155 | 0.65084 | −0.0007 |
| untuned LGB | 0.65253 | 0.65216 | 0.65168 | −0.0005 |
| untuned CatBoost / depth 4 | 0.64991 / 0.64952 | 0.64997 / 0.64903 | — | — |

- The 1.2× full-data refit hurts almost every model, most of all with TE. F4 took its test predictions only from refits; F5 (`src/final_blend.py`) uses the fold models instead: public +0.0002.
- Early stopping on the scored fold makes CV about 0.0004 optimistic, about equally for every model, so model ranking is unaffected.
- Tuning is real: tuned CatBoost beats untuned by +0.002 on the holdout too.
- Blend weights re-fit on the holdout (nested) score 0.65423 vs 0.65427 for F4's weights: no gain, weights kept.

## Main path: what improved the score

| Step | Version | What changed | CV AUC | Change |
|---|---|---|---|---|
| 0 | — | LightGBM on the 25 raw columns (`analysis/cv_lgb.py raw`) | 0.65101 | — |
| 1 | 01 | **Feature set v1**: application date decoded from the ID, money ratios, data-entry flags, value-frequency encodings, category-combo frequencies | 0.65437 | **+0.0034** |
| 2 | B1 | Rank-average blend: LightGBM 0.63 + CatBoost 0.27 + logistic regression 0.10 | 0.65524 | +0.0009 |
| 3 | 11 | **Feature set v3**: calendar features (payday distance, birth month) + cleaned money columns (unit-entry mistakes fixed) | 0.65458 | +0.0002 vs 01 |
| 4 | 15 | Optuna-tuned LightGBM (80 trials, `tuning/tune_lgb.py`) | 0.65498 | +0.0004 vs 11 |
| 5 | 16 | Tuned LightGBM + out-of-fold **target encoding** of six category combinations | 0.65451 | −0.0005 alone, but helps every blend |
| 6 | B2 | Equal-weight blend of 7 models (tuned LGB, TE LGB, CatBoost, LR …) | 0.65588 | +0.0006 vs B1 |
| 7 | B3 | More seeds of tuned LightGBM (seed bagging) | 0.65680 | +0.0009 |
| 8 | 22 | **Feature selection** by null importance: keep 53 of 78 features whose gain beats a shuffled-target model (`analysis/select_features.py`) | 0.65574 | **+0.0008** vs 15, same seeds |
| 9 | 20 | Selected features, 5 seeds | 0.65635 | best single LGB |
| 10 | B4 | Blend with selected-feature LGB seeds + depth-4 CatBoost | 0.65692 | +0.0001 |
| 11 | 37 | **Tuned CatBoost** (`tuning/tune_cat.py`, 35 trials) on selected features | 0.65600 | **+0.0033** vs untuned CatBoost (21: 0.65272) |
| 12 | B5 | Blend: LGB group 0.4 + tuned CatBoost 0.4 + TE LGB 0.1 + LR 0.1 | 0.65757 | +0.0007 |
| 13 | 41 | **Tuned XGBoost** (`tuning/tune_xgb.py`, 40 trials, native categoricals) | 0.65616 | +0.0029 vs untuned XGB (18: 0.65325) |
| 14 | 42 | TE LightGBM on selected features | 0.65599 | +0.0015 vs 16 |
| 15 | B6 | Blend of tuned groups: TE 0.25, CatBoost 0.35, XGB 0.10, LGB 0.20, LR 0.10 | 0.65775 | +0.0002 |
| 16 | 43/46 | Logistic-regression stack over model groups (nested CV) | 0.65785 | +0.0001 (same as B6 within noise) |
| 17 | 54 | CatBoost + 6 extra v4 features | 0.65648 | best single model |
| 18 | F1 | `src/final_blend.py`: 5 groups, some retrained on 100% of train | 0.65780 | — |
| 19 | **F2** | **Every group retrained on 100% of train** (≈1.2× the mean CV iteration count) | **0.65789** | expected ≈ +0.001–0.002 on LB (not visible in CV) |
| 20 | F3 | Adds 2nd-round CatBoost, a TE CatBoost/XGBoost group (weight 0.15), retuned TE LightGBM, more refit seeds | 0.65796 | +0.0001 (rank correlation with F2: 0.9994) |
| 21 | **F4** (final) | 10 more full-refit CatBoost seeds: v4-extra CatBoost (0.65618, best single model) and TE CatBoost (0.65481) | **0.65797** | 0 (rank correlation with F3: 0.99996); steadier test predictions |

**Why retrain on 100% of the data (F2)?** `analysis/learning_curve.py` trains on growing slices of each fold:

| Share of a training fold | 40% | 55% | 70% | 85% | 100% |
|---|---|---|---|---|---|
| Mean AUC | 0.64373 | 0.64872 | 0.65160 | 0.65306 | 0.65447 |

The curve is still rising at 100%. A model trained on all rows (25% more than a CV fold) should therefore do a little better on test than the CV models do.

## Where the gains came from (rough totals)

| Source | Gain in CV AUC |
|---|---|
| Feature engineering (v1 → v3) | ≈ +0.0036 |
| Hyperparameter tuning (LGB, CatBoost, XGB) | ≈ +0.001 on the blend (+0.003 per untuned CatBoost/XGB model) |
| Feature selection | ≈ +0.0008 |
| Seed bagging | ≈ +0.0005–0.0009 |
| Blending diverse models | ≈ +0.0015 over the best single model |
| **Total** | **0.65101 → 0.65797** (≈ +0.0070) |

## Tried and dropped

Unless noted, each change is compared against a baseline on the same seeds.

| Idea | Run | CV AUC | vs baseline | Verdict |
|---|---|---|---|---|
| Shallow LightGBM (4 leaves) | 02 | 0.65279 | −0.0016 | worse |
| Drop date features | 03 | 0.65374 | −0.0006 | date features help a little |
| Drop frequency encodings | 04 | 0.65387 | −0.0005 | frequencies help |
| Drop data-entry flags | 05 | 0.65393 | −0.0004 | flags help |
| Calendar features alone (v2) | 07 | 0.65421 | −0.0002 | neutral |
| Logistic regression with feature pairs | 10 | 0.63853 | −0.0023 vs plain LR | worse |
| Feature set v4 (profile rarity, consistency flags, peer ratios) | 12 | 0.65426 | −0.0003 vs 11 | no gain for LGB; +0.0001 for CatBoost (noise) |
| CatBoost with numbers as extra categories | 13 / 61 | 0.65199 / 0.65566 | 0 / −0.0003 | no gain |
| Explainable Boosting Machine | 14 | 0.64533 | — | made the blend worse |
| sklearn MLP on binned features | 17 | 0.63006 | — | too weak; no blend gain |
| Untuned XGBoost | 18 | 0.65325 | — | 99% correlated with LGB; no blend gain |
| Monotone constraints | 23 | 0.65531 | −0.0004 | worse |
| DART boosting | 27 | 0.65259 | −0.003 (1 seed) | worse and slow |
| Pseudo-labeling the test set (weight 0.3) | 28 | 0.65542 | −0.0001 | no gain |
| max_bin 63 / 127 / 511 | 30–32 | 0.65530–0.65533 | −0.0001 | no gain |
| Separate models per application channel | 33 | 0.65152 | −0.0039 | worse |
| Repeat-applicant / household matching, employer fingerprint, gaps in the ID sequence | — | — | — | no usable signal |
| Adversarial validation (train vs test) | — | AUC ≈ 0.50 | — | train and test are a random split; no shift to exploit |
| Default rate drifting by day/week | — | dispersion 1.13 (day), 1.01 (day × channel) | — | consistent with chance |
| Blend-weight optimization (nested CV) | — | 0.65789–0.65801 | ±0.0001 | noise; kept simple weights |
| 2nd CatBoost tuning round (2 CV splits) | 59 | 0.65615 | 0 (vs 0.65610–0.65648 on other seeds) | no gain alone; kept for blend diversity |
| TE CatBoost / TE XGBoost | 55 / 56 | 0.65568 / 0.65617 | −0.0003 / 0 | +0.0001 in blend; kept as a small group |
| LightGBM extra_trees | 57 | 0.65271 | −0.0027 | worse |
| LightGBM learning rate 0.004 (vs 0.01) | 58 | 0.65521 | −0.0002 | no gain, 2.5× slower |
| LightGBM linear trees | 60 | 0.64802 | −0.0074 | worse |
| LightGBM retuned with TE features | 64 | 0.65553 | −0.0005 | worse alone; less correlated, so kept in the TE group |
| CatBoost learning rate 0.015 (vs 0.03) | — | 0.65568 | −0.0003 | no gain, 2× slower |

## Takeaways

- Most of the gain came early, from features built on domain logic: the date hidden in the ID, cleaned income/rent values, debt-to-income ratios and how common each exact value is.
- After that, tuning, feature selection, seed bagging and blending each added about 0.001.
- Since about CV 0.6578 every idea has moved the score by ≤0.0001. The data's signal looks close to fully used by tree models.
- With the CV → public gap of about 0.004, the best expected public score is about 0.654–0.655.
