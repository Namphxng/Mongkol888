# Experiment log

What was tried, in order, and how much each step changed the score. The README describes only the current version.

**How to read the numbers**
- **CV AUC**: out-of-fold AUC from stratified 5-fold cross-validation on the 68,546 training rows. This is the number used to pick models.
- **Harness runs** (most rows under "Tried and dropped") use one LightGBM per fold, averaged over 2 fold splits (seeds 42 and 7), so a change and its baseline see the same splits. Results that hold up on splits the search never saw are marked **unseen splits**.
- **Noise**: a different fold split moves a single model by about ±0.0005–0.001. Gains below that are treated as no change.
- **Public LB**: 0.0016–0.0030 below CV so far. The public leaderboard's own noise is about ±0.003.

## Versions

| Model | v1 | v2 | v3 | v4 | **v6 (current)** |
|---|---|---|---|---|---|
| Logistic regression | 0.6307 | 0.6371 | 0.6373 | 0.6386 | 0.6375 |
| LightGBM | 0.6499 | 0.6510 | 0.6511 | 0.6528 | **0.6539** |
| XGBoost | 0.6503 | 0.6494 | 0.6498 | 0.6512 | 0.6519 |
| CatBoost | 0.6468 | 0.6483 | 0.6489 | 0.6501 | 0.6511 |
| Ensemble | 0.6512 | 0.6520 | 0.6519 | 0.6535 | **0.6544** |
| Stack | — | — | — | 0.6535 | 0.6542 |

| Version | What changed |
|---|---|
| v1 | Raw 25 columns, four models, plain mean ensemble |
| v2 | Ratio features (`add_features`), stronger tree regularisation, quantile scaling for logistic regression (+0.006 on LR) |
| v3 | 3 seeds per fold, averaged. Lifts single models a little; the ensemble is unchanged |
| v4 | Count features over train + test (+0.0007), wider but more regularised LightGBM (+0.0010), XGBoost lr 0.01, ensemble weighted LGB×3 / XGB×1 / Cat×1 / LR×0 |
| v4.1 | Logistic-regression stack on the four models' OOF logits (`models/stack_logreg.joblib`). Same CV as the ensemble |
| v5 | Experiment round only (Optuna, stacking variants, target encoding, outlier capping). No model change |
| **v6** | 18 new features (63 in total): date decoded from the ID, payday timing, birth month, unit-entry fixes, category-pair counts, age at move-in (+0.0008 on LGB). Tuned CatBoost (+0.0019) and XGBoost (+0.0007), checked on unseen splits |

## Public leaderboard

| File | Version | CV AUC | Public LB | Gap |
|---|---|---|---|---|
| `submission_ensemble.csv` | v4 | 0.6535 | 0.65174 | −0.0018 |
| `submission_stack.csv` (kept as `submission_stack_logreg.csv`) | v4.1 | 0.6535 | **0.65186** | −0.0016 |
| `submission_ensemble.csv` | v6 | **0.6544** | 0.65140 | −0.0030 |
| `submission_stack.csv` | v6 | 0.6542 | 0.65160 | −0.0026 |

The two v4 files rank test rows 99.8% the same, so their 0.0001 gap is noise. The v6 stack ranks rows 98.3% the same as the v4 stack, so it is a real change.

**v6 is +0.0009 on CV but −0.0003 on the public LB.** Public-LB noise is about ±0.003, so this does not show v6 is worse. Adversarial validation on all 63 v6 features scores AUC 0.4989 (train and test indistinguishable), and every new feature has the same mean in train and test. So the new features do not behave differently on test. CV covers all 68,546 labelled rows, against a subset of test for the public LB, so CV is the more reliable guide for the private LB.

## v4 round: what improved

Harness runs, LightGBM, 2 fold splits.

| Change | CV AUC | vs baseline (0.65095) |
|---|---|---|
| Counts of each value over train + test, all raw columns | 0.65161 | +0.0007 |
| Counts, numeric columns only (kept) | 0.65163 | +0.0007 |
Tree shape, on counts + age at move-in (that feature set alone: 0.65145):

| Change | CV AUC | vs 0.65145 |
|---|---|---|
| 63 leaves, min_child_samples 1000, lr 0.01 | 0.65221 | +0.0008 |
| … + colsample 0.3, lambda 30 (kept) | 0.65243 | +0.0010 |
| 255 leaves, colsample 0.3 | 0.65244 | +0.0010 (same; kept the smaller tree) |
| 127 leaves, min_child_samples 1500 | 0.65231 | +0.0009 |

Blend over one split (seed 42): greedy selection over eight model variants picked LGB×3, XGB×1, Cat×1 at 0.65338, against 0.65236 for the mean of all eight.

## v6 round: what improved

| Change | CV AUC | vs baseline |
|---|---|---|
| Date features decoded from the ID, without calendar offset | 0.65231 | −0.0003 vs 0.65261 |
| … + payday / day-of-month features, offset −1 / 0 / +1 / **+2** | 0.65242 / 0.65257 / 0.65270 / **0.65288** | +0.0003 at +2 (kept: maps day 1185 to 2018-04-01, the start of FY2018) |
| Full candidate set (63 features: dates, unit fixes, pair counts, age at move-in) | 0.65337 | **+0.0008** vs 0.65261 |
| CatBoost trial 19 (l2 64.8, random strength 6.15, rsm 0.58), **unseen splits** | 0.65068 | **+0.0019** vs 0.64874 |
| XGBoost trial 39 (depth 4, subsample 0.535, L1 12.66), **unseen splits** | 0.65224 | **+0.0007** vs 0.65156 |

**ID format**: `2` + 4-digit day number (1185–1549, 365 consecutive days) + 4-digit order within that day. The highest order number in a day equals that day's application count exactly.

**Unit-entry mistakes**: 1,726 rents above ¥1m (e.g. ¥42,300,000 for ¥42,300) were typed in thousands. 221 incomes above ¥100m (e.g. ¥21.3bn for ¥2.13m) are in units of ¥10,000.

## Tried and dropped

| Round | Idea | CV AUC | vs baseline | Verdict |
|---|---|---|---|---|
| v2–v3 | Category-frequency encoding | — | noise | no gain |
| v2–v3 | Flags for round declared amounts (multiples of ¥100k / ¥1m) | — | noise | no gain |
| v2–v3 | Income relative to peers (occupation, industry, company size, age band) | — | noise | no gain |
| v2–v3 | Rank-averaging; dropping logistic regression from the mean | — | ±0.0002 | no gain |
| v2–v3 | Optuna on LightGBM, stopped after 7 of 40 trials | — | +0.0004 | noise |
| v4 | ID or file row order as a feature | 0.65042 / 0.65024 | −0.0005 / −0.0007 | worse |
| v4 | Exact-duplicate applicants between train and test | — | — | none exist |
| v4 | Smaller trees: 4 / 7 / 15 leaves | 0.64851 / 0.64968 / 0.65063 | −0.0003 to −0.0024 | worse |
| v4 | Age at move-in alone | 0.65126 | +0.0003 | noise (kept later as part of v6) |
| v4 | LightGBM `extra_trees` | 0.64725 | −0.0052 | worse |
| v4 | `path_smooth` 50 | 0.65251 | +0.0001 | noise |
| v4 | colsample 0.2 | 0.65173 | −0.0007 | worse |
| v4 | In-fold target encoding of 36 category pairs | 0.64928 | −0.0032 | worse |
| v4 | CatBoost depth 4 / 8, rsm 0.5 + Bernoulli (one split) | 0.64727 / 0.64843 / 0.64862 | vs 0.64887 | no gain |
| v4 | XGBoost depth 7 / lossguide 63 leaves (one split) | 0.65084 / 0.65064 | vs 0.65101 | no gain |
| v4 | Pseudo-labelling: top 2% / bottom 30% and top 5% / bottom 50% of test | 0.63689 / 0.63279 | −0.016 / −0.020 | much worse |
| v5 | Optuna, 40 trials over 9 LightGBM settings; top 3 on **unseen splits** | 0.65280 / 0.65249 / 0.65214 | vs 0.65283 | current settings already optimal |
| v5 | Stack: logistic regression on OOF logits | 0.65349 | vs 0.65354 blend | tie (kept as v4.1 for its LB score) |
| v5 | Stack: LightGBM on OOF + raw features | 0.6514 | −0.0021 | worse |
| v5 | In-fold target encoding of single columns | 0.65100 | −0.0016 | worse |
| v5 | Capping outliers / setting them to missing | 0.65236 / 0.65252 | −0.0002 / −0.0001 | noise; rescaling them (v6) works instead |
| v5 | LightGBM with Optuna trial 12, full 5×3 run | 0.65267 | vs 0.65276 | tie |
| v6 | Null-importance feature selection: keep 40 / 18 / 10 of 63 | 0.65329 / 0.64156 / 0.60107 | vs 0.65338 | no gain; all 63 kept |
| v6 | CatBoost trial 0 (best at fast lr 0.08), **unseen splits** at lr 0.03 | 0.64888 | +0.0001 | its fast-lr gain did not survive |
| v6 | XGBoost native categoricals | — | — | crashed when a rare category appeared only in a validation fold; integer codes kept |
| v6 | Re-searching ensemble weights (grid) | 0.6545 | +0.0001 | noise; 3:1:1 kept |

## Takeaways

- The biggest gains came from features built on how the data was produced: counts of exact values, the date hidden in the ID, and fixing money typed in the wrong unit.
- Strong regularisation wins everywhere. LightGBM, CatBoost and XGBoost all improved when pushed towards heavier penalties or more sampling.
- Tuning at a fast learning rate can mislead. Always re-check the winner at the real learning rate on fold splits the search never saw.
- The three boosters are 94–96% rank-correlated, so blending them adds only about 0.0005–0.0009 over the best single model.

## Ideas not yet tried

- **Refit on 100% of train** for the final test predictions (about 1.2× the mean CV iteration count). An external log reports +0.001–0.002 on the leaderboard. CV cannot measure it.
- **More seeds** for LightGBM (10+), reported at +0.0005–0.0009.
- **Target-encoded LightGBM** as an extra ensemble member: worse alone, but reported to help blends.
- **A neural network** (MLP with category embeddings) as a more diverse ensemble member.
