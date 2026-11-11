# AIFUL 12-Month Default Prediction

Predicts the probability that a loan applicant defaults within 12 months (`12-Month Default Flag` = 1). The competition metric is **ROC AUC**.

| | Score |
|---|---|
| Best cross-validated AUC (final blend) | **0.6580** |
| Best public leaderboard score submitted so far (B2) | 0.65172 |
| Expected public score of the final blend | ≈ 0.654–0.655 (public has run 0.003–0.004 below CV) |

The final model is a rank-average blend of tuned **LightGBM**, **CatBoost** and **XGBoost** models, some with target-encoded features, plus a **binned logistic regression**. Every boosted model is retrained on 100% of the training data.

See **[EXPERIMENTS.md](EXPERIMENTS.md)** for every version, what it changed and how much it moved the score, including the ideas that didn't work.

## Folder layout

```
├── README.md            this file
├── EXPERIMENTS.md       version-by-version log with score changes
├── reproduce.sh         every command needed to rebuild the final submission
├── requirements.txt
│
├── data/                competition files go here (the only thing not in git; see data/README.md)
├── src/                 the pipeline
│   ├── paths.py           shared setup: every script runs from the project root
│   ├── features.py        feature engineering (v1 → v4)
│   ├── experiment.py      cross-validation / training harness for every model run
│   ├── linear.py          binned logistic regression (and the MLP experiment)
│   ├── final_blend.py     builds submissions/submission_final.csv
│   ├── stack.py           logistic-regression stacking of saved runs
│   └── save_versions.py   one submission file per run + submissions/INDEX.csv
├── tuning/              Optuna searches; each writes a file in params/
├── analysis/            one-off studies: feature selection, learning curve, pseudo-labeling, first baseline
├── params/              tuned model settings (best_*.json) and the selected-feature list (feature_rank.csv)
├── oof/                 saved predictions of every run and results.txt (CV AUC of every run)
├── submissions/         submission_final.csv, all/ (every saved version), INDEX.csv, FINAL_LOG.txt
└── history/
    ├── feature_code/      snapshots of features.py at each feature version (v1–v4)
    └── old_scripts/       earlier copies of the scripts, from before the folder reorganization
```

Everything except the competition data is in the repo, including every run's saved predictions and every submission file:

- `oof/<run>_oof.npy`: out-of-fold predictions on the 68,546 training rows.
- `oof/<run>_test.npy`: test predictions; for `FULLFIT=1` runs these come from the full-data refit.
- `oof/<run>_test_cvfolds.npy`: the fold models' test predictions (`FULLFIT=1` runs only).
- `submissions/all/`: one file per run (`01_…` to `69_…`), per hand-made blend (`B1`–`B6`) and per final blend (`F1`–`F4`). `submissions/INDEX.csv` describes each one.
- `submissions/submission_final.csv`: the final blend, **F4** (CV 0.65797).

---

## Where each piece comes from

```mermaid
flowchart LR
    D["data/<br/>train + test<br/>25 raw columns"] --> F["src/features.py<br/>78 features (v3)<br/>+ 25 more in v4"]
    F --> S["analysis/select_features.py<br/>null-importance test<br/>→ params/feature_rank.csv (53 kept)"]
    S --> T["tuning/tune_*.py<br/>Optuna searches<br/>→ params/best_*.json"]
    S --> E["src/experiment.py<br/>repeated 5-fold CV + optional<br/>target encoding & full refit<br/>→ oof/&lt;run&gt;_*.npy"]
    T --> E
    F --> L["src/linear.py<br/>binned logistic regression"]
    L --> B
    E --> B["src/final_blend.py<br/>rank-average of 6 model groups"]
    B --> O["submissions/<br/>submission_final.csv"]
```

### 1. Features (`src/features.py`)

All features come from the 25 raw columns. Counts and frequencies are computed over train and test together; the target is never used here.

| Feature group | Built from | How | Why it helps |
|---|---|---|---|
| **Application date** (`day`, `dow`, `seq`, `day_count`, `seq_frac`) | `ID` | The ID is `day × 10000 + sequence`. `day` is a SAS date (days since 1960-01-01; 21185 = 2018-01-01) and `seq` counts applications within that day | Gives the application date and weekday, plus how busy that day was |
| **Calendar** (`month`, `dom`, `days_to_payday`, `days_since_payday`, `birth_month`) | decoded date + `Payday` + `Age (in months)` | Days between the application and the applicant's payday; birth month from age in months | Applying right before payday is a sign of cash stress |
| **Cleaned money** (`inc_clean`, `rent_clean`, `inc_c_*`) | income, rent, borrowing amount | Fixes likely unit-entry mistakes: income or borrowing ≥ 100M yen → ÷10,000; rent between 1 and 9,999 → ×10; rent ≥ 1M → missing | Some values were clearly typed in the wrong unit, which distorted the ratios |
| **Lending-cap room** (`inc_c_cap`) | cleaned income, borrowing, credit limit | income/3 − existing borrowing − requested limit | Japan's lending cap is 1/3 of annual income |
| **Ratios** (`bor_inc`, `lim_inc`, `totdebt_inc`, `rent_inc`, `bor_per_loan`, `lim_bor`, `res_age`, `age_at_move`, `inc_per_dep`, `disposable`) | money, age, residence, dependents | Debt-to-income, rent-to-income, average loan size, share of life at current address, … | Standard credit-risk signals |
| **Data-entry flags** (`inc_round100k`, `bor_round`, `res_mod12`, `res_eq_age`, …) | income, borrowing, rent, residence period | Round numbers, zero or implausible values, residence period ≈ age | Rough or careless answers carry risk information |
| **Value frequencies** (`*_freq`) | 6 numeric columns | How many applicants gave exactly the same value | Common answers (e.g. income 3,000,000) behave differently from unusual ones |
| **Category-combo frequencies** | 5 category pairs (job × industry, housing type × ownership, …) | How common the combination is | Rare combinations are informative |
| **Profile count** (`sig_count`) | 9 profile columns | Number of applicants with an identical profile | — |
| **v4 extras** (`prof_*_freq`, `married_no_dep`, `emp_no_social_ins`, `inc_vs_size`, …) | groups of related answers | Rarity of whole profiles, answers that contradict each other, income vs peers of the same age or company size | Mostly no gain; 6 of them help CatBoost slightly |

Older versions of this file are in `history/feature_code/`:
- `features_v1_base.py`: base features.
- `features_v2_calendar.py`: adds calendar features.
- `features_v3_clean_money.py`: adds cleaned money columns.
- `features_v4_profiles.py`: adds the v4 extras.

### 2. Feature selection (`analysis/select_features.py` → `params/feature_rank.csv`)

LightGBM is trained 3 times on the real target and 20 times on a shuffled target. A feature is kept when its real gain beats the 75th percentile of its shuffled-target gain. This keeps **53 of 78 features** and adds +0.0008 AUC on the same seeds. `SEL=1` in `src/experiment.py` uses this list.

### 3. Target encoding (`TE=1` in `src/experiment.py`)

For six category combinations, the encoding is the smoothed default rate of that combination (prior weight 30):
- the six job columns;
- employer;
- occupation × industry;
- housing × family;
- channel × age × gender;
- loans × credit limit × channel.

It is computed **out-of-fold inside each CV training fold** (a nested 5-fold), so a row's own label never leaks into its encoding.

### 4. Models (`python src/experiment.py <run_name> <model>`)

| Model | Settings file | Where the settings came from |
|---|---|---|
| `lgb_tuned` | `params/best_lgb_params.json` | `tuning/tune_lgb.py`: Optuna, 80 trials, all v3 features |
| `lgb_tuned2` | `params/best_lgb_params_sel.json` | `tuning/tune_lgb_sel.py`: 50 trials on the 53 selected features, scored on 2 CV splits |
| `lgb_tuned_te` | `params/best_lgb_params_te.json` | `tuning/tune_lgb_te.py`: 40 trials with target encoding |
| `cat_tuned` | `params/best_cat_params.json` | `tuning/tune_cat.py`: 35 trials (depth 5, strong L2 and random strength) |
| `cat_tuned2` | `params/best_cat_params2.json` | `tuning/tune_cat2.py`: 25 trials on 2 CV splits, warm-started from the above |
| `xgb_tuned` | `params/best_xgb_params.json` | `tuning/tune_xgb.py`: 40 trials, native categorical support |
| logistic regression | — | `src/linear.py`: numbers cut into 20 quantile bins, all one-hot, L2 with C = 0.02 |

Every run:
1. trains on repeated stratified 5-fold CV, one repeat per seed in `SEEDS`, with early stopping on the held-out fold;
2. saves out-of-fold predictions to `oof/<run>_oof.npy` and test predictions to `oof/<run>_test.npy`;
3. appends its CV AUC to `oof/results.txt`.

With `FULLFIT=1`, it then retrains on all training rows for 1.2× the average best iteration. The full-data test predictions replace `_test.npy`, and the fold-model ones are kept as `_test_cvfolds.npy`.

Environment options:
- `FEAT`: feature version (`v3` or `full`, the latter being v4);
- `SEL`, `EXTRA`: use the selected features, plus extra named features;
- `TE`: add target encoding;
- `SEEDS`, `FULLFIT`: seeds and full-data refit;
- `LGB_PARAMS`, `CAT_PARAMS`: JSON overrides of the model settings;
- `CAT_AS_CAT`, `MONO`, `MAXBIN`: experimental options.

### 5. Final blend (`src/final_blend.py`)

1. Runs are grouped by model family. Within a group, each run is weighted by its number of seeds.
2. Groups are combined by a fixed-weight average of **ranks**, since AUC only depends on order.
3. The CV score uses every run's out-of-fold predictions. The test file uses only full-data refits.

| Group | Weight | Contents |
|---|---|---|
| `cat` | 0.30 | tuned CatBoost (7 runs, 35 seeds) |
| `lgb_te` | 0.21 | LightGBM + target encoding |
| `lgb` | 0.17 | tuned LightGBM on selected features |
| `gbm_te` | 0.15 | CatBoost and XGBoost + target encoding |
| `xgb` | 0.085 | tuned XGBoost |
| `lin` | 0.085 | binned logistic regression |

Output:
- `submissions/submission_final.csv`;
- a numbered copy at `submissions/all/F<n>_final_blend.csv`;
- a line in `submissions/FINAL_LOG.txt`.

---

## How to run

1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put the competition files in `data/` (see [data/README.md](data/README.md)).
3. Rebuild the final submission. This takes several hours on a 16-core CPU:
   ```bash
   bash reproduce.sh
   ```

The saved predictions in `oof/` are already in the repo, so you don't need to retrain to rebuild only the blend. With the data in `data/`, this takes under a minute:

```bash
python src/final_blend.py
```

`reproduce.sh` lists every model run in the final blend with its exact command. Any single run can be repeated on its own, for example:

```bash
SEL=1 FULLFIT=1 SEEDS=0,1,2,3,4 python src/experiment.py lgb_tuned_sel_full lgb_tuned
```

Scripts can be started from any folder. `src/paths.py` switches every script to the project root.

## Submission format

Same as `data/submission_template_for_test.csv`:
- the `ID` column and row order are unchanged;
- `12-Month Default Flag` holds probabilities in [0, 1];
- all 137,091 rows are present.
