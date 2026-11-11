# AIFUL 12-month default: project summary and migration notes

Status as of **Mon 9 Nov 2026**. Written so a new version can be built from a new idea without losing what
v2 and v3 already learned. Sources: `NOTES.md`, `PLAN.md`, `CANDIDATES.md`, `experiments.csv`,
`submissions_log.csv` on `main` (= `v3`, commit `64ea2ca`), and `README.md` / `EXPERIMENTS.md` on `v2/main`
and `v2/np-model`. C05 was not yet pushed to GitHub; its row comes from the Probspace leaderboard only.

---

## 1. Objective and context

- **Competition**: AIHack Thailand 2026 selection round, hosted on Probspace. Data from AIFUL (Japanese
  consumer-loan company).
- **Task**: predict the probability that a loan applicant **defaults within 12 months**
  (`12-Month Default Flag` = 1).
- **Metric**: ROC AUC. Only the ranking of applicants matters, so probabilities need no calibration and rank
  averaging is the natural way to blend.
- **Boards**: the public board scores part of the test set (share unknown; about 30% assumed); the private
  board on the rest decides the ranking.
- **Rules that shape the work**:
  - 30 uploads per day, shared by the team, reset at 22:00 ICT.
  - **Pick up to 2 already-uploaded files before 10:00 ICT, Sat 14 Nov.**
  - A mentor confirmed the earlier application's label may be used.
  - Explainability does not constrain the picks.
  - The data must be deleted after 14 Nov.
- **Leaderboard on 8 Nov**: we were 26th at 0.65257. 30th place was 0.65224. The top 10 spanned 0.65364 to
  0.66080. Our stated target is 0.66080 or more.
- **Where we are now**: best public **0.65456 (C05)**, +0.0020 over the v2 best.

## 2. The data

| File | Rows | Notes |
|---|---|---|
| `train_dataset.csv` | 68,546 | with the label; 9.68% defaults |
| `test_without_gt.csv` | 137,091 | no label |
| `submission_template_for_test.csv` | 137,091 | the required ID order (equals the test file order; neither file is sorted by ID) |
| `data_dictionary_customers.xlsx` | — | column descriptions |

25 integer columns, no missing values, plus `ID` and the label:
- **10 numbers**: Age (in months), Residence Period (in months), Declared Annual Income, Declared Borrowing
  Amount, Desired Credit Limit, Rent Burden, Declared Number of Borrowings, Number of Dependents, Number of
  Dependent Children, Payday.
- **4 flags**: Home / Mobile / Employer Phone Number Available, Driver Licence Number Available.
- **11 coded categories**: Application Channel, Gender, Marital Status, Occupation, Industry, Employment
  Type, Insurance Type, Company Size, Business Entity Type, Residence Type, Residence Ownership Status.

What we know about it:
- **The ID hides the application date**: `ID = SAS day × 10000 + sequence within the day`. Day 21185 is
  2018-01-01, and every row falls in 2018.
- **Train and test are a random split**: an adversarial model scores AUC about 0.50. Train and test rows
  interleave at random within each day.
- **The signal is weak**: the best models reach about 0.655 honest CV.
- **Unit-entry mistakes**:
  - income or borrowing ≥ 100M yen is 10,000× too high;
  - rent between 1 and 9,999 is 10× too low;
  - rent ≥ 1M is unusable.
- **Non-linear money effects**:
  - Income is an inverted U, which is why its univariate AUC is only 0.503: the lowest decile defaults
    at 6.9%, the middle at 10–10.7%, the top at 8.4%.
  - Borrowing is not monotonic: zero borrowing defaults at 8.2%, 100k yen at 12.6%.
- **Time of day**: the default rate rises slightly later in the day, from about 9.4% in the first half to
  10.1% in the second.
- **No drift**: the default rate per day is consistent with chance (dispersion 1.05).
- **Learning curve**: still rising at 100% of the training rows. Every extra 10% of rows is worth about
  +0.001 AUC, so **never hold out data you don't need to**.

## 3. History at a glance

| Version | Where | Idea | Best public |
|---|---|---|---|
| AiHack | teammate's separate folder (not in this repo) | raw-feature models, its own blend | about 0.6533 CV on its setup; its OOFs were used as v3 blend members |
| **v2** | branches `v2/main` (= old `main`) and `v2/np-model` | feature engineering, Optuna tuning, feature selection, 6-group rank blend | 0.65257 (H2) |
| **v3** | `main` = `v3` | honest validation, DAE representation, wide ensemble, nested blending | **0.65456 (C05)** |

## 4. Every public score

CV for v2 rows is the old optimistic setup; for C01, C03 and C05 it is honest CV.

| File | Version | What it is | CV | Public | Gap |
|---|---|---|---|---|---|
| 01_lgb_full | v2 | LightGBM, feature set v1 | 0.65437 | 0.65108 | −0.0033 |
| 11_lgb_clean | v2 | LightGBM, feature set v3 | 0.65458 | 0.65082 | −0.0038 |
| 15_lgb_tuned_v3 | v2 | tuned LightGBM | 0.65498 | 0.65156 | −0.0034 |
| 21_cat_sel | v2 | untuned CatBoost, 53 features | 0.65272 | 0.64916 | −0.0036 |
| 22_lgb_tuned_sel_3s | v2 | tuned LightGBM, 53 features | 0.65574 | 0.65182 | −0.0039 |
| 37_cat_tuned_sel_5s | v2 | tuned CatBoost | 0.65600 | 0.65011 | −0.0059 |
| 54_cat_tuned_sel_v4x_full | v2 | tuned CatBoost + v4 extras | 0.65648 | 0.64950 | −0.0070 |
| B1 | v2 | LightGBM + CatBoost + logistic regression | 0.65524 | 0.65146 | −0.0038 |
| B2 | v2 | 7-model blend | 0.65588 | 0.65172 | −0.0042 |
| B3 | v2 | + seed bagging | 0.65680 | 0.65232 | −0.0045 |
| B6 | v2 | blend of tuned groups | 0.65775 | 0.65247 | −0.0053 |
| F4 | v2 | final blend, full-data refits | 0.65797 | 0.65237 | −0.0056 |
| H1 (= F5) | v2 | F4 with fold-model test predictions | 0.65797 | 0.65256 | −0.0054 |
| H2 | v2 | mix of refit and fold-model predictions | 0.65797 | 0.65257 | −0.0054 |
| C01_v3only_all | v3 | only new v3 models (random GBMs, DAE models, raw view) | 0.65614 | 0.65321 | −0.0029 |
| C02_e5_all_1 | v3 | v2's old predictions + new v3 groups | 0.65786 (inflated) | 0.65366 | −0.0042 |
| C03_honest_all_1 | v3 | v2's configs retrained honestly + new v3 groups | 0.65726 | 0.65387 | −0.0034 |
| **C05_honest_lin_3** | v3 | not pushed yet; the name suggests C03 plus a linear (logistic-regression) group, unconfirmed | ? | **0.65456** | ? |

Pattern:
- **Honestly built files land about 0.003–0.0035 below their CV**: LightGBM-type files in v2, and C01 and C03.
- **Files that relied on CV-picked choices land 0.005–0.007 below**: tuned CatBoost and the v2 final
  blends.

## 5. Lesson 1: validation (the most important thing to carry over)

**v2's CV was inflated in three stacked ways:**
1. early stopping on the scored fold: +0.0003 for LightGBM, +0.0009 for CatBoost;
2. Optuna picked the best of 35–80 settings on the same 68,546 rows: tuned CatBoost's +0.0033 CV became
   +0.0010 public;
3. null-importance feature selection used all training labels: +0.0008 CV became +0.0003 public.

Re-scored honestly, v2's tuned models drop from about 0.6560 to 0.6545–0.6548: **about 0.0014 of optimism**.

**The rule that follows:** honestly measured gains transfer to public at about 1×. Gains picked by CV
transfer at about 0.3×.

**The v3 honest harness** (`common.py`), which is what to reuse:
- Stratified 5-fold on 100% of train, repeated over fold seeds 0, 1, 2 (identical to v2's splits, so old
  prediction files line up row for row).
- Early stopping on a 10% slice of each fold's **training** rows. The model is then refit on the whole
  training fold for 1.1× the best number of rounds.
- Test predictions = the average of the fold models. No 100% refit: a v2 holdout check showed the 1.2× full
  refit hurt 7 of 8 model types, by up to −0.0012 with target encoding.
- Every fold, seed and test prediction is saved, so any run can join a blend later.
- **Blend weights by nested CV**: the weights are chosen on 4/5 of the rows and scored on the other 1/5.
- **Proof it works**: C03 was expected at 0.65376 and scored 0.65387 on public. C01 landed 0.0029 below its
  honest CV.

**Noise: treat smaller differences as no difference.**

| Comparison | SD |
|---|---|
| One OOF AUC on all training rows | 0.004 |
| Paired difference, two similar models, same 3 fold seeds | 0.0005 |
| Public board, one score (30% assumed) | 0.005 |
| Public board, paired, two similar blends | 0.0003–0.0004 |
| Public board, paired, two different model families | 0.001 |
| Private board, one score | 0.003 |

**Decision rules used in v3:**
- A change is real when the paired gain on the same 3 seeds is at least **+0.0008**.
- Smaller gains are kept only as blend members, and only if their rank correlation with the blend is below
  0.97.
- A new candidate file is built only if honest CV beats the best by **+0.0005** or more.
- Public scores never choose; they only veto a broken file (one landing 0.003 or more below its expected
  public score).

## 6. Lesson 2: features (+0.0036 CV, the largest single source)

v2 built 78 features from the 25 columns (`src/features.py`, identical in v2 and v3). Counts and
frequencies use train and test together; the label is never used.

| Group | Examples | Effect |
|---|---|---|
| Date from the ID | day, weekday, sequence, applications that day, `seq_frac` | helps (dropping them: −0.0006) |
| Calendar | days to/since payday, birth month, month | small; applying just before payday signals cash stress |
| Cleaned money | income/rent/borrowing with unit mistakes fixed | needed for meaningful ratios |
| Lending-cap room | income/3 − borrowing − requested limit | Japan's lending cap |
| Ratios | debt-to-income, rent-to-income, loan size, share of life at the current address | standard credit signals |
| Data-entry flags | round numbers, residence ≈ age, residence in whole years | helps (dropping them: −0.0004) |
| Value frequencies | how many applicants gave exactly this value | helps (dropping them: −0.0005) |
| Category-combo frequencies | job × industry, housing × ownership, … | rare combinations are informative |

Steps: raw 25 columns 0.65101 → feature set v1 0.65437 (**+0.0034**) → v3 with calendar and cleaned money
0.65458.

**Didn't help:**
- feature set v4 (profile rarity, contradictions, income vs peers): −0.0003 for LightGBM, +0.0001 for CatBoost;
- logistic regression with feature pairs: −0.0023;
- kNN target features (v3, E2): −0.0012.

**Use with care:** the 53-feature null-importance selection was chosen with all the labels. v3 builds every
new model on all 78 features.

## 7. Lesson 3: models

| Model | Honest CV alone | Verdict |
|---|---|---|
| LightGBM, untuned, 78 features (e001, the reference) | 0.65384 | core model |
| LightGBM, v2-tuned, 53 features (e030) | 0.65481 | blend member |
| LightGBM + target encoding of 6 category combos (e033) | 0.65447 | blend member, large weight |
| XGBoost, v2-tuned (e036) | 0.65447 | blend member |
| CatBoost, v2-tuned (e039) | 0.65458 | blend member, large weight |
| 8 random LightGBM settings | 0.6523–0.6545 | small blend members (diversity) |
| 8 random XGBoost GPU settings | 0.6515–0.6541 | small blend members |
| Random CatBoost GPU settings | 0.6498–0.6519 | weak; only some used |
| LightGBM / CatBoost on the 25 raw columns | 0.6503–0.6512 | small members (a different view of the data) |
| **LightGBM + 64 DAE components** (e020, e027, e040) | 0.6539–0.6545 | **the main new gain**: same score as e001, rank correlation 0.95, blend +0.0015 |
| XGBoost + DAE components (e035) | 0.6535 | member |
| **MLP on DAE activations** (e019–e034) | 0.641–0.645 | weak alone but the most different (rank correlation 0.84–0.86); about 12% of C03 |
| Logistic regression, 20 quantile bins, one-hot, C = 0.02 | (v2) | small v2 member; the C05 name suggests it was added back |

**Denoising autoencoder (DAE)**, `src/dae.py` (borrowed from the Porto Seguro winning solution):
- **Inputs**: numbers rank-gauss scaled, flags 0/1, categories one-hot.
- **Training**: train + test together (205,637 rows, no labels). Swap noise replaces each field with
  another row's value with probability 0.15. The network has 3 layers of 1,024 units and rebuilds the clean
  row (MSE loss), for 300 epochs (about 16 minutes on the GPU).
- **What we use from it**: its 3,072 hidden values, either compressed to 64 principal components for the
  GBMs, or fed whole to the MLP.
- **Settings already tried**: dae1 (3×1024, swap 0.15) was best for trees. dae2 (3×1500, swap 0.3) was
  worse for trees and equal for the MLP. dae3 (4×768, swap 0.1) was queued; its result isn't recorded yet.
- **Effect**: the DAE groups add **+0.0012** to the honest blend.

**Tuning:** Optuna added +0.003 per CatBoost or XGBoost model, but only about 0.3× of it reached public.
v3 did no new tuning; only a nested re-tune (choose on seeds 0–1, confirm on seed 2) is considered safe.

## 8. Lesson 4: blending

- **Method** (`scripts/e5_blend.py`):
  1. Turn each run's predictions into ranks from 0 to 1.
  2. Average related runs into groups.
  3. Choose group weights by **greedy selection with replacement**: start from the best group, add
     whichever group raises the AUC most, 80 steps, and keep the best combination.
  4. Repeat inside a **nested 5-fold** split and average the weights.
  5. Old CatBoost is capped at 0.30.
- **C03 weights**: DAE-feature GBMs 0.30, old LightGBM + target encoding 0.28, old CatBoost 0.25, DAE MLPs
  0.12, rest about 0.05.
- **Key insight**: a blend gains from *different* models, not from stronger or re-weighted ones. v2's
  B6, F4, F5 and H2 had test rank correlation 0.995–0.999 with each other and all scored 0.6523–0.6526.
  v3 moved public only by adding new views of the data (the DAE, raw columns, random settings).
- **Didn't help:** logistic-regression stacking (+0.0001), optimised blend weights (±0.0001), weights
  re-fitted on a holdout (no gain).

## 9. Tried and dropped (don't repeat without a new reason)

| Idea | Result |
|---|---|
| Leak / structure audit (row order, duplicates, same-day labels, file position) | no usable signal |
| Repeat applicants (matched by birth month, job, payday) | about 740 real pairs, but only about 200 training rows have an earlier application, and its label shows no link (0.053 vs 0.084) |
| kNN target-rate features / kNN model | −0.0012 / blend weight 0.004 |
| Pseudo-labelling the test set (weight 0.3) | −0.0001 |
| Feature set v4 | no gain |
| Per-channel models | −0.0039 |
| DART / extra_trees / linear trees | −0.003 / −0.0027 / −0.0074 |
| Monotone constraints | −0.0004 |
| Shallow LightGBM (4 leaves) | −0.0016 |
| max_bin 63 / 127 / 511 | −0.0001 |
| Lower learning rates (LightGBM 0.004, CatBoost 0.015) | no gain, 2–2.5× slower |
| Explainable Boosting Machine, sklearn MLP on bins, plain MLP | 0.630–0.645, no blend gain |
| CatBoost with numbers as extra categories | no gain |
| 10-fold CV | no gain on holdout; its higher CV was early-stopping optimism |
| Full-data 1.2× refit for test predictions | hurt 7 of 8 model types |
| A 10% holdout (old setup B) | too small to resolve 0.001 effects (SE 0.012), and it costs about 0.001 AUC |
| Bigger / noisier DAE (dae2) for trees | worse than dae1 |

## 10. Ideas not yet tried (candidates for the new version)

- **Tabular foundation models: TabPFN, TabICL, TableFM.**
  - TabPFN was built for small tables; we have 68.5k rows, so it would need subsampling or splitting.
  - TabICL scales to our size.
  - It's not clear which model "TableFM" refers to.
  - Best use: an extra, *different* blend member under the honest harness.
- **AutoGluon.**
  - Strong defaults and stacking with little code, so it's a good check on whether we missed something.
  - Its internal CV must be replaced or checked with our honest folds, or its scores will be inflated
    again.
- **Literature:** similar competitions (Home Credit, Porto Seguro, Lending Club) and credit-scoring papers,
  for features and methods.
- **Outside data:** check the rules first. The columns are anonymised codes, so it can't be joined row by
  row; at most it can add context by date (Japanese macro data).
- **Deeper EDA:** default-rate plots by age, income, borrowing and channel, and anomaly flags beyond the
  unit mistakes.
  - Class imbalance (9.7%) rarely matters for AUC; one check with class weights is enough.
- **From the v3 plan, still open:** seed bagging of the strongest members, the dae3 result, and a nested
  re-tune of the DAE-feature LightGBM.

## 11. Rules for the new version (so its results stay comparable)

1. **Reuse `common.py`'s folds** (stratified 5-fold, seeds 0, 1, 2). Then every new model's out-of-fold
   predictions line up with the v2 and v3 ones and can be blended with C03/C05 directly.
2. **Score honestly:** no early stopping, tuning or selection on the rows being scored. Compare against e001
   (0.65384) with the paired difference on the same seeds.
3. **Judge a new model by what it adds to the blend, not by its score alone.** Check its rank correlation
   with the current blend: the DAE MLP scored only 0.644 and still earned 12%.
4. **Save the out-of-fold and test predictions of every run.**
5. **Log every run** in `experiments.csv` and every upload in `submissions_log.csv` (`submit.py record`).
6. **Check every submission** with `submit.py check`: template ID order, 137,091 rows, values in [0, 1].

## 12. Where things are

| What | Where |
|---|---|
| v2 code, logs, every v2 prediction (`oof/*.npy`) and submission file | branch `v2/main` (10-fold extras on `v2/np-model`) |
| v3 code, plan, notes, logs | `main` (= `v3`) |
| v3 predictions (`runs/`), blends (`blend/`), DAE caches (`cache/`), C-series files (`submissions/`) | **not in git**: only on the teammate's machine |
| Competition data | local `data/` here; v3's `common.py` reads `../Hacker/data`, so that path must be changed to `data/` to run v3 on this machine |
| C04 and C05 details | not pushed yet: ask the teammate to push `NOTES.md` / `CANDIDATES.md` |

## 13. Do we need to re-run the C series?

**No, not for the migration.** Their scores, CV, contents and weights are recorded here and in the logs. What
a new version actually needs is the **saved predictions**, not a re-run: the teammate's `runs/`, `blend/` and
`cache/` folders (or at least the C03/C05 out-of-fold and test files). With those, any new model can be
blended with C05 in minutes.

Re-running from scratch takes several hours (the GPU queue alone is about 2.5 hours) and gives slightly
different numbers. It's only worth it if the teammate's files can't be shared, or to check that this
machine reproduces e001 (about 0.6538, a few minutes on the CPU).
