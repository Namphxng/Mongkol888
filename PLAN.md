# v4 plan: trying the new ideas (Mon 9 to Sat 14 Nov 2026)

Source ideas: `Pipeline Improvement Idea.md` (section 1 foundation models and AutoML, section 3 deeper EDA).
Section 2 (research: literature and outside data) is archived in `history/archive/research_idea.md` and is not
part of this plan.

**Deadline:** pick up to 2 already-uploaded files before **10:00 ICT Sat 14 Nov**. Ideas freeze Fri 12:00.

**How we decide:** by the leaderboard's tendency.
- Each upload changes one thing from a file already on the board, so the public difference shows what that
  change did.
- Two blends built on the same base differ on public by about ±0.0004 from chance alone. A difference of
  about +0.001 or more is a real signal; smaller is a tie.
- The harness still logs each model's honest CV for free. A file landing 0.003 or more below its expected
  score is treated as broken, not as a tendency.

**Machine:** this Mac only (M3, 8 GB). One heavy job at a time. Overnight runs go through `caffeinate -i`
so the Mac doesn't sleep.

---

## Step 0. A base to add the ideas to (Mon night, overnight)

**Why:**
- The leaderboard can only show an idea helping if the idea is added to a strong blend. TabICL alone would
  score about 0.62–0.63 on public and say nothing.
- C03/C05's saved files are on the teammate's PC, so C03's strongest members are rebuilt here instead. All
  of them run on the CPU, apart from the DAE, which runs on the Mac's GPU.

| Order | Run | v3 equivalent | v3 honest CV |
|---|---|---|---|
| 1 | `exps/e5_old_lgb_tuned2.py` | e030 | 0.65481 |
| 2 | `exps/e5_old_lgb_tuned2_te.py` | e033 | 0.65447 |
| 3 | `exps/e5_old_xgb_tuned.py` | e036 | 0.65447 |
| 4 | `exps/e5_old_cat_tuned.py` (about 40 min) | e039 | 0.65458 |
| 5 | `exps/e5_lgb_rand0.py`, `exps/e5_raw_lgb_codes.py` | e010, e018 | 0.65445, 0.65115 |
| 6 | `src/dae.py dae1` (300 epochs, about 25 min on the Mac's GPU) | dae1 | — |
| 7 | `exps/e3_lgb_dae1.py`, `exps/e3_lgb_dae1_b.py`, `exps/e3_lgb_dae1_c.py` | e020, e027, e040 | 0.6539–0.6545 |
| 8 | `scripts/dae_nn.py dae1 --hidden 256 --wd 1e-2` | e026 | 0.64437 |
| — | v2 linear model `hk:lr_C0.02_b20` (already in `v2/oof`) | C05's probable extra | — |

- **Total:** about 4–5 hours.
- **Then:** blend **B0** = nested-CV rank blend of the runs above (`blend.py`). Expected honest CV about
  0.657, close to C03's 0.65726.
- **Upload B0 on Tue morning** as the reference file. Expected public about 0.6535–0.6540, close to C03's
  0.65387.

## Step 1. TabICL (the main idea; Tue to Wed noon)

**Measured on this Mac** (fold 0, 3,000 scored rows, 1 estimator, CPU with context caching). The Mac's GPU
ran out of memory: macOS and the other apps already hold most of the 8 GB.

| Context rows | Fit | Predict | AUC on the 3,000 rows |
|---|---|---|---|
| 5,000 | 7 s | 0.9 ms/row | 0.6006 |
| 20,000 | 284 s | 1.7 ms/row | 0.6175 |
| 40,000 | did not finish: the Mac ran out of memory (16 GB of swap in use), stopped after 4 min | | |
| LightGBM e042 (full 55k fold), same rows | | | **0.650** |

The fit time grows with the square of the context size, so a full 55k context per fold is too slow.

**Plan:**
1. **Harness:** add a `tabicl` model type to `common.fit_predict` (no early stopping; "fitting" just stores
   the context). Add an optional `FOLD_SEEDS` setting so a slow model can run on fold seed 0 only (5 folds
   instead of 15). Its out-of-fold predictions are still valid for every training row.
2. **Context bagging:** split each fold's training rows into 3 separate contexts of about 18k rows and
   average the 3 predictions. Every training row gets used, and the cost grows only in proportion to the
   rows. Estimate: about 24 min per fold, about 2 h for 5 folds.
3. **Variants**, each only if the previous one looks promising:
   - 78 features, then the 25 raw columns;
   - 1 estimator, then 4;
   - no contexts above about 20k rows: 40k did not fit in 8 GB.
4. **Go / no-go:**
   - Go if the out-of-fold AUC is 0.635 or more, the rank correlation with B0 is 0.95 or less, and blending it
     into B0 adds +0.0005 or more by nested CV. Then upload **B1 = B0 + TabICL**.
   - Otherwise drop it and move to Step 2.

## Step 2. AutoGluon (Wed to Thu)

- **CPU presets only.** The `extreme` preset, which adds TabICL, TabPFN and TabDPT, needs an NVIDIA GPU.
- **Run inside our folds:** one AutoGluon model per fold, trained on that fold's training rows. It predicts
  the scored fold and the test set. Fold seed 0 only, preset `high_v150`, a time limit of about 15 min per
  fold, about 1.5 h in total.
- **Watch memory:** with 8 GB, limit it to its GBMs and neural nets.
- **What it's for:** a check on whether we missed something, and a source of different members (its neural
  nets). Same go / no-go as Step 1. Upload **B2** = the best blend so far plus AutoGluon.

## Step 3. TabPFN and "TableFM" (only if Step 1 shows foundation models add something)

- **TabPFN 3.5:** its weights are non-commercial only. Check the competition rules or ask a mentor first. On
  this CPU it would be as slow as TabICL.
- **"TableFM":** skipped until whoever suggested it names the exact model.

## Step 4. Deeper EDA, then new features (Tue to Thu, alongside the steps above)

This is light work and runs while the heavy jobs train.
1. **Default-rate tables and plots** by age, income, borrowing, channel, date, weekday and time of day, saved
   to `reports/eda_*`. Aggregates only, never single rows.
2. **Segments:** two- and three-way combinations (e.g. young + renting + many loans) whose default rate is far
   from 9.7% and that have 300 rows or more.
   - Found on fold seeds 0–1 and confirmed on seed 2, so noise isn't mistaken for a pattern.
   - Survivors become segment flags, or in-fold target-encoded combinations (`TARGET_ENCODE`).
3. **Anomalies** beyond the unit-entry fixes. v2's "contradiction" features (feature set v4) gave nothing, so
   only genuinely new checks.
4. **Imbalance:** one run of the e042 settings with class weighting (`is_unbalance`). One check, not a
   rebuild.
5. **Testing:** each batch of new features is one LightGBM run against e042. Features that help go into a new
   member, and then **B3** = the best blend plus that member.

## Uploads and the final picks

| When | File | What it shows |
|---|---|---|
| Tue morning | B0 | the local rebuild lands near C03/C05 |
| Wed | B1 = B0 + TabICL | whether TabICL helps |
| Thu | B2 = best + AutoGluon | whether AutoGluon helps |
| Thu/Fri | B3 = best + EDA features | whether the new features help |
| Fri afternoon | the best combination | the final v4 candidate |

**Saturday picks:**
- Keep **C05** (0.65456, already uploaded) as one pick, unless a v4 file beats it clearly (+0.001 or more on
  public).
- The other pick is the best v4 file.

## Day plan

| Day | Daytime | Night (unattended) |
|---|---|---|
| Mon 9 | plan; TabICL timing | Step 0: base members + DAE |
| Tue 10 | B0 blend + upload; TabICL harness; EDA tables | TabICL run 1 (fold seed 0) |
| Wed 11 | TabICL verdict, B1; AutoGluon set-up; EDA segments | AutoGluon (fold seed 0) |
| Thu 12 | B2; EDA features into a LightGBM member | spare: extra TabICL variant or seed bagging |
| Fri 13 | **freeze 12:00**; B3 and the final candidate uploaded | none |
| Sat 14 | pick 2 files before 10:00 | none |
