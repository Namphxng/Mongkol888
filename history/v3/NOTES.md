# v3 notes

Running log for the last week of the AIHack Thailand 2026 selection round. The plan is `PLAN.md`; this file
records what actually happened. Aggregates only: no data rows ever go here.

## Facts
- Deadline: pick up to 2 already-uploaded files before **10:00 ICT Sat 14 Nov**. Quota 30/day, shared with
  teammates, reset 22:00 ICT.
- Leaderboard (as of Sun 8 Nov): team **26th**, team best public **0.65257** (a teammate's file); 30th place
  0.65224; top 10 span 0.65364 to 0.66080. Submission history is visible on Probspace.
- Public-board fraction: unknown. `final_check.py` (setup-B holdout) was never run.
- Mentor answer: the earlier application's label may be used (E1, if repeat applicants exist).
- Explainability does not constrain the picks.

## Setup decisions
- **Data is read in place from `../Hacker/data`** (see `common.CONFIG`). No new copy of the competition files
  exists in v3, so the 14 Nov deletion covers the same folders as before (Hacker, AiHack, Downloads).
- `.gitignore` excludes data/, oof/, runs/, blend/, submissions/ before the first commit.
- Environment: `.venv` with the old project's exact package versions, plus torch 2.15.0+cu132 (GPU visible).
- Harness adapted from `Hacker/common.py`: no holdout, fold seeds 0/1/2 (identical splits to old setup A),
  honest early stopping (10% slice of the training fold, refit at 1.1x), per-fold test predictions saved.
- `preds.py` loads old predictions: `hk:<run>` (Hacker .npy), `hk:blend:<stem>`, `ah:<exp_id>` (AiHack CSV
  joined on ID). Verified: it reproduces every logged OOF AUC exactly (lgb_clean 0.65458, F4 0.65797,
  AiHack e023 0.65159, ...).
- Template ID order equals the test file order (checked). Neither file is sorted by ID: to look at in E1.
- `submit.py check` treats Windows line endings as a warning, since Probspace accepted F4 with them.

## Experiments

### e001 — E0 baseline (Sun 8 Nov)
- Changed: nothing new; untuned LightGBM with the old `lgb_clean` settings on all 78 v3 features, under the
  honest v3 harness. Full-data refit saved (1373 rounds; rank corr with fold-average test 0.9971).
- Honest CV **0.65384** (repeats 0.65187 / 0.65232 / 0.65135). Target 0.6543 +/- 0.001: **pass**. Versus the
  old honest re-score of the same model (0.65430): -0.00046, bootstrap SD 0.00028, OOF rank corr 0.997.
- Keep: this is the reference for every later paired comparison (`--parent e001`).
- Smoke tests: nested blend of e001 + three old Hacker runs gives 0.65758 honest; submission writer and
  checker work (smoke-test file deleted, nothing uploaded).

### E1 — structure and leak audit (Sun 8 Nov)
Script `scripts/e1_audit.py`; full outputs in `reports/e1_*.txt` (aggregates only).
- Changed: no model change; seven diagnostics on row order, duplicates, same-day labels, repeat applicants,
  within-day sequence, money deciles, and file position.
- Honest CV vs baseline: no lever found. The only stacked test (file position on top of e001) gives 0.65371
  vs 0.65378 for e001 alone.
- Drop every E1 lever; nothing goes into a model. Details:
  - **Duplicates**: 2 train rows share all 25 columns; 36 share the 10-column identity subset. Negligible.
  - **Same-day labels (diagnostic only)**: window +/-20 in ID order AUC 0.5103, same-day-only 0.5081 vs
    within-day-shuffle control 0.5035 +/- 0.0051. Within noise; day-level default-rate dispersion 1.05 (chance).
  - **Repeat applicants**: real but rare. Pairs with consistent residence advance: 3,416 real vs 2,678 +/- 55
    under the date-permutation control, so about 740 true pairs (z 13.6) among 205,637 rows, and chance
    matches still outnumber them about 3 to 1. Roughly 200 training rows have a genuine earlier application,
    below the "few hundred" bar. The earlier label shows no positive link (later-default rate 0.053 when the
    earlier defaulted, n 38, vs 0.084). Not built.
  - **File order**: position predicts default weakly (AUC 0.511), but both files are ordered by within-day
    position (rank corr 0.995 with `seq_frac`), which is already a v3 feature; e001 already predicts the trend.
  - **Within-day sequence**: numbers are dense (no gaps), train/test interleave at random (dispersion 1.05);
    default rate rises slightly later in the day (about 0.094 in the first half, 0.101 in the second).
  - **Income** is an inverted U (lowest decile 0.069, middle 0.10 to 0.107, top 0.084): explains its 0.503
    univariate AUC; trees handle it, cleaning rule fine. Borrowing is non-monotonic too (zero 0.082, 100k 0.126).
- Implication (PLAN.md section 0): E1 was the only route to 0.6608 that the data could reveal, and it found no
  unused information. The top team's edge is modelling, something not detectable from aggregates, or luck.
  The week's weight moves to E2, E3 and the robust blend E5.

### E2 — out-of-fold kNN target features (Sun 8 Nov)
- Changed: five kNN columns (default rate of the 50/200/1000 nearest training rows, a distance-weighted rate,
  a label-free density) added to the e001 LightGBM (e004); and the kNN rate alone saved as a model (e006).
  The kNN rates themselves are informative (univariate out-of-fold AUC up to 0.6065).
- Honest CV vs baseline: e004 0.65263, -0.0012 vs e001 (bootstrap SD 0.0008, rank corr 0.977). e006 as a
  blend member: weight 0.004, blend 0.65380 vs 0.65384.
- Drop both (stop rule: below +0.0005 and rank corr above 0.97).

### Running from Sun 8 Nov evening (user: proceed with the whole plan without asking)
- Locks queue per device (`WAIT_FOR_LOCK=1`): at most one GPU job and one CPU job at a time.
- GPU: 8 random XGBoost settings (e002-e009 so far) -> DAE config 1 (3x1024, swap 0.15, 300 epochs) ->
  supervised MLP on its activations -> raw-view CatBoost -> 8 random CatBoost settings.
- CPU: 8 random LightGBM settings -> raw-view LightGBM (codes as categories, codes as numbers) -> LightGBM on
  e001 features + 64 DAE principal components.
- First nested blend of the old groups only (`scripts/e5_blend.py`): 0.65771 pooled vs F4 recipe 0.65797 on
  the same groups, difference -0.00028 +/- 0.00040 over 30%-size subsets. AiHack's raw-feature models take 14%
  of the weight, a sign that a different feature view adds diversity; hence the raw-view runs above.

### E5 members so far: random XGBoost GPU settings (e002, e003, e005, e007, e008, e009, e011, e013)
- Alone 0.6516 to 0.6541 honest CV, rank corr 0.984 to 0.993 with e001. Blend members only.

### E3 (b) — supervised MLP on DAE config 1 activations (e019)
- Changed: DAE dae1 (3x1024, swap noise 0.15 per field, 300 epochs on train + test, 16 min, reconstruction
  MSE 0.105); MLP 512-256 with dropout 0.4 on its 3,072 activations, honest early stopping.
- Honest CV: 0.64098 alone (-0.0129 vs e001; the old plain MLPs scored 0.634 to 0.637), OOF rank corr 0.84.
  Nested blend with e001: 0.65478 (+0.00093, weight 0.21); in a 12-member blend it keeps weight 0.08.
- Keep as a blend member; drop as a single model. It overfits after about 5 epochs, so next: regularised heads
  (lr 1e-4, dropout 0.5, weight decay) and DAE config 2 (3x1500, swap 0.3).

### E3 (a) — LightGBM on 78 v3 features + 64 DAE components (e020)
- Changed: the 64 principal components of dae1's activations (label-free, 96% of their variance) added to e001.
- Honest CV: 0.65393 (+0.0001 vs e001) alone, but OOF rank corr 0.953: a different model of equal strength.
  Nested blend e001 + e020: **0.65544 (+0.0015)**, weights about 50/50.
- Keep as a blend member (passes the 0.0008 bar at blend level; eligible for Pick A). More models in this view
  queued: LightGBM with random setting 0, LightGBM on raw columns + components, XGBoost GPU, dae2 components.

### E5 raw view and random LightGBM (e010, e012, e014-e018)
- Raw-view LightGBM: codes as categories (e017) 0.65031, codes as numbers (e018) 0.65115; rank corr 0.95 / 0.94.
  Blend with e001: +0.0003 / +0.0008.
- Random LightGBM settings on 78 features: 0.6526 to 0.6545 alone (setting 0, e010, is +0.0006).
- Honest v3-only nested blend of e001, e020, e018, e019 (+ e017 at weight 0): **0.65576**, +0.0019 over e001,
  every member untuned and honestly scored.

### E3 more DAE-feature models and heads (e022-e029)
- LightGBM random setting 0 + dae1 components (e027): 0.65426, rank corr 0.944. Raw columns + dae1 (e028):
  0.64984, rank corr 0.913 (the most different model so far). v3 + dae2 components (e029): 0.65307, 0.959.
- Regularised MLP heads on dae1: 0.64282 (lr 1e-4, dropout 0.5) and 0.64437 (256 units, weight decay 1e-2).
  Still under the plan's 0.645 bar for the network alone; kept as blend members only.
- Raw-view CatBoost GPU (e022): 0.65096.

### E5 blend status (Sun 8 Nov, night)
- All groups, nested greedy (`blend/e5_all_1`): 0.65787 pooled vs F4 recipe 0.65797 on the same OOFs; the DAE
  GBM group takes 0.16 and the DAE network 0.08. Tie, but tilted: the old groups' OOFs carry early-stopping
  and tuning optimism, the new ones do not.
- Fair test, honest v3 runs only (`blend/v3only_all` vs `v3only_nodae`): **0.65614 with the DAE groups vs
  0.65494 without: the DAE representation adds +0.0012 honestly.** E3 verdict: keep (as blend members).
- The F4 recipe's honest equivalent is about 0.6559 (public 0.65237 plus the usual 0.0035 LightGBM gap), so the
  all-honest, all-untuned v3 blend is at least level with F4.
- Next fairness step, running on the CPU: the four old tuned configurations (LightGBM, LightGBM + TE, XGBoost,
  CatBoost on the 53 features) re-scored under the honest harness, so old and new groups compete on equal terms
  (tuning optimism remains; early-stopping inflation goes).

### E3 DAE config 2 (e034) and the stop rule
- Changed: dae2 = 3x1500, swap noise 0.3, 300 epochs (17 min, reconstruction MSE 0.214); regularised head
  (lr 1e-4, dropout 0.5, weight decay 1e-3).
- Honest CV: 0.64450 alone (-0.0093 vs e001), rank corr 0.86; equal to the best dae1 head (0.64437).
- Stop rule met (two DAE configurations, network below 0.645): no more DAE network work. The DAE networks
  (e019, e024, e026, e034) stay as one low-weight blend group; the DAE-feature GBMs stay the main use.

### Public scores (uploaded by the user, Sun 8 Nov ~21:50, quota day 8 Nov)
| File | Honest CV | Public | Gap | vs F4 (0.65237) |
|---|---|---|---|---|
| C01 all-honest v3 blend | 0.65614 | **0.65321** | -0.0029 | +0.0008 (rank corr 0.974, paired SD ~0.001) |
| C02 old + new groups | 0.65786 (inflated) | **0.65366** | -0.0042 | +0.0013 (rank corr 0.995, paired SD ~0.0003) |
- C02 beats F4 by about 4 paired SDs: the new DAE and wide-ensemble groups help on unseen data.
- Honest CV transferred fully (C01's gap -0.0029 vs the usual -0.0035), so the harness is trustworthy.
- C02 vs C01: +0.00045, within chance. Team public best now 0.65366 (10th place was 0.65364 on 8 Nov).
- Both files are now eligible as final picks (finals must be already-uploaded files).

### Paused (Sun 8 Nov ~22:20, user's request)
- All queues stopped, no training process left, locks cleared, no half-written run folders. 37 runs saved.
- Lost: only the two runs in progress (old tuned CatBoost on the CPU, CatBoost random setting 3 on the GPU).
- To resume: `bash scripts/resume.sh cpu` (old tuned CatBoost, DAE-feature LightGBM setting 7; about 30 min)
  and `bash scripts/resume.sh gpu` (CatBoost random settings 3 to 7, DAE-feature CatBoost; about 2.5 h).

### Pushed and resumed (Sun 8 Nov ~23:54)
- The user pushed v3 as branch `v3` of the private repo `Yokebear/AiHackv2` (history checked first: code, notes,
  aggregate reports and score logs only). Later commits need a push by the user; Claude's push is blocked.
- Resumed with `scripts/resume.sh cpu` and `gpu` at 23:54 (CPU about 30 min, GPU about 2.5 h).

### Inherited configs re-scored honestly (e030, e033, e036, e039) and the first all-honest mixed blend
- Old tuned LightGBM 0.65481, + TE 0.65447, tuned XGBoost 0.65447, tuned CatBoost 0.65458 (old method said
  0.65600: about 0.0014 of early-stopping and tuning optimism). DAE-feature LightGBM setting 7 (e040) 0.65450.
- All-honest blend of every v3-harness group (`blend/honest_all_1`, file C03): **0.65728**, +0.0011 over C01.
  Weights: DAE-feature GBMs 0.30, old LightGBM + TE 0.28, old CatBoost 0.25, DAE networks 0.12, rest small.
  Expected public 0.6538 (usual gap) to 0.6544 (C01's measured gap). Rank corr with C02 0.996.
- Caveat: the re-scored old configs still carry tuning optimism (their settings were chosen on these rows),
  so the old CatBoost weight may be a little high; it stays under the 0.30 cap.

### C03 public: 0.65387 (uploaded Mon 9 Nov, quota day 9 Nov)
- Best public so far: +0.0015 over F4, +0.0002 over C02 (rank corr 0.996, within chance).
- Expected 0.65376 from honest CV with the usual 0.0035 gap; landed within 0.0001. With C01 (gap 0.0029),
  two all-honest blends now confirm that honest CV predicts public well. C03 is eligible as a final pick.

### Improvement rounds (user: keep improving until told to stop; user is away)
- CPU: seed-bagged copies (3 seeds per fold) of the three DAE-feature LightGBMs and the old LightGBM + TE.
- GPU: CatBoost settings 4-7 and DAE-feature CatBoost, then DAE config 3 (4x768, swap 0.1) and XGBoost on it;
  then LightGBM on dae3 components on the CPU.
- New version only if honest CV beats the best (C03 0.65726 / C04 when built) by +0.0005 or more.

## Next
- After the GPU queue: C04 (final all-honest blend of everything finished), then improvement rounds, E6 Thursday.
