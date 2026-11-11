# AIFUL 12-month default: plan for the last 5 days (v3)

Written Sun 8 Nov 2026 evening (revised the same evening after two external reviews: same-day-cohort labels
dropped as a lever, decisions on honest CV only, no public-fraction probe, honest pseudo-label teacher,
all new work on 78 features, repeat-applicant matcher given tolerances, a permutation control and a
backward-only rule; third pass: harness adapted from `Hacker/common.py`, one GPU job at a time with
background runs at night, pseudo-labelling dropped, repeat-applicant features eligible for Pick A, day plan
re-cut with E1 spilling into Tuesday), after reading `Hacker` (README, EXPERIMENTS, team_notes, experiments.csv,
blend_log.csv, src/, analysis/, common.py, evaluate.py, params/, oof/results.txt, PUBLIC_LB.*) and `AiHack`
(CLAUDE.md, NOTES.md, logs/experiments.csv, tools/runner.py, src/features.py, tools/blend.py).
Nothing was run on the data. Deadline: pick 2 files before **10:00 ICT, Sat 14 Nov**. That leaves Mon to Fri plus
Saturday morning.

Leaderboard facts (latest from the user): the team is **26th**; the team's best public score is **0.65257**
(a teammate's file; the Hacker best is 0.65247); **30th place is 0.65224**, only 0.0003 below us; the
**top 10 span 0.65364 to 0.66080**. Submission history is visible on Probspace. The stated target is to
reach at least 0.66080.

What the top-10 spread says: 10th place at 0.65364 is only +0.0011 above our best, and 1st sits +0.0072 above
10th. That is the "one team found something" shape (section 0), not a smooth climb, so E1 stays the right
bet. It also means the top-30 line is crowded: 0.0003 separates us from 30th, well inside private-board
luck, so the robust floor (E5, Pick A) matters as much as the ceiling.

## 0. What the target implies

- 0.66080 is **+0.0082 on public** over the team's best. Honest CV gains have transferred to public at about
  1x, so this needs roughly **+0.008 honest CV**, from about 0.6555 to about 0.6635.
- The incremental items below (E2, E3, E5: kNN features, DAE, wide blend) add up to **+0.001 to
  +0.003** even if every one of them works. They cannot reach the target on their own. Only a **discovery**
  can: information in the data that no model so far has used (E1), or a representation that changes the game
  rather than adds a member (E3 at its very best, historically +0.003 to +0.004).
- So the plan is re-weighted: **E1 becomes a full day, not two hours**, and is widened (section 4). E2 and E3
  stay, because they are what we have if E1 finds nothing, and because rank 21 must be defended: the robust
  blend (E5) is the floor, the discovery is the ceiling. Pseudo-labelling (formerly E4) is dropped up front to
  keep the week inside its budget.
- Part of 0.66080 is probably luck: a team that keeps its best of many submissions inflates its score by
  about 0.001 to 0.0025 (the paired spread between its own files, times the max-of-N factor), and a model that
  happens to fit the public rows adds another 0.0015 to 0.003. So the real gap is more likely **0.004 to
  0.007** than the full 0.0083, which is one more reason to let the target drive few risky decisions.
- One more source of evidence costs nothing: **the shape of the leaderboard**. If the top is one team at
  0.6608 and everyone else sits at 0.652 to 0.655, that one team found something (a leak-like signal), and E1
  is the right bet. If scores rise continuously through 0.656, 0.658, 0.660, it is modelling depth, and E3 and
  the wide blend deserve more of the week. Section 6 asks for the top-10 scores.
- Honest statement of odds: I put the chance of reaching 0.6608 by Saturday at roughly one in four, almost
  all of it riding on E1. The chance of improving the team's best by +0.001 to +0.003 and holding a top-30
  place is high. The plan is built so that chasing the ceiling never risks the floor: nothing is picked by
  public score, and Pick A stays the robust blend whatever happens.

---

## 1. Audit of the evidence

### 1.1 What is reliable
- **Data facts**: 68,546 / 137,091 rows, 9.68% defaults, 25 integer columns, no missing values, ID = SAS day
  x 10000 + sequence, all of 2018, adversarial AUC about 0.50. Checked against `data_profile.md` and the code.
- **Feature set v1 to v3 (+0.0036 CV)** is real: it held on public (01, 11, 15 all sit 0.0033 to 0.0039 below CV,
  a stable gap) and the drop-group ablations (03/04/05) agree. Nothing in `src/features.py` uses the target; all
  counts are over train+test, which is legitimate (no labels). I found no leaky feature.
- **Seed bagging and blending families** help a little and are robust kinds of gains (no CV-based choice).
- **The learning curve** (40% to 100% of a fold: 0.6437 to 0.6545) is clean and matters: every 10% of training
  rows is worth about +0.001 AUC. This is the strongest argument against a holdout.
- **The public-score record** (13 files) is the most valuable thing in the old folders. Its two solid facts:
  LightGBM-like files sit about 0.0035 below setup-A CV, and files built with more CV-based selection
  (tuned CatBoost, the final blends) sit 0.0053 to 0.0070 below.
- **Early-stopping inflation** was measured properly (`early_stop_check.py`): +0.0003 LightGBM, +0.0007 to
  +0.0009 CatBoost.

### 1.2 What is misleading or weaker than it looks
1. **Setup-A CV (0.658) is optimistic in three stacked ways**, not one: (a) early stopping on the scored fold;
   (b) Optuna picked the best of 35 to 80 settings on the same 68,546 rows (fold seeds 42/7, but the same
   sample), so "tuned CatBoost +0.0033" was two thirds sample-fitting (public showed +0.0010); (c) null-importance
   selection used all training labels, then was scored on the same rows (+0.0008 CV became +0.0003 public).
   The honest CV of F4 is probably 0.655 to 0.656, which is exactly public 0.6524 plus the normal 0.0035 gap.
   So there is no mystery in the "shrinking transfer": **honest gains transferred at roughly 1x, selected
   gains at roughly 0.3x.** The "0.4 to 0.5x transfer" slope mixes the two and should not be used as a forecast
   for new, honestly measured ideas.
2. **"Every blend lands at 0.6523 to 0.6525 = a plateau of the approach"** is over-read. B6, F4, G1, G2 have test
   rank-correlation 0.995 to 0.999 with each other: they are the same file four times. They prove re-weighting
   does nothing, not that the member models are exhausted.
3. **The 10% holdout of setup B is useless at the resolution that matters, and was never scored** (no record
   anywhere). 6,855 rows with about 663 defaults: the standard error of one AUC is about 0.012, and of a paired
   difference between two similar models about 0.002 to 0.003. It cannot adjudicate 0.001 effects, and it
   costs about 0.001 AUC of training data in every CV run. Setup B's lower numbers (0.6506 vs 0.6563) are fully
   explained by 10% less data (about 0.001), honest early stopping (0.0003), one fold split instead of three, and
   early stopping on a 10% slice (noisier round choice). Nothing in setup B contradicts setup A.
4. **Agent-team conclusions (setup B, 7 cycles)** are single-run comparisons at 0.0005 noise, several from
   one seed. Its "target encoding costs 0.003" disagrees with setup A (TE LightGBM 0.65599 vs 0.65586
   without TE, same seeds). Treat the team notes as hints, not findings.
5. **All "chance" numbers assume a 30% public board.** That is unconfirmed. If the public board is 50% or
   100% of test, the paired noise is smaller and the gap to 0.66080 is even more clearly real; if it is 20%,
   the opposite. The fraction has to come from the rules page or a mentor (section 6).
6. **Pseudo-labelling was tried once** (one weight, one model, LightGBM only, peek early stopping). That is not
   a negative result, just an untested idea; it is nonetheless dropped this round for lack of time (E4).
7. **Repeat-applicant / household matching "no usable signal"** has no run, no numbers and no code in the
   repo. It is the one claim I cannot verify, and it is the kind of thing that would explain a +0.008 team.
   It gets a proper re-check with a matcher and a permutation control (E1, a full day).
8. **Declared Annual Income univariate AUC 0.503** in credit data is odd. Either income is almost pure noise
   after self-declaration, or it is non-monotonic (very low *and* very high declared incomes defaulting more).
   A decile table costs five minutes and tells us whether the cleaning rule and ratios are built on sand.

### 1.3 Noise table (use these instead of gut feel)

| Comparison | SD |
|---|---|
| One OOF AUC on all 68,546 rows (absolute) | 0.004 |
| Paired difference, two similar models, same 3 fold-seeds | 0.0005 |
| Public board, one score (30% assumption, 41k rows) | 0.005 |
| Public board, paired, two similar blends | 0.0003 to 0.0004 |
| Public board, paired, two different families | 0.001 |
| Private board, one score (70%, 96k rows) | 0.003 |
| Private board, paired vs another team's file | roughly 0.0015 |
| Setup-B holdout, one score / paired | 0.012 / 0.0025 |

Consequence: the top-30 cut on private will be decided to within about 0.002 by luck. We can only move the
expected value; robustness (low variance across plausible test subsets) is worth as much as mean gain.

---

## 2. Validation setup for the rest of the round

**Choice: stratified 5-fold on 100% of train, repeated over 3 fixed fold seeds (0, 1, 2), honest early
stopping, OOF and test predictions saved for every run.** In detail:

- **100% of train, no holdout.** Reasons: the holdout cannot resolve anything (1.2, item 3); each 10% of rows is
  worth about 0.001 AUC; and, decisively, the 236 saved prediction files in `Hacker/oof/` are indexed on the full
  68,546 rows with fold seeds 0,1,2, so new runs blend with them directly. The 32 AiHack OOF files (seed-42
  folds, full train) are also usable: an out-of-fold prediction is valid per row whatever the fold scheme.
- **Honest early stopping**: stop on a 10% slice of the training fold, then refit the training fold for
  1.1x the rounds (setup B's rule), or at a fixed round count found on the other folds. This removes the
  +0.0003/+0.0009 inflation and makes CatBoost and LightGBM comparable.
- **No decision is made on the rows it is scored on.** Anything that picks the best of N (tuning, feature
  selection, blend weights by search) is chosen on fold seeds 0 and 1 and reported on seed 2 only; or, for
  blends, by nested CV (the `blend.py` / AiHack `blend.py` procedure, which is already honest).
- **Acceptance rule**: a change is "real" when the paired gain over the same 3 seeds is at least +0.0008 (about
  1.5x the paired noise). Smaller gains are kept only as blend members, and only when the member's rank
  correlation with the current blend is below 0.97.
- **Full-data refit** for the test predictions of every member that ends in a submission (already standard in
  Hacker; expected +0.001 on test, invisible in CV). Fold-model test predictions are kept too.
- **GPU**: CatBoost `task_type=GPU` and XGBoost `device=cuda` run in parallel with CPU LightGBM. GPU CatBoost is
  a different implementation (border counts, categorical handling), so old CPU-tuned CatBoost settings are not
  guaranteed to carry over; that is fine, since we average untuned settings anyway.

**Old OOF files and optimism**: setup-A OOFs carry +0.0003 (LightGBM) to +0.0009 (CatBoost) of peek inflation.
Five of them exist in honest form (`oof/honest/`). When they enter a blend whose weights are chosen by CV, the
weights tilt slightly toward old members. Mitigation: group weights are set by hand or by nested CV, with the
old CatBoost group's weight capped at its honest nested-CV weight; its F4 share (0.30) is an upper bound only,
because F4's weights were themselves chosen on optimistic CV.

**Public board and quota**: 30/day x 5 days = 150 slots; quota is not the constraint, information is.
- Submit **once per new model family** (repeat-applicant features, kNN features, DAE-NN) as a *single-family* file,
  as a **disaster check only**: a file that lands 0.003 or more below its expected public range (its honest CV
  minus the usual 0.0035 gap) is broken or leaky and is pulled from every blend. One submission cannot
  measure a transfer ratio: the paired noise between families on public (0.001) equals the gains in play.
- Submit a **blend** only when its honest CV is at least +0.0015 over the best submitted file, or when it
  contains a new family that has passed the disaster check.
- The public-board fraction is read from the rules page or asked of a mentor. A random-prediction probe
  was considered and dropped: 6 to 8 files cannot separate a 30% board from a 50% one.
- **Every decision, including the final picks, is made on honest CV.** Public scores never choose a parent
  or a pick; they only veto a broken file.

---

## 3. The +0.008 gap to 0.66080

Candidates, in my order of likelihood:
1. **Information we have not used** (45%). The two independent efforts (AiHack raw-feature blend 0.6533 on
   setup C; Hacker 0.658 on setup A) plateaued at the same place. A 0.008 jump from re-expressing 25 columns
   is implausible; both projects tried that hard. Things a +0.008 team could have found: (a) repeat applicants
   across train/test and within train (the same person applying twice in 2018); (b) label clustering along
   the ID sequence within a day (batches, branches, campaigns), which a same-day-cohort feature would
   capture, but which exploits the random split rather than a real-world regularity and would not be
   defensible under the "application-time information" objective (see E1); (c) a reading of a column we have
   wrong (income units, payday coding). E1 checks (a) and (b) on Monday; (c) partly via the income decile table.
2. **A genuinely better representation** (25%): a DAE/NN or kNN-feature stack of the Porto Seguro kind. Those
   gave +0.002 to +0.004 over GBM blends on that weak-signal problem, not +0.008 alone, but combined with (1) or
   with much heavier bagging it is conceivable.
3. **Public-board luck** (30% as the *main* cause). Two mechanisms, roughly independent: keeping the best of
   many submissions (max-of-N over the paired spread between a team's own files, 0.001 to 0.0025), and a
   model that happens to suit the public rows (0.0015 to 0.003). Together 0.002 to 0.004 of the 0.0083 could
   be luck; the rest is most likely real.

**How to tell with the submissions we have**: we cannot measure their model, only ours. What we can do:
- Watch whether that score moved in one jump (a discovery) or crept up over many submissions (overfitting),
  if Probspace shows submission counts or a history.
- Learn the public fraction from the rules page or a mentor. A large public set makes luck a weaker
  explanation.
- Our own single-family submissions can only catch disasters (a file 0.003 or more below its expected range),
  not measure transfer ratios: the paired noise between families on public (0.001) is as large as the gains
  being measured. Only a large effect (E1-sized, +0.005 or more) is confirmable on public.
- The private board answers it on Saturday; the decision rule in section 5 is written so we do not need the
  answer.

---

## 4. Ranked experiment plan (Mon 9 to Sat 14)

Capacity: one CPU GBM job at a time (3-seed 5-fold LightGBM about 4 to 6 min, CatBoost CPU about 7 to 8 min).
**GPU rule: never two GPU jobs at once.** The card has 8 GB; DAE training and GPU CatBoost/XGBoost would
compete for memory and slow or crash each other. GPU work is sequenced: background CatBoost/XGBoost random
configs run Monday night, DAE configuration 1 Tuesday night, DAE configuration 2 Wednesday night. The kNN
distance step (E2) is seconds of GPU time or minutes on CPU and runs on CPU when the GPU is busy. Everything
new goes in `v3/`; old folders are read-only; old OOF files are imported by path, not copied by hand.

### E0. Harness (Mon morning, about half a day, prerequisite)
**Adapt `Hacker/common.py` and `evaluate.py` rather than write a new harness**: they already do honest early
stopping on a training-fold slice with refit, in-fold target encoding, all three model families, GPU
settings through `PARAMS`, and the row-count / column / target safeguards. What changes: holdout fraction 0
(`holdout_split` and `prepare` get a no-holdout branch), fold seeds 0, 1, 2 as three repeats in `run_cv`
instead of one fixed seed 42, one saved test prediction per fold and seed in addition to the average, and
the per-run metadata. Added alongside: a loader for the old predictions in both formats (Hacker `oof/*.npy`
in training-row order; AiHack `artifacts/oof/*.csv` keyed by id), a nested-CV blend script (port of
`Hacker/blend.py` onto the full-train index), a submission writer in template order with a checker (port of
AiHack `submit.py check`), and the experiments log. Reuse `Hacker/src/features.py` (v3) as the feature code.
**Feature rule: every new family and every new comparison uses all 78 v3 features.** The 53-feature list was
selected with all training labels and carries that optimism into anything built on it; the old record also
shows untuned settings scoring higher on 78 than on 53. The 53-feature tuned LightGBM survives only as an
inherited blend member. Stop rule: the baseline (untuned LightGBM, 78 features, 3 seeds) must land near
0.6543 honest (0.65458 peek minus 0.0003), within plus or minus 0.001, since slice-based early stopping will
not reproduce the old rounds exactly; if it is further off, fix before anything else. The PyTorch install
for E3 starts Monday evening in the background (bandwidth only, no GPU).

### E1. Structure and leak audit (Mon, full day, aggregates only)
Hypothesis: the data carries row-to-row information the models never see. This is the only item that can
reach the target, so it gets a day and is done systematically, cheapest checks first.
- **Row order and ID**: is each file sorted by ID? If not, what is the order, and does the label show any
  structure along file order (runs test, autocorrelation)? Ten minutes, and a classic source of leaks.
- **Exact duplicates** on all 25 columns and on identity-like subsets (gender, age, residence period,
  occupation, industry, employment, company size, income, payday, residence type): counts within train, within
  test, across train and test; label agreement among train-train duplicate pairs vs the 9.68% base rate.
- **Repeat applicants across dates** (the strongest legitimate candidate for the top team's edge, and the one
  the old notes claim to have checked without any code or numbers; the old `sig_count` feature matched exact
  values with no date arithmetic, so it could not see a person whose age had advanced). A person who applies
  twice has the same gender, occupation, industry, employment type, company size, insurance, business entity
  and payday, and **the same birth year-month**, which is application date minus age in months, computed
  per row from the ID (the date is in the ID). That invariant is the matcher's core.
  *Tolerances*: birth year-month is matched to within 1 month, because age in months rounds differently
  depending on the day of birth within the month. Residence period is **not** a hard key: people round it
  to whole years (the old `res_mod12` flag exists for that reason) and movers change it; it is used only as
  a confidence score (consistent advance within 1 month, or a round-year value, or a change together with a
  changed residence type).
  *Control for chance matches*: a common profile matches strangers by coincidence, so the raw count means
  nothing on its own. The same matcher is run with the application dates permuted across rows (shuffling
  the ID day while keeping every other column), which breaks the birth-month alignment of true repeats and
  leaves the chance rate intact. The real number of repeat applicants is the matched count minus the
  permuted count, over several permutations for its spread. E1 proceeds only if the excess is beyond 3 SD
  of the permuted counts and amounts to at least a few hundred training rows; fewer cannot move AUC by 0.001.
  Then: count pairs train-train, train-test and test-test, and measure label agreement among train-train
  pairs, against the same permuted control.
  **Features look backward only.** For a row dated D, the features use only matched applications dated
  strictly before D, from train or test alike (no labels involved, so test rows are a legitimate source):
  a prior application exists, how many, days since the last one, its channel, and whether the declared
  income, borrowing or limit changed. All of that is application-time information the lender would hold,
  and it is explainable. Never the symmetric versions: "this person applied more than once in 2018" or "a
  later application exists" are future information, and reapplying later may itself follow from financial
  trouble. The matcher finds pairs; the feature code must take the pair's direction from the dates every
  time, and a unit check asserts that no feature of row D changes when rows dated after D are removed.
  **What is held back**: the earlier application's 12-month label. Its window overlaps the later
  application, so it is partly future information; it goes in only if a mentor confirms it is acceptable
  (section 6).
- **Same-day cohort diagnostic (not a feature)**: for each train row, the mean label of the k nearest train
  rows in the ID sequence (same day, closest sequence numbers), k = 1, 5, 20, as a univariate predictor.
  This is run only to learn whether such a signal exists, because it would explain the top team and tell us
  how much of 0.6608 is unreachable by legitimate means. It is **not** used in any model: it works only
  because train and test share days, not because of anything a lender knows at application time, and it
  would not survive the explainability round or a rules review. 30 minutes.
- **Sequence number within the day**: its distribution per channel (contract office vs online) and per hour
  proxy; whether train and test interleave uniformly. Any non-uniformity is information.
- **Income and borrowing decile tables** after cleaning (default rate per decile): checks the cleaning rule and
  whether income is non-monotonic.
Everything that becomes a feature is built out-of-fold the same way as target encoding, so nothing it finds
can inflate CV. The line between a legitimate feature and a split exploit: a legitimate feature captures a
property of the applicant that a lender would hold at application time and that generalises to future
applicants; a split exploit works only because train and test are drawn from the same days.
Expected: most likely nothing (CV +0). If the repeat-applicant features are positive: +0.002 to +0.01, and
it becomes the whole week. Stop rule: end of Monday; whatever is not beyond 2 SD of chance is dropped.

### E2. Out-of-fold k-nearest-neighbour target features (Tue, after any E1 overflow, about 0.5 day)
Hypothesis: local default rates in a standardised feature space add information trees cannot build with
axis-aligned splits on 68k rows. Features per row: mean label of the k nearest training rows (k = 50, 200,
1000) and a distance-weighted version, built like the existing in-fold target encoding (inner split inside
the training fold; validation and test rows use all training rows). Plus an unsupervised density feature
(distance to the k-th neighbour, built on train+test). Distances by chunked matrix products, on the GPU when
it is idle and on CPU otherwise; either way a few minutes.
Expected: CV +0.0003 to +0.0015; judged on honest CV only (public cannot resolve gains this size). Cost: 4 h
build, 1 h runs. Built on all 78 v3 features.
Stop rule: below +0.0005 paired on 3 seeds means keep as a blend member only if rank-corr below 0.97, else drop.

### E3. Denoising autoencoder on train + test, then GBM and NN on its features (Tue night to Thu morning, GPU)
Hypothesis: 205,637 unlabeled rows let a network learn a representation that a supervised MLP could not
learn from 68k (the previous MLPs overfit in 4 to 15 epochs at 0.634 to 0.637). Recipe (Porto Seguro): rank-gauss
numerics + one-hot categories (about 130 inputs), 3 hidden layers of 1000 to 1500, swap noise 0.15, MSE, about
1000 epochs over all rows (about an hour on the 4060), no labels. Then (a) LightGBM on v3 features + a 64 to
128-dim bottleneck, and (b) a supervised MLP on the 3000 to 4500 hidden activations with dropout, honest early
stopping, 5 seeds. Needs PyTorch with CUDA in a new venv (about 2.5 GB download; neither old venv has torch).
Expected: NN alone 0.645 to 0.655 (vs 0.637 before); blend gain +0.0005 to +0.0015 if the NN reaches 0.650 or
more with rank-corr 0.93 or less to the GBMs. LightGBM + DAE features: 0 to +0.0005.
Schedule: configuration 1 trains Tuesday night; Wednesday is the supervised NN and the LightGBM-with-bottleneck
runs on it; configuration 2 (changed width, noise or depth, chosen from what Wednesday showed) trains
Wednesday night; Thursday morning scores it. Stop rule: if after the two configurations the supervised NN is
below 0.645, stop; keep the best OOF as a low-weight blend candidate. Hard cap: Thu 12:00.

### E4. Pseudo-labelling: dropped
Considered and removed before the week starts. Done honestly it needs per-fold teachers, which excludes every
old member; its expected gain is 0 to +0.0008; and the schedule has no slack for it. The old single test
(weight 0.3, LightGBM) stays the last word on it for this round.

### E5. Robust final blend (Thu afternoon to Fri noon, about 0.5 day)
- Background, Monday night on the idle GPU: 8 random untuned CatBoost-GPU settings and 8 XGBoost-GPU settings
  x 3 seeds, all kept (the W1 finding: averaging untuned settings beat the tuned group). If they do not finish
  by Tuesday morning, the rest run Thursday night.
- Rank-average of groups: LightGBM (tuned + random), LightGBM-TE, CatBoost (old tuned + new random), XGBoost,
  gbm-TE, logistic regression, plus the new families from E1 to E3 at weights set by nested CV with a cap.
- Report honest nested CV, rank-corr with F4, predicted public, and bootstrap spread across 30% subsets.
Expected: +0.0003 to +0.0008 CV over F4-equivalent; on public about 0; on private, lower variance. This item
is about not losing, and it is done regardless of E1 to E3.

### E6. Hyperparameter search: what it can still add
Honestly: at most +0.0005 honest CV and at most +0.0002 on public, because the previous searches already
consumed the sample-specific gain and their public transfer was 0.3x. I schedule **no** Optuna time. The only
"tuning" is the random-setting averaging in E5, which gains from variance reduction, not from selection. If
Friday has spare hours, a nested re-tune of LightGBM (pick on seeds 0 and 1, confirm on seed 2) is the last
thing to do.

### Not doing, and why
More v4-style re-expressions of the 25 columns (two projects exhausted them); per-segment models (lost 0.004);
stacking (within noise); DART, extra-trees, linear trees; a plain MLP without the DAE; blend-weight
optimisation beyond nested CV.

### Day plan
The plan assumes E1 spills into Tuesday morning; that is budgeted, not a slip. A slip of more than half a
day anywhere is absorbed by shortening E2 first, then by skipping DAE configuration 2. Nothing pushes past
the Friday-noon freeze.

| Day | Daytime (CPU) | Night (GPU, one job) | Submissions |
|---|---|---|---|
| Mon 9 | E0 harness (morning); E1 audit (afternoon, evening); torch install in the background | E5 random CatBoost/XGBoost configs | F4-equivalent re-submitted as the new reference |
| Tue 10 | E1 overflow (morning); E2 kNN features (afternoon); DAE code and smoke test | E3 DAE configuration 1 | repeat-applicant single-family file if E1 found something |
| Wed 11 | E3 supervised NN and LightGBM on DAE features; E2 runs if not finished | E3 DAE configuration 2 | kNN-feature single-family file |
| Thu 12 | E3 configuration 2 scored (morning); E5 blend assembly (afternoon) | leftover E5 configs if any | DAE-NN single-family file; first blend candidate |
| Fri 13 | **Idea freeze at noon**; final blends, nested-CV check, bootstrap spread; both finalists uploaded by 20:00 | none | 2 finalists (+1 or 2 variants) |
| Sat 14 | Before 09:30: confirm selection on Probspace | none | none |

### Addendum, Mon 9 Nov: improvement rounds (user: keep improving after C04)
E1 to E3 and most of E5 finished by Sunday night, about three days early. The spare days go only to directions
that already proved themselves, in order of expected value:
1. **Seed bagging** of the strongest members (DAE-feature GBMs, old LightGBM + TE): 3 model seeds per fold.
   Steadier test predictions; expected +0.0002 to +0.0005.
2. **DAE config 3 for tree features** (the DAE stop rule ended the DAE *network* work, not DAE components as
   GBM features, which gave the largest honest gain, +0.0012). Lower noise than dae2, which was worse for trees.
   Expected +0.0003 to +0.0008.
3. **E6 nested re-tune** of the DAE-feature LightGBM on Thursday: settings chosen on fold seeds 0 and 1,
   confirmed on seed 2. At most +0.0005.
A new candidate version is built only when its honest CV beats the best by +0.0005 or more. The Friday-noon
freeze and the Saturday deadline are unchanged.

---

## 5. The final two picks

Written now so Saturday needs no judgement calls.

**Pick A, robust**: the E5 rank-average blend of all healthy families with simple hand-set group weights
(nested-CV-informed, capped), every member full-data refit, chosen by honest CV, **not** by public. Required:
public score within the family's usual gap of its CV; bootstrap spread across 30% test subsets no wider than
F4's; rank-corr with F4 of 0.98 or more (it should be an evolution, not a gamble). The rank-corr check is
waived when an accepted discovery, such as the backward-only repeat-applicant features, is in the blend:
a real new signal is expected to reorder the test rows.

Any component that passes the acceptance rule (paired gain of +0.0008 or more on 3 seeds, honest CV) belongs
in **Pick A**. That includes the backward-only repeat-applicant features if E1 finds them real: they are
application-time information and pass the same rule as any other feature, so they are not held back for B.

**Pick B, higher risk**: the same blend with the components that fall *between* the two bars (nested-CV gain
of +0.0005 or more but below the +0.0008 acceptance rule: typically DAE-NN or kNN features) at 2 to 3x their
Pick-A weight, so that rank-corr(A, B) is below 0.995, provided their single-family files passed the public
disaster check. One component is B-only by construction: the earlier application's 12-month label, if a
mentor allows it, because its legitimacy rests on that answer rather than on CV. If no in-between component
exists, B is a different-weights variant of A (LightGBM-heavy), accepting that the two picks then differ
little. The best public file is never chosen as B on its public score; it qualifies only if its honest CV is
within 0.002 of A.

Never: a pick chosen because it topped public with weaker CV; a pick whose test predictions have not been
checked for template order, 137,091 rows, values in [0, 1], no BOM.

---

## 6. What I need from you before starting

1. **Your latest note** (`<PATH TO YOUR NOTE>` in the prompt was not filled in), and the remaining leaderboard
   facts: number of teams, the 30th-place score, the **top-10 scores** (the shape of the top decides between
   E1 and E3, see section 0), and whether Probspace shows per-team submission counts or score history.
1b. **The teammate's 0.65257 file**: what model and features produced it, and whether it is an independent
   pipeline. If it is, its out-of-fold predictions on the training rows would be a genuinely diverse blend
   member. Tell me whether prediction files may be brought onto this PC under the team's data rules, or
   whether only the code may travel (then it is re-run here).
2. **Confirm the new folder** is `C:\Users\ADMIN\Desktop\v3`, and which data regime applies there: the Hacker
   style (I run scripts on the data myself, every script prints aggregates only, I never open a data file in
   an editor or print rows), or the AiHack style (you run every command and paste numbers back). The two old
   projects used different regimes; the plan above assumes the Hacker style.
3. **OK to install PyTorch with CUDA** into a new `v3/.venv` (about 2.5 GB download) for E3.
4. **Public board fraction**, if the competition page states it, and whether final picks must be among already
   uploaded files (the AiHack notes assume yes).
5. **A question for a mentor**, if repeat applicants turn out to exist: may the earlier application's
   12-month outcome be used as a feature for the later application? The plan uses only the existence and
   timing of the earlier application until that answer comes.
6. Whether anyone ever ran `final_check.py` on the setup-B holdout (no record exists). If yes, the numbers.
7. Whether teammates submit from this quota too (for the day plan's slot counts).
8. Whether Final-Round explainability should constrain the picks now. My recommendation: no; the logistic
   scorecard and SHAP reports in the old folders cover that later.
