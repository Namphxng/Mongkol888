## 1. Try tabular foundation models and AutoML

Candidates: **TableFM, TabICL, TabPFN, AutoGluon**. For each, write down the pros, cons and how it fits our route, then pick the one that **generalises best**. That means judging on honest CV and the CV-to-public gap, not on public score alone.

|Option|What it is|Pros|Cons for our data|
|---|---|---|---|
|**TabPFN**|A model pre-trained on millions of synthetic tables; it predicts in one pass with no training or tuning.|Strong on small tables; nothing to tune.|Built for small data: v2 handles up to about 10k rows, and later versions about 50k. We have 68.5k training rows, so it would need subsampling or a split-and-average setup.|
|**TabICL**|Same idea, designed to scale to larger tables.|Handles our size (hundreds of thousands of rows).|Needs a GPU, and it's still unproven on weak-signal credit data like ours.|
|**TableFM**|Not sure which model this refers to; it may just mean "table foundation models" in general.|—|Needs the exact name or paper to check.|
|**AutoGluon**|AutoML: trains many models (GBMs, neural nets, and recent versions also TabPFN and TabICL) and stacks them automatically.|Little code, strong defaults, and a good check on whether our pipeline missed something.|Its stacking uses its own CV, which can be optimistic again. It needs to run inside our honest harness to be compared fairly.|

**Most useful role for us:** a new kind of model is exactly what helped in v3 (the DAE). A foundation model that ranks applicants differently could add to C03's blend even if it's no better alone.

## 2. Research (archived)

Archived on 9 Nov and not part of the v4 plan. See `history/archive/research_idea.md`.

## 3. Explore the data more deeply

- **Visualise trends:** plot default rate by age, income, borrowing, channel and date. We already know some of these:
    - income has an inverted U (middle incomes default most, about 10%, against 7–8% at the extremes);
    - borrowing doesn't rise steadily (zero borrowing 8.2%, 100k yen 12.6%);
    - default rises slightly later in the day (9.4% → 10.1%).
- **Find patterns by group,** for example "this age group defaults more" or combinations like young + renting + many loans. These can become new features.
- **Imbalance:** 9.7% defaults. Since the metric is AUC, which depends only on ranking, re-balancing tricks like SMOTE or class weights rarely help. It's worth one check, not a rebuild.
- **Anomalies:** odd or impossible values, beyond the unit-entry mistakes already fixed, could be flagged as features.

## Before rebuilding

- **Time:** final picks are due 10:00 ICT Sat 14 Nov, 5 days from now. A full rebuild is risky.
- **Safer path:** keep C03 as the safe pick and test each idea as an **extra blend member** under the honest harness. Upload only if honest CV improves by +0.0005 or more.

The row limits for TabPFN and TabICL are from my training data and may have changed; check the current docs before relying on them. I can set up a quick TabICL or AutoGluon test inside the v3 harness if you want to try one.