# v4 (AIFUL 12-month default)

The history is in `PROJECT_SUMMARY.md`; the new ideas are in `Pipeline Improvement Idea.md`; the plan for them is
in `PLAN.md`. The v3 plan, notes
and reports are kept under `history/v3/`. Everything here is the v3 harness from `AiHackv2` (branch `main` = `v3`,
commit `64ea2ca`), re-pointed to this folder.

| What | Where |
|---|---|
| Honest harness (folds: seeds 0/1/2 × 5, early stopping on a training slice, refit at 1.1×) | `common.py` |
| Run an experiment file → `runs/eNNN/` + a row in `experiments.csv` | `python evaluate.py "desc" --exp exps/x.py --parent <ref> [--refit-full]` |
| Nested-CV rank blend of any saved runs | `blend.py`, `scripts/e5_blend.py` |
| Load saved predictions (`eNNN`, `hk:<v2 run>`) | `preds.py` |
| Write, check and record submissions | `submit.py` |
| 78 v3 features, DAE | `src/features.py`, `src/exp_base.py`, `src/dae.py` |
| v3 experiment configs (C03 members) | `exps/` |
| v2 tuned params, every v2 OOF/test prediction, v2 submission files (extracted from branch `v2/main` + `v2/np-model`) | `v2/` (git-ignored) |
| Python env (v3's exact package versions; no torch yet) | `.venv`, `requirements.txt` |

**Reference run: `e042`** is e001 reproduced on this Mac (same numbers to the last digit, 206 s). Use
`--parent e042` for every v4 paired comparison.

What changed from v3:
- Data comes from `data/`, v2 predictions from `v2/oof`, and tuned params from `v2/params`.
- New run ids continue after the inherited log, so they never reuse v3's e001–e041.
- `scripts/candidates.py` starts with an empty list.

Not carried over: the kNN code (dropped in v3), `resume.sh` and the E1 audit script (v3 only).

**Mac compatibility (Apple M3, 8 GB, no CUDA):**
- Experiment files are unchanged. When there's no NVIDIA card, `common.load_experiment` runs GPU CatBoost and
  XGBoost settings on the CPU with every core. CatBoost on CPU is not bit-identical to GPU, so log these runs
  as new members, not as reproductions of v3's runs.
- `src/dae.py` and `scripts/dae_nn.py` pick CUDA, then MPS (Apple's GPU), then CPU (`common.torch_device`).
  They also build their large float32 arrays in chunks to fit in 8 GB. torch 2.15.0 is installed.
- Measured here: GPU CatBoost settings about 3–9 min a run, XGBoost about 3 min, DAE about 4.5 s an epoch on
  MPS (about 23 min for 300 epochs, 1.6 GB peak), DAE network about 1.6 s per fold-epoch.

**Not on this machine:** v3's `runs/`, `blend/`, `cache/` and `submissions/` (C01–C05 predictions and the DAE
features). Get them from the teammate, or rebuild them.
