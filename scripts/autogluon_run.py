"""v4 Step 2: AutoGluon as a blend member, scored on our shared folds (PLAN.md Step 2).

One AutoGluon predictor per outer fold, trained on that fold's training rows only (its own bagging / stacking
runs inside them), so the scored fold is never seen. Test predictions: fold-model average. Saves runs/eNNN like
evaluate.py and logs the paired comparison with the parent run. Runs in the separate .venv-ag (AutoGluon pins
older torch / xgboost than the main .venv). Prints aggregates only.
Usage: .venv-ag/bin/python scripts/autogluon_run.py [--parent e043] [--preset high_quality] [--minutes 15]
       [--fold-seeds 0]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from common import CONFIG, N_TEST, TARGET, JobLock, folds, load_data, paired_delta, run_dir, verdict  # noqa: E402
from evaluate import claim_exp  # noqa: E402
from exp_base import CAT_COLS, build_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default="e043")
    ap.add_argument("--preset", default="high_quality")
    ap.add_argument("--minutes", type=float, default=15, help="time limit per outer fold")
    ap.add_argument("--fold-seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    from autogluon.tabular import TabularPredictor
    with JobLock("cpu"):
        t0 = time.time()
        train, test, _ = load_data()
        y = train[TARGET].values.astype(int)
        X, Xt = build_features(train.drop(columns=[TARGET]), test)
        for c in CAT_COLS:  # codes are categories, not numbers
            X[c], Xt[c] = X[c].astype(str).astype("category"), Xt[c].astype(str).astype("category")
        R, K, n = len(args.fold_seeds), CONFIG["n_folds"], len(y)
        oof_rep = np.zeros((R, n))
        test_folds = np.zeros((R, K, N_TEST), dtype=np.float32)
        fold_aucs, tmp = [], Path(CONFIG["runs_dir"]) / ".ag_tmp"
        for r, fs in enumerate(args.fold_seeds):
            for k, (a, b) in enumerate(folds(y, fs)):
                shutil.rmtree(tmp, ignore_errors=True)
                m = TabularPredictor(label=TARGET, eval_metric="roc_auc", path=str(tmp), verbosity=0)
                m.fit(X.iloc[a].assign(**{TARGET: y[a]}), presets=args.preset, time_limit=int(args.minutes * 60),
                      excluded_model_types=["KNN"], ag_args_fit=dict(num_cpus=8))
                oof_rep[r, b] = m.predict_proba(X.iloc[b])[1].values
                test_folds[r, k] = m.predict_proba(Xt)[1].values
                fold_aucs.append(float(roc_auc_score(y[b], oof_rep[r, b])))
                print(f"  fold seed {fs} fold {k}: AUC {fold_aucs[-1]:.5f}, best {m.model_best}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        oof = oof_rep.mean(0)
        exp = claim_exp()
        out = run_dir(exp)
        np.save(out / "oof.npy", oof)
        np.save(out / "oof_repeats.npy", oof_rep)
        test = test_folds.mean(axis=(0, 1)).astype(np.float64)
        np.save(out / "test.npy", test)
        np.save(out / "test_folds.npy", test_folds)
        pdir = run_dir(args.parent)
        cmp = paired_delta(y, oof, np.load(pdir / "oof.npy"))
        cmp["rank_corr"] = float(spearmanr(oof, np.load(pdir / "oof.npy")).statistic)
        auc = float(roc_auc_score(y, oof))
        reps = [round(float(roc_auc_score(y, o)), 6) for o in oof_rep]
        desc = f"v4 Step 2: AutoGluon {args.preset}, {args.minutes:g} min per fold"
        meta = dict(exp=exp, time=time.strftime("%Y-%m-%dT%H:%M:%S"), model="autogluon", cv_auc=round(auc, 6),
                    repeat_aucs=reps, fold_aucs=fold_aucs, description=desc, args=vars(args), comparison=cmp)
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with open(CONFIG["log_file"], "a", encoding="utf-8") as fh:
            fh.write(f"{exp},{meta['time']},autogluon,{auc:.6f},{' '.join(f'{v:.5f}' for v in reps)},{X.shape[1]},"
                     f",{time.time() - t0:.0f},{args.parent},{cmp['delta']:.6f},{verdict(cmp['delta'])},\"{desc}\"\n")
        print(f"\n{exp}: CV AUC {auc:.5f}, {time.time() - t0:.0f}s")
        print(f"vs {args.parent}: {cmp['delta']:+.5f} (bootstrap SD {cmp['boot_sd']:.5f}), OOF rank corr "
              f"{cmp['rank_corr']:.4f}")


if __name__ == "__main__":
    main()
