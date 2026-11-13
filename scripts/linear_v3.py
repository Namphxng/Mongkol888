"""E9: binned one-hot logistic regression (scorecard style) on the v3 features, optionally with DAE components.

Same recipe as the old team's Hacker/src/linear.py (lr_C0.02_b20, weight 0.085 in F4): every v3 column with more
than --bins distinct values is cut into --bins quantile bins (cut points from train + test, label-free), codes and
small-count columns are used as they are, everything is one-hot encoded (levels under 30 rows pooled), and a plain
logistic regression is fitted. No early stopping, so out-of-fold scores are honest; folds are the shared ones
(fold seeds 0, 1, 2 x 5). Optional: principal components of DAE activations, either binned (--pc-bins) or as
standardised numeric columns (--pc-bins 0). Test: fold-model average, plus one fit on all training rows.
Saves runs/eNNN like evaluate.py and logs the paired comparison with --parent. Prints aggregates only.
Usage: python scripts/linear_v3.py [--C 0.02] [--bins 20] [--dae dae1,dae1b] [--pcs 64] [--pc-bins 10] [--pairs]
                                   [--parent e001]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

from common import CONFIG, JobLock, TARGET, folds, load_data, paired_delta, run_dir, verdict  # noqa: E402
from evaluate import claim_exp  # noqa: E402

PAIR_KEYS = ["Application Channel", "Residence Type", "Declared Number of Borrowings", "Marital Status",
             "Gender", "Company Size Category", "Insurance Type"]
PAIR_COARSE = ["Age (in months)", "Declared Annual Income", "totdebt_inc", "Residence Period (in months)"]


def binned(v, nb):
    q = np.unique(np.nanquantile(v, np.linspace(0, 1, nb + 1)[1:-1]))
    return pd.Series(np.where(v.isna(), -1, np.searchsorted(q, v.values, side="right")), index=v.index).astype(str)


def design(args):
    from features import CAT_COLS, build
    train, test, _ = load_data()
    X, y, Xt = build(train, test, "v3")
    al = pd.concat([X, Xt], ignore_index=True)
    B = pd.DataFrame(index=al.index)
    for c in al.columns:
        v = al[c]
        B[c] = v.astype(str) if (c in CAT_COLS or v.nunique() <= args.bins) else binned(v.astype(float), args.bins)
    if args.pairs:
        pool = {**{k: B[k] for k in PAIR_KEYS},
                **{c: pd.qcut(al[c], 5, labels=False, duplicates="drop").astype(str) for c in PAIR_COARSE}}
        names = list(pool)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                B[names[i] + "*" + names[j]] = pool[names[i]] + "_" + pool[names[j]]
    num = []
    for d in [d for d in args.dae.split(",") if d]:
        src = f"dae_{d}_pca.npy" if args.pcs <= 64 else f"dae_{d}_pca256.npy"   # pca256 from scripts/dae_pca.py
        pcs = np.load(ROOT / "cache" / src)[:, :args.pcs].astype(np.float64)
        if args.pc_bins:
            for i in range(pcs.shape[1]):
                B[f"{d}_pc{i}"] = binned(pd.Series(pcs[:, i]), args.pc_bins)
        else:
            z = (pcs - pcs.mean(0)) / pcs.std(0)
            num.append(z.astype(np.float32) if getattr(args, "dense", False) else z)
    if getattr(args, "dense", False):
        # one dense float32 matrix: same columns as the sparse path, about a third of the memory when the DAE
        # components dominate (53+ copies); each fit gets a float64 copy of its own rows only
        oh = OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False,
                           dtype=np.float32).fit_transform(B)
        M = np.hstack([oh] + num) if num else oh
        del oh, num
        return M[: len(y)], M[len(y):], y.astype(int)
    M = OneHotEncoder(handle_unknown="ignore", min_frequency=30).fit_transform(B).tocsr()
    if num:
        M = sparse.hstack([M, sparse.csr_matrix(np.hstack(num))]).tocsr()
    return M[: len(y)], M[len(y):], y.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=0.02)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--dae", default="")
    ap.add_argument("--pcs", type=int, default=64)
    ap.add_argument("--pc-bins", type=int, default=10)
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--parent", default="e001")
    ap.add_argument("--dense", action="store_true", help="dense float32 design (for many DAE copies; same model)")
    args = ap.parse_args()
    with JobLock("cpu"):
        t0 = time.time()
        Mtr, Mte, y = design(args)
        n = len(y)
        print(f"linear: {Mtr.shape[1]} columns, C {args.C}, dae [{args.dae}]", flush=True)

        def fit(rows):
            Xr = Mtr[rows].astype(np.float64) if args.dense else Mtr[rows]
            return LogisticRegression(C=args.C, max_iter=5000).fit(Xr, y[rows])

        R, K = len(CONFIG["fold_seeds"]), CONFIG["n_folds"]
        oof_rep = np.zeros((R, n))
        test_folds = np.zeros((R, K, Mte.shape[0]), dtype=np.float32)
        fold_aucs = []
        for r, fs in enumerate(CONFIG["fold_seeds"]):
            for k, (a, b) in enumerate(folds(y, fs)):
                m = fit(a)
                oof_rep[r, b] = m.predict_proba(Mtr[b])[:, 1]
                test_folds[r, k] = m.predict_proba(Mte)[:, 1]
                fold_aucs.append(float(roc_auc_score(y[b], oof_rep[r, b])))
        refit = fit(np.arange(n)).predict_proba(Mte)[:, 1]
        oof = oof_rep.mean(0)
        exp = claim_exp()
        out = run_dir(exp)
        np.save(out / "oof.npy", oof)
        np.save(out / "oof_repeats.npy", oof_rep)
        test = test_folds.mean(axis=(0, 1)).astype(np.float64)
        np.save(out / "test.npy", test)
        np.save(out / "test_folds.npy", test_folds)
        np.save(out / "test_refit.npy", refit)
        pdir = run_dir(args.parent)
        cmp = paired_delta(y, oof, np.load(pdir / "oof.npy"), oof_rep, np.load(pdir / "oof_repeats.npy"))
        cmp["rank_corr"] = float(spearmanr(oof, np.load(pdir / "oof.npy")).statistic)
        auc = float(roc_auc_score(y, oof))
        reps = [round(float(roc_auc_score(y, o)), 6) for o in oof_rep]
        extra = (f" + {args.dae} components ({args.pcs}, " + (f"{args.pc_bins} bins" if args.pc_bins else "numeric")
                 + ")") if args.dae else ""
        desc = (f"E9 linear: binned one-hot logistic regression on v3{extra}{' + pairs' if args.pairs else ''} "
                f"(C {args.C}, {args.bins} bins)")
        meta = dict(exp=exp, time=time.strftime("%Y-%m-%dT%H:%M:%S"), model="lr", cv_auc=round(auc, 6),
                    repeat_aucs=reps, fold_aucs=fold_aucs, description=desc, args=vars(args), comparison=cmp,
                    n_columns=int(Mtr.shape[1]), refit_rank_corr=float(spearmanr(refit, test).statistic))
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with open(CONFIG["log_file"], "a", encoding="utf-8") as fh:
            fh.write(f"{exp},{meta['time']},lr,{auc:.6f},{' '.join(f'{v:.5f}' for v in reps)},{Mtr.shape[1]},"
                     f"0,{time.time() - t0:.0f},{args.parent},{cmp['delta']:.6f},{verdict(cmp['delta'])},\"{desc}\"\n")
        print(f"{exp}: CV AUC {auc:.5f} (repeats {' '.join(f'{v:.5f}' for v in reps)}), {Mtr.shape[1]} columns, "
              f"{time.time() - t0:.0f}s")
        print(f"vs {args.parent}: {cmp['delta']:+.5f} (bootstrap SD {cmp['boot_sd']:.5f}), OOF rank corr "
              f"{cmp['rank_corr']:.4f}")


if __name__ == "__main__":
    main()
