"""Rank blend of saved predictions with an honest score.

Usage:
  python blend.py --members hk:lgb_clean ah:e023_cat_tuned_5seed e001 [--cap hk:cat_tuned_sel_5s=0.3] [--name b01]
  python blend.py --weights hk:lgb_clean=0.6 e001=0.4 [--name b02]
  add --dry-run to print without writing.

Members are any names preds.py understands (v3 runs, hk:<run>, ah:<exp_id>). Every member is rank-normalised.
--members: Caruana greedy selection with replacement. The honest score is nested: the training rows are split
  into 5 blend folds (seed 7); in each, the weights are chosen on the other 4 folds and scored on the held-out
  one. The final weights are the average of the 5 fold weights. --cap limits a member's weight.
--weights: fixed hand-set weights, scored directly (no choice made on the scored rows, so the score is honest).
Writes blend/<name>/ (oof.npy, test.npy, meta.json). The test blend uses each member's full-refit test
predictions when they exist. Prints aggregates only.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import preds
from common import rank01

BLEND_SEED = 7


def greedy(O, y, names, idx, iters, caps):
    """Greedy selection with replacement fitted on rows idx. Returns {name: weight}."""
    single = {n: roc_auc_score(y[idx], O[n][idx]) for n in names}
    start = max(single, key=single.get)
    counts, total = Counter({start: 1}), O[start][idx].copy()
    best = (single[start], counts.copy())
    for _ in range(iters):
        k = sum(counts.values())
        scores = {}
        for n in names:
            if n in caps and (counts[n] + 1) / (k + 1) > caps[n]:
                continue
            scores[n] = roc_auc_score(y[idx], (total + O[n][idx]) / (k + 1))
        if not scores:
            break
        n = max(scores, key=scores.get)
        counts[n] += 1
        total += O[n][idx]
        if scores[n] > best[0]:
            best = (scores[n], counts.copy())
    k = sum(best[1].values())
    return {n: c / k for n, c in best[1].items()}


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.rsplit("=", 1)
        out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--members", nargs="+")
    g.add_argument("--weights", nargs="+", help="name=weight ...")
    ap.add_argument("--cap", nargs="*", help="name=max_weight ...")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--name")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run and not args.name:
        ap.error("--name is required unless --dry-run")

    y = preds.y_train()
    fixed = parse_kv(args.weights) if args.weights else None
    names = list(fixed) if fixed else list(dict.fromkeys(args.members))
    P = {n: preds.load(n) for n in names}
    O = {n: rank01(P[n]["oof"]) for n in names}
    single = {n: roc_auc_score(y, O[n]) for n in names}
    best_single = max(single, key=single.get)
    print("members (OOF AUC):")
    for n in sorted(names, key=lambda n: -single[n]):
        print(f"  {n:40s} {single[n]:.5f}  [{P[n]['source']}]")

    if fixed:
        tot = sum(fixed.values())
        weights = {n: w / tot for n, w in fixed.items()}
        oof = sum(w * O[n] for n, w in weights.items())
        honest = float(roc_auc_score(y, oof))
        fold_aucs = None
        method = "fixed"
    else:
        caps = parse_kv(args.cap)
        nested = np.zeros(len(y))
        fold_aucs, wsum = [], Counter()
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=BLEND_SEED).split(np.zeros(len(y)), y):
            w = greedy(O, y, names, tr, args.iters, caps)
            nested[va] = sum(wt * O[n][va] for n, wt in w.items())
            fold_aucs.append(float(roc_auc_score(y[va], nested[va])))
            wsum.update(w)
        weights = {n: v / 5 for n, v in sorted(wsum.items(), key=lambda kv: -kv[1])}
        oof = sum(w * O[n] for n, w in weights.items())
        honest = float(np.mean(fold_aucs))
        method = "hill (nested)"

    print(f"\nweights ({method}):")
    for n, w in weights.items():
        print(f"  {n:40s} {w:.3f}")
    print(f"blend CV AUC {honest:.5f} (honest) vs best single {best_single} {single[best_single]:.5f} "
          f"({honest - single[best_single]:+.5f})")
    if fold_aucs:
        print(f"  blend-fold AUCs {' '.join(f'{a:.5f}' for a in fold_aucs)}; "
              f"in-sample AUC of averaged weights {roc_auc_score(y, oof):.5f} (optimistic)")

    missing = [n for n in weights if P[n]["test"] is None]
    if missing:
        print(f"no test predictions for {missing}: OOF-only blend, nothing to submit")
    if args.dry_run:
        print("dry run: nothing written")
        return
    out = Path("blend") / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof)
    if not missing:
        test = sum(w * rank01(P[n]["test"]) for n, w in weights.items())
        np.save(out / "test.npy", test)
        folds_avg = sum(w * rank01(P[n]["test_folds_avg"]) for n, w in weights.items())
        print(f"test rank corr, refit-based vs fold-average blend: {spearmanr(test, folds_avg).statistic:.4f}")
    meta = dict(name=args.name, time=time.strftime("%Y-%m-%dT%H:%M:%S"), method=method, cv_auc=round(honest, 6),
                fold_aucs=fold_aucs, weights={n: round(w, 4) for n, w in weights.items()},
                best_single=best_single, best_single_auc=round(single[best_single], 6), caps=parse_kv(args.cap))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
