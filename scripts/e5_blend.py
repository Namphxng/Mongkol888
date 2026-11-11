"""E5: robust final blend of model groups (PLAN.md section 4, E5 and section 5).

Each group is a rank-average of related runs (old Hacker groups weighted by seeds as in Hacker/src/final_blend.py;
new v3 groups equally). Group weights are chosen by Caruana greedy selection inside a nested 5-fold split of
the training rows (weights never see the rows they are scored on), with the old CatBoost group capped at its
F4 share (0.30) as an upper bound. The reference is the F4 recipe (F4's group weights) on the same groups.

Reports: honest nested CV of the blend; CV of the F4 recipe; spread of each over bootstrap subsets the size of a
30% public board, and of their difference; test rank correlation with F4. Writes blend/<name>/ and, with
--write, a submission file in submissions/. Old setup-A OOFs carry early-stopping peek inflation (+0.0003
LightGBM, +0.0009 CatBoost), so old groups look slightly better than they are; the cap limits the effect.
Usage: python scripts/e5_blend.py [--name e5a] [--exclude group ...] [--write] [--fixed group=w ...]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import preds  # noqa: E402
from common import rank01, run_dir  # noqa: E402

HK_GROUPS = {  # copied from Hacker/src/final_blend.py: group -> (F4 weight, {run: seeds})
    "hk_lgb": (0.17, {"lgb_tuned_sel_full": 5, "lgb_tuned_sel_full_s5": 5, "lgb_tuned2_sel_10s": 10,
                      "lgb_tuned2_sel_full_b": 10, "lgb_tuned2_sel_3s": 3, "lgb_tuned_sel_3s": 3}),
    "hk_lgb_te": (0.2125, {"lgb_tuned2_sel_te_full": 5, "lgb_tuned2_sel_te": 5, "lgb_tuned_v3te": 3,
                           "lgb_tuned_te_full": 5, "lgb_tuned2_sel_te_full_b": 5}),
    "hk_cat": (0.2975, {"cat_tuned_sel_full": 5, "cat_tuned_sel_v4x_full": 5, "cat_tuned_sel_5s": 5,
                        "cat_tuned_sel_5s_b": 5, "cat_tuned_sel_v4x": 5, "cat_tuned2_v4x_full": 5,
                        "cat_tuned_sel_v4x_full_b": 5}),
    "hk_gbm_te": (0.15, {"cat_tuned_sel_te": 5, "cat_tuned_sel_te_full": 5, "cat_tuned_sel_te_full_b": 5,
                         "xgb_tuned_sel_te": 5, "xgb_tuned_sel_te_full": 5}),
    "hk_xgb": (0.085, {"xgb_tuned_sel_full": 5, "xgb_tuned_sel_5s": 5, "xgb_tuned_sel_5s_b": 5,
                       "xgb_tuned_sel_full_b": 5}),
    "hk_lin": (0.085, {"lr_C0.02_b20": 1}),
}
EXTRA_OLD = {
    "hk_lgb_rand": {f"lgb_rand{i}_{'sel' if i % 2 == 0 else 'all'}": 3 for i in range(8)},
    "ah_raw": {"e023_cat_tuned_5seed": 5, "e032_lgbm_rawv2_full": 5, "e031_lgbm_tuned_full": 5,
               "e033_lgbm_codes_full": 5, "e010_xgb_raw": 1},
}
V3_GROUPS = {  # group -> description prefix of v3 runs (runs/*/meta.json)
    "v3_lgb_base": "E0 baseline",
    "v3_lgb_rand": "E5 wide: LightGBM random",
    "v3_xgb_rand": "E5 wide: XGBoost GPU random",
    "v3_cat_rand": "E5 wide: CatBoost GPU random",
    "v3_dae_nn": "E3 supervised MLP on DAE",
    "v3_dae_gbm": ("E3: e001 + DAE", "E3 DAE-feature GBM"),
    "v3_raw": "E5 raw view",
    "v3_old_lgb": "E5 inherited: tuned LightGBM, 53",
    "v3_old_lgb_te": "E5 inherited: tuned LightGBM + TE",
    "v3_old_cat": "E5 inherited: tuned CatBoost",
    "v3_old_xgb": "E5 inherited: tuned XGBoost",
}
CAP = {"hk_cat": 0.30}


def v3_runs(prefix):
    out = []
    for d in sorted(Path("runs").glob("e*")):
        m = d / "meta.json"
        if m.exists() and (d / "oof.npy").exists() and json.loads(m.read_text())["description"].startswith(prefix):
            out.append(d.name)
    return out


def build_groups(exclude):
    G = {}
    for g, (_, runs) in HK_GROUPS.items():
        G[g] = {f"hk:{r}": s for r, s in runs.items()}
    for g, runs in EXTRA_OLD.items():
        G[g] = {(f"hk:{r}" if g.startswith("hk") else f"ah:{r}"): s for r, s in runs.items()}
    for g, prefix in V3_GROUPS.items():
        rs = v3_runs(prefix)
        if rs:   # weight each run by its model seeds per fold (seed-bagged runs count more)
            G[g] = {r: int(json.loads((Path("runs") / r / "meta.json").read_text()).get("bag", 1) or 1) for r in rs}
    O, T, members = {}, {}, {}
    for g, runs in G.items():
        if g in exclude:
            continue
        loaded = {}
        for r, s in runs.items():
            try:
                loaded[r] = (preds.load(r), s)
            except FileNotFoundError:
                continue
        if not loaded:
            continue
        tot = sum(s for _, s in loaded.values())
        O[g] = sum(s * rank01(p["oof"]) for p, s in loaded.values()) / tot
        T[g] = sum(s * rank01(p["test"]) for p, s in loaded.values()) / tot
        members[g] = list(loaded)
    return O, T, members


def greedy(O, y, names, idx, iters=80):
    single = {n: roc_auc_score(y[idx], O[n][idx]) for n in names}
    start = max(single, key=single.get)
    counts, total = Counter({start: 1}), O[start][idx].copy()
    best = (single[start], counts.copy())
    for _ in range(iters):
        k = sum(counts.values())
        scores = {n: roc_auc_score(y[idx], (total + O[n][idx]) / (k + 1)) for n in names
                  if not (n in CAP and (counts[n] + 1) / (k + 1) > CAP[n])}
        n = max(scores, key=scores.get)
        counts[n] += 1
        total += O[n][idx]
        if scores[n] > best[0]:
            best = (scores[n], counts.copy())
    k = sum(best[1].values())
    return {n: c / k for n, c in best[1].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e5a")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--fixed", nargs="*", help="group=weight ...: score these weights instead of choosing them")
    ap.add_argument("--write", action="store_true", help="also write submissions/<name>.csv")
    args = ap.parse_args()
    y = preds.y_train()
    O, T, members = build_groups(set())          # every group, so the F4 reference can always be built
    names = [g for g in O if g not in set(args.exclude)]
    print("groups (rank-averaged OOF AUC, members):")
    for g in names:
        print(f"  {g:13s} {roc_auc_score(y, O[g]):.5f}  ({len(members[g])} runs)")
    f4w = {g: w for g, (w, _) in HK_GROUPS.items() if g in O}
    f4_oof = sum(w * O[g] for g, w in f4w.items()) / sum(f4w.values())
    f4_test = sum(w * T[g] for g, w in f4w.items()) / sum(f4w.values())

    if args.fixed:
        weights = {k: float(v) for k, v in (it.rsplit("=", 1) for it in args.fixed)}
        tot = sum(weights.values())
        weights = {g: w / tot for g, w in weights.items()}
        oof = sum(w * O[g] for g, w in weights.items())
        nested = oof                                   # no choice made on these rows: the OOF is honest as is
        honest, method = float(roc_auc_score(y, oof)), "fixed (hand-set)"
    else:
        nested, wsum = np.zeros(len(y)), Counter()
        fold_aucs = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y):
            w = greedy(O, y, names, tr)
            nested[va] = sum(wt * O[g][va] for g, wt in w.items())
            fold_aucs.append(roc_auc_score(y[va], nested[va]))
            wsum.update(w)
        weights = {g: v / 5 for g, v in sorted(wsum.items(), key=lambda kv: -kv[1])}
        oof = sum(w * O[g] for g, w in weights.items())
        honest, method = float(np.mean(fold_aucs)), "nested greedy"
        f4_fold = [roc_auc_score(y[va], f4_oof[va]) for _, va in
                   StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y)]
    test = sum(w * T[g] for g, w in weights.items())

    print(f"\nweights ({method}):")
    for g, w in weights.items():
        print(f"  {g:13s} {w:.3f}")
    f4_cv = float(np.mean(f4_fold)) if not args.fixed else float(roc_auc_score(y, f4_oof))
    print(f"blend CV {honest:.5f} vs F4 recipe {f4_cv:.5f} on the same groups ({honest - f4_cv:+.5f}); "
          f"pooled AUC of the honest blend OOF {roc_auc_score(y, nested):.5f} vs F4 recipe {roc_auc_score(y, f4_oof):.5f}")
    rng = np.random.default_rng(0)
    m = int(0.3 * len(y))  # same share of rows as a 30% public board, drawn from the training rows
    b_bl, b_f4, b_d = [], [], []
    for _ in range(300):
        i = rng.integers(0, len(y), m)
        a1, a2 = roc_auc_score(y[i], nested[i]), roc_auc_score(y[i], f4_oof[i])
        b_bl.append(a1), b_f4.append(a2), b_d.append(a1 - a2)
    print(f"bootstrap over {m}-row subsets: SD blend {np.std(b_bl):.5f}, SD F4 recipe {np.std(b_f4):.5f}, "
          f"difference {np.mean(b_d):+.5f} +/- {np.std(b_d):.5f}, blend ahead in {np.mean(np.array(b_d) > 0):.0%}")
    print(f"test rank corr with the F4 recipe: {spearmanr(test, f4_test).statistic:.4f}")

    out = Path("blend") / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof)
    np.save(out / "test.npy", test)
    meta = dict(name=args.name, time=time.strftime("%Y-%m-%dT%H:%M:%S"), method=method, cv_auc=round(honest, 6),
                f4_recipe_cv=round(f4_cv, 6), weights={g: round(w, 4) for g, w in weights.items()},
                members=members, excluded=args.exclude)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"written blend/{args.name}")
    if args.write:
        import subprocess
        subprocess.run([sys.executable, "-X", "utf8", "submit.py", "write", f"blend:{args.name}", args.name], check=True)


if __name__ == "__main__":
    main()
