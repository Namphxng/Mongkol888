"""Evaluation harness for v3: repeated CV of an experiment file on 100% of train, logged and saved.

Usage:
  python evaluate.py "short description" [--exp experiment.py] [--parent e001] [--refit-full]
  python evaluate.py --quick [--exp experiment.py]   20% sample, 1 fold seed, 2 folds; not logged or saved

A full run writes runs/eNNN/ (oof.npy, oof_repeats.npy, test.npy, test_folds.npy [, test_refit.npy],
experiment.py, meta.json) and appends a row to experiments.csv. With --parent it prints the paired gain over
that run (same folds, same rows) and the KEEP / MEMBER? / DROP verdict of PLAN.md section 2:
  KEEP    gain >= +0.0008      MEMBER?  +0.0005 <= gain < +0.0008 (blend member if rank-corr < 0.97)   DROP otherwise
Prints aggregates only.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from common import (CONFIG, LOG_COLUMNS, JobLock, paired_delta, prepare, read_log, refit_full, run_cv,
                    run_dir, verdict)


def claim_exp():
    """Create the next free runs/eNNN folder atomically (a CPU and a GPU job may finish at the same time)."""
    Path(CONFIG["runs_dir"]).mkdir(exist_ok=True)
    while True:
        nums = [int(p.name[1:]) for p in Path(CONFIG["runs_dir"]).glob("e*") if p.name[1:].isdigit()]
        # v4: also skip ids already in the inherited log (v3's e001-e041 ran on the teammate's PC, not in runs/)
        nums += [int(e[1:]) for e in read_log()["exp"] if str(e)[1:].isdigit()]
        exp = f"e{max(nums, default=0) + 1:03d}"
        try:
            run_dir(exp).mkdir()
            return exp
        except FileExistsError:
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("description", nargs="?", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--exp", default="experiment.py")
    ap.add_argument("--parent", default="")
    ap.add_argument("--refit-full", action="store_true", help="also train on 100%% of train for the test predictions")
    args = ap.parse_args()
    if not args.quick and not args.description.strip():
        ap.error('give a short description, e.g. python evaluate.py "baseline"')

    from common import load_experiment
    device = load_experiment(args.exp)[1]["DEVICE"]
    with JobLock(device):
        t0 = time.time()
        source = Path(args.exp).read_text(encoding="utf-8")
        d = prepare(args.exp)
        s = d["settings"]
        print(f"model {s['MODEL']}, {d['X'].shape[1]} features, TE on {len(s['TARGET_ENCODE'])} specs, "
              f"bag {s['BAG']}, {len(d['y'])} train rows, fold seeds {list(s['FOLD_SEEDS'])}", flush=True)
        if args.quick:
            keep, _ = train_test_split(np.arange(len(d["y"])), train_size=0.2, stratify=d["y"], random_state=0)
            keep = np.sort(keep)
            r = run_cv(s, d["X"].iloc[keep].reset_index(drop=True), d["y"][keep], d["Xtest"].iloc[:5],
                       fold_seeds=[0], n_folds=2, row_ids=keep, test_rows=np.arange(5))
            print(f"QUICK (20% sample, 2 folds; not logged): CV AUC {r['cv_auc']:.5f}, features {r['n_features']}, "
                  f"rounds {r['mean_iter']:.0f}, {time.time() - t0:.0f}s")
            return

        r = run_cv(s, d["X"], d["y"], d["Xtest"])
        exp = claim_exp()
        out = run_dir(exp)
        np.save(out / "oof.npy", r["oof"])
        np.save(out / "oof_repeats.npy", r["oof_repeats"])
        np.save(out / "test.npy", r["test"])
        np.save(out / "test_folds.npy", r["test_folds"])
        refit_note = ""
        if args.refit_full:
            pt, it = refit_full(s, d["X"], d["y"], d["Xtest"])
            np.save(out / "test_refit.npy", pt)
            rho = spearmanr(pt, r["test"]).statistic
            refit_note = f"full refit: {it:.0f} rounds, rank corr with fold-average test {rho:.4f}"
            print(refit_note, flush=True)
        (out / "experiment.py").write_text(source, encoding="utf-8")

        cmp = None
        if args.parent:
            pd_ = run_dir(args.parent)
            ref, ref_rep = np.load(pd_ / "oof.npy"), np.load(pd_ / "oof_repeats.npy")
            cmp = paired_delta(d["y"], r["oof"], ref, r["oof_repeats"], ref_rep)
            cmp["rank_corr"] = float(spearmanr(r["oof"], ref).statistic)
        seconds = time.time() - t0
        meta = dict(exp=exp, time=time.strftime("%Y-%m-%dT%H:%M:%S"), model=s["MODEL"], cv_auc=round(r["cv_auc"], 6),
                    repeat_aucs=[round(a, 6) for a in r["repeat_aucs"]], fold_aucs=r["fold_aucs"],
                    n_features=r["n_features"], mean_iter=round(r["mean_iter"], 1), seconds=round(seconds, 1),
                    description=args.description, params=s["PARAMS"], bag=s["BAG"], es_rounds=s["ES_ROUNDS"],
                    target_encode=[x if isinstance(x, str) else list(x) for x in s["TARGET_ENCODE"]],
                    fold_seeds=list(s["FOLD_SEEDS"]), n_folds=s["N_FOLDS"], parent=args.parent, comparison=cmp, refit=refit_note)
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

        log = Path(CONFIG["log_file"])
        new_file = read_log().empty and not log.exists()
        row = dict(meta, repeat_aucs=" ".join(f"{a:.5f}" for a in r["repeat_aucs"]),
                   delta="" if cmp is None else round(cmp["delta"], 6),
                   verdict="" if cmp is None else verdict(cmp["delta"]))
        with open(log, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(LOG_COLUMNS)
            w.writerow([row.get(c, "") for c in LOG_COLUMNS])

        print(f"\n{exp}: CV AUC {r['cv_auc']:.5f} (repeats {' '.join(f'{a:.5f}' for a in r['repeat_aucs'])}), "
              f"{r['n_features']} features, {r['mean_iter']:.0f} rounds, {seconds:.0f}s")
        if cmp:
            reps = "" if cmp["per_repeat"] is None else " per repeat " + " ".join(f"{v:+.5f}" for v in cmp["per_repeat"])
            print(f"vs {args.parent}: {cmp['delta']:+.5f} (row-bootstrap SD {cmp['boot_sd']:.5f};{reps}), "
                  f"rank corr {cmp['rank_corr']:.4f} -> {verdict(cmp['delta'])}")


if __name__ == "__main__":
    main()
