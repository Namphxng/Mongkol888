"""Write, check and record Probspace submission files.

Usage:
  python submit.py write <source> <out_name>      source: a v3 run (e012), blend:<name>, or any preds.py name
                                                  -> submissions/<out_name>.csv in template order
  python submit.py check submissions/<file>.csv   format checks + near-duplicate warning vs recorded files
  python submit.py record submissions/<file>.csv --cv 0.65612 --reason "why this is worth a slot"
  python submit.py lb submissions/<file>.csv 0.65301
  python submit.py quota

Rules enforced by check: UTF-8 without BOM, header exactly `ID,12-Month Default Flag`, 137,091 rows, IDs in the template's exact order, finite values in [0, 1], more than 1,000 distinct values.
The quota (30/day, reset 22:00 ICT) is shared with teammates, so the local count is only a lower bound.
Prints aggregates only.
"""
import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import ID, N_TEST, TARGET, load_data, run_dir

LOG = Path("submissions_log.csv")
FIELDS = ["time", "quota_day", "file", "cv_auc", "public_auc", "reason"]
HEADER = f"{ID},{TARGET}"
ICT = dt.timezone(dt.timedelta(hours=7))


def quota_day(ts=None):
    ts = ts or dt.datetime.now(ICT)
    if ts.hour >= 22:
        ts += dt.timedelta(days=1)
    return ts.strftime("%Y-%m-%d")


def read_log():
    return pd.read_csv(LOG, dtype=str).fillna("") if LOG.exists() else pd.DataFrame(columns=FIELDS)


def source_test(src):
    if src.startswith("blend:"):
        return np.load(Path("blend") / src[6:] / "test.npy")
    if run_dir(src).exists():
        d = run_dir(src)
        return np.load(d / "test_refit.npy") if (d / "test_refit.npy").exists() else np.load(d / "test.npy")
    import preds
    t = preds.load(src)["test"]
    if t is None:
        raise SystemExit(f"{src} has no test predictions")
    return t


def write(src, out_name):
    _, test, template = load_data()
    pred = source_test(src)
    if len(pred) != len(test):
        raise SystemExit(f"{src}: {len(pred)} test predictions, expected {len(test)}")
    s = pd.Series(np.clip(pred, 0, 1), index=test[ID].values)
    sub = pd.DataFrame({ID: template[ID].values, TARGET: s.reindex(template[ID].values).values})
    if sub[TARGET].isna().any():
        raise SystemExit("some template IDs have no prediction")
    out = Path("submissions") / f"{out_name}.csv"
    out.parent.mkdir(exist_ok=True)
    sub.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    print(f"wrote {out}")
    return out


def check(file):
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        print("  FAIL:", msg)

    print(f"checking {file}")
    raw = Path(file).read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        fail("not valid UTF-8")
        print("  RESULT: DO NOT SUBMIT")
        return False
    if raw.startswith(b"\xef\xbb\xbf"):
        fail("UTF-8 BOM present")
    first = raw.split(b"\n", 1)[0]
    if first.endswith(b"\r"):
        print("  WARN: Windows line endings (Probspace accepted such files before: F4 scored 0.65237)")
    if first.rstrip(b"\r") != HEADER.encode():
        fail(f"header {first!r} != {HEADER!r}")
    _, _, template = load_data()
    sub = pd.read_csv(file)
    if list(sub.columns) != [ID, TARGET]:
        fail(f"columns {list(sub.columns)}")
    else:
        if len(sub) != N_TEST:
            fail(f"{len(sub)} rows, expected {N_TEST}")
        elif not (sub[ID].values == template[ID].values).all():
            fail("ID order differs from the template")
        p = pd.to_numeric(sub[TARGET], errors="coerce")
        if p.isna().any() or not np.isfinite(p).all():
            fail("non-numeric / NaN / inf values")
        elif (p < 0).any() or (p > 1).any():
            fail("values outside [0, 1]")
        elif p.nunique() <= 1000:
            fail(f"only {p.nunique()} distinct values (labels instead of probabilities?)")
        log = read_log()
        for f in log["file"]:
            if Path(f).exists() and Path(f).resolve() != Path(file).resolve():
                rho = spearmanr(p, pd.read_csv(f)[TARGET]).statistic
                if rho > 0.9995:
                    print(f"  WARN: rank corr {rho:.5f} with already-submitted {f} (near duplicate)")
    print("  RESULT:", "OK to submit" if ok else "DO NOT SUBMIT")
    return ok


def quota():
    log = read_log()
    used = int((log["quota_day"] == quota_day()).sum()) if len(log) else 0
    print(f"quota day {quota_day()}: {used} recorded from this PC (teammates share the 30; check the team tracker)")


def append(row):
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("write"); a.add_argument("source"); a.add_argument("out_name")
    a = sp.add_parser("check"); a.add_argument("file")
    a = sp.add_parser("record"); a.add_argument("file"); a.add_argument("--cv", default=""); a.add_argument("--reason", required=True)
    a = sp.add_parser("lb"); a.add_argument("file"); a.add_argument("score")
    sp.add_parser("quota")
    args = ap.parse_args()
    if args.cmd == "write":
        check(write(args.source, args.out_name))
    elif args.cmd == "check":
        sys.exit(0 if check(args.file) else 1)
    elif args.cmd == "record":
        if not check(args.file):
            sys.exit(1)
        append(dict(time=dt.datetime.now(ICT).isoformat(timespec="seconds"), quota_day=quota_day(),
                    file=args.file, cv_auc=args.cv, public_auc="", reason=args.reason))
        quota()
    elif args.cmd == "lb":
        log = read_log()
        idx = log.index[log["file"] == args.file]
        if not len(idx):
            raise SystemExit(f"{args.file} not recorded; run record first")
        log.loc[idx[-1], "public_auc"] = args.score
        log.to_csv(LOG, index=False)
        print(f"logged public {args.score} for {args.file}")
    else:
        quota()


if __name__ == "__main__":
    main()
