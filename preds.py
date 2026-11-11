"""Load saved predictions by name, from v3 runs or the two old projects, aligned to train / test file order.

Names:
  e012                v3 run (runs/e012/)
  hk:<run>            Hacker run (Hacker/oof/<run>_oof.npy, _test.npy, _test_cvfolds.npy); training-row order
  hk:blend:<stem>     Hacker blend OOF (Hacker/oof/blends/<stem>_oof.npy); no test file
  ah:<exp_id>         AiHack experiment (AiHack/artifacts/oof|test/<exp_id>.csv, columns [id, pred]); joined on ID

Returns dict(oof, test, test_folds_avg, source). For Hacker runs refit on 100% of train ("FULLFIT"), `test` is
the full refit and `test_folds_avg` the fold-model average; otherwise both are the fold-model average.
Hacker setup-A OOFs carry early-stopping peek inflation (+0.0003 LightGBM, +0.0009 CatBoost).
Usage: python preds.py hk:lgb_clean ah:e023_cat_tuned_5seed   (prints AUC and shapes only)
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from common import ID, N_TEST, ROOT, TARGET, load_data, run_dir

HACKER = ROOT / "v2"  # v4: v2 (Hacker) oof/, params/, submissions/ extracted from branch v2/main
AIHACK = ROOT.parent / "AiHack"  # shortcut: teammate folder, not on this Mac; ah: names fail until it is copied here


@lru_cache(maxsize=1)
def _ids():
    train, test, _ = load_data()
    return train[ID].values, test[ID].values, train[TARGET].values.astype(int)


def _check(name, oof, test):
    tr_ids, te_ids, _ = _ids()
    if oof is not None and len(oof) != len(tr_ids):
        raise ValueError(f"{name}: OOF has {len(oof)} rows, train has {len(tr_ids)}")
    if test is not None and len(test) != len(te_ids):
        raise ValueError(f"{name}: test has {len(test)} rows, expected {len(te_ids)}")
    for what, v in (("OOF", oof), ("test", test)):
        if v is not None and not np.isfinite(v).all():
            raise ValueError(f"{name}: {what} has non-finite values")


def load(name):
    if name.startswith("hk:blend:"):
        stem = name.split(":", 2)[2]
        oof = np.load(HACKER / "oof" / "blends" / f"{stem}_oof.npy")
        _check(name, oof, None)
        return dict(oof=oof, test=None, test_folds_avg=None, source="hacker-blend")
    if name.startswith("hk:"):
        run = name[3:]
        d = HACKER / "oof"
        oof = np.load(d / f"{run}_oof.npy")
        test = np.load(d / f"{run}_test.npy") if (d / f"{run}_test.npy").exists() else None
        cv = d / f"{run}_test_cvfolds.npy"
        folds_avg = np.load(cv) if cv.exists() else test
        _check(name, oof, test)
        return dict(oof=oof, test=test, test_folds_avg=folds_avg, source="hacker" + ("-refit" if cv.exists() else ""))
    if name.startswith("ah:"):
        exp = name[3:]
        tr_ids, te_ids, _ = _ids()
        o = pd.read_csv(AIHACK / "artifacts" / "oof" / f"{exp}.csv")
        t = pd.read_csv(AIHACK / "artifacts" / "test" / f"{exp}.csv")
        idc = o.columns[0]
        oof = pd.Series(o["pred"].values, index=o[idc].values).reindex(tr_ids).values
        test = pd.Series(t["pred"].values, index=t[t.columns[0]].values).reindex(te_ids).values
        if np.isnan(oof).any() or np.isnan(test).any():
            raise ValueError(f"{name}: {int(np.isnan(oof).sum())} train / {int(np.isnan(test).sum())} test ids missing")
        _check(name, oof, test)
        return dict(oof=oof, test=test, test_folds_avg=test, source="aihack")
    d = run_dir(name)
    oof = np.load(d / "oof.npy")
    test = np.load(d / "test.npy")
    refit = d / "test_refit.npy"
    out = dict(oof=oof, test=np.load(refit) if refit.exists() else test, test_folds_avg=test, source="v3")
    _check(name, out["oof"], out["test"])
    return out


def y_train():
    return _ids()[2]


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    y = y_train()
    for n in sys.argv[1:]:
        p = load(n)
        print(f"{n:40s} {p['source']:13s} OOF AUC {roc_auc_score(y, p['oof']):.5f}  "
              f"test {'yes' if p['test'] is not None else 'no'} ({N_TEST if p['test'] is not None else 0} rows)")
