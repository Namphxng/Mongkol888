"""Shared harness code for v3: config, data, folds, features, target encoding, models, CV.

Adapted from Hacker/common.py (setup B). What changed, and why (see PLAN.md section 2):
- No holdout. CV runs on 100% of train: the 10% holdout could not resolve 0.001 effects and cost ~0.001 AUC.
- Folds are stratified 5-fold repeated over fold seeds 0, 1, 2, built exactly like the old setup A
  (StratifiedKFold(5, shuffle=True, random_state=seed)), so every saved Hacker OOF file lines up row for row.
  A row's out-of-fold prediction is the average over the 3 repeats; per-repeat OOFs are kept for paired noise.
- Early stopping stays honest: it uses a 10% slice of each fold's TRAINING rows, never the scored fold, and the
  model is then refit on all of the fold's training rows for best x 1.1 rounds.
- Every (fold seed, fold, model seed) test prediction is kept, not only the average.
- v4 (Mac): data is read from v4/data; old v2 (Hacker) predictions and params from v4/v2 (extracted from git).
Nothing in this file prints a data row: only counts, AUCs and paths.
"""
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))  # feature code (copied from Hacker/src) lives in src/

CONFIG = dict(
    data_dir=str(ROOT / "data"),  # v4: the competition files live in v4/data (delete after 14 Nov)
    train_file="train_dataset.csv",
    test_file="test_without_gt.csv",
    template_file="submission_template_for_test.csv",
    target="12-Month Default Flag",
    id_col="ID",
    n_folds=5,
    fold_seeds=(0, 1, 2),
    es_frac=0.10,      # share of each fold's training rows used for early stopping
    es_rounds=200,     # default patience; an experiment may set ES_ROUNDS
    refit_scale=1.1,   # refit on ALL the fold's training rows for best rounds x this
    log_file="experiments.csv",
    runs_dir="runs",
)
LOG_COLUMNS = ["exp", "time", "model", "cv_auc", "repeat_aucs", "n_features", "mean_iter", "seconds",
               "parent", "delta", "verdict", "description"]
MODELS = ("lgb", "xgb", "cat")
TARGET, ID = CONFIG["target"], CONFIG["id_col"]
N_TEST = 137091
HAS_CUDA = shutil.which("nvidia-smi") is not None   # NVIDIA card present (teammate's PC); False on the Mac
ACCEPT = 0.0008    # paired gain needed to call a change real (PLAN.md section 2)
MEMBER = 0.0005    # below ACCEPT but at least this: candidate blend member only


# ----------------------------------------------------------------------------------------------- data
def load_data():
    """Returns (train, test, template) exactly as in the data folder."""
    d = Path(CONFIG["data_dir"])
    train = pd.read_csv(d / CONFIG["train_file"])
    test = pd.read_csv(d / CONFIG["test_file"])
    template = pd.read_csv(d / CONFIG["template_file"])
    return train, test, template


def folds(y, seed, n_folds=None):
    """Stratified folds for one fold seed; identical to the old setup A split for the same seed."""
    skf = StratifiedKFold(n_folds or CONFIG["n_folds"], shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


# ----------------------------------------------------------------------------------------- experiment
def load_experiment(path="experiment.py"):
    """Load an experiment file by path. Missing settings get defaults."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"experiment_{abs(hash(str(path.resolve())))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_features"):
        raise ValueError(f"{path} must define build_features(train, test)")
    s = dict(
        MODEL=getattr(mod, "MODEL", "lgb"),
        PARAMS=dict(getattr(mod, "PARAMS", {}) or {}),
        TARGET_ENCODE=list(getattr(mod, "TARGET_ENCODE", []) or []),
        TE_SMOOTHING=float(getattr(mod, "TE_SMOOTHING", 20)),
        TE_DROP_ORIGINAL=bool(getattr(mod, "TE_DROP_ORIGINAL", False)),
        CATEGORICAL=getattr(mod, "CATEGORICAL", None),
        BAG=int(getattr(mod, "BAG", 1)),                     # model seeds per fold
        ES_ROUNDS=int(getattr(mod, "ES_ROUNDS", CONFIG["es_rounds"])),
        # optional fold-dependent features: fold_features(train_rows, y_train, valid_rows, tag) ->
        # (F_train, F_valid or None, F_test) as DataFrames; rows index the full training set, F_test covers
        # every test row. Used for anything built from training labels (e.g. kNN target features).
        FOLD_FEATURES=getattr(mod, "fold_features", None),
        DEVICE=getattr(mod, "DEVICE", None),                 # "gpu" or "cpu"; inferred from PARAMS if None
    )
    if s["DEVICE"] is None:
        p = s["PARAMS"]
        s["DEVICE"] = "gpu" if (str(p.get("task_type", "")).upper() == "GPU" or "cuda" in str(p.get("device", ""))) else "cpu"
    if s["DEVICE"] == "gpu" and not HAS_CUDA:
        # v4 Mac: run GPU configs on the CPU with every core. CatBoost CPU is not bit-identical to CatBoost GPU,
        # so these runs are new members, not reproductions of the v3 GPU runs.
        p = s["PARAMS"]
        if str(p.get("task_type", "")).upper() == "GPU":
            p.pop("task_type")
        if "cuda" in str(p.get("device", "")):
            p.pop("device")
        for k in ("thread_count", "nthread"):
            if k in p:
                p[k] = -1
        s["DEVICE"] = "cpu"
    if s["MODEL"] not in MODELS:
        raise ValueError(f"MODEL must be one of {MODELS}, got {s['MODEL']!r}")
    return mod, s


def build(mod, train, test):
    """Run build_features with safeguards. The target column is NOT passed to build_features."""
    if TARGET in test.columns:
        raise ValueError("test data contains the target column")
    out = mod.build_features(train.drop(columns=[TARGET]).copy(), test.copy())
    if not (isinstance(out, tuple) and len(out) == 2):
        raise ValueError("build_features must return (X_train, X_test)")
    Xtr, Xte = (pd.DataFrame(o).reset_index(drop=True) for o in out)
    if len(Xtr) != len(train) or len(Xte) != len(test):
        raise ValueError(f"row count changed: train {len(train)} -> {len(Xtr)}, test {len(test)} -> {len(Xte)}")
    if set(Xtr.columns) != set(Xte.columns):
        only_tr, only_te = set(Xtr.columns) - set(Xte.columns), set(Xte.columns) - set(Xtr.columns)
        raise ValueError(f"train/test column mismatch: only in train {sorted(only_tr)}, only in test {sorted(only_te)}")
    Xte = Xte[Xtr.columns]
    if Xtr.columns.duplicated().any():
        raise ValueError(f"duplicate feature names: {list(Xtr.columns[Xtr.columns.duplicated()])}")
    y = train[TARGET].values
    if TARGET in Xtr.columns:
        raise ValueError("the target column is among the features")
    for c in Xtr.columns:
        v = pd.to_numeric(Xtr[c], errors="coerce").values
        if np.array_equal(v, y) or np.array_equal(v, 1 - y):
            raise ValueError(f"feature {c!r} is identical to the target")
    return Xtr, Xte


def categorical_columns(X, declared):
    if declared is None:
        return [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) in ("category", "bool", "string")]
    missing = [c for c in declared if c not in X.columns]
    if missing:
        raise ValueError(f"CATEGORICAL columns not in the features: {missing}")
    return list(declared)


# ------------------------------------------------------------------------------------ target encoding
def _key(X, cols):
    sub = X[list(cols)]
    key = sub.astype(str).agg("|".join, axis=1) if len(cols) > 1 else sub.iloc[:, 0].astype(str)
    return key.where(sub.notna().all(axis=1), None)


def te_name(spec):
    cols = [spec] if isinstance(spec, str) else list(spec)
    return "te_" + "__".join(cols), cols


def _te_stats(keys, y):
    df = pd.DataFrame({"k": keys, "y": y}).dropna(subset=["k"])
    return df.groupby("k")["y"].agg(["sum", "count"])


def _te_apply(keys, stats, prior, m):
    st = stats.reindex(keys)
    return ((st["sum"].fillna(0) + m * prior) / (st["count"].fillna(0) + m)).values


def target_encode(Xa, ya, others, specs, smoothing=20.0, drop_original=False, seed=0):
    """In-fold target encoding (unchanged from Hacker/common.py).

    Xa/ya: the fold's training rows; their encodings come from an inner 5-fold out-of-fold scheme. others:
    frames encoded with statistics from all of Xa (the scored fold, test). Unseen keys map to the prior.
    """
    if not specs:
        return Xa, others
    Xa = Xa.copy()
    others = [o.copy() for o in others]
    prior = float(np.mean(ya))
    inner = list(StratifiedKFold(5, shuffle=True, random_state=seed + 1000).split(np.zeros(len(ya)), ya))
    used = set()
    for spec in specs:
        name, cols = te_name(spec)
        used.update(cols)
        ka = _key(Xa, cols).values
        enc = np.full(len(Xa), prior)
        for a, b in inner:
            enc[b] = _te_apply(ka[b], _te_stats(ka[a], ya[a]), float(np.mean(ya[a])), smoothing)
        full = _te_stats(ka, ya)
        Xa[name] = enc
        for o in others:
            o[name] = _te_apply(_key(o, cols).values, full, prior, smoothing)
    if drop_original:
        drop = [c for c in used if c in Xa.columns]
        Xa = Xa.drop(columns=drop)
        others = [o.drop(columns=drop) for o in others]
    return Xa, others


# --------------------------------------------------------------------------------------------- models
def _as_category(frames, cats):
    """Same category set for a column across all frames (needed by LightGBM / XGBoost)."""
    out = [f.copy() for f in frames]
    for c in cats:
        levels = pd.Index(sorted(pd.concat([f[c] for f in frames]).dropna().unique()))
        for f in out:
            f[c] = pd.Categorical(f[c], categories=levels)
    return out


def _as_string(frames, cats):
    """CatBoost wants categorical values as strings; missing values become the string 'NA'."""
    out = [f.copy() for f in frames]
    for f in out:
        for c in cats:
            f[c] = f[c].astype(object).where(f[c].notna(), "NA").astype(str)
    return out


def fit_predict(model, params, Xa, ya, others, cats, seed, es_rounds=None):
    """Find the number of rounds by early stopping on a 10% slice of Xa, then refit on all of Xa for
    best x refit_scale rounds. Returns (predictions for each frame in others, best rounds found)."""
    fit_i, es_i = train_test_split(np.arange(len(ya)), test_size=CONFIG["es_frac"], stratify=ya,
                                   random_state=seed + 7)
    rounds, scale = es_rounds or CONFIG["es_rounds"], CONFIG["refit_scale"]
    params = dict(params)
    if model == "lgb":
        import lightgbm as lgb
        Xa, *others = _as_category([Xa] + others, cats)
        p = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=15, min_child_samples=100,
                 feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                 seed=seed, n_jobs=-1)
        p.update(params)
        p["seed"] = seed
        n = int(p.pop("n_estimators", p.pop("num_iterations", 20000)))
        dfit = lgb.Dataset(Xa.iloc[fit_i], ya[fit_i])
        des = lgb.Dataset(Xa.iloc[es_i], ya[es_i], reference=dfit)
        m = lgb.train(p, dfit, n, valid_sets=[des], callbacks=[lgb.early_stopping(rounds, verbose=False)])
        best = m.best_iteration or n
        m = lgb.train(p, lgb.Dataset(Xa, ya), max(1, int(best * scale)))
        return [m.predict(o) for o in others], best
    if model == "xgb":
        import xgboost as xgb
        Xa, *others = _as_category([Xa] + others, cats)
        p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", learning_rate=0.02,
                 max_depth=4, min_child_weight=20, subsample=0.8, colsample_bytree=0.5, reg_lambda=10,
                 max_cat_to_onehot=8, seed=seed, nthread=-1)
        p.update(params)
        p["seed"] = seed
        n = int(p.pop("n_estimators", 20000))
        dfit = xgb.DMatrix(Xa.iloc[fit_i], ya[fit_i], enable_categorical=True)
        des = xgb.DMatrix(Xa.iloc[es_i], ya[es_i], enable_categorical=True)
        m = xgb.train(p, dfit, n, evals=[(des, "es")], early_stopping_rounds=rounds, verbose_eval=False)
        best = m.best_iteration + 1
        m = xgb.train(p, xgb.DMatrix(Xa, ya, enable_categorical=True), max(1, int(best * scale)))
        return [m.predict(xgb.DMatrix(o, enable_categorical=True)) for o in others], best
    if model == "cat":
        from catboost import CatBoostClassifier, Pool
        Xa, *others = _as_string([Xa] + others, cats)
        p = dict(learning_rate=0.05, depth=6, l2_leaf_reg=10, iterations=20000, eval_metric="AUC",
                 od_type="Iter", od_wait=rounds, verbose=0, thread_count=-1, allow_writing_files=False)
        p.update(params)
        p["random_seed"] = seed
        m = CatBoostClassifier(**p)
        m.fit(Pool(Xa.iloc[fit_i], ya[fit_i], cat_features=cats),
              eval_set=Pool(Xa.iloc[es_i], ya[es_i], cat_features=cats), use_best_model=True)
        best = m.get_best_iteration() + 1
        p2 = {k: v for k, v in p.items() if k not in ("od_type", "od_wait", "eval_metric")}
        m = CatBoostClassifier(**dict(p2, iterations=max(1, int(best * scale))))
        m.fit(Pool(Xa, ya, cat_features=cats))
        return [m.predict_proba(Pool(o, cat_features=cats))[:, 1] for o in others], best
    raise ValueError(model)


def model_seed(fold_seed, fold, bag):
    """Distinct model seed for every (fold seed, fold, bag member)."""
    return 1000 * bag + 100 * fold_seed + fold


# ------------------------------------------------------------------------------------------------- CV
def _add_fold_features(settings, Xa, Xb, Xt, a_rows, ya, b_rows, test_rows, tag):
    ff = settings.get("FOLD_FEATURES")
    if ff is None:
        return Xa, Xb, Xt
    Fa, Fb, Ft = ff(a_rows, ya, b_rows, tag)
    Xa = pd.concat([Xa.reset_index(drop=True), Fa.reset_index(drop=True)], axis=1)
    if Xb is not None:
        Xb = pd.concat([Xb.reset_index(drop=True), Fb.reset_index(drop=True)], axis=1)
    Xt = pd.concat([Xt.reset_index(drop=True), Ft.iloc[test_rows].reset_index(drop=True)], axis=1)
    return Xa, Xb, Xt


def run_cv(settings, X, y, Xtest, fold_seeds=None, n_folds=None, verbose=True, row_ids=None, test_rows=None):
    """Repeated CV on all training rows.

    Returns dict with
      oof          (n,)          average over repeats of each row's out-of-fold prediction
      oof_repeats  (R, n)        one out-of-fold vector per fold seed
      test         (n_test,)     mean over every fold model
      test_folds   (R, K, n_test) mean over bag members, per fold seed and fold (float32)
      cv_auc, repeat_aucs, fold_aucs, mean_iter, n_features, seconds
    """
    t0 = time.time()
    fold_seeds = list(fold_seeds if fold_seeds is not None else CONFIG["fold_seeds"])
    K = n_folds or CONFIG["n_folds"]
    cats = categorical_columns(X, settings["CATEGORICAL"])
    bag = settings["BAG"]
    full = row_ids is None
    row_ids = np.arange(len(y)) if row_ids is None else np.asarray(row_ids)
    test_rows = np.arange(len(Xtest)) if test_rows is None else np.asarray(test_rows)
    oof_rep = np.zeros((len(fold_seeds), len(y)))
    test_folds = np.zeros((len(fold_seeds), K, len(Xtest)), dtype=np.float32)
    iters, n_feat, fold_aucs = [], None, []
    for r, fs in enumerate(fold_seeds):
        for k, (a, b) in enumerate(folds(y, fs, K)):
            Xa, (Xb, Xt) = target_encode(X.iloc[a], y[a], [X.iloc[b], Xtest], settings["TARGET_ENCODE"],
                                         settings["TE_SMOOTHING"], settings["TE_DROP_ORIGINAL"], seed=fs * 100 + k)
            Xa, Xb, Xt = _add_fold_features(settings, Xa, Xb, Xt, row_ids[a], y[a], row_ids[b], test_rows,
                                            (fs, k) if full and K == CONFIG["n_folds"] else None)
            n_feat = Xa.shape[1]
            c = [c for c in cats if c in Xa.columns]
            pb, pt = np.zeros(len(b)), np.zeros(len(Xtest))
            for j in range(bag):
                (pbj, ptj), it = fit_predict(settings["MODEL"], settings["PARAMS"], Xa, y[a], [Xb, Xt], c,
                                             seed=model_seed(fs, k, j), es_rounds=settings["ES_ROUNDS"])
                pb += pbj / bag
                pt += ptj / bag
                iters.append(it)
            oof_rep[r, b] = pb
            test_folds[r, k] = pt
            fold_aucs.append(float(roc_auc_score(y[b], pb)))
            if verbose:
                print(f"  fold seed {fs} fold {k}: AUC {fold_aucs[-1]:.5f}, rounds {it}", flush=True)
    oof = oof_rep.mean(axis=0)
    repeat_aucs = [float(roc_auc_score(y, o)) for o in oof_rep]
    return dict(oof=oof, oof_repeats=oof_rep, test=test_folds.mean(axis=(0, 1)).astype(np.float64),
                test_folds=test_folds, cv_auc=float(roc_auc_score(y, oof)), repeat_aucs=repeat_aucs,
                fold_aucs=fold_aucs, mean_iter=float(np.mean(iters)), n_features=int(n_feat),
                seconds=float(time.time() - t0))


def refit_full(settings, X, y, Xtest, n_seeds=3):
    """Full-data refit for the test predictions: same procedure as one fold (slice early stopping, then
    refit on all rows), trained on 100% of train, averaged over n_seeds model seeds."""
    cats = categorical_columns(X, settings["CATEGORICAL"])
    Xa, (Xt,) = target_encode(X, y, [Xtest], settings["TARGET_ENCODE"], settings["TE_SMOOTHING"],
                              settings["TE_DROP_ORIGINAL"], seed=9999)
    Xa, _, Xt = _add_fold_features(settings, Xa, None, Xt, np.arange(len(y)), y, None, np.arange(len(Xtest)), "full")
    c = [c for c in cats if c in Xa.columns]
    pred, iters = np.zeros(len(Xtest)), []
    for j in range(n_seeds):
        (pt,), it = fit_predict(settings["MODEL"], settings["PARAMS"], Xa, y, [Xt], c, seed=50000 + j,
                                es_rounds=settings["ES_ROUNDS"])
        pred += pt / n_seeds
        iters.append(it)
    return pred, float(np.mean(iters))


def prepare(exp_path="experiment.py"):
    """Load data and experiment, build features. Returns a dict used by every script."""
    mod, settings = load_experiment(exp_path)
    train, test, template = load_data()
    Xtr, Xte = build(mod, train, test)
    y = train[TARGET].values.astype(int)
    return dict(mod=mod, settings=settings, train=train, test=test, template=template, X=Xtr, Xtest=Xte, y=y)


# ------------------------------------------------------------------------------------- comparisons
def paired_delta(y, oof_new, oof_ref, reps_new=None, reps_ref=None, n_boot=200, seed=0):
    """Gain of oof_new over oof_ref on the same rows: overall delta, per-repeat deltas, and the row-bootstrap
    SD of the delta (sampling noise of the comparison)."""
    delta = float(roc_auc_score(y, oof_new) - roc_auc_score(y, oof_ref))
    per_rep = None
    if reps_new is not None and reps_ref is not None and len(reps_new) == len(reps_ref):
        per_rep = [float(roc_auc_score(y, a) - roc_auc_score(y, b)) for a, b in zip(reps_new, reps_ref)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(roc_auc_score(y[i], oof_new[i]) - roc_auc_score(y[i], oof_ref[i]))
    return dict(delta=delta, per_repeat=per_rep, boot_sd=float(np.std(boots)))


def verdict(delta):
    return "KEEP" if delta >= ACCEPT else "MEMBER?" if delta >= MEMBER else "DROP"


# ---------------------------------------------------------------------------------------------- runs
def read_log():
    p = Path(CONFIG["log_file"])
    if not p.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(p, dtype={"exp": str}, encoding="utf-8")


def torch_device():
    """Best torch device here: CUDA (teammate's PC), else Apple's GPU (MPS), else CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def run_dir(exp):
    return Path(CONFIG["runs_dir"]) / exp


def rank01(v):
    return pd.Series(v).rank(method="average").values / len(v)


class JobLock:
    """Only one training job at a time per device ("cpu" or "gpu"): one CPU job and one GPU job may overlap,
    never two GPU jobs (PLAN.md: the 8 GB card cannot hold two)."""

    def __init__(self, device="cpu"):
        self.path = Path(CONFIG["runs_dir"]) / f".job.{device}.lock"

    def __enter__(self):
        """Take the lock atomically. With WAIT_FOR_LOCK=1 in the environment, wait for it instead of failing,
        so jobs can be queued per device."""
        self.path.parent.mkdir(exist_ok=True)
        wait = os.environ.get("WAIT_FOR_LOCK") == "1"
        while True:
            if self.path.exists() and time.time() - self.path.stat().st_mtime >= 12 * 3600:
                self.path.unlink(missing_ok=True)                     # stale lock from a crashed job
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if not wait:
                    raise SystemExit(f"Another training job is running ({self.path.read_text().strip()}). "
                                     f"Wait for it to finish. If none is running, delete {self.path}.")
                time.sleep(20)
                continue
            os.write(fd, f"pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}".encode())
            os.close(fd)
            return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
