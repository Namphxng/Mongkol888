"""Binned one-hot logistic regression (scorecard style) for ensemble diversity."""
import paths  # noqa: F401  (switches to the project root)
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from features import CAT_COLS, build, load

C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 20
PAIRS = len(sys.argv) > 3 and sys.argv[3] == "pairs"
MLP = len(sys.argv) > 3 and sys.argv[3] == "mlp"

tr, te = load()
X, y, Xt = build(tr, te, "v3")
al = pd.concat([X, Xt], ignore_index=True)
B = pd.DataFrame(index=al.index)
for c in al.columns:
    v = al[c]
    if c in CAT_COLS or v.nunique() <= NB:
        B[c] = v.astype(str)
    else:
        q = np.unique(np.nanquantile(v, np.linspace(0, 1, NB + 1)[1:-1]))
        B[c] = np.where(v.isna(), -1, np.searchsorted(q, v.values, side="right")).astype(str)
if PAIRS:  # interactions between a few key drivers, coarse bins
    key = ["Application Channel", "Residence Type", "Declared Number of Borrowings", "Marital Status",
           "Gender", "Company Size Category", "Insurance Type"]
    coarse = {c: pd.qcut(al[c], 5, labels=False, duplicates="drop").astype(str)
              for c in ["Age (in months)", "Declared Annual Income", "totdebt_inc", "Residence Period (in months)"]}
    pool = {**{k: B[k] for k in key}, **coarse}
    names = list(pool)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            B[names[i] + "*" + names[j]] = pool[names[i]] + "_" + pool[names[j]]
enc = OneHotEncoder(handle_unknown="ignore", min_frequency=30)
M = enc.fit_transform(B).tocsr()
Mtr, Mte = M[: len(y)], M[len(y):]

oof = np.zeros(len(y))
pt = np.zeros(Mte.shape[0])
for seed in [0, 1, 2]:
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Mtr, y):
        if MLP:
            from sklearn.neural_network import MLPClassifier
            m = MLPClassifier(hidden_layer_sizes=(32,), alpha=C, batch_size=512, learning_rate_init=1e-3,
                              early_stopping=True, validation_fraction=0.15, n_iter_no_change=5,
                              max_iter=100, random_state=seed)
        else:
            m = LogisticRegression(C=C, max_iter=3000)
        m.fit(Mtr[a], y[a])
        oof[b] += m.predict_proba(Mtr[b])[:, 1] / 3
        pt += m.predict_proba(Mte)[:, 1] / 15
auc = roc_auc_score(y, oof)
name = f"{'mlp' if MLP else 'lr'}_C{C}_b{NB}{'_pairs' if PAIRS else ''}"
print(name, "features:", M.shape[1], "OOF AUC:", round(auc, 5))
np.save(f"oof/{name}_oof.npy", oof)
np.save(f"oof/{name}_test.npy", pt)
with open("oof/results.txt", "a") as fh:
    fh.write(f"{name}\tlr\t\t{M.shape[1]}\t{auc:.5f}\n")
