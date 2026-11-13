"""v4 Step 4.3 (anomalies): e048 settings plus a label-free anomaly signal, the IsolationForest score over the
78 v3 features fitted on train + test together (exact duplicate answers were checked too: at most 2 copies of
any application, so no signal); 10 fold seeds, paired with e048."""
import pandas as pd
from sklearn.ensemble import IsolationForest

from exps.e5_old_lgb_tuned2_te import *  # noqa: F401,F403
from exp_base import CAT_COLS, build_features as base_features, sel53_features


def build_features(train, test):
    X, Xt = sel53_features(train, test)
    F, Ft = base_features(train, test)
    al = pd.concat([F, Ft], ignore_index=True)
    al = al.assign(**{c: pd.factorize(al[c])[0] for c in CAT_COLS if c in al}).astype(float).fillna(-1)
    iso = -IsolationForest(n_estimators=300, random_state=0, n_jobs=-1).fit(al).score_samples(al)
    X["iso_score"], Xt["iso_score"] = iso[:len(X)], iso[len(X):]
    return X, Xt
