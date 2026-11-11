"""Write a ready-to-submit file for every candidate version and a manifest (CANDIDATES.md).

Each candidate is a blend (blend/<name>/) or a single run (runs/<exp>/). For each one this writes
submissions/<id>_<name>.csv in the template's exact order, runs the format check, and records: what it is,
honest CV (and whether its members are all honestly scored), test rank correlation with the F4 file already on
the public board and with every other candidate. The manifest is aggregates only and is committed; the CSV
files are git-ignored.
Usage: python scripts/candidates.py      (the candidate list is CANDIDATES below; add new versions there)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import submit  # noqa: E402
from common import TARGET  # noqa: E402

F4_FILE = ROOT / "v2" / "submissions" / "all" / "F4_final_blend.csv"
F4_PUBLIC = 0.65237
GAP = 0.0035   # usual public-minus-honest-CV gap of plain LightGBM files (PLAN.md section 1)

# id, source, kind, honest_members, what it is
# v4: the v3 entries (C01-C03, S01-S02) are in history/v3/CANDIDATES.md; their blend/ and runs/ folders are on the
# teammate's PC only. Add v4 candidates here, e.g. ("C06", "blend:<name>", "blend", True, "what it is").
CANDIDATES = []


def info(src):
    if src.startswith("blend:"):
        m = json.loads((ROOT / "blend" / src[6:] / "meta.json").read_text())
        return m["cv_auc"], m.get("method", "")
    m = json.loads((ROOT / "runs" / src / "meta.json").read_text())
    return m["cv_auc"], "single run"


def public_scores():
    log = submit.read_log()
    return {Path(f).name: s for f, s in zip(log["file"], log["public_auc"]) if s}


def main():
    f4 = pd.read_csv(F4_FILE)[TARGET].values
    pub = public_scores()
    rows, preds = [], {}
    for cid, src, kind, honest, what in CANDIDATES:
        name = src.split(":")[-1]
        out = submit.write(src, f"{cid}_{name}")
        ok = submit.check(out)
        p = pd.read_csv(out)[TARGET].values
        preds[cid] = p
        cv, method = info(src)
        rho = spearmanr(p, f4).statistic
        exp_pub = f"{cv - GAP:.5f}" if honest else "not predictable (inflated old OOFs)"
        rows.append(dict(id=cid, file=str(out).replace("\\", "/"), what=what, cv=cv, honest=honest, method=method,
                         rho_f4=rho, expected_public=exp_pub, check="OK" if ok else "FAIL",
                         public=pub.get(Path(out).name, "not uploaded")))
    ids = list(preds)
    corr = pd.DataFrame([[spearmanr(preds[a], preds[b]).statistic for b in ids] for a in ids], index=ids, columns=ids)

    lines = ["# Submission candidates", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/candidates.py`. Every file is in `submissions/`, "
             "built from the template in its exact ID order, and passed `submit.py check` unless marked FAIL.", "",
             f"Reference on the public board: F4 = {F4_PUBLIC} (team best 0.65257). \"Expected public\" applies only "
             f"to all-honest candidates: honest CV minus the usual {GAP} gap; one public score moves about +/-0.005 by "
             "chance, so it is a range centre, not a promise.", "",
             "| ID | File | What it is | CV | Honest members only | Rank corr with F4 | Expected public | Public | Check |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | `{r['file']}` | {r['what']} | {r['cv']:.5f} | {'yes' if r['honest'] else 'no'} | "
                     f"{r['rho_f4']:.4f} | {r['expected_public']} | {r['public']} | {r['check']} |")
    lines += ["", "Test rank correlation between candidates:", "", "| | " + " | ".join(ids) + " |",
              "|---|" + "---|" * len(ids)]
    for a in ids:
        lines.append(f"| {a} | " + " | ".join(f"{corr.loc[a, b]:.4f}" for b in ids) + " |")
    lines += ["", "Upload rule (PLAN.md section 2): single-family files (S..) are disaster checks only; a file landing "
              "0.003 or more below its expected public score is broken. Record every upload with "
              "`python submit.py record <file> --cv <cv> --reason \"...\"` and its score with `python submit.py lb`."]
    (ROOT / "CANDIDATES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
