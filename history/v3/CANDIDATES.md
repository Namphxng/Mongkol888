# Submission candidates

Generated 2026-11-09 00:47 by `scripts/candidates.py`. Every file is in `submissions/`, built from the template in its exact ID order, and passed `submit.py check` unless marked FAIL.

Reference on the public board: F4 = 0.65237 (team best 0.65257). "Expected public" applies only to all-honest candidates: honest CV minus the usual 0.0035 gap; one public score moves about +/-0.005 by chance, so it is a range centre, not a promise.

| ID | File | What it is | CV | Honest members only | Rank corr with F4 | Expected public | Public | Check |
|---|---|---|---|---|---|---|---|---|
| C01 | `submissions/C01_v3only_all.csv` | All-honest v3 blend: random LightGBM, DAE-feature GBMs, DAE network, raw view (nested weights) | 0.65614 | yes | 0.9739 | 0.65264 | 0.65321 | OK |
| C02 | `submissions/C02_e5_all_1.csv` | Mixed blend: old Hacker groups + new v3 groups (nested weights, old CatBoost capped at 0.30) | 0.65786 | no | 0.9951 | not predictable (inflated old OOFs) | 0.65366 | OK |
| C03 | `submissions/C03_honest_all_1.csv` | All-honest blend of old tuned configs re-scored honestly + new groups (nested weights, 4 of 8 CatBoost settings) | 0.65726 | yes | 0.9894 | 0.65376 | 0.65387 | OK |
| S01 | `submissions/S01_e020.csv` | Single family: LightGBM on 78 v3 features + 64 DAE components (disaster check) | 0.65393 | yes | 0.9465 | 0.65043 | not uploaded | OK |
| S02 | `submissions/S02_e026.csv` | Single family: MLP on DAE activations, best head so far (disaster check) | 0.64437 | yes | 0.8673 | 0.64087 | not uploaded | OK |

Test rank correlation between candidates:

| | C01 | C02 | C03 | S01 | S02 |
|---|---|---|---|---|---|
| C01 | 1.0000 | 0.9894 | 0.9906 | 0.9822 | 0.9129 |
| C02 | 0.9894 | 1.0000 | 0.9963 | 0.9667 | 0.9001 |
| C03 | 0.9906 | 0.9963 | 1.0000 | 0.9726 | 0.9059 |
| S01 | 0.9822 | 0.9667 | 0.9726 | 1.0000 | 0.8837 |
| S02 | 0.9129 | 0.9001 | 0.9059 | 0.8837 | 1.0000 |

Upload rule (PLAN.md section 2): single-family files (S..) are disaster checks only; a file landing 0.003 or more below its expected public score is broken. Record every upload with `python submit.py record <file> --cv <cv> --reason "..."` and its score with `python submit.py lb`.
