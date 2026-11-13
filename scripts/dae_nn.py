"""E3 (b): supervised MLP on the DAE hidden activations, scored on the shared folds (default fold seeds 0, 1, 2 x 5;
--folds / --fold-seeds change them).

Honest early stopping: each fold's network trains on 90% of the fold's training rows and stops on the other 10%
by AUC (best epoch restored); the scored fold is never seen. Test predictions: fold-model average, plus a
full-data version (3 seeds, each stopping on a 10% slice of all training rows). Saves runs/eNNN like
evaluate.py and logs the paired comparison with the parent run. Prints aggregates only.
Usage: python scripts/dae_nn.py <dae_name> [--parent e042] [--hidden 512 --drop 0.4 --lr 3e-4 --epochs 40]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from common import CONFIG, JobLock, TARGET, folds, load_data, paired_delta, run_dir, torch_device, verdict  # noqa: E402
from evaluate import claim_exp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dae")
    ap.add_argument("--parent", default="e042")  # v4: e001 reproduced on this Mac
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--drop", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--folds", type=int, default=CONFIG["n_folds"])  # more folds = each network sees more rows
    ap.add_argument("--fold-seeds", type=int, nargs="+", default=list(CONFIG["fold_seeds"]))
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    with JobLock("gpu"):
        t0 = time.time()
        dev = torch_device()
        train, _, _ = load_data()
        y = train[TARGET].values.astype(int)
        act = np.load(Path(CONFIG["runs_dir"]).parent / "cache" / f"dae_{args.dae}_act.npy")
        n = len(y)
        A = torch.from_numpy(act).to(dev)                       # float16 on the GPU
        # column mean / SD in chunks: a float32 copy of all activations (2.5 GB) does not fit next to the rest on 8 GB
        s1 = sum(A[i:i + 20000].float().sum(0) for i in range(0, len(A), 20000))
        s2 = sum(A[i:i + 20000].float().pow(2).sum(0) for i in range(0, len(A), 20000))
        mu = s1 / len(A)
        sd = (s2 / len(A) - mu ** 2).clamp_min(0).mul(len(A) / (len(A) - 1)).sqrt().clamp_min(1e-3)
        Atr, Ate = A[:n], A[n:]
        Din = A.shape[1]
        print(f"DAE {args.dae}: {Din} activation inputs; MLP {args.hidden}-{args.hidden // 2}, dropout {args.drop}",
              flush=True)

        def net():
            h = args.hidden
            return nn.Sequential(nn.Dropout(0.1), nn.Linear(Din, h), nn.ReLU(), nn.Dropout(args.drop),
                                 nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(args.drop), nn.Linear(h // 2, 1)).to(dev)

        def predict(m, rows=None, test=False):
            m.eval()
            src = Ate if test else Atr[rows]
            out = []
            with torch.no_grad():
                for s in range(0, len(src), 16384):
                    out.append(torch.sigmoid(m(((src[s:s + 16384].float() - mu) / sd)).squeeze(1)))
            return torch.cat(out).cpu().numpy()

        def fit(rows, seed):
            fit_i, es_i = train_test_split(rows, test_size=0.1, stratify=y[rows], random_state=seed + 7)
            torch.manual_seed(seed)
            m = net()
            opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.wd)
            lossf = nn.BCEWithLogitsLoss()
            Xf = Atr[torch.from_numpy(fit_i).to(dev)]
            yf = torch.from_numpy(y[fit_i].astype(np.float32)).to(dev)
            best, state, wait, ep_best = -1, None, 0, 0
            for ep in range(args.epochs):
                m.train()
                perm = torch.randperm(len(fit_i), device=dev)
                for s in range(0, len(perm), args.batch):
                    b = perm[s:s + args.batch]
                    opt.zero_grad()
                    lossf(m(((Xf[b].float() - mu) / sd)).squeeze(1), yf[b]).backward()
                    opt.step()
                a = roc_auc_score(y[es_i], predict(m, es_i))
                if a > best:
                    best, wait, ep_best = a, 0, ep + 1
                    state = {k: v.clone() for k, v in m.state_dict().items()}
                else:
                    wait += 1
                    if wait >= args.patience:
                        break
            m.load_state_dict(state)
            return m, ep_best

        R, K = len(args.fold_seeds), args.folds
        oof_rep = np.zeros((R, n))
        test_folds = np.zeros((R, K, 137091), dtype=np.float32)
        eps, fold_aucs = [], []
        for r, fs in enumerate(args.fold_seeds):
            for k, (a, b) in enumerate(folds(y, fs, K)):
                m, ep = fit(a, 100 * fs + k)
                oof_rep[r, b] = predict(m, b)
                test_folds[r, k] = predict(m, test=True)
                eps.append(ep)
                fold_aucs.append(float(roc_auc_score(y[b], oof_rep[r, b])))
                print(f"  fold seed {fs} fold {k}: AUC {fold_aucs[-1]:.5f}, best epoch {ep}", flush=True)
        refit = np.zeros(137091)
        for j in range(3):
            m, _ = fit(np.arange(n), 50000 + j)
            refit += predict(m, test=True) / 3
        oof = oof_rep.mean(0)
        exp = claim_exp()
        out = run_dir(exp)
        np.save(out / "oof.npy", oof)
        np.save(out / "oof_repeats.npy", oof_rep)
        test = test_folds.mean(axis=(0, 1)).astype(np.float64)
        np.save(out / "test.npy", test)
        np.save(out / "test_folds.npy", test_folds)
        np.save(out / "test_refit.npy", refit)
        pdir = run_dir(args.parent)
        cmp = paired_delta(y, oof, np.load(pdir / "oof.npy"), oof_rep, np.load(pdir / "oof_repeats.npy"))
        cmp["rank_corr"] = float(spearmanr(oof, np.load(pdir / "oof.npy")).statistic)
        auc = float(roc_auc_score(y, oof))
        reps = [round(float(roc_auc_score(y, o)), 6) for o in oof_rep]
        desc = f"E3 supervised MLP on DAE {args.dae} activations"
        meta = dict(exp=exp, time=time.strftime("%Y-%m-%dT%H:%M:%S"), model="nn", cv_auc=round(auc, 6),
                    repeat_aucs=reps, fold_aucs=fold_aucs, description=desc, args=vars(args), comparison=cmp,
                    mean_epochs=float(np.mean(eps)), refit_rank_corr=float(spearmanr(refit, test).statistic))
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with open(CONFIG["log_file"], "a", encoding="utf-8") as fh:
            fh.write(f"{exp},{meta['time']},nn,{auc:.6f},{' '.join(f'{v:.5f}' for v in reps)},{Din},"
                     f"{np.mean(eps):.1f},{time.time() - t0:.0f},{args.parent},{cmp['delta']:.6f},"
                     f"{verdict(cmp['delta'])},\"{desc}\"\n")
        print(f"\n{exp}: CV AUC {auc:.5f} (repeats {' '.join(f'{v:.5f}' for v in reps)}), mean best epoch "
              f"{np.mean(eps):.1f}, {time.time() - t0:.0f}s")
        print(f"vs {args.parent}: {cmp['delta']:+.5f} (bootstrap SD {cmp['boot_sd']:.5f}), OOF rank corr "
              f"{cmp['rank_corr']:.4f}; full refit vs fold-average test rank corr {meta['refit_rank_corr']:.4f}")


if __name__ == "__main__":
    main()
