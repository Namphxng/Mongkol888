"""E3: denoising autoencoder on train + test (no labels), Porto Seguro style (PLAN.md section 4, E3).

Inputs: the 25 raw columns (money cleaned of unit-entry mistakes) as "fields": numbers and counts
quantile-transformed to a normal shape, phone flags as 0/1, the 11 code columns one-hot. Swap noise works per
field: with probability SWAP a field's value (all its one-hot dims together) is replaced by the same field of
a random other row. The network reconstructs the clean input (MSE). Its hidden activations become features:
  cache/dae_<name>_act.npy     all hidden layers concatenated, float16, train rows then test rows
  cache/dae_<name>_pca.npy     the first N_PCA principal components of those activations (for LightGBM)
Usage: python src/dae.py <name> [--hidden 1024 --layers 3 --swap 0.15 --epochs 300 --batch 256 --lr 3e-3 --seed 0]
Prints losses and timings only.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
CACHE = ROOT / "cache"
N_PCA = 64
NUM_COLS = ["Age (in months)", "Residence Period (in months)", "inc", "bor", "Desired Credit Limit", "rent",
            "Declared Number of Borrowings", "Number of Dependents", "Number of Dependent Children", "Payday"]
FLAG_COLS = ["Home Phone Number Available", "Mobile Phone Number Available", "Employer Phone Number Available",
             "Driver Licence Number Available"]


def inputs():
    """(X float32 [n_train + n_test, D], field index of every dim, n_train)."""
    from sklearn.preprocessing import QuantileTransformer
    from common import TARGET, load_data
    from features import CAT_COLS
    train, test, _ = load_data()
    al = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
    inc = al["Declared Annual Income"].astype(float)
    bor = al["Declared Borrowing Amount"].astype(float)
    rent = al["Rent Burden"].astype(float)
    al["inc"] = inc.where(inc < 1e8, inc / 10000)
    al["bor"] = bor.where(bor < 1e8, bor / 10000)
    rc = rent.where(~rent.between(1, 9999), rent * 10)
    al["rent"] = rc.where(rc < 1e6, np.nan).fillna(rc.median())
    num = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**9,
                              random_state=0).fit_transform(al[NUM_COLS].astype(float).values)
    blocks, fields = [num, al[FLAG_COLS].values.astype(float)], list(range(len(NUM_COLS) + len(FLAG_COLS)))
    f = len(fields)
    for c in CAT_COLS:
        oh = pd.get_dummies(al[c].astype(str)).values.astype(float)
        blocks.append(oh)
        fields += [f] * oh.shape[1]
        f += 1
    return np.hstack(blocks).astype(np.float32), np.array(fields), len(train)


def build_net(D, hidden, layers):
    import torch.nn as nn
    enc, w = [], D
    for _ in range(layers):
        enc += [nn.Linear(w, hidden), nn.ReLU()]
        w = hidden
    return nn.Sequential(*enc, nn.Linear(w, D))


def activations(net, X, dev, chunk=8192):
    import torch
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            h = torch.from_numpy(X[s:s + chunk]).to(dev)
            acts = []
            for m in net[:-1]:
                h = m(h)
                if m.__class__.__name__ == "ReLU":
                    acts.append(h)
            outs.append(torch.cat(acts, 1).half().cpu().numpy())
    return np.vstack(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--swap", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="", help="cuda / mps / cpu; default: the best one available")
    ap.add_argument("--seed", type=int, default=0, help="torch seed (dae1 used 0); other seeds give DAE copies")
    args = ap.parse_args()

    import torch
    from sklearn.decomposition import PCA
    from common import JobLock, torch_device
    dev = torch.device(args.device) if args.device else torch_device()
    lock = JobLock("gpu") if dev.type != "cpu" else None
    if lock:
        lock.__enter__()
    try:
        t0 = time.time()
        torch.manual_seed(args.seed)
        X, fields, n_train = inputs()
        N, D = X.shape
        F = int(fields.max()) + 1
        print(f"{args.name}: {N} rows ({n_train} train), {D} input dims in {F} fields, hidden {args.layers}x"
              f"{args.hidden}, swap {args.swap}, {args.epochs} epochs, device {dev}", flush=True)
        Xg = torch.from_numpy(X).to(dev)
        fod = torch.from_numpy(fields).to(dev)
        dims = torch.arange(D, device=dev)
        net = build_net(D, args.hidden, args.layers).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.995 ** (300 / max(args.epochs, 1)))
        lossf = torch.nn.MSELoss()
        g = torch.Generator(device=dev).manual_seed(args.seed)
        for ep in range(args.epochs):
            net.train()
            perm = torch.randperm(N, device=dev, generator=g)
            tot = 0.0
            for s in range(0, N, args.batch):
                b = perm[s:s + args.batch]
                xb = Xg[b]
                mask = torch.rand((len(b), F), device=dev, generator=g) < args.swap
                src = torch.randint(0, N, (len(b), F), device=dev, generator=g)
                noisy = torch.where(mask[:, fod], Xg[src[:, fod], dims], xb)
                opt.zero_grad()
                loss = lossf(net(noisy), xb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sched.step()
            if ep % 25 == 0 or ep == args.epochs - 1:
                print(f"  epoch {ep}: reconstruction MSE {tot / N:.5f}, {time.time() - t0:.0f}s", flush=True)
        act = activations(net, X, dev)
        CACHE.mkdir(exist_ok=True)
        np.save(CACHE / f"dae_{args.name}_act.npy", act)
        pca = PCA(N_PCA, random_state=0).fit(act[::4].astype(np.float32))
        # in chunks: a float32 copy of all activations is 2.5 GB, too much next to everything else on 8 GB
        pcs = np.vstack([pca.transform(act[s:s + 20000].astype(np.float32)) for s in range(0, len(act), 20000)]).astype(np.float32)
        np.save(CACHE / f"dae_{args.name}_pca.npy", pcs)
        torch.save(net.state_dict(), CACHE / f"dae_{args.name}_net.pt")
        print(f"saved activations {act.shape} (float16) and {N_PCA} PCs (explained variance "
              f"{pca.explained_variance_ratio_.sum():.3f}); {time.time() - t0:.0f}s")
    finally:
        if lock:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    main()
