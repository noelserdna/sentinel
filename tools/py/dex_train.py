"""Dynamic DEX fee: can a tiny on-ledger model predict the volatility of the next
hour better than the classic rule (recent volatility)?

  python tools/py/dex_train.py data/dex.csv --out data/dex.json [--models "lin;16,16;64,64"]
  python tools/py/dex_train.py data/dex.csv --final 16,16 --out data/dex.tm01

Target: y = log2(1 + V / 64), V = sum of absolute log2 returns of the swaps in the next hour (Q16, from
`guard-data dexfeatures`). Two folds by pool: train on half of the pools, test on the other half, and swap. Every model
is quantized and scored with the ledger's integer arithmetic (output in Q12 of y). Baselines: a linear fit on a single
feature (the rule a hand-written dynamic fee would use) and on all features.

Metrics on unseen pools: R2 and Spearman rank correlation of the prediction with y, and "top decile capture": the
share of all next-hour volatility that falls in the 10 % of swaps with the highest prediction (where a dynamic fee
would charge most). A good dynamic fee is high exactly when the next hour moves.
"""
import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard_train import int_norm, int_eval, to_mult_shift, quantize, blob  # noqa: E402

FEATS = ["vol_fast", "vol_slow", "vol_1h", "vol_24h", "rate_1h", "gap", "size_vs_typical", "imbalance_1h", "side"]
# v2 features (tinymodel::dex::DexFlow2): time-decayed, volume-weighted, independent of the trade size
FEATS2 = ["vol_10m", "vol_6h", "vol_1h", "vol_24h", "flow_1h", "imbalance_1h", "side"]
if os.environ.get("DEX_V2"):
    FEATS = FEATS2


def load(path):
    cache = path + ".npz"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    comp, X, tgt, t = [], [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            comp.append(r["component"]); t.append(int(r["t"]))
            X.append([int(r[k]) for k in FEATS]); tgt.append(int(r["target"]))
    d = dict(comp=np.array(comp), t=np.array(t, dtype=np.int64), X=np.array(X, dtype=np.int64),
             V=np.array(tgt, dtype=np.int64))
    np.savez(cache, **d)
    return d


def train_reg(Xn, y, hidden, seed, epochs=15, lr=2e-3, l2=1e-5):
    """MLP regression (MSE) with Adam; same parameter layout as guard_train.train_mlp."""
    rng = np.random.default_rng(seed)
    dims = [Xn.shape[1]] + hidden + [1]
    P = [[rng.normal(0, np.sqrt(2 / dims[i]), (dims[i + 1], dims[i])), np.zeros(dims[i + 1])] for i in range(len(dims) - 1)]
    P[-1][1][:] = y.mean()
    m = [[np.zeros_like(w), np.zeros_like(b)] for w, b in P]
    v = [[np.zeros_like(w), np.zeros_like(b)] for w, b in P]
    t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), 512):
            bi = idx[s:s + 512]
            a, acts = Xn[bi], [Xn[bi]]
            for k, (W, b) in enumerate(P):
                z = a @ W.T + b
                a = np.maximum(z, 0) if k < len(P) - 1 else z
                acts.append(a)
            g = ((a[:, 0] - y[bi]) / len(bi))[:, None]
            t += 1
            for k in range(len(P) - 1, -1, -1):
                W, b = P[k]
                gW, gb = g.T @ acts[k] + l2 * W, g.sum(0)
                if k > 0:
                    g = (g @ W) * (acts[k] > 0)
                for j, gr in enumerate((gW, gb)):
                    m[k][j] = 0.9 * m[k][j] + 0.1 * gr
                    v[k][j] = 0.999 * v[k][j] + 0.001 * gr * gr
                    P[k][j] -= lr * (m[k][j] / (1 - 0.9 ** t)) / (np.sqrt(v[k][j] / (1 - 0.999 ** t)) + 1e-8)
    return P


def ranks(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x)); return r


def metrics(pred, y, V):
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sp = np.corrcoef(ranks(pred), ranks(y))[0, 1]
    top = pred >= np.percentile(pred, 90)
    cap = V[top].sum() / max(1, V.sum())
    return dict(r2=float(r2), spearman=float(sp), top10_capture=float(cap))


def fit_norm(X):
    mean, std = X.mean(0), X.std(0) + 1
    norm = []
    for i in range(X.shape[1]):
        mul, sh = to_mult_shift(32 / std[i], max_mult=1 << 14)
        norm.append((int(round(mean[i])), mul, sh))
    return norm


def fit_quantized(X, y, tr, hidden, seed, epochs):
    norm = fit_norm(X[tr])
    Xi = int_norm(X, norm)
    P = train_reg(Xi[tr] / 32.0, y[tr], hidden, seed, epochs=epochs)
    layers = quantize(P, Xi[tr], 32.0)
    for W, b, mult, shift, _ in layers:
        assert 127 * 127 * W.shape[1] + np.abs(b).max() < 2**31 and mult < 2**31
    return norm, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="lin;16,16;64,64;128,128")
    ap.add_argument("--max-train", type=int, default=300000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final")
    a = ap.parse_args()
    t0 = time.time()
    d = load(a.csv)
    X, V = d["X"], d["V"]
    y = np.log2(1 + V / 64.0)
    rng = np.random.default_rng(a.seed)
    pools = sorted(set(d["comp"].tolist()))
    print(f"swaps {len(y)}, pools {len(pools)}, mean y {y.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)

    if a.final:
        tr = rng.choice(len(y), min(a.max_train, len(y)), replace=False)
        hidden = [int(h) for h in a.final.split(",")]
        norm, layers = fit_quantized(X, y, tr, hidden, a.seed, a.epochs)
        s = int_eval(X, norm, layers)
        b = blob(norm, layers)
        open(a.out, "wb").write(b)
        pick = rng.choice(len(y), 5000, replace=False)
        with open(a.out + ".check.csv", "w") as f:
            f.write("component,quote,state_version,t,tx,size,buy,lp," + ",".join(FEATS) + ",py_score\n")
            for i in pick:
                f.write(f"{d['comp'][i]},-,0,{d['t'][i]},-,0,0,0," + ",".join(str(v) for v in X[i]) + f",{int(s[i])}\n")
        meta = dict(arch=hidden, bytes=len(b), macs=int(sum(W.size for W, *_ in layers)), norm=norm,
                    score_p10=int(np.percentile(s, 10)), score_p50=int(np.percentile(s, 50)), score_p90=int(np.percentile(s, 90)),
                    in_sample=metrics(s / 4096.0, y, V))
        json.dump(meta, open(a.out + ".json", "w"), indent=1)
        print(json.dumps({k: v for k, v in meta.items() if k != "norm"}, indent=1))
        return

    perm = list(pools); rng.shuffle(perm)
    folds = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
    models = [m.strip() for m in a.models.split(";") if m.strip()]
    singles = {"rule_vol_1h": 2, "rule_vol_slow": 1, "rule_vol_fast": 0, "rule_vol_24h": 3}  # same columns in v2
    preds = {k: np.zeros(len(y)) for k in list(singles) + models}
    for k, test_pools in enumerate(folds):
        te = np.isin(d["comp"], list(test_pools))
        tr_all = np.where(~te)[0]
        tr = rng.choice(tr_all, min(a.max_train, len(tr_all)), replace=False)
        print(f"\n[fold {k}] train swaps {len(tr)} from {len(pools) - len(test_pools)} pools, test {te.sum()} from {len(test_pools)} pools", flush=True)
        for name, col in singles.items():
            A = np.c_[X[tr, col], np.ones(len(tr))].astype(np.float64)
            coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            preds[name][te] = X[te, col] * coef[0] + coef[1]
        for m in models:
            t1 = time.time()
            hidden = [] if m == "lin" else [int(h) for h in m.split(",")]
            norm, layers = fit_quantized(X, y, tr, hidden, a.seed, a.epochs)
            preds[m][te] = int_eval(X[te], norm, layers) / 4096.0
            mt = metrics(preds[m][te], y[te], V[te])
            print(f"  {m:>8}: R2 {mt['r2']:.3f}  spearman {mt['spearman']:.3f}  top10 {mt['top10_capture']:.1%}  ({time.time() - t1:.0f}s)", flush=True)
    print("\n== unseen pools, both folds (integer models as on ledger)")
    res = {}
    for k, p in preds.items():
        mt = metrics(p, y, V)
        per_pool = [metrics(p[d["comp"] == c], y[d["comp"] == c], V[d["comp"] == c])["spearman"] for c in pools]
        mt["median_pool_spearman"] = float(np.median(per_pool))
        res[k] = mt
        print(f"{k:>14}: R2 {mt['r2']:.3f}  spearman {mt['spearman']:.3f}  per-pool median spearman {mt['median_pool_spearman']:.3f}"
              f"  top10 capture {mt['top10_capture']:.1%}")
    json.dump(dict(pools=pools, folds=[sorted(f) for f in folds], results=res), open(a.out, "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
