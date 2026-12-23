"""Leave-one-incident-out sweep for the withdrawal firewall: how far can a tiny on-ledger model go?

  python tools/py/guard_sweep.py data/full.csv --victims data/victims.txt --out data/sweep.json

For each real incident I: train on the normal training pools plus the victims of every OTHER incident (their real
exploit rows are positives, together with the injected synthetic attacks), then test on the victims of I plus the
held-out normal pools. Every model is quantized and scored with the same integer arithmetic as the ledger. Each
vault calibrates its own threshold on the first half of its normal history (per-vault budget). Rules need no
training and are scored on the same folds, so the comparison is like for like.

Reports, per model: real incidents caught (summed over folds), synthetic episodes caught, false alarms on the
held-out normal pools, multiply-accumulates (MACs) and blob size.
"""
import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard_train import FEATS, int_norm, int_eval, to_mult_shift, train_mlp, float_eval, quantize, blob  # noqa: E402

BUDGET = 1e-2


def load_cached(path):
    cache = path + ".npz"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    comp, t, tx, kind, amt, bal, lab, X = [], [], [], [], [], [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            comp.append(r["component"]); t.append(int(r["t"])); tx.append(r["tx"]); kind.append(r["kind"])
            amt.append(float(r["amount"])); bal.append(float(r["balance_before"])); lab.append(int(r["label"]))
            X.append([int(r[k]) for k in FEATS])
    d = dict(comp=np.array(comp), t=np.array(t, dtype=np.int64), tx=np.array(tx), kind=np.array(kind),
             amt=np.array(amt), bal=np.array(bal), y=np.array(lab, dtype=np.int8), X=np.array(X, dtype=np.int64))
    np.savez(cache, **d)
    return d


def prepare_vaults(d, comps):
    """Per vault: calibration indices (first half of normal history), evaluation normals (second half),
    and attack episodes (synthetic: one injected sequence; real: all exploit rows of the component)."""
    vaults = {}
    order = np.argsort(d["t"], kind="stable")
    for c in comps:
        ix = order[d["comp"][order] == c]
        normal = ix[d["y"][ix] == 0]
        if len(normal) < 200:
            continue
        half = len(normal) // 2
        eps = {}
        for i in ix[d["y"][ix] == 1]:
            key = d["tx"][i] if d["tx"][i].startswith("syn") else "real"
            eps.setdefault(key, []).append(i)
        vaults[c] = (normal[:half], normal[half:], eps)
    return vaults


def evaluate(score, d, vaults, inc):
    fa = tot = 0
    kinds = {}
    drained = []
    victims = {}
    for c, (cal, ev, eps) in vaults.items():
        cs = np.sort(score[cal])[::-1]
        thr = cs[max(1, int(BUDGET * len(cs))) - 1]
        fa += int((score[ev] > thr).sum()); tot += len(ev)
        for key, eix in eps.items():
            hit, lost = False, 0.0
            for i in eix:
                if score[i] > thr:
                    hit = True
                    break
                lost += d["amt"][i]
            b0 = d["bal"][eix[0]]
            drained.append(min(1.0, lost / b0) if b0 > 0 else 0.0)
            k = "real:" + inc[c] if key == "real" else str(d["kind"][eix[0]])
            kk = kinds.setdefault(k, [0, 0]); kk[0] += hit; kk[1] += 1
            if key == "real":
                victims[c] = bool(hit)
    return dict(fa=fa, normal=tot, kinds=kinds, drained=drained, victims=victims)


def rank_in_vault(scores, vaults, n):
    """Combine scores: per vault, each score -> its percentile among the vault's calibration normals; take the max.
    An alarm then means 'extreme for any of them', and each vault's 1 % budget is shared."""
    out = np.full(n, -1.0)
    for c, (cal, ev, eps) in vaults.items():
        ix = np.concatenate([cal, ev] + [np.array(e) for e in eps.values()])
        r = np.zeros(len(ix))
        for sc in scores:
            ref = np.sort(sc[cal])
            r = np.maximum(r, np.searchsorted(ref, sc[ix], side="right") / len(ref) + 1e-9 * np.tanh(sc[ix] * 1e-6))
        out[ix] = r
    return out


def merge(acc, r):
    acc["fa"] += r["fa"]; acc["normal"] += r["normal"]; acc["drained"] += r["drained"]
    acc.setdefault("victims", {}).update(r.get("victims", {}))
    for k, (a, b) in r["kinds"].items():
        kk = acc["kinds"].setdefault(k, [0, 0]); kk[0] += a; kk[1] += b


def summary(acc):
    real = [v for k, v in acc["kinds"].items() if k.startswith("real:")]
    syn = [v for k, v in acc["kinds"].items() if not k.startswith("real:")]
    return dict(real_caught=sum(a for a, _ in real), real_total=sum(b for _, b in real),
                syn_caught=sum(a for a, _ in syn), syn_total=sum(b for _, b in syn),
                fa_rate=acc["fa"] / max(1, acc["normal"]),
                median_drained=float(np.median(acc["drained"])) if acc["drained"] else 0.0,
                kinds={k: f"{a}/{b}" for k, (a, b) in sorted(acc["kinds"].items())},
                victims=dict(sorted(acc.get("victims", {}).items())))


def final_model(d, inc, arch, a, out):
    """Train the chosen architecture on everything (all normal pools, all incidents), quantize, write the TM01 blob,
    suggested ledger thresholds (99th percentile of the normal scores and of frac_tvl: ~1 % budget, global; a real
    vault should calibrate on its own history), and a sample of rows with their Python integer scores, for the
    native cross-check with `guard-data score`."""
    rng = np.random.default_rng(a.seed)
    X, y = d["X"], d["y"]
    is_real = (y == 1) & ~np.char.startswith(d["tx"].astype(str), "syn")
    nrm = np.where(y == 0)[0]
    if len(nrm) > a.max_train:
        nrm = rng.choice(nrm, a.max_train, replace=False)
    tr = np.concatenate([nrm, np.where(y == 1)[0]])
    src = X[nrm]
    mean, std = src.mean(0), src.std(0) + 1
    norm = []
    for i in range(X.shape[1]):
        mul, sh = to_mult_shift(32 / std[i], max_mult=1 << 14)
        norm.append((int(round(mean[i])), mul, sh))
    Xi = int_norm(X, norm)
    reps = np.concatenate([tr] + [tr[is_real[tr]]] * int(max(0, a.real_weight - 1)))
    hidden = [int(h) for h in arch.split(",")]
    P = train_mlp(Xi[reps] / 32.0, y[reps].astype(np.float64), hidden, a.seed, epochs=a.epochs)
    layers = quantize(P, Xi[tr], 32.0)
    for W, b, mult, shift, _ in layers:
        assert 127 * 127 * W.shape[1] + np.abs(b).max() < 2**31 and mult < 2**31
    s = int_eval(X, norm, layers)
    normal_all = np.where(y == 0)[0]
    thr = int(np.percentile(s[normal_all], 99))
    frac_limit = int(np.percentile(X[normal_all, 0], 99))
    b = blob(norm, layers)
    open(out, "wb").write(b)
    pick = rng.choice(len(y), 5000, replace=False)
    with open(out + ".check.csv", "w") as f:
        f.write("component,resource,state_version,t,tx,kind,amount,balance_before," + ",".join(FEATS) + ",py_score\n")
        for i in pick:
            f.write(f"{d['comp'][i]},-,0,{d['t'][i]},{d['tx'][i]},{d['kind'][i]},0,0," + ",".join(str(v) for v in X[i]) + f",{int(s[i])}\n")
    meta = dict(arch=hidden, bytes=len(b), macs=int(sum(W.size for W, *_ in layers)), norm=norm,
                threshold=thr, frac_limit=frac_limit, train_rows=int(len(tr)), real_attack_rows=int(is_real.sum()),
                held_normal_rate=float(((s[normal_all] > thr) | (X[normal_all, 0] > frac_limit)).mean()),
                caught_attack_rows=float(((s[y == 1] > thr) | (X[y == 1, 0] > frac_limit)).mean()))
    json.dump(meta, open(out + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "norm"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--victims", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="logreg;16,16;32,32;64,64;128,128;64,64,64")
    ap.add_argument("--max-train", type=int, default=300000, help="subsample training normals")
    ap.add_argument("--real-weight", type=float, default=20.0, help="extra weight of real exploit rows")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final", help="train this architecture (e.g. 16,16) on all data and write it to --out (TM01)")
    a = ap.parse_args()

    t0 = time.time()
    d = load_cached(a.csv)
    inc = {}
    for l in open(a.victims):
        if l.strip():
            c, i = l.split()[:2]
            inc[c] = i
    if a.final:
        return final_model(d, inc, a.final, a, a.out)
    allc = sorted(set(d["comp"].tolist()))
    normals = [c for c in allc if c not in inc]
    rng = np.random.default_rng(a.seed)
    rng.shuffle(normals)
    n_half = len(normals) // 2
    train_norm, test_norm = set(normals[:n_half]), set(normals[n_half:])
    incidents = sorted({inc[c] for c in allc if c in inc})
    print(f"rows {len(d['y'])}, normal pools: train {len(train_norm)} test {len(test_norm)}, incidents {incidents}"
          f" ({time.time() - t0:.0f}s)", flush=True)

    X, y = d["X"], d["y"]
    is_real = (y == 1) & ~np.char.startswith(d["tx"].astype(str), "syn")
    models = [m.strip() for m in a.models.split(";") if m.strip()]
    rules = {"rule_frac_tvl": 0, "rule_vs_typical": 1, "rule_out_1h_frac": 2}
    hyb = [f"{m} OR frac_tvl" for m in models]
    acc = {k: dict(fa=0, normal=0, kinds={}, drained=[]) for k in models + list(rules) + hyb + ["frac_tvl OR vs_typical"]}
    meta = {}

    for I in incidents:
        test_c = test_norm | {c for c in allc if inc.get(c) == I}
        train_c = train_norm | {c for c in allc if c in inc and inc[c] != I}
        vaults = prepare_vaults(d, sorted(test_c))
        trm = np.isin(d["comp"], list(train_c))
        tr = np.where(trm)[0]
        # subsample training normals (keep every attack row)
        nrm = tr[y[tr] == 0]
        if len(nrm) > a.max_train:
            nrm = rng.choice(nrm, a.max_train, replace=False)
        tr = np.concatenate([nrm, tr[y[tr] == 1]])
        src = X[nrm]
        mean, std = src.mean(0), src.std(0) + 1
        norm = []
        for i in range(X.shape[1]):
            mul, sh = to_mult_shift(32 / std[i], max_mult=1 << 14)
            norm.append((int(round(mean[i])), mul, sh))
        Xi = int_norm(X, norm)
        Xn = Xi / 32.0
        # real exploit rows weigh more: there are few, and they are what we care about
        reps = np.concatenate([tr] + [tr[is_real[tr]]] * int(max(0, a.real_weight - 1)))
        print(f"\n[{I}] train rows {len(tr)} (real attack rows {int(is_real[tr].sum())}), test vaults {len(vaults)}", flush=True)
        for name, col in rules.items():
            merge(acc[name], evaluate(X[:, col].astype(np.float64), d, vaults, inc))
        ftvl = X[:, 0].astype(np.float64)
        merge(acc["frac_tvl OR vs_typical"], evaluate(rank_in_vault([ftvl, X[:, 1].astype(np.float64)], vaults, len(y)), d, vaults, inc))
        for m in models:
            hidden = [] if m == "logreg" else [int(h) for h in m.split(",")]
            t1 = time.time()
            P = train_mlp(Xn[reps], y[reps].astype(np.float64), hidden, a.seed, epochs=a.epochs)
            layers = quantize(P, Xi[tr], 32.0)
            for W, b, mult, shift, _ in layers:
                assert 127 * 127 * W.shape[1] + np.abs(b).max() < 2**31 and mult < 2**31
            s = int_eval(X, norm, layers).astype(np.float64)
            r = evaluate(s, d, vaults, inc)
            merge(acc[m], r)
            merge(acc[f"{m} OR frac_tvl"], evaluate(rank_in_vault([s, ftvl], vaults, len(y)), d, vaults, inc))
            got = {k: f"{p}/{q}" for k, (p, q) in r["kinds"].items() if k.startswith("real:")}
            print(f"  {m:>10}: real {got}  fa {r['fa'] / max(1, r['normal']):.3%}  ({time.time() - t1:.0f}s)", flush=True)
            b = blob(norm, layers)
            meta[m] = dict(bytes=len(b), macs=int(sum(W.size for W, *_ in layers)))

    print("\n== summary (per-vault budget 1%, leave-one-incident-out)")
    out = {}
    for k in list(rules) + ["frac_tvl OR vs_typical"] + models + hyb:
        s = summary(acc[k]); s.update(meta.get(k, dict(bytes=0, macs=0))); out[k] = s
        print(f"{k:>16}: real {s['real_caught']}/{s['real_total']}  synthetic {s['syn_caught']}/{s['syn_total']}"
              f"  false alarms {s['fa_rate']:.3%}  median drained {s['median_drained']:.1%}  MACs {s['macs']}  {s['kinds']}")
    json.dump(dict(budget=BUDGET, train_normal=sorted(train_norm), test_normal=sorted(test_norm), results=out),
              open(a.out, "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
