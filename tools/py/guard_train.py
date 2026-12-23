"""Train and quantize the withdrawal firewall model, and compare it with rules.

  python tools/py/guard_train.py data/features.csv --out data/model.tm01 [--hidden 16] [--seed 1]

Split by component: train on some pools, test on the others (never seen). Real withdrawals are the
normal class (label 0); label 1 = injected synthetic attacks or listed exploits. Reports, at fixed
false-alarm budgets on real withdrawals of the test pools: share of attack episodes caught and share of
the balance drained before the first alarm, for the model and for the best single-feature rules.

Writes the TM01 blob plus, next to it, <out>.json with normalization, scales and the Python integer
scores of the test rows, so `guard-data score` can be checked bit for bit.
"""
import argparse, csv, json, struct, sys
import numpy as np

FEATS = ["frac_tvl", "vs_typical", "out_1h_frac", "out_24h_frac", "rate_1h", "gap", "net_1h", "history"]


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    X = np.array([[int(r[k]) for k in FEATS] for r in rows], dtype=np.int64)
    y = np.array([int(r["label"]) for r in rows])
    return rows, X, y


# ---------- integer model (must match tinymodel::Model::eval exactly) ----------

def int_norm(X, norm):
    out = np.empty(X.shape, dtype=np.int64)
    for i, (off, mul, sh) in enumerate(norm):
        d = np.clip(X[:, i] - off, -(1 << 40), 1 << 40)
        out[:, i] = np.clip((d * mul) >> sh, -127, 127)  # |d*mul| < 2^71? no: mul < 2^14, so < 2^54
    return out


def int_eval(X, norm, layers):
    a = int_norm(X, norm)
    for k, (W, b, mult, shift, relu) in enumerate(layers):
        acc = a @ W.T.astype(np.int64) + b  # i32 range checked at export
        if relu:
            acc = np.maximum(acc, 0)
        y = (acc * mult) >> shift
        a = y if k == len(layers) - 1 else np.clip(y, -127, 127)
    return a[:, 0]


def to_mult_shift(scale, max_mult=(1 << 20)):
    """scale ~= mult / 2^shift with mult < max_mult."""
    assert scale > 0
    shift = 0
    while scale * (1 << (shift + 1)) < max_mult and shift < 50:
        shift += 1
    return int(round(scale * (1 << shift))), shift


def blob(norm, layers):
    b = b"TM01" + bytes([len(norm), len(layers)])
    for off, mul, sh in norm:
        b += struct.pack("<qiB", off, mul, sh)
    for W, bias, mult, shift, relu in layers:
        out, inp = W.shape
        b += bytes([out, 1 if relu else 0, shift]) + struct.pack("<i", mult)
        b += b"".join(struct.pack("<i", int(x)) for x in bias)
        b += bytes((int(x) & 0xFF) for x in W.reshape(-1))
    return b


# ---------- float training ----------

def train_mlp(Xn, y, hidden, seed, epochs=30, lr=3e-3, l2=1e-4):
    rng = np.random.default_rng(seed)
    dims = [Xn.shape[1]] + hidden + [1]
    P = []
    for i in range(len(dims) - 1):
        P.append([rng.normal(0, np.sqrt(2 / dims[i]), (dims[i + 1], dims[i])), np.zeros(dims[i + 1])])
    m = [[np.zeros_like(w), np.zeros_like(b)] for w, b in P]
    v = [[np.zeros_like(w), np.zeros_like(b)] for w, b in P]
    pos_w = (y == 0).sum() / max(1, (y == 1).sum())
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
            p = 1 / (1 + np.exp(-np.clip(a[:, 0], -30, 30)))
            yy = y[bi]
            wgt = np.where(yy == 1, pos_w, 1.0)
            g = ((p - yy) * wgt / wgt.sum())[:, None]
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


def float_eval(Xn, P):
    a = Xn
    for k, (W, b) in enumerate(P):
        a = a @ W.T + b
        if k < len(P) - 1:
            a = np.maximum(a, 0)
    return a[:, 0]


def quantize(P, Xn_int, in_scale):
    """Post-training quantization. Inputs are int8 with x_int = x * in_scale."""
    layers, s_in, a = [], in_scale, Xn_int.astype(np.float64) / in_scale
    for k, (W, b) in enumerate(P):
        last = k == len(P) - 1
        s_w = 127 / max(1e-12, np.abs(W).max())
        Wq = np.clip(np.round(W * s_w), -127, 127).astype(np.int64)
        z = a @ W.T + b
        if not last:
            z = np.maximum(z, 0)
            s_out = 127 / max(1e-9, np.percentile(z, 99.9))
        else:
            s_out = 4096.0  # logit in Q12
        bq = np.round(b * s_in * s_w).astype(np.int64)
        mult, shift = to_mult_shift(s_out / (s_in * s_w))
        layers.append((Wq, bq, mult, shift, not last))
        a = np.clip(np.round(z * s_out), -127, 127) / s_out if not last else z
        s_in = s_out
    return layers


# ---------- evaluation ----------

def episodes(rows, idx):
    """Attack episodes among rows idx: key -> list of row indices in time order."""
    ep = {}
    for i in idx:
        r = rows[i]
        if r["label"] == "1":
            # a synthetic episode is one injected sequence; a real one is all attack rows of a component
            key = (r["component"], r["tx"]) if r["tx"].startswith("syn") else (r["component"], "real")
            ep.setdefault(key, []).append(i)
    return ep


def report(name, score, rows, test_idx, normal_idx, budgets, inc={}):
    out = {}
    ep = episodes(rows, test_idx)
    ns = np.sort(score[normal_idx])[::-1]
    for fa in budgets:
        k = max(1, int(round(fa * len(ns))))
        thr = ns[k - 1]  # alarm if score > thr  -> at most k-1 false alarms
        caught, drained, by_kind = 0, [], {}
        for key, ix in ep.items():
            bal0 = int(rows[ix[0]]["balance_before"])
            lost = 0
            hit = False
            for i in ix:
                if score[i] > thr:
                    hit = True
                    break
                lost += int(rows[i]["amount"])
            caught += hit
            drained.append(lost / bal0 if bal0 else 0)
            kd = rows[ix[0]]["kind"] if rows[ix[0]]["tx"].startswith("syn") else "real:" + inc.get(rows[ix[0]]["component"], "?")
            c = by_kind.setdefault(kd, [0, 0])
            c[0] += hit
            c[1] += 1
        out[fa] = dict(
            false_alarms=int((score[normal_idx] > thr).sum()), normal=len(normal_idx),
            caught=caught, episodes=len(ep), median_drained=float(np.median(drained)) if drained else 0,
            mean_drained=float(np.mean(drained)) if drained else 0,
            by_kind={k: f"{a}/{b}" for k, (a, b) in by_kind.items()},
        )
    print(f"\n== {name}")
    for fa, o in out.items():
        print(f"  false alarms {fa:.4%}: {o['false_alarms']}/{o['normal']}  caught {o['caught']}/{o['episodes']}"
              f"  drained before alarm: median {o['median_drained']:.1%} mean {o['mean_drained']:.1%}  {o['by_kind']}")
    return out


def per_vault_max_rank(scores, rows, test_idx):
    """Combine several scores: in each vault, map each score to its percentile among that vault's first-half
    normal scores (the calibration data) and take the maximum. An alarm then means "extreme for any of them"."""
    by = {}
    for i in test_idx:
        by.setdefault(rows[i]["component"], []).append(i)
    out = np.full(len(rows), -1.0)
    for comp, ix in by.items():
        normal = sorted((i for i in ix if rows[i]["label"] == "0"), key=lambda i: int(rows[i]["t"]))
        cal = normal[: len(normal) // 2]
        if not cal:
            continue
        ix = np.array(ix)
        r = np.zeros(len(ix))
        for sc in scores:
            ref = np.sort(sc[cal])
            r = np.maximum(r, np.searchsorted(ref, sc[ix], side="right") / len(ref) + 1e-9 * sc[ix] / (1 + np.abs(sc[ix])))
        out[ix] = r
    return out


def report_per_vault(name, score, rows, test_idx, budgets, inc={}):
    """Each vault calibrates its own threshold on the first half of its normal history (time order);
    false alarms are counted on the second half; attacks anywhere in the vault are scored with it."""
    by = {}
    for i in test_idx:
        by.setdefault(rows[i]["component"], []).append(i)
    out = {}
    for fa in budgets:
        fa_n = fa_tot = caught = n_ep = 0
        drained, kinds = [], {}
        for comp, ix in by.items():
            normal = sorted((i for i in ix if rows[i]["label"] == "0"), key=lambda i: int(rows[i]["t"]))
            if len(normal) < 200:
                continue
            half = len(normal) // 2
            cal = np.sort(score[normal[:half]])[::-1]
            k = max(1, int(fa * len(cal)))
            thr = cal[k - 1]
            ev = score[normal[half:]]
            fa_n += int((ev > thr).sum())
            fa_tot += len(ev)
            for key, eix in episodes(rows, ix).items():
                bal0 = int(rows[eix[0]]["balance_before"])
                lost, hit = 0, False
                for i in eix:
                    if score[i] > thr:
                        hit = True
                        break
                    lost += int(rows[i]["amount"])
                n_ep += 1
                caught += hit
                drained.append(min(1.0, lost / bal0) if bal0 else 0)
                kd = rows[eix[0]]["kind"] if rows[eix[0]]["tx"].startswith("syn") else "real:" + inc.get(comp, "?")
                c = kinds.setdefault(kd, [0, 0])
                c[0] += hit
                c[1] += 1
        out[fa] = dict(false_alarms=fa_n, normal=fa_tot, caught=caught, episodes=n_ep,
                       median_drained=float(np.median(drained)) if drained else 0,
                       mean_drained=float(np.mean(drained)) if drained else 0,
                       by_kind={k: f"{a}/{b}" for k, (a, b) in sorted(kinds.items())})
    print(f"\n== [per-vault threshold] {name}")
    for fa, o in out.items():
        rate = o["false_alarms"] / max(1, o["normal"])
        print(f"  budget {fa:.2%}: false alarms {o['false_alarms']}/{o['normal']} ({rate:.3%})  caught {o['caught']}/{o['episodes']}"
              f"  drained before alarm: median {o['median_drained']:.1%} mean {o['mean_drained']:.1%}  {o['by_kind']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", default="16,16")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--test-frac", type=float, default=0.35)
    ap.add_argument("--victims", help="components always in the test set (lines: component incident ...)")
    a = ap.parse_args()
    rows, X, y = load(a.csv)
    inc = {}
    if a.victims:
        for l in open(a.victims):
            if l.strip():
                c, i = l.split()[:2]
                inc[c] = i
    comps = sorted({r["component"] for r in rows} - set(inc))
    rng = np.random.default_rng(a.seed)
    rng.shuffle(comps)
    n_test = max(1, int(round(a.test_frac * len(comps))))
    test_c = set(comps[:n_test]) | ({r["component"] for r in rows} & set(inc))
    # attacks injected into training pools only; real exploits only ever in test
    
    is_test = np.array([r["component"] in test_c for r in rows])
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    print(f"rows {len(rows)} (attack rows {y.sum()}), components: train {len(comps) - n_test}, "
          f"test {len(test_c)} ({len(test_c & set(inc))} victims of real incidents)")

    # input normalization from training normals: x_int = clamp((f - mean) * 32 / std)
    norm_src = X[tr][y[tr] == 0]
    mean, std = norm_src.mean(0), norm_src.std(0) + 1
    norm = []
    for i in range(X.shape[1]):
        mul, sh = to_mult_shift(32 / std[i], max_mult=1 << 14)
        norm.append((int(round(mean[i])), mul, sh))
    Xi = int_norm(X, norm)
    Xn = Xi / 32.0

    hidden = [int(h) for h in a.hidden.split(",") if h]
    P = train_mlp(Xn[tr], y[tr], hidden, a.seed)
    layers = quantize(P, Xi[tr], 32.0)
    s_int = int_eval(X, norm, layers)
    s_flt = float_eval(Xn, P)
    for W, b, mult, shift, _ in layers:
        bound = 127 * 127 * W.shape[1] + np.abs(b).max()
        assert bound < 2**31 and mult < 2**31, "i32 overflow risk"

    normal_te = te[y[te] == 0]
    budgets = [1e-3, 1e-4]
    res = {}
    res["model_int"] = report("TinyModel (integer, as on ledger)", s_int.astype(np.float64), rows, te, normal_te, budgets, inc)
    res["model_float"] = report("same model, float", s_flt, rows, te, normal_te, budgets, inc)
    for i, f in enumerate(FEATS):
        if f in ("frac_tvl", "out_1h_frac", "out_24h_frac", "vs_typical"):
            res["rule_" + f] = report(f"rule: {f} > threshold", X[:, i].astype(np.float64), rows, te, normal_te, budgets, inc)
    # logistic regression baseline (one layer)
    P1 = train_mlp(Xn[tr], y[tr], [], a.seed)
    res["logreg"] = report("logistic regression (float)", float_eval(Xn, P1), rows, te, normal_te, budgets, inc)

    pv_budgets = [1e-2, 1e-3]
    res["pv_model_int"] = report_per_vault("TinyModel (integer)", s_int.astype(np.float64), rows, te, pv_budgets, inc)
    for i, f in enumerate(FEATS):
        if f in ("frac_tvl", "out_1h_frac", "vs_typical"):
            res["pv_rule_" + f] = report_per_vault(f"rule: {f}", X[:, i].astype(np.float64), rows, te, pv_budgets, inc)
    res["pv_logreg"] = report_per_vault("logistic regression", float_eval(Xn, P1), rows, te, pv_budgets, inc)
    hyb = per_vault_max_rank([s_int.astype(np.float64), X[:, 0].astype(np.float64)], rows, te)
    res["pv_hybrid"] = report_per_vault("TinyModel OR rule frac_tvl", hyb, rows, te, pv_budgets, inc)

    b = blob(norm, layers)
    open(a.out, "wb").write(b)
    macs = sum(W.size for W, *_ in layers)
    json.dump(dict(norm=norm, hidden=hidden, bytes=len(b), macs=macs, test_pools=sorted(test_c),
                   results={k: {str(fa): o for fa, o in v.items()} for k, v in res.items()},
                   int_scores={rows[i]["tx"] + "|" + rows[i]["state_version"] + "|" + rows[i]["amount"]: int(s_int[i])
                               for i in te[:2000]}),
              open(a.out + ".json", "w"), indent=1)
    print(f"\nmodel: {len(b)} bytes, {macs} MACs -> {a.out}")


if __name__ == "__main__":
    main()
