"""Confidence intervals for the vault-drain simulation, bootstrap by component.

    python3 tools/py/attack_ci.py <attack.jsonl[.gz]> [--reps 2000] [--seed 1] [--json out.json]

Reads the per-state rows of `guard-data attack` (one row per starting state, with its component). For each guard:
median t50, median t90 and the share of states not drained to 90 % in 30 days, with 95 % percentile intervals from a
cluster bootstrap that resamples components (with all their states), not states: states of one component share its
history and limits, so they are not independent. Medians use the same lower-median rule as `attack_report.py`.

If the rows carry `m10` (stronger attackers, `ATTACK_M10=1`), it also compares each strategy with the current attacker
on the same states: median t90 of each, the paired ratio t90(current) / t90(strategy) (median, and share of states
sped up >= 2x), with the same bootstrap (the same resample for both, so the difference is paired).
"""
import gzip
import json
import sys

import numpy as np

BIG = 10**12  # "not drained in 30 d"
GUARDS = ["none", "rule", "model", "model_or_rule", "budget_24h", "all", "all_vault_thr", "all_vault_thr_1h",
          "net_drain", "net_all", "drawdown", "dd_all"]


def lower_median(x):
    """Same rule as attack_report.q(xs, 0.5): element int((n - 1) * 0.5) of the sorted list."""
    s = np.sort(x)
    return s[(len(s) - 1) // 2]


def fmt_t(s):
    if s is None or s >= BIG:
        return "> 30 d"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"


def fmt_r(r):
    if r != r:
        return "-"
    if r >= 1e6:
        return "inf"
    return f"{r:.2f}x" if r < 100 else f"{r:.0f}x"


def nz(x):
    return BIG if x is None else x


def load(path):
    rows = [json.loads(l) for l in (gzip.open(path, "rt") if path.endswith(".gz") else open(path))]
    return [r for r in rows if not r.get("calib")]


def boot_index(comp_of_row, reps, seed):
    """Row-index arrays of `reps` cluster resamples."""
    comps = sorted(set(comp_of_row))
    by = {c: [] for c in comps}
    for i, c in enumerate(comp_of_row):
        by[c].append(i)
    groups = [np.array(by[c]) for c in comps]
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[k] for k in pick])


def ci(vals):
    v = np.sort(np.asarray(vals, dtype=float))
    if len(v) == 0:
        return np.nan, np.nan
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def stats(t50, t90):
    return lower_median(t50), lower_median(t90), float(np.mean(t90 >= BIG)), float(np.mean(t50 < 60))


def main(path, reps=2000, seed=1, out_json=None):
    rows = load(path)
    comp = [r["component"] for r in rows]
    idx = list(boot_index(comp, reps, seed))
    guards = [g for g in GUARDS if g in rows[0]["best"]]
    res = {"states": len(rows), "components": len(set(comp)), "reps": reps, "seed": seed, "guards": {}}
    print(f"== {path}: {len(rows)} starting states from {len(set(comp))} components; bootstrap by component, {reps} resamples, 95 % percentile intervals\n")
    print(f"{'guard':<17} {'t50 median [95% CI]':>26} {'t90 median [95% CI]':>28} {'not 90% in 30 d [95% CI]':>27}   {'50% out in < 1 min [95% CI]'}")
    for g in guards:
        t50 = np.array([nz(r["best"][g]["t50"]) for r in rows], dtype=np.int64)
        t90 = np.array([nz(r["best"][g]["t90"]) for r in rows], dtype=np.int64)
        p = stats(t50, t90)
        b = np.array([stats(t50[i], t90[i]) for i in idx])
        c50, c90, cst, c1m = ci(b[:, 0]), ci(b[:, 1]), ci(b[:, 2]), ci(b[:, 3])
        res["guards"][g] = {"t50": int(p[0]), "t50_ci": [int(x) for x in c50], "t90": int(p[1]), "t90_ci": [int(x) for x in c90],
                            "stuck": p[2], "stuck_ci": [float(x) for x in cst], "t50_under_1min": p[3], "t50_under_1min_ci": [float(x) for x in c1m]}
        print(f"{g:<17} {fmt_t(p[0]):>8} [{fmt_t(c50[0])} - {fmt_t(c50[1])}]".ljust(45)
              + f"{fmt_t(p[1]):>8} [{fmt_t(c90[0])} - {fmt_t(c90[1])}]".ljust(29)
              + f"{p[2]:>6.1%} [{cst[0]:.1%} - {cst[1]:.1%}]".ljust(30) + f"{p[3]:>6.1%} [{c1m[0]:.1%} - {c1m[1]:.1%}]")
    if "m10" in rows[0]:
        res["m10"] = m10(rows, idx, guards)
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)


NO_DEPOSIT = ["current", "adaptive", "burst", "adaptive_burst"]


def add_best(rows):
    """Virtual strategies: per state, the best of the attacker's options (min t90, min t50)."""
    for r in rows:
        for g, per in r["m10"].items():
            # *_24h variants start their clock after a 24 h wait (history leaves the windows), so they are not
            # comparable with the others and stay out of best_*
            same_clock = [s for s in per if not s.endswith("24h")]
            for name, pool in [("best_no_deposit", NO_DEPOSIT), ("best_all", same_clock)]:
                xs = [per[s] for s in pool if s in per and not s.startswith("best_")]
                t90s = [nz(x["t90"]) for x in xs]
                k = int(np.argmin(t90s))
                per[name] = {"t90": None if t90s[k] >= BIG else t90s[k], "t50": min(nz(x["t50"]) for x in xs),
                             "cap": xs[k].get("cap") or 0, "via": [s for s in pool if s in per][k]}


def m10(rows, idx, guards):
    out = {}
    strats = [s for s in next(iter(rows[0]["m10"].values())).keys() if s != "current"]
    add_best(rows)
    print("\n== M10: stronger attackers vs the current one, same starting states. Per guard and strategy: t90 median"
          " [95% CI]; share of states drained to 90 % within 1 h and within 24 h; not in 30 d; speed-up t90(current) /"
          " t90(strategy) median over the states where the current attacker needs >= 1 h ('binding'); t50 median and"
          " share of states with 50 % out in < 1 min; median own capital put in (x starting balance) when the best run used"
          " deposits. Strategies other than best_* are run alone, so they can be slower than the current attacker.")
    for g in guards + [g for g in rows[0]["m10"] if g not in guards]:
        if g not in rows[0]["m10"]:
            continue
        cur = [r["m10"][g]["current"] for r in rows]
        if g in rows[0]["best"]:
            assert all((c["t90"], c["t50"]) == (r["best"][g]["t90"], r["best"][g]["t50"]) for c, r in zip(cur, rows)), "drain2 != drain"
        base90 = np.array([nz(c["t90"]) for c in cur], dtype=np.int64)
        binding = base90 >= 3600
        print(f"\n-- {g}   (binding states: {binding.sum()} of {len(rows)})")
        print(f"  {'strategy':<20} {'t90 median [95% CI]':<30} {'<=1h [CI]':<22} {'<=24h [CI]':<22} {'stuck':>6}  "
              f"{'speed-up, binding [CI]':<26} {'t50':>7} {'t50<1min [CI]':<22} capital")
        out[g] = {}
        for s in ["current"] + strats + ["best_no_deposit", "best_all"]:
            t90 = np.array([nz(r["m10"][g][s]["t90"]) for r in rows], dtype=np.int64)
            t50 = np.array([nz(r["m10"][g][s]["t50"]) for r in rows], dtype=np.int64)
            ratio = np.where(t90 >= BIG, np.where(base90 >= BIG, 1.0, 0.0), base90.astype(float) / np.maximum(t90, 1))
            ratio = np.where((base90 >= BIG) & (t90 < BIG), 1e9, ratio)

            def st_(i):
                bi = i[binding[i]]
                return (lower_median(t90[i]), float(np.mean(t90[i] <= 3600)), float(np.mean(t90[i] <= 86400)),
                        float(np.mean(t90[i] >= BIG)), lower_median(ratio[bi]) if len(bi) else np.nan,
                        lower_median(t50[i]), float(np.mean(t50[i] < 60)))
            p = st_(np.arange(len(rows)))
            bs = np.array([st_(i) for i in idx])
            c = [ci(bs[:, k][~np.isnan(bs[:, k])]) for k in range(bs.shape[1])]
            caps = [r["m10"][g][s].get("cap") or 0 for r in rows]
            capm = float(np.median([x for x in caps if x])) / 1e6 if any(caps) else 0.0
            out[g][s] = {"t90": int(p[0]), "t90_ci": [int(x) for x in c[0]], "le_1h": p[1], "le_1h_ci": [float(x) for x in c[1]],
                         "le_24h": p[2], "le_24h_ci": [float(x) for x in c[2]], "stuck": p[3], "stuck_ci": [float(x) for x in c[3]],
                         "speedup_binding": float(p[4]), "speedup_binding_ci": [float(x) for x in c[4]], "t50": int(p[5]),
                         "t50_under_1min": p[6], "t50_under_1min_ci": [float(x) for x in c[6]],
                         "states_faster": int(np.sum(t90 < base90)), "states_slower": int(np.sum(t90 > base90)),
                         "median_capital_over_balance": capm}
            print(f"  {s:<20} " + f"{fmt_t(p[0])} [{fmt_t(c[0][0])} - {fmt_t(c[0][1])}]".ljust(31)
                  + f"{p[1]:.1%} [{c[1][0]:.1%}-{c[1][1]:.1%}]".ljust(23) + f"{p[2]:.1%} [{c[2][0]:.1%}-{c[2][1]:.1%}]".ljust(23)
                  + f"{p[3]:>6.1%}  " + f"{fmt_r(p[4])} [{fmt_r(c[4][0])} - {fmt_r(c[4][1])}]".ljust(27)
                  + f"{fmt_t(p[5]):>7} " + f"{p[6]:.1%} [{c[6][0]:.1%}-{c[6][1]:.1%}]".ljust(23)
                  + (f"{capm:.2f}xB" if capm else "-"))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    if "--reps" in a:
        kw["reps"] = int(a[a.index("--reps") + 1])
    if "--seed" in a:
        kw["seed"] = int(a[a.index("--seed") + 1])
    if "--json" in a:
        kw["out_json"] = a[a.index("--json") + 1]
    main(a[0], **kw)
