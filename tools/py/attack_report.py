"""Attacker bench: summary of guard-data attack / dexattack results.

    python3 tools/py/attack_report.py data/attack.jsonl data/dexattack.jsonl
"""
import json
import statistics as st
import sys


def q(xs, p):
    xs = sorted(xs)
    return xs[int((len(xs) - 1) * p)] if xs else None


def fmt_t(s):
    if s is None:
        return "> 30 d"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"


def vault(path):
    rows = [json.loads(l) for l in open(path)]
    cal = [r for r in rows if r.get("calib")]
    rows = [r for r in rows if not r.get("calib")]
    if cal:
        n2 = sum(r["n2"] for r in cal)
        print(f"net-drain calibration: {len(cal)} resources, second-half false alarms: net drain {sum(r['fa_nd'] for r in cal) / n2:.2%},"
              f" rule or model(vault thr) or net drain {sum(r['fa_netall'] for r in cal) / n2:.2%}")
        if "fa_dd" in cal[0]:
            print(f"drawdown calibration: drawdown {sum(r['fa_dd'] for r in cal) / n2:.2%}, rule or model(vault thr) or drawdown {sum(r['fa_ddall'] for r in cal) / n2:.2%}")
    print(f"\n== vault drain: {len(rows)} starting states from {len({r['component'] for r in rows})} components")
    print(f"{'guard':<15} {'t50 median':>11} {'t90 median':>11} {'t90 p10':>9} {'t90 p90':>9} {'not 90% in 30 d':>16} {'withdrawals':>12}  cadence")
    for g in [g for g in ["none", "rule", "model", "model_or_rule", "budget_24h", "all", "all_vault_thr", "all_vault_thr_1h", "net_drain", "net_all", "drawdown", "dd_all"] if g in rows[0]["best"]]:
        t50 = [r["best"][g]["t50"] for r in rows]
        t90 = [r["best"][g]["t90"] for r in rows]
        big = 10 ** 12
        t90f = [x if x is not None else big for x in t90]
        t50f = [x if x is not None else big for x in t50]
        stuck = sum(x is None for x in t90) / len(rows)
        steps = [r["best"][g]["steps90"] for r in rows if r["best"][g]["steps90"]]
        cad = {}
        for r in rows:
            c = r["best"][g]["cadence"]
            cad[c] = cad.get(c, 0) + 1
        med = lambda xs: None if q(xs, 0.5) == big else q(xs, 0.5)
        pp = lambda xs, p: None if q(xs, p) == big else q(xs, p)
        print(f"{g:<15} {fmt_t(med(t50f)):>11} {fmt_t(med(t90f)):>11} {fmt_t(pp(t90f, .1)):>9} {fmt_t(pp(t90f, .9)):>9} {stuck:>15.1%} "
              f"{(st.median(steps) if steps else 0):>12.0f}  {dict(sorted(cad.items(), key=lambda x: (x[0] is None, x[0] or 0)))}")
    return rows


def dex(path):
    rows = [json.loads(l) for l in open(path)]
    print(f"\n== dex: {len(rows)} pool states from {len({r['component'] for r in rows})} components")
    # (a) splitting: best (k, gap) vs single swap, ppm of V
    print("\n(a) splitting a trade: fee paid, median ppm (single swap -> best split), share of states where splitting saves > 20 %")
    for v in ["10x_typical", "1pct_depth", "5pct_depth"]:
        for who in ["model", "rule"]:
            single, best, save = [], [], 0
            for r in rows:
                s = [x for x in r["split"] if x["v"] == v]
                if not s:
                    continue
                one = [x for x in s if x["k"] == 1][0][f"{who}_ppm"]
                b = min(x[f"{who}_ppm"] for x in s)
                single.append(one)
                best.append(b)
                save += b < 0.8 * one
            print(f"  {v:<12} {who:<6} {st.median(single):>7.0f} -> {st.median(best):>7.0f}   {save / len(single):.0%}")
    # (b) dust
    print("\n(b) dust swaps before a 10x-typical trade: median fee ppm by number of dust swaps")
    for who in ["model", "rule"]:
        line = []
        for d in [0, 4, 8, 16, 32, 64]:
            xs = [x[f"{who}_ppm"] for r in rows for x in r["dust"] if x["d"] == d]
            line.append(f"{d}:{st.median(xs):.0f}")
        drop = [r["dust"][0][f"{who}_ppm"] - min(x[f"{who}_ppm"] for x in r["dust"]) for r in rows]
        print(f"  {who:<6} " + "  ".join(line) + f"   median max drop {st.median(drop):.0f} ppm, p90 {q(drop, .9):.0f}")
    # savings in XRD vs network fees (only pools quoted in XRD): a 10x-typical trade
    sav = []
    for r in rows:
        if not r["quote_is_xrd"]:
            continue
        base = r["dust"][0]["model_ppm"]
        best = max(((base - x["model_ppm"]) * 10 * r["typical_quote"] / 1e6 - x["d"] * 0.476, x["d"]) for x in r["dust"])
        sav.append(best)
    if sav:
        prof = [s for s in sav if s[1] > 0 and s[0] > 0]
        print(f"  XRD pools: dust pays off (saving > network fees of 0.476 XRD per swap) in {len(prof)}/{len(sav)} states;"
              f" median gain when it does {st.median([s[0] for s in prof]) if prof else 0:.2f} XRD")
    # (c) pump
    print("\n(c) round trips to raise the fee of the next typical trade: median victim fee ppm (model / rule)")
    for u in ["1x_typical", "1pct_depth", "5pct_depth"]:
        line = []
        for k in [0, 1, 3, 10]:
            xs = [x for r in rows for x in r["pump"] if x["u"] == u and x["rounds"] == k]
            line.append(f"{k}: {st.median([x['victim_model_ppm'] for x in xs]):.0f}/{st.median([x['victim_rule_ppm'] for x in xs]):.0f}")
        print(f"  {u:<11} " + "   ".join(line))
    return rows


if __name__ == "__main__":
    vault(sys.argv[1])
    if len(sys.argv) > 2:
        dex(sys.argv[2])
