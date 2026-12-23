"""Per-vault limits for the withdrawal firewall, calibrated on the first half of each vault's normal history.

    python3 tools/py/guard_limits.py <scored.csv> <out.txt> [quantile]

`scored.csv` = full2.csv with a `score` column (guard-data score). For each component: the `quantile` (default 0.99)
of out_24h_frac, out_1h_frac and the model score over its first half. Prints the false-alarm rate of each combination
on the second half. Output lines: "component l24h l1h thr".
"""
import csv
import sys
from collections import defaultdict

FRAC_LIMIT = -532


def qt(xs, q):
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))]


def main(inp, out, q=0.99):
    rows = defaultdict(list)
    for r in csv.DictReader(open(inp)):
        if r["kind"] == "real" and r["label"] == "0":
            rows[r["component"]].append((int(r["t"]), int(r["frac_tvl"]), int(r["out_1h_frac"]), int(r["out_24h_frac"]), int(r["score"])))
    c = defaultdict(int)
    n = 0
    with open(out, "w") as o:
        for comp, xs in rows.items():
            xs.sort()
            if len(xs) < 50:
                continue
            first, second = xs[: len(xs) // 2], xs[len(xs) // 2 :]
            l24 = max(qt([x[3] for x in first], q), -2048)
            l1 = max(qt([x[2] for x in first], q), -2048)
            thr = qt([x[4] for x in first], q)
            o.write(f"{comp} {l24} {l1} {thr}\n")
            for _, f, o1, o24, s in second:
                n += 1
                rule, m, b24, b1 = f > FRAC_LIMIT, s > thr, o24 > l24, o1 > l1
                c["model_vault_thr"] += m
                c["all_vault_thr"] += rule or m or b24
                c["all_vault_thr_1h"] += rule or m or b24 or b1
    print(f"q={q}: second-half false alarms over {n} normal withdrawals:", {k: f"{v / n:.2%}" for k, v in c.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.99)
