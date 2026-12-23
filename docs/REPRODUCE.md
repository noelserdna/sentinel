# Reproducing Sentinel

The two shipped models (`models/guard.tm01`, `models/dex2.tm01`) are the reference. Each comes with 5,000 real
mainnet rows and the integer score the Python trainer gave them (`models/*.check.csv`), and
`cargo test --release --manifest-path tools/guard-data/Cargo.toml` checks that the native engine gives the same
scores. The blueprint tests check that the Radix Engine gives the same scores as the native engine.

This page explains how to rebuild the data, retrain and rerun the attacker bench. Expect hours and a few GB of disk.

## 0. Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # NumPy only
cargo build --release --manifest-path tools/guard-data/Cargo.toml
G=tools/guard-data/target/release/guard-data
```

## 1. Data (read-only, public Gateway)

```bash
scripts/fetch_data.sh
```

- It downloads the transaction history of 104 components: the normal pools in `data/lists/pools*.txt` and the
  victim components in `data/lists/victims.txt`. About 530 MB of JSON lines go to `data/raw/`.
- It then writes `data/full2.csv` (1.86 M movements plus injected synthetic attacks, `--inject 8000 --seed 7`) and
  `data/dex2.csv` (~991 k swaps from 22 pools).
- `data/lists/exploits.txt` lists the attacker transactions of the 2026 incidents (public ledger identifiers).
- The published run fetched each component separately on 19-12-2026. The script pins every component to the latest
  state version of that run (`AT_STATE_VERSION=578217021`), so a few components may come back with a little more
  history than the published one. Small differences in the counts are expected.

## 2. Firewall model

```bash
# leave-one-incident-out sweep: logistic regression and networks of several sizes, ~1 % false alarms per vault
.venv/bin/python tools/py/guard_sweep.py data/full2.csv --victims data/lists/victims.txt \
    --out data/sweep2.json --models "logreg;16,16;64,64;128,128"

# final 16+16 on all the data -> TM01, suggested thresholds and a check file
.venv/bin/python tools/py/guard_sweep.py data/full2.csv --victims data/lists/victims.txt \
    --final 16,16 --out data/guard.tm01

# native scores and per-vault limits (quantile 0.99 of the first half of each vault's history)
$G score models/guard.tm01 data/full2.csv data/full2.scored.csv
.venv/bin/python tools/py/guard_limits.py data/full2.scored.csv data/limits_q0.99.txt 0.99
```

`data/limits_q0.99.txt` already ships with the limits used for the published bench.

## 3. Attacker who knows the weights

```bash
# vault: time to drain 50 % / 90 % from 1,357 real starting states, every guard
BUDGETS=data/limits_q0.99.txt ND_Q=0.995 $G attack models/guard.tm01 8836 -532 \
    --out data/attack_dd0.995.jsonl data/raw/*.jsonl
.venv/bin/python tools/py/attack_report.py data/attack_dd0.995.jsonl

# stronger attackers (bursts in one second, flash deposits, adaptive cadence) and bootstrap CIs by component
ATTACK_M10=1 BUDGETS=data/limits_q0.99.txt ND_Q=0.995 $G attack models/guard.tm01 8836 -532 \
    --out data/attack_m10.jsonl data/raw/*.jsonl
.venv/bin/python tools/py/attack_ci.py data/attack_m10.jsonl --reps 2000
```

`8836` and `-532` are the model threshold and the rule (log2 Q8 of withdrawal / balance) from
`models/guard.tm01.json`.

## 4. Dynamic fee

```bash
# two folds by pool: linear, 16+16, 64+64 on unseen pools
DEX_V2=1 .venv/bin/python tools/py/dex_train.py data/dex2.csv --out data/dex2_eval.json --models "lin;16,16;64,64"
DEX_V2=1 .venv/bin/python tools/py/dex_train.py data/dex2.csv --final 16,16 --out data/dex2.tm01

# fee manipulation bench: score range = p10 / p90 of models/dex2.tm01.json, fee 0.05 % .. 1 %
$G dexattack models/dex2.tm01 8730 29008 500 10000 --out data/dexattack2.jsonl --v2 data/raw/*.jsonl
.venv/bin/python tools/py/attack_report.py data/attack_dd0.995.jsonl data/dexattack2.jsonl
```

The exact `dexattack` arguments of the published run were not recorded. The ones above are the model's own p10/p90
and the 0.05 %–1 % fee range of the pool, so the figures may differ slightly from the README.

## 5. TM03 test vectors

```bash
.venv/bin/python crates/tinymodel/tools/tm03.py synth /tmp/tm03 && diff -r /tmp/tm03 crates/tinymodel/testdata/tm03
```

The synthetic vectors regenerate byte for byte. `guard_gbdt64d4` comes from a LightGBM model whose training
pipeline is not included (see below), so it is only listed by `diff` as missing from `/tmp/tm03`.

## What is not in this repository, and why

| Left out | Why |
|---|---|
| Raw history and feature CSVs (~530 MB raw, ~1.5 GB with caches) | Too large; `scripts/fetch_data.sh` rebuilds them from public data |
| `DynamicPool` v1 blueprint | Replaced by v2; v1 figures are quoted only for comparison |
| Deployment scripts for Stokenet | They sign and submit transactions with test keys. The deployed addresses are listed in the README; `tests/export.rs` in each blueprint writes the package and the manifests |
| The scale curve (400 to 16.8 M weights), the matched "honest" firewall table, the GBDT training (LightGBM) and the fixed-price DEX re-evaluation | They needed GPU notebooks and extra dependencies. Their figures are quoted in the README as published results and cannot be rerun from this repository alone |
| The liquidation study and its lending contract | A separate use case. Its conclusion is quoted in the README |
| Text and sentiment models | Unrelated to guarding vaults and pools |
