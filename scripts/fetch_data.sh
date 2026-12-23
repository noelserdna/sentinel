#!/usr/bin/env bash
# Read-only: download the Radix mainnet history Sentinel was trained on, from the public Gateway, and rebuild the
# feature CSVs. Only read endpoints are called; nothing is signed or submitted.
#
#   scripts/fetch_data.sh            # ~530 MB of raw history in data/raw/, then data/full2.csv and data/dex2.csv
#
# Environment:
#   AT_STATE_VERSION  ledger snapshot (default: the latest state version of the published snapshot, 19-12-2026)
#   MAX_TXS           cap per component (default 150000, as in the published run)
#   GATEWAY           Gateway base URL (default https://mainnet.radixdlt.com)
#
# The tool identifies itself with the generic User-Agent "sentinel-research". It retries with back-off on 429/5xx.
set -euo pipefail
cd "$(dirname "$0")/.."

export AT_STATE_VERSION="${AT_STATE_VERSION:-578217021}"
MAX_TXS="${MAX_TXS:-150000}"

cargo build --release --manifest-path tools/guard-data/Cargo.toml
G=tools/guard-data/target/release/guard-data
mkdir -p data/raw

ids() { grep -hv '^#' "$@" | awk 'NF {print $1}' | sort -u; }

# 1. history of every listed component: normal pools and victims of the 2026 incidents (resumable)
ids data/lists/pools.txt data/lists/pools2.txt data/lists/victims.txt | while read -r c; do
  [ -s "data/raw/$c.jsonl.done" ] && continue
  "$G" fetch "$c" "data/raw/$c.jsonl" "$MAX_TXS"
  echo ok > "data/raw/$c.jsonl.done"
done

# 2. firewall rows: one per withdrawal, features from tinymodel::flow (the contract's own code); label 1 = listed
#    attacker transaction or injected synthetic attack
"$G" features data/raw/*.jsonl --out data/full2.csv --exploits data/lists/exploits.txt --inject 8000 --seed 7

# 3. DEX rows: one per swap of the normal pools, v2 features (tinymodel::dex::DexFlow2) and next-hour target
mapfile -t normals < <(ids data/lists/pools.txt data/lists/pools2.txt | sed 's|^|data/raw/|; s|$|.jsonl|')
"$G" dexfeatures "${normals[@]}" --v2 --out data/dex2.csv

echo "done: data/full2.csv data/dex2.csv"
