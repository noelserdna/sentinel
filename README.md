<p align="center"><img src="assets/banner.jpg" alt="A violet watchtower whose lime searchlight holds back a stream of coins escaping between vaults" width="100%">
  <br><img src="assets/banner.svg" alt="Sentinel: tiny models that stand guard over vaults and pools, on-ledger" width="100%"></p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Scrypto 1.4.0" src="https://img.shields.io/badge/Scrypto-1.4.0-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/Rust-1.92-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="no_std, no floats" src="https://img.shields.io/badge/inference-integer%20only%2C%20no__std-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Network: Stokenet" src="https://img.shields.io/badge/network-Stokenet%20only-9A8CC6?style=flat-square&labelColor=2A1846">
  <img alt="Status: research" src="https://img.shields.io/badge/status-research%2C%20not%20audited-9A8CC6?style=flat-square&labelColor=2A1846">
</p>

<p align="center"><b>English</b> · <a href="README.es.md">Español</a></p>

# Sentinel

**Tiny models that stand guard over vaults and pools, on-ledger.**

Sentinel is a set of Scrypto blueprints and an integer-only Rust library that put small decision models *inside*
a Radix contract:

- **`GuardedVault`** scores every withdrawal and **holds** the suspicious ones for a while instead of rejecting them.
  A guardian can cancel a held withdrawal before it is released.
- **`DynamicPoolV2`** sets the fee of each swap from a forecast of the pool's volatility over the next hour.
- **`ModelRegistry`** publishes models by hash so other contracts can call them, with a native royalty per call.

Every score is computed with integers. The same bytes give the same score in Python, natively and in the Radix
Engine. This report covers what the guards stop and, with the same weight, what they do not.

> **Status.** This is research code, deployed on Stokenet only and not audited. Do not use it on mainnet to protect
> real funds.

---

## Why

In December 2026 two Radix DEXs were drained: DeXian, and AlphaDEX, whose cause has not been published. In a drain
like that, what you need most is **time**. Someone has to notice, and the attacker must not get everything in one
transaction.

A classifier that **rejects** a withdrawal is a bad trade: every false alarm locks a legitimate user out of their own
funds. Sentinel uses the opposite stance:

- **Hold, don't reject.** A flagged withdrawal moves to a separate vault and the caller receives a claim ticket. The
  funds are released after `hold_secs` unless the guardian cancels first.
- A false alarm costs a **delay**. A true alarm stops a drain **before it completes**.
- The model is **a guard rail, not the only key.** It sits next to a plain rule and a cumulative guard, never alone.

The pool applies the same idea to pricing. Liquidity providers lose most to arbitrage when the price is about to
move, so the fee should rise *before* the move. The question is whether a tiny model forecasts that better than the
classic rule (the last hour's volatility).

## How it works

### The vault: three guards, one hold

```mermaid
flowchart LR
    W([withdraw shares]) --> F["Flow statistics<br/>24 hourly buckets, EMAs<br/>(updated on every deposit and withdrawal)"]
    F --> R{"Rule<br/>amount / balance<br/>> frac_limit?"}
    F --> M{"Model<br/>TM01 16+16, 8 features<br/>score > threshold?"}
    F --> D{"Drawdown<br/>fall from the 24 h<br/>hourly peak > limit?"}
    R -- any yes --> H["HOLD<br/>funds to a separate vault<br/>claim ticket to the caller"]
    M -- any yes --> H
    D -- any yes --> H
    R -- all no --> P([paid at once])
    M -- all no --> P
    D -- all no --> P
    H --> C{"before hold_secs:<br/>guardian cancels?"}
    C -- yes --> B([funds back to the vault])
    C -- no --> CL([claim after hold_secs])
```

- **Rule:** a single withdrawal larger than a share of the balance (the trained model uses about 24 %).
- **Model:** a 16+16 integer network (663 bytes, 400 multiplications) reads eight features in log2 Q8 that the
  contract keeps itself: fraction of the balance, size against the typical withdrawal, outflow in the last hour and
  the last day, rate, time since the last withdrawal, net flow of the hour, and age.
- **Drawdown:** the balance may not fall more than `drain_limit_ppm` below its hourly peak of the last 24 h. The
  balance of each hour is rebuilt from the flow buckets the vault already keeps. A flash deposit does not widen the
  limit, and deposits made inside the window are protected too.
- The thresholds are calibrated **per vault** on its own history.

### The pool: a fee from forecast volatility

```mermaid
flowchart LR
    S([swap]) --> X["DexFlow2 statistics<br/>time-decayed volatility (10 min, 6 h),<br/>1 h and 24 h volatility,<br/>volume-weighted flow and imbalance, side"]
    X --> E{"model source"}
    E -- embedded --> M1["TM01 16+16<br/>in the pool's KV store"]
    E -- by model_id --> REG["ModelRegistry.score<br/>(+ royalty per call)"]
    M1 --> SC["score: next-hour volatility"]
    REG --> SC
    SC --> FEE["fee = interpolate(score;<br/>fee_min_ppm … fee_max_ppm)"]
    FEE --> OUT([constant-product swap<br/>fee stays with LPs])
```

No v2 feature depends on the size of the trade being priced or on the number of swaps. Volatilities decay with
time, and flows are weighted by volume.

## Results and limits

All the data comes from Radix mainnet, read-only through the public Gateway. Limits are listed next to the results
they qualify, not in a footnote.

### On-ledger cost and exactness

| | Result |
|---|---|
| Model 16+16 in a withdrawal | ~16 k execution units out of ~7.0 M; a normal withdrawal costs **~0.51 XRD** on Stokenet |
| Largest TM01 (128+128+128, 33,920 multiplications) | ~1 M units, **1 %** of a transaction |
| Largest TM02 (row-chunked int8) | ~**4.3 M weights** per transaction (71.8 M units) |
| Bit-exactness | Python = native on 5,000/5,000 rows per model; simulator = native on 9/9 withdrawals; Stokenet pool **20/20** swaps |
| Swap with the model embedded vs through the registry | 0.476 XRD vs 0.618 XRD on Stokenet (+1.84 M units per call, 0.05 XRD royalty) |

Calling another contract costs ~620 k units plus ~6.25 k per KB of the callee's WASM, on every call. That is about
60 times the model itself, so the registry pays off when a model is costly to maintain or update, not to save
computation.

### Firewall: real attacks (leave one incident out)

Data: 104 components, 1.86 M movements, 7 incidents from 2026, 48 victim components with enough history, and 10,318
synthetic attacks (one-shot, burst and slow drain). Each vault's threshold is set for ~1 % false alarms.

| Detector | Real attacks | Synthetic | False alarms |
|---|---|---|---|
| Rule `frac_tvl` (withdrawal / balance) | 39/48 | 5,552 | 2.29 % |
| Network 16+16 | 23/48 | 7,995 | 1.41 % |
| Network 128+128 | 27/48 | 8,079 | 1.41 % |
| **Network 16+16 or rule** | **41/48** | **8,091** | 2.14 % |
| Network 128+128 or rule | 42/48 | 8,039 | 2.08 % |

| Limit | What it means |
|---|---|
| **30 of the 48 victims are from HYP_coll**, a resource-level burn outside the threat model | The 41-42/48 headline is mostly one incident that a vault guard should not be credited with. Without HYP_coll (18 victims of 5 incidents, every detector at ≤ 1 % false alarms) the rule catches **12**, the best GBDT or 64+64 network 10, the 16+16 network **6**, and no model is significantly better (Holm). |
| **No network alone reaches the rule** | Scale curve from 400 to 16.8 M weights: in float the curve is flat (27-32/48 real attacks). Size is not the limit; data is. |
| Rule and network were compared at different false-alarm rates | 2.29 % against ~1.0-1.4 %. A fully matched table is still missing. |
| What the network adds | ~45 % more synthetic attacks (slow and burst drains), and cases the rule misses (DeXian, Weft December). |
| New vaults | On Stokenet a v1 vault a few minutes old, with a global threshold, did **not** see a gradual drain. Hence per-vault calibration and the drawdown guard. |

### Firewall: an attacker who knows the weights

Weights, features and state are public, so an attacker can simulate locally before acting. Simulation from 1,357 real
mainnet vault states of 80 components: time to drain 90 % against each guard.

| Guard | Drain 50 % (median) | Drain 90 % (median) | False alarms |
|---|---|---|---|
| None | 1 s | 1 s | — |
| Rule | 3 s | 10 s | 0.99 % |
| Model 16+16 | 4 s | 37 s | 0.76 % |
| Rule or model | 9 s | 76 s | 1.63 % |
| **Rule + model + drawdown (v2)** | 19 s | **2.0 days** [CI 25.6 h – 3.0 d] | **4.65 %** |

- **Per-withdrawal classifiers are evaded.** An attacker who knows the weights splits the drain into withdrawals that
  each pass, whatever the model size. Only the cumulative guards slow them down.
- **A burst in the same second** (≤ 64 withdrawals in one manifest or across accounts) empties the per-withdrawal
  guards in **1 s**: t90 goes from 76 s to 1 s, and 1 s is enough in 62 % of states. A flash deposit breaks the
  model alone. Where the cumulative guards hold, the best attacker found gains nothing: speed-up 1.00 [1.00 – 1.01].
- **2.0 days is a step, not a smooth figure.** Medians move in steps of one 24 h window, so "between 1 and 3 days" is
  the honest reading.
- **The guard only buys time beyond the limit.** Calibrated limits are high: a median of 68 % a day (p25 36 %, p75
  98 %), because normal mainnet traffic moves a lot in a day. In about half of the states (53-55 %) the attacker takes
  50 % in under a minute.
- The drawdown guard sees hourly peaks, so it sees nothing during a vault's first hour.
- Scrypto does not expose the caller's identity, so "new account" or the call path cannot be features without badges.

### Dynamic fee: forecasting next-hour volatility

991 k swaps from 22 mainnet pools, two folds by pool (each model is tested on pools it never saw).

| Predictor | R² |
|---|---|
| Rule: last-hour volatility | 0.353 |
| Linear (v2 features) | 0.477 |
| **Network 16+16, v2** | **0.507** (cross-validated); 0.552 final model |
| Network 16+16, v1 | 0.509 |

v2 resists the manipulations that broke v1:

| Attack | v1 model | v2 model | Rule |
|---|---|---|---|
| Split 10× the typical trade: median fee, alone → best split | 6,848 → 2,390 ppm | 4,365 → 2,557 | 6,069 → 3,816 |
| … states where splitting saves > 20 % | 95 % | 68 % | 58 % |
| XRD pools where dust swaps pay for themselves | 261 of 500 | **26 of 500** | — |
| Round trips to raise another trader's fee | 4,905 → 8,095 | 4,365 → 7,933 | 6,069 → 8,927 |

| Limit | What it means |
|---|---|
| R² 0.51-0.55 vs 0.35 is about **level**, not timing | Within a pool, deciding *when* to raise the fee is a tie: median per-pool rank correlation 0.58 vs 0.59 for the rule. |
| **No dynamic fee beats a fixed fee calibrated per pool** | In a re-evaluation with a single price definition (marginal price after the swap, without fee), across 30 combinations the median per-pool gain is 0.00 bp. R² on unseen pools there: last 10 min volatility 0.530, HAR 0.609, linear 0.628, network 0.636, GBDT 0.638. |
| The deployed v2 prices with the execution price, which includes its own dynamic fee | This creates a fee → volatility → fee loop whose size has not been measured. Training used the execution price with a fixed fee. |
| Splitting still saves, by timing | Spreading the pieces over time and waiting for volatility to drop works against the model as it does against the rule. |
| Round trips still raise the fee others pay | That is inherent to any volatility-based fee. |

### Beyond vaults and pools: liquidations

The same method was tried on liquidation risk (Aave v2/v3, Spark, and Weft with the exact health factor) with a
consumer lending contract. **As a classifier the model wins** (+0.085 [+0.037; +0.107] on real positions). **As a
policy, with the same allowed debt, it does not beat the rule** ln(HF) / volatility, and the gain comes from the
features rather than the non-linearity: a logistic regression on the same features matches it. That contract is not
part of this repository.

**Bottom line.** The tiny models here are exact, cheap and verifiable, but on these tasks none of them beats a
well-chosen rule. What protects the vault is the cumulative guard, and the model is one more rail next to it.

## Quick start

Requirements: Rust 1.92 with the `wasm32-unknown-unknown` target (pinned by `rust-toolchain.toml`) and a C toolchain.
Python 3 with NumPy is needed for training only.

```bash
git clone <this repository> sentinel && cd sentinel

# integer inference library (TM01 / TM02 / TM03, flow and DEX features)
cargo test --release --manifest-path crates/tinymodel/Cargo.toml

# blueprints in the Scrypto simulator (Scrypto 1.4.0); the first build takes a while
(cd blueprints/guarded-vault   && cargo test --release)
(cd blueprints/dynamic-pool-v2 && cargo test --release)   # also publishes ../model-registry

# data tool: the shipped models score 5,000 mainnet rows each exactly like the Python trainer
cargo test --release --manifest-path tools/guard-data/Cargo.toml

# model identity (Blake2b-256 of the bytes)
b2sum -l 256 models/*.tm01
```

Expected `model_id`s:

| Model | File | `model_id` |
|---|---|---|
| Firewall 16+16 (threshold 8,836, rule −532) | `models/guard.tm01` | `88971477072fc3cab6f6f8402924f6d3e86d8c8823fc91ba7917152546dece2f` |
| DEX v2 16+16 | `models/dex2.tm01` | `384f40618327651207365e73a054c04bfaba4c50c69bc3ec7c584bcf83087829` |

To download the data and retrain, see [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository map

| Path | What |
|---|---|
| `crates/tinymodel` | `no_std`, integer-only inference: TM01 (small MLP), TM02 (row-chunked, larger), TM03 (tree ensembles, [spec](crates/tinymodel/TM03.md)); `flow` (vault features, drawdown), `dex` (pool features v1/v2) |
| `blueprints/guarded-vault` | `GuardedVault` v2: rule + model + drawdown, hold and claim, guardian cancel |
| `blueprints/dynamic-pool-v2` | `DynamicPoolV2`: constant-product pool, fee from the model (embedded or via the registry) |
| `blueprints/model-registry` | `ModelRegistry`: models by `model_id`, `score` with a native royalty per call |
| `tools/guard-data` | Read-only Gateway fetch, features (the contract's own code), native scoring, attacker bench |
| `tools/py` | Training, quantization, leave-one-incident-out sweep, per-vault limits, attack reports and bootstrap CIs |
| `models/` | The two trained models, their metadata and 5,000 verification rows each |
| `data/lists/` | Components (normal pools and victims) and attacker transactions: public ledger identifiers |

Not included: the raw data (a script downloads it), the v1 pool, the deployment scripts and the studies that needed
GPU notebooks. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists each one and says why.

## Deployed on Stokenet

Public component addresses on the Radix test network. They are for inspection only, with no value and no guarantees.

| Component | Address |
|---|---|
| `GuardedVault` v2 (hold 180 s, drawdown limit 25 %) | `component_tdx_2_1czc3lvuydgymfhh7w3ul87lg4fkm2fs7yfz030sc4w50zcdwcgxwe7` |
| `DynamicPoolV2` (model through the registry) | `component_tdx_2_1czff0ktgr7204xmdml0kqy54npp9y29dj3pnqescuw0mdjeu7wkzuy` |
| `ModelRegistry` (royalty 0.05 XRD per `score`) | `component_tdx_2_1cz48686j5yv8vp5rlfjjgkvthmzsjk55j2nl8cdtrxcp78fd0spwag` |
| `GuardedVault` v1 (no drawdown guard; historical) | `component_tdx_2_1cz5kztrp59hml8ez22e8r3ldhde86astqpfrqezhhxzlcefp3muujc` |

On the v2 vault, a gradual drain of 6 × 260 shares every 20 s was held at the first withdrawal by the model. The
second and third passed, and from the fourth on the drawdown guard held every one (26.9 % fall). A normal withdrawal
still costs 0.510 XRD.

## Why "Sentinel"

A sentinel does not shoot whoever approaches. It stops them at the gate, raises the alarm and waits for someone with
authority to decide. That is the whole design: hold, alert the guardian, release on time. A sentinel also reports
what it could not see, and so does this README.

## License

Apache-2.0. See [`LICENSE`](LICENSE). Data under `data/` and `models/` is derived from public Radix ledger data.
