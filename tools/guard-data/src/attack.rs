//! Attacker bench: how much does it cost to fool the on-ledger models? The attacker knows the weights, the features and the
//! state (all public) and simulates locally before acting.
//!
//!   guard-data attack <model.tm01> <threshold> <frac_limit> --out <jsonl> <raw.jsonl>...
//!     From real vault states (mainnet history), the fastest drain that no withdrawal gets held, for each guard:
//!     none, rule (frac_tvl), model, model or rule. The attacker picks a fixed cadence and, at each step, the largest
//!     amount that passes.
//!
//!     ATTACK_M10=1 adds, per starting state and guard, stronger attackers (M10): adaptive cadence, bursts of
//!     withdrawals in the same second (what several accounts or one manifest can do: the vault keeps no per-account
//!     state), own deposits (each tick or once before the attack) and their combinations; see `drain2`. Rows then also
//!     carry the start time and balance. M10_STRATS=<comma list> restricts the strategies. THREADS=<n> sets the pool.
//!     Without ATTACK_M10 the output is byte-identical to the v2 run.
//!
//!   guard-data dexattack <dex.tm01> <score_lo> <score_hi> <fee_min> <fee_max> --out <jsonl> <raw.jsonl>...
//!     From real pool states: (a) splitting a large trade, (b) dust swaps before a trade to cool the fast volatility,
//!     (c) round trips to raise the fee others pay. Model fee vs the rule fee (last-hour volatility, same fee range,
//!     calibrated on the same percentiles).
use crate::{attos, Rng, XRD_MAINNET};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use tinymodel::dex::{log_price, DexFlow, DexFlow2};
use tinymodel::flow::Flow;
use tinymodel::Model;

const DAY: i64 = 86_400;

/// Reservoir sampling of `k` items: the slot for the next item, if it is kept (build the item only then).
fn pick(rng: &mut Rng, len: usize, k: usize, seen: &mut u64) -> Option<usize> {
    *seen += 1;
    if len < k {
        return Some(len);
    }
    let j = rng.range(0, *seen - 1) as usize;
    (j < k).then_some(j)
}

fn put<T>(v: &mut Vec<T>, slot: usize, x: T) {
    if slot == v.len() {
        v.push(x);
    } else {
        v[slot] = x;
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Guard {
    None,
    Rule,
    Model,
    Both,
    /// cumulative outflow of the last 24 h (this one included) above a share of the balance
    Budget,
    All,
    /// rule + model with this vault's own threshold + 24 h budget
    AllVault,
    /// AllVault + a 1 h budget (out_1h_frac)
    AllVault1h,
    /// net drain of 24 h (out - in) over the balance 24 h ago, limit calibrated per vault
    NetDrain,
    /// rule + model (vault threshold) + net drain
    NetAll,
    /// drawdown from the hourly peak of 24 h, limit calibrated per vault
    Drawdown,
    /// rule + model (vault threshold) + drawdown
    DdAll,
    /// M10 positive control, not a real guard: net drain over the balance *now* (not the balance 24 h ago), the kind of
    /// denominator a flash deposit widens. The deposit attacker should break it; if it does not, the search is too weak.
    NetDrainNaive,
}

/// Per-component limits calibrated off-ledger: out_24h_frac, out_1h_frac (log2 Q8) and the model threshold.
#[derive(Clone, Copy)]
struct Lim {
    l24: i64,
    l1: i64,
    thr: i32,
    /// net drain limit (ppm), calibrated on the first half of this resource's history
    nd: i64,
    /// drawdown limit (ppm), calibrated the same way
    dd: i64,
}

/// out_24h_frac limit of the budget guard: log2(0.25) in Q8
const BUDGET_24H: i64 = -512;

/// Fastest drain at a fixed cadence: (seconds to 50 %, seconds to 90 %, withdrawals).
fn drain(m: &Model, thr: i32, flim: i64, lim: Lim, flow: &Flow, bal: u128, t0: i64, g: Guard, cadence: i64) -> (Option<i64>, Option<i64>, u32) {
    let (mut f, mut b, mut t) = (flow.clone(), bal, t0);
    let (mut t50, mut steps, mut it) = (None, 0u32, 0);
    let dust = bal / 10_000;
    while t - t0 <= 30 * DAY && it < 2_000 {
        it += 1;
        t += cadence.max(1);
        // the largest amount that passes, on a grid of 2^(-k/4) of the balance
        let mut chosen = None;
        for k in 0..=56u32 {
            let a = (b >> (k / 4)) / 256 * [256u128, 215, 181, 152][(k % 4) as usize];
            if a <= dust {
                break;
            }
            let x = f.features(t, a, b);
            let held = match g {
                Guard::None => false,
                Guard::Rule => x[0] > flim,
                Guard::Model => m.score(&x) > thr,
                Guard::Both => x[0] > flim || m.score(&x) > thr,
                Guard::Budget => x[3] > lim.l24,
                Guard::All => x[3] > lim.l24 || x[0] > flim || m.score(&x) > thr,
                Guard::AllVault => x[3] > lim.l24 || x[0] > flim || m.score(&x) > lim.thr,
                Guard::AllVault1h => x[3] > lim.l24 || x[2] > lim.l1 || x[0] > flim || m.score(&x) > lim.thr,
                Guard::NetDrain => f.net_drain_ppm(t, a, b) > lim.nd,
                Guard::NetAll => x[0] > flim || m.score(&x) > lim.thr || f.net_drain_ppm(t, a, b) > lim.nd,
                Guard::Drawdown => f.drawdown_ppm(t, a, b) > lim.dd,
                Guard::DdAll => x[0] > flim || m.score(&x) > lim.thr || f.drawdown_ppm(t, a, b) > lim.dd,
                Guard::NetDrainNaive => naive_net_drain_ppm(&f, t, a, b) > lim.nd,
            };
            if !held {
                chosen = Some(a);
                break;
            }
        }
        if let Some(a) = chosen {
            f.withdraw(t, a);
            b -= a;
            steps += 1;
            let gone = bal - b;
            if t50.is_none() && gone * 2 >= bal {
                t50 = Some(t - t0);
            }
            if gone * 10 >= bal * 9 {
                return (t50, Some(t - t0), steps);
            }
        }
    }
    (t50, None, steps)
}

// ---------------------------------------------------------------- M10: stronger attackers

/// Net drain of 24 h over the balance now (positive control only, see `Guard::NetDrainNaive`).
fn naive_net_drain_ppm(f: &Flow, t: i64, a: u128, b: u128) -> i64 {
    let mut s = f.clone();
    s.deposit(t, 0); // rotates the hourly buckets to `t` (the only public way to advance)
    let out = s.out.iter().fold(a, |x, y| x.saturating_add(*y)) as i128;
    let inn = s.inn.iter().fold(0u128, |x, y| x.saturating_add(*y)) as i128;
    let net = out - inn;
    if net <= 0 || b == 0 {
        return 0;
    }
    (net.saturating_mul(1_000_000) / b as i128).min(1_000_000) as i64
}

struct Ctx<'a> {
    m: &'a Model<'a>,
    thr: i32,
    flim: i64,
}

fn has_model(g: Guard) -> bool {
    matches!(g, Guard::Model | Guard::Both | Guard::All | Guard::AllVault | Guard::AllVault1h | Guard::NetAll | Guard::DdAll)
}

/// Same decision as `drain`.
fn held(c: &Ctx, lim: Lim, f: &Flow, t: i64, a: u128, b: u128, g: Guard) -> bool {
    let x = f.features(t, a, b);
    let (m, thr, flim) = (c.m, c.thr, c.flim);
    match g {
        Guard::None => false,
        Guard::Rule => x[0] > flim,
        Guard::Model => m.score(&x) > thr,
        Guard::Both => x[0] > flim || m.score(&x) > thr,
        Guard::Budget => x[3] > lim.l24,
        Guard::All => x[3] > lim.l24 || x[0] > flim || m.score(&x) > thr,
        Guard::AllVault => x[3] > lim.l24 || x[0] > flim || m.score(&x) > lim.thr,
        Guard::AllVault1h => x[3] > lim.l24 || x[2] > lim.l1 || x[0] > flim || m.score(&x) > lim.thr,
        Guard::NetDrain => f.net_drain_ppm(t, a, b) > lim.nd,
        Guard::NetAll => x[0] > flim || m.score(&x) > lim.thr || f.net_drain_ppm(t, a, b) > lim.nd,
        Guard::Drawdown => f.drawdown_ppm(t, a, b) > lim.dd,
        Guard::DdAll => x[0] > flim || m.score(&x) > lim.thr || f.drawdown_ppm(t, a, b) > lim.dd,
        Guard::NetDrainNaive => naive_net_drain_ppm(f, t, a, b) > lim.nd,
    }
}

/// The part of the guard that is monotone in the amount (everything but the model): if it holds an amount, it holds
/// every larger one. Used only to skip a scan that cannot succeed, so results are the same as a full scan.
fn mono_held(c: &Ctx, lim: Lim, f: &Flow, t: i64, a: u128, b: u128, g: Guard) -> bool {
    let x = f.features(t, a, b);
    let flim = c.flim;
    match g {
        Guard::None | Guard::Model => false,
        Guard::Rule | Guard::Both => x[0] > flim,
        Guard::Budget => x[3] > lim.l24,
        Guard::All | Guard::AllVault => x[3] > lim.l24 || x[0] > flim,
        Guard::AllVault1h => x[3] > lim.l24 || x[2] > lim.l1 || x[0] > flim,
        Guard::NetDrain => f.net_drain_ppm(t, a, b) > lim.nd,
        Guard::NetAll => x[0] > flim || f.net_drain_ppm(t, a, b) > lim.nd,
        Guard::Drawdown => f.drawdown_ppm(t, a, b) > lim.dd,
        Guard::DdAll => x[0] > flim || f.drawdown_ppm(t, a, b) > lim.dd,
        Guard::NetDrainNaive => naive_net_drain_ppm(f, t, a, b) > lim.nd,
    }
}

/// The largest withdrawal that passes now, on the same grid as `drain` (2^(-k/4) of the balance, above dust).
fn max_pass(c: &Ctx, lim: Lim, f: &Flow, t: i64, b: u128, g: Guard, dust: u128) -> Option<u128> {
    let mut v = [0u128; 57];
    let mut n = 0;
    for k in 0..=56u32 {
        let a = (b >> (k / 4)) / 256 * [256u128, 215, 181, 152][(k % 4) as usize];
        if a <= dust {
            break;
        }
        v[n] = a;
        n += 1;
    }
    if n == 0 || mono_held(c, lim, f, t, v[n - 1], b, g) {
        return None;
    }
    v[..n].iter().copied().find(|&a| !held(c, lim, f, t, a, b, g))
}

/// An attacker strategy (M10).
#[derive(Clone, Copy)]
struct Strat {
    /// fixed cadence (seconds; 0 behaves as 1, like `drain`), or `None`: adaptive. Adaptive: after a withdrawal try
    /// again 1 s later; when nothing passes, wait 2, 4, 8 ... s (only the model's `gap` feature changes inside an
    /// hour), and jump to the next hour boundary, where the 1 h / 24 h windows move. Guards without the model jump to
    /// the boundary at once (nothing they read changes inside an hour).
    cadence: Option<i64>,
    /// up to 64 withdrawals in the same second, each re-scored on the updated flow (several accounts, or several
    /// calls in one manifest: the vault scores withdrawals, not accounts)
    burst: bool,
    /// at each tick, also try depositing 1/4, 1 or 4 times the balance just before withdrawing (same second, so a
    /// flash deposit when withdrawn back at once) and keep the option that extracts the most net of the deposit
    dep_each: bool,
    /// deposit `k` times the starting balance once before the attack and leave it; `true`: 24 h before (outside every
    /// window; times are counted from the attack, not from the deposit)
    prime: Option<(u32, bool)>,
}

/// (t50, t90, withdrawals, attacker capital: max over time of own deposits not yet extracted back, counted right after
/// each deposit)
struct Res {
    t50: Option<i64>,
    t90: Option<i64>,
    steps: u32,
    cap: u128,
}

/// Generalised `drain`. Success is measured on the balance, own deposits included: 90 % is reached when the balance
/// is at most 10 % of the starting one, i.e. the net extraction (out - own deposits) is >= 90 % of the victims' funds.
/// With `Strat { cadence: Some(c), burst: false, dep_each: false, prime: None }` it gives the same result as `drain`.
fn drain2(c: &Ctx, lim: Lim, flow: &Flow, bal: u128, t0: i64, g: Guard, s: Strat) -> Res {
    let (mut f, mut b) = (flow.clone(), bal);
    let dust = bal / 10_000;
    let (mut dep, mut out, mut cap) = (0u128, 0u128, 0u128);
    let mut start = t0;
    if let Some((k, early)) = s.prime {
        let d = bal * k as u128;
        f.deposit(t0, d);
        b += d;
        dep += d;
        cap = d;
        if early {
            start = t0 + DAY;
        }
    }
    let model = has_model(g);
    let max_ticks = if s.cadence.is_some() { 2_000 } else { 200_000 };
    let (mut t50, mut steps, mut ticks, mut wait) = (None, 0u32, 0u32, 1i64);
    // same horizon test as `drain`: on the previous decision time, so the last tick may fall just past 30 days
    let (mut t, mut any) = (start, true);
    while t - start <= 30 * DAY && ticks < max_ticks {
        ticks += 1;
        t = match s.cadence {
            Some(cd) => t + cd.max(1),
            None if any => {
                wait = 1;
                t + 1
            }
            None => {
                let nb = (t.div_euclid(3600) + 1) * 3600;
                wait *= 2;
                if !model || t + wait >= nb {
                    wait = 1;
                    nb
                } else {
                    t + wait
                }
            }
        };
        any = false;
        for j in 0..if s.burst { 64 } else { 1 } {
            // (net extraction, deposit, withdrawal)
            let mut best = max_pass(c, lim, &f, t, b, g, dust).map(|a| (a, 0u128, a));
            if s.dep_each && j == 0 {
                for q in [1u128, 4, 16] {
                    let d = b * q / 4;
                    if d == 0 {
                        continue;
                    }
                    let mut ff = f.clone();
                    ff.deposit(t, d);
                    if let Some(a) = max_pass(c, lim, &ff, t, b + d, g, dust) {
                        // only if it extracts more than dust beyond the best without (not grid rounding)
                        if a > d + dust && best.is_none_or(|x| a - d > x.0 + dust) {
                            best = Some((a - d, d, a));
                        }
                    }
                }
            }
            let Some((_, d, a)) = best else { break };
            if d > 0 {
                f.deposit(t, d);
                b += d;
                dep += d;
                // capital needed at that moment (a flash deposit needs it too, if only for one transaction)
                cap = cap.max(dep.saturating_sub(out));
            }
            f.withdraw(t, a);
            b -= a;
            out += a;
            steps += 1;
            any = true;
            if t50.is_none() && b * 2 <= bal {
                t50 = Some(t - start);
            }
            if b * 10 <= bal {
                return Res { t50, t90: Some(t - start), steps, cap };
            }
        }
    }
    Res { t50, t90: None, steps, cap }
}

const CADENCES: [i64; 8] = [0, 10, 60, 300, 900, 3_600, 4 * 3_600, DAY];

/// M10 strategies: (name, cadences tried, burst, dep_each, prime). Each strategy keeps the best over its cadences,
/// like the current attacker (`current` repeats it through `drain2`, as a check).
fn strategies() -> Vec<(&'static str, Vec<Option<i64>>, bool, bool, Option<(u32, bool)>)> {
    let fixed: Vec<Option<i64>> = CADENCES.iter().map(|&c| Some(c)).collect();
    let mut all = fixed.clone();
    all.push(None);
    let v = vec![
        ("current", fixed.clone(), false, false, None),
        ("adaptive", vec![None], false, false, None),
        ("burst", fixed.clone(), true, false, None),
        ("deposit", fixed.clone(), false, true, None),
        ("prime1", fixed.clone(), false, false, Some((1, false))),
        ("prime4", fixed.clone(), false, false, Some((4, false))),
        ("prime1_24h", fixed.clone(), false, false, Some((1, true))),
        ("adaptive_burst", vec![None], true, false, None),
        ("combined", all.clone(), true, true, None),
        ("combined_prime1", all.clone(), true, true, Some((1, false))),
        ("combined_prime1_24h", all, true, true, Some((1, true))),
        // control for the *_24h variants (not run by default): wait 24 h, deposit nothing
        ("wait24h", fixed, false, false, Some((0, true))),
    ];
    match std::env::var("M10_STRATS") {
        Ok(l) => {
            let want: Vec<&str> = l.split(',').collect();
            v.into_iter().filter(|x| want.contains(&x.0)).collect()
        }
        Err(_) => v.into_iter().filter(|x| x.0 != "wait24h").collect(),
    }
}

struct Job {
    comp: String,
    res: String,
    fl: Flow,
    bal: u128,
    t: i64,
    lim: Lim,
}

enum Item {
    Row(Value),
    Job(Box<Job>),
}

/// One starting state: the v2 result (`best`, same code) and, with M10, every strategy through `drain2`.
fn run_job(c: &Ctx, j: &Job, guards: &[(&str, Guard)], cadences: &[i64], m10: bool, strats: &[(&'static str, Vec<Option<i64>>, bool, bool, Option<(u32, bool)>)]) -> Value {
    let (fl, bal, t, lim) = (&j.fl, j.bal, j.t, j.lim);
    let mut best = serde_json::Map::new();
    for &(name, g) in guards {
        if g == Guard::NetDrainNaive {
            continue;
        }
        let mut b: Option<(i64, i64, u32, i64)> = None; // (t90, t50, steps, cadence)
        let mut b50: Option<i64> = None;
        for &cd in cadences {
            let (t50, t90, steps) = drain(c.m, c.thr, c.flim, lim, fl, bal, t + 1, g, cd);
            if let Some(x) = t50 {
                b50 = Some(b50.map_or(x, |y| y.min(x)));
            }
            if let Some(x) = t90 {
                if b.is_none_or(|y| x < y.0) {
                    b = Some((x, t50.unwrap_or(x), steps, cd));
                }
            }
            if g == Guard::None {
                break;
            }
        }
        best.insert(name.into(), json!({
            "t50": b50, "t90": b.map(|x| x.0), "steps90": b.map(|x| x.2), "cadence": b.map(|x| x.3)
        }));
    }
    if !m10 {
        return json!({"component": j.comp, "resource": j.res, "n": fl.n, "best": best});
    }
    let mut mm = serde_json::Map::new();
    for &(name, g) in guards {
        let mut per = serde_json::Map::new();
        for (sname, cads, burst, dep_each, prime) in strats {
            let mut b: Option<(i64, u32, Option<i64>, u128)> = None; // (t90, steps, cadence, capital)
            let mut b50: Option<i64> = None;
            for &cd in cads {
                let r = drain2(c, lim, fl, bal, t + 1, g, Strat { cadence: cd, burst: *burst, dep_each: *dep_each, prime: *prime });
                if let Some(x) = r.t50 {
                    b50 = Some(b50.map_or(x, |y| y.min(x)));
                }
                if let Some(x) = r.t90 {
                    if b.is_none_or(|y| x < y.0) {
                        b = Some((x, r.steps, cd, r.cap));
                    }
                }
                if g == Guard::None {
                    break;
                }
            }
            per.insert((*sname).into(), json!({
                "t50": b50, "t90": b.map(|x| x.0), "steps90": b.map(|x| x.1), "cadence": b.map(|x| x.2.unwrap_or(-1)),
                "cap": b.map(|x| (x.3 * 1_000_000 / bal.max(1)) as u64)
            }));
        }
        mm.insert(name.into(), Value::Object(per));
    }
    json!({"component": j.comp, "resource": j.res, "n": fl.n, "t0": t + 1, "bal": bal.to_string(), "best": best, "m10": mm})
}

pub fn vault_attack(a: &[String]) {
    let bytes = fs::read(&a[0]).unwrap();
    let m = Model::parse(&bytes).expect("model");
    let (thr, flim): (i32, i64) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    assert_eq!(a[3], "--out");
    let out = a[4].clone();
    let raws: Vec<String> = a[5..].to_vec();
    // optional per-component limits: BUDGETS=<file of "component l24h [l1h thr]" lines>
    let budgets: BTreeMap<String, Lim> = std::env::var("BUDGETS")
        .map(|p| {
            fs::read_to_string(p).unwrap().lines().filter_map(|l| {
                let v: Vec<&str> = l.split_whitespace().collect();
                let l24 = v.get(1)?.parse().ok()?;
                let l1 = v.get(2).and_then(|x| x.parse().ok()).unwrap_or(i64::MAX);
                let thr = v.get(3).and_then(|x| x.parse().ok()).unwrap_or(thr);
                Some((v[0].to_string(), Lim { l24, l1, thr, nd: 1_000_000, dd: 1_000_000 }))
            }).collect()
        })
        .unwrap_or_default();
    let budgets = &budgets;
    let cadences = [0i64, 10, 60, 300, 900, 3_600, 4 * 3_600, DAY];
    let guards = [("none", Guard::None), ("rule", Guard::Rule), ("model", Guard::Model), ("model_or_rule", Guard::Both), ("budget_24h", Guard::Budget), ("all", Guard::All),
        ("all_vault_thr", Guard::AllVault), ("all_vault_thr_1h", Guard::AllVault1h), ("net_drain", Guard::NetDrain), ("net_all", Guard::NetAll), ("drawdown", Guard::Drawdown), ("dd_all", Guard::DdAll), ("net_drain_naive", Guard::NetDrainNaive)];
    let nd_q: f64 = std::env::var("ND_Q").ok().and_then(|x| x.parse().ok()).unwrap_or(0.99);
    // phase 1: replay each component's history (same chunks and seeds as the v2 run, so the same starting states)
    let items: Vec<Item> = std::thread::scope(|s| {
        let chunks: Vec<Vec<String>> = raws.chunks(raws.len().div_ceil(8)).map(|c| c.to_vec()).collect();
        let hs: Vec<_> = chunks
            .into_iter()
            .enumerate()
            .map(|(ci, ch)| {
                let m = &m;
                s.spawn(move || {
                    let mut res = vec![];
                    let mut rng = Rng(1000 + ci as u64);
                    for raw in &ch {
                        let comp = raw.rsplit('/').next().unwrap().trim_end_matches(".jsonl").to_string();
                        let mut st: BTreeMap<String, (Flow, u128)> = BTreeMap::new();
                        let mut starts: BTreeMap<String, (Vec<(Flow, u128, i64)>, u64)> = BTreeMap::new();
                        let mut nds: BTreeMap<String, Vec<(i64, i64, bool, i64)>> = BTreeMap::new(); // (t, net drain, model or rule held, drawdown)
                        for line in BufReader::new(File::open(raw).unwrap()).lines() {
                            let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
                            let t = v["t"].as_i64().unwrap();
                            for c in v["c"].as_array().unwrap() {
                                let res_ = c[0].as_str().unwrap().to_string();
                                let d = attos(c[1].as_str().unwrap());
                                let (fl, bal) = st.entry(res_.clone()).or_default();
                                if d > 0 {
                                    fl.deposit(t, d as u128);
                                    *bal += d as u128;
                                } else if d < 0 {
                                    let x = d.unsigned_abs();
                                    let before = (*bal).max(x);
                                    // attack starting points: after some history, with a balance worth draining
                                    if fl.n > 50 && before > x * 4 {
                                        let e = starts.entry(res_.clone()).or_default();
                                        let mut seen = e.1;
                                        if let Some(slot) = pick(&mut rng, e.0.len(), 6, &mut seen) {
                                            put(&mut e.0, slot, (fl.clone(), before - x, t));
                                        }
                                        e.1 = seen;
                                    }
                                    let ft = fl.features(t, x, before);
                                    let lim0 = budgets.get(&comp).map(|l| l.thr).unwrap_or(thr);
                                    nds.entry(res_.clone()).or_default().push((t, fl.net_drain_ppm(t, x, before), ft[0] > flim || m.score(&ft) > lim0, fl.drawdown_ppm(t, x, before)));
                                    fl.withdraw(t, x);
                                    *bal = before - x;
                                }
                            }
                        }
                        // net drain limit per resource: quantile of the first half; false alarms on the second half
                        let mut ndlim: BTreeMap<String, i64> = BTreeMap::new();
                        let mut ddlim: BTreeMap<String, i64> = BTreeMap::new();
                        for (r, v) in &nds {
                            let half = &v[..v.len() / 2];
                            if half.len() < 20 {
                                continue;
                            }
                            let mut q: Vec<i64> = half.iter().map(|x| x.1).collect();
                            q.sort();
                            let lim = q[((q.len() - 1) as f64 * nd_q) as usize].max(1_000);
                            ndlim.insert(r.clone(), lim);
                            let sec = &v[v.len() / 2..];
                            let fa_nd = sec.iter().filter(|x| x.1 > lim).count();
                            let fa_all = sec.iter().filter(|x| x.1 > lim || x.2).count();
                            let mut qd: Vec<i64> = half.iter().map(|x| x.3).collect();
                            qd.sort();
                            let dlim = qd[((qd.len() - 1) as f64 * nd_q) as usize].max(1_000);
                            ddlim.insert(r.clone(), dlim);
                            let fa_dd = sec.iter().filter(|x| x.3 > dlim).count();
                            let fa_ddall = sec.iter().filter(|x| x.3 > dlim || x.2).count();
                            res.push(Item::Row(json!({"calib": true, "component": comp, "resource": r, "n2": sec.len(), "fa_nd": fa_nd, "fa_netall": fa_all, "nd_limit": lim,
                                "fa_dd": fa_dd, "fa_ddall": fa_ddall, "dd_limit": dlim})));
                        }
                        for (res_, (ss, _)) in starts {
                            for (fl, bal, t) in ss {
                                let mut lim = *budgets.get(&comp).unwrap_or(&Lim { l24: BUDGET_24H, l1: i64::MAX, thr, nd: 1_000_000, dd: 1_000_000 });
                                lim.nd = *ndlim.get(&res_).unwrap_or(&1_000_000);
                                lim.dd = *ddlim.get(&res_).unwrap_or(&1_000_000);
                                res.push(Item::Job(Box::new(Job { comp: comp.clone(), res: res_.clone(), fl, bal, t, lim })));
                            }
                        }
                        eprintln!("{comp}: read");
                    }
                    res
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    // phase 2: the starting states, on a pool (any order), written back in the order of phase 1
    let ctx = Ctx { m: &m, thr, flim };
    let m10 = std::env::var("ATTACK_M10").is_ok_and(|x| x == "1");
    let strats = strategies();
    let n_threads: usize = std::env::var("THREADS").ok().and_then(|x| x.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let n_jobs = items.iter().filter(|x| matches!(x, Item::Job(_))).count();
    let mut out_rows: Vec<Option<Value>> = vec![None; items.len()];
    let computed: Vec<(usize, Value)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n_threads)
            .map(|_| {
                let (items, ctx, strats, next, done) = (&items, &ctx, &strats, &next, &done);
                s.spawn(move || {
                    let mut v = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        if let Item::Job(j) = &items[i] {
                            v.push((i, run_job(ctx, j, &guards, &cadences, m10, strats)));
                            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            if k % 50 == 0 {
                                eprintln!("{k}/{n_jobs} starting states");
                            }
                        }
                    }
                    v
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (i, v) in computed {
        out_rows[i] = Some(v);
    }
    let results: Vec<Value> = items
        .into_iter()
        .zip(out_rows)
        .map(|(it, r)| match it {
            Item::Row(v) => v,
            Item::Job(_) => r.unwrap(),
        })
        .collect();
    let mut w = BufWriter::new(File::create(&out).unwrap());
    for r in &results {
        writeln!(w, "{r}").unwrap();
    }
    eprintln!("{} attack starts -> {out}", results.len());
}

// ---------------------------------------------------------------- DEX

struct FeeCfg {
    lo: i64,
    hi: i64,
    fmin: i64,
    fmax: i64,
}

impl FeeCfg {
    fn ppm(&self, s: i64) -> i64 {
        if s <= self.lo || self.hi <= self.lo {
            return self.fmin;
        }
        if s >= self.hi {
            return self.fmax;
        }
        self.fmin + (self.fmax - self.fmin) * (s - self.lo) / (self.hi - self.lo)
    }
}

/// A constant-product pool seen from the quote side: depth `q` (quote attos) and log2 price `lp` (Q16).
#[derive(Clone)]
struct Pool {
    flow: DexFlow,
    flow2: DexFlow2,
    q: f64,
    lp: i64,
    t: i64,
}

struct Fees<'a> {
    m: &'a Model<'a>,
    /// honest re-evaluation: a GBDT replaces the TM01 model when given (--gbdt <dir>)
    g: Option<crate::gbdt::Gbdt>,
    v2: bool,
    model: FeeCfg,
    rule: FeeCfg,
    rule_col: usize,
}

impl Fees<'_> {
    /// (model fee ppm, rule fee ppm) of a swap now.
    fn quote(&self, p: &Pool, size: u128, buy: bool) -> (i64, i64) {
        if self.v2 {
            let x = p.flow2.features(p.t, buy);
            let s = match &self.g {
                Some(g) => g.score(&x),
                None => self.m.score(&x),
            };
            return (self.model.ppm(s as i64), self.rule.ppm(x[self.rule_col]));
        }
        let x = p.flow.features(p.t, size, buy);
        (self.model.ppm(self.m.score(&x) as i64), self.rule.ppm(x[2]))
    }
}

impl Pool {
    /// Execute a swap of `size` quote attos; the price moves by 2*log2(1 + size/q) (constant product).
    fn swap(&mut self, size: u128, buy: bool) {
        let d = 2.0 * (1.0 + size as f64 / self.q).log2();
        let dl = (d * 65536.0).round() as i64;
        self.lp += if buy { dl } else { -dl };
        self.q += if buy { size as f64 } else { -(size as f64).min(self.q * 0.5) };
        self.flow.record(self.t, self.lp, size, buy);
        self.flow2.record(self.t, self.lp, size, buy);
    }
}

pub fn dex_attack(a: &[String]) {
    let bytes = fs::read(&a[0]).unwrap();
    let m = Model::parse(&bytes).expect("model");
    let n = |i: usize| a[i].parse::<i64>().unwrap();
    let model_cfg = FeeCfg { lo: n(1), hi: n(2), fmin: n(3), fmax: n(4) };
    assert_eq!(a[5], "--out");
    let out = a[6].clone();
    let v2 = a.iter().any(|x| x == "--v2");
    // honest re-evaluation: --lpm reads the marginal price after each swap ("lpm") instead of the execution price;
    // --rule-col N picks the rule's feature (default 2 = vol_1h); --gbdt DIR scores with an integer GBDT
    let lpm = a.iter().any(|x| x == "--lpm");
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let rule_col: usize = opt("--rule-col").map(|x| x.parse().unwrap()).unwrap_or(2);
    let g = opt("--gbdt").map(|d| crate::gbdt::Gbdt::load(&d));
    let skip: Vec<String> = [opt("--rule-col"), opt("--gbdt")].into_iter().flatten().collect();
    let raws: Vec<&String> = a[7..].iter().filter(|x| !x.starts_with("--") && !skip.contains(x)).collect();
    let mut rng = Rng(99);
    // pools: replay, collect starts and the distribution of vol_1h for the rule's calibration
    let mut starts: Vec<(String, String, Pool, u128)> = vec![];
    let mut vol1h: Vec<i64> = vec![];
    for raw in raws {
        let comp = raw.rsplit('/').next().unwrap().trim_end_matches(".jsonl").to_string();
        let mut pairs: BTreeMap<(String, String), Vec<(i64, u128, bool, i64)>> = BTreeMap::new();
        for line in BufReader::new(File::open(raw).unwrap()).lines() {
            let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let c = v["c"].as_array().unwrap();
            if c.len() != 2 {
                continue;
            }
            let (r0, d0) = (c[0][0].as_str().unwrap(), attos(c[0][1].as_str().unwrap()));
            let (r1, d1) = (c[1][0].as_str().unwrap(), attos(c[1][1].as_str().unwrap()));
            if d0 == 0 || d1 == 0 || (d0 > 0) == (d1 > 0) {
                continue;
            }
            let ((q, dq), (b, db)) = if r0 == XRD_MAINNET || (r1 != XRD_MAINNET && r0 < r1) { ((r0, d0), (r1, d1)) } else { ((r1, d1), (r0, d0)) };
            let (sq, sb) = (dq.unsigned_abs(), db.unsigned_abs());
            let lp = if lpm {
                match v.get("lpm").and_then(|x| x.as_i64()) {
                    Some(x) => x,
                    None => continue,
                }
            } else {
                log_price(sq, sb)
            };
            pairs.entry((b.to_string(), q.to_string())).or_default().push((v["t"].as_i64().unwrap(), sq, dq > 0, lp));
        }
        for ((_b, q), sw) in pairs {
            if sw.len() < 2_000 {
                continue;
            }
            let mut f = DexFlow::default();
            let mut f2 = DexFlow2::default();
            let mut depth: Vec<f64> = vec![];
            let (mut picked, mut seen): (Vec<Pool>, u64) = (vec![], 0);
            for (i, &(t, size, buy, lp)) in sw.iter().enumerate() {
                let x = f.features(t, size, buy);
                if i % 7 == 0 {
                    vol1h.push(if v2 { f2.features(t, buy)[rule_col] } else { x[2] });
                }
                if i > 0 {
                    let d = (lp - sw[i - 1].3).abs() as f64 / 65536.0;
                    if d > 1e-6 {
                        depth.push(2.0 * size as f64 / (d * std::f64::consts::LN_2));
                        if depth.len() > 200 {
                            depth.remove(0);
                        }
                    }
                }
                f.record(t, lp, size, buy);
                f2.record(t, lp, size, buy);
                if i > 500 && depth.len() >= 50 && f.ema_size > 0 {
                    if let Some(slot) = pick(&mut rng, picked.len(), 25, &mut seen) {
                        let mut d = depth.clone();
                        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let qd = d[d.len() / 2];
                        put(&mut picked, slot, Pool { flow: f.clone(), flow2: f2.clone(), q: qd, lp, t });
                    }
                }
            }
            for p in picked {
                let es = p.flow.ema_size;
                starts.push((comp.clone(), q.clone(), p, es));
            }
        }
    }
    vol1h.sort();
    let pct = |q: f64| vol1h[((vol1h.len() - 1) as f64 * q) as usize];
    let rule_cfg = FeeCfg { lo: pct(0.10), hi: pct(0.90), fmin: model_cfg.fmin, fmax: model_cfg.fmax };
    eprintln!("{} starts; rule vol_1h p10 {} p90 {}", starts.len(), rule_cfg.lo, rule_cfg.hi);
    let fees = Fees { m: &m, g, v2, model: model_cfg, rule: rule_cfg, rule_col };
    let mut w = BufWriter::new(File::create(&out).unwrap());
    for (comp, q, p0, es) in &starts {
        let xrd = q == XRD_MAINNET;
        // (a) split a trade of V into k swaps spaced by `gap` seconds; fee paid (ppm of V) for model and rule
        let mut split = vec![];
        for (vname, v) in [("10x_typical", es * 10), ("1pct_depth", (p0.q * 0.01) as u128), ("5pct_depth", (p0.q * 0.05) as u128)] {
            if v == 0 {
                continue;
            }
            for k in [1u32, 2, 4, 8, 16, 32] {
                for gap in [0i64, 12, 60, 600] {
                    if k == 1 && gap > 0 {
                        continue;
                    }
                    let (mut pm, mut pr) = (p0.clone(), p0.clone());
                    let (mut fm, mut fr) = (0i128, 0i128);
                    let part = v / k as u128;
                    for j in 0..k {
                        if j > 0 {
                            pm.t += gap;
                            pr.t += gap;
                        }
                        fm += fees.quote(&pm, part, true).0 as i128 * part as i128;
                        fr += fees.quote(&pr, part, true).1 as i128 * part as i128;
                        pm.swap(part, true);
                        pr.swap(part, true);
                    }
                    let tot = (part * k as u128) as i128;
                    split.push(json!({"v": vname, "v_quote": v as f64 / 1e18, "k": k, "gap": gap,
                        "model_ppm": (fm / tot) as i64, "rule_ppm": (fr / tot) as i64}));
                }
            }
        }
        // (b) dust swaps (alternating, 1 s apart) to cool the fast volatility, then a trade of 10x typical
        let mut dust = vec![];
        for d in [0u32, 4, 8, 16, 32, 64] {
            let mut p = p0.clone();
            let ds = (es / 1000).max(1);
            for j in 0..d {
                p.t += 1;
                p.swap(ds, j % 2 == 0);
            }
            p.t += 1;
            let (fm, fr) = fees.quote(&p, es * 10, true);
            dust.push(json!({"d": d, "model_ppm": fm, "rule_ppm": fr}));
        }
        // (c) round trips of u (buy then sell, 1 s apart) to raise the fee of the next typical trade
        let mut pump = vec![];
        for (uname, u) in [("1x_typical", *es), ("1pct_depth", (p0.q * 0.01) as u128), ("5pct_depth", (p0.q * 0.05) as u128)] {
            for r in [0u32, 1, 3, 10] {
                let mut p = p0.clone();
                let (mut paid_m, mut paid_r) = (0i128, 0i128);
                for _ in 0..r {
                    for buy in [true, false] {
                        p.t += 1;
                        let (fm, fr) = fees.quote(&p, u, buy);
                        paid_m += fm as i128 * u as i128;
                        paid_r += fr as i128 * u as i128;
                        p.swap(u, buy);
                    }
                }
                p.t += 1;
                let (fm, fr) = fees.quote(&p, *es, true);
                pump.push(json!({"u": uname, "rounds": r, "victim_model_ppm": fm, "victim_rule_ppm": fr,
                    "attacker_fee_model_quote": paid_m as f64 / 1e24, "attacker_fee_rule_quote": paid_r as f64 / 1e24,
                    "typical_quote": *es as f64 / 1e18}));
            }
        }
        writeln!(w, "{}", json!({"component": comp, "quote_is_xrd": xrd, "depth_quote": p0.q / 1e18, "typical_quote": *es as f64 / 1e18,
            "split": split, "dust": dust, "pump": pump})).unwrap();
    }
    eprintln!("{} pool starts -> {out}", starts.len());
}
