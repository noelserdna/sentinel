//! Sentinel data tool: read-only mainnet history, features and integer scoring.
//!
//!   guard-data fetch <component> <out.jsonl> [max_txs]   read-only: Gateway transaction stream, Asc
//!   guard-data features <raw.jsonl>... --out <csv> [--exploits <file>] [--inject <n> --seed <s>]
//!   guard-data score <model.tm01> <in.csv> <out.csv>     append the integer score of each row
//!   guard-data attack | dexattack ...                    attacker bench, see attack.rs
//!
//! `fetch` keeps only successful user transactions and the fungible balance changes of the component
//! itself (fees excluded). `features` replays each (component, resource) through `tinymodel::flow::Flow`,
//! the same code the contract runs, so features are bit-identical to the ledger ones. Rows are
//! withdrawals; label 1 = listed exploit transaction or injected synthetic attack.
//!
//! GATEWAY defaults to the public mainnet Gateway. Only read endpoints are called. AT_STATE_VERSION pins the snapshot.

mod attack;
mod gbdt;

use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::{env, thread, time::Duration};
use tinymodel::dex::{log_price, DexFlow, DexFlow2, DEX2_FEATURE_NAMES, DEX_FEATURE_NAMES};
use tinymodel::flow::{Flow, FEATURE_NAMES, N_FEATURES};
use tinymodel::Model;

fn gateway() -> String {
    env::var("GATEWAY").unwrap_or_else(|_| "https://mainnet.radixdlt.com".into())
}

fn post(path: &str, body: &Value) -> Value {
    for i in 0..8 {
        let r = ureq::post(&format!("{}{path}", gateway()))
            .set("User-Agent", "sentinel-research")
            .timeout(Duration::from_secs(60))
            .send_json(body.clone());
        match r {
            Ok(r) => return r.into_json().unwrap(),
            Err(ureq::Error::Status(code, r)) if (code == 429 || code >= 500) && i < 7 => {
                let _ = r.into_string();
                thread::sleep(Duration::from_secs(5 << i.min(3)));
            }
            Err(ureq::Error::Status(code, r)) => {
                let t = r.into_string().unwrap_or_default();
                panic!("gateway {path} {code}: {}", &t[..t.len().min(600)]);
            }
            Err(e) if i < 7 => {
                eprintln!("retry {path}: {e}");
                thread::sleep(Duration::from_secs(5));
            }
            Err(e) => panic!("gateway {path}: {e}"),
        }
    }
    unreachable!()
}

/// "2024-05-01T12:34:56.789Z" -> unix seconds.
fn unix(ts: &str) -> i64 {
    let n = |a: usize, b: usize| ts[a..b].parse::<i64>().unwrap();
    let (y, m, d) = (n(0, 4), n(5, 7), n(8, 10));
    let (hh, mm, ss) = (n(11, 13), n(14, 16), n(17, 19));
    // days from civil (Howard Hinnant)
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    days * 86400 + hh * 3600 + mm * 60 + ss
}

/// Decimal string with up to 18 decimals -> attos.
fn attos(s: &str) -> i128 {
    let (neg, s) = s.strip_prefix('-').map(|r| (true, r)).unwrap_or((false, s));
    let (i, f) = s.split_once('.').unwrap_or((s, ""));
    assert!(f.len() <= 18, "decimal {s}");
    let v = i.parse::<i128>().unwrap() * 10i128.pow(18) + format!("{f:0<18}").parse::<i128>().unwrap();
    if neg {
        -v
    } else {
        v
    }
}

fn fetch(comp: &str, out: &str, max: usize) {
    let mut w = BufWriter::new(File::create(out).unwrap());
    let mut cursor: Option<String> = None;
    let (mut n, mut kept) = (0usize, 0usize);
    // AT_STATE_VERSION pins the snapshot (scripts/fetch_data.sh uses the one of the published results); default: now.
    let at = match env::var("AT_STATE_VERSION") {
        Ok(v) => json!(v.parse::<u64>().expect("AT_STATE_VERSION")),
        Err(_) => post("/status/gateway-status", &json!({}))["ledger_state"]["state_version"].clone(),
    };
    loop {
        let mut body = json!({
            "at_ledger_state": {"state_version": at},
            "affected_global_entities_filter": [comp],
            "kind_filter": "User",
            "order": "Asc",
            "limit_per_page": 100,
            "opt_ins": {"balance_changes": true}
        });
        if let Some(c) = &cursor {
            body["cursor"] = json!(c);
        }
        let r = post("/stream/transactions", &body);
        for it in r["items"].as_array().unwrap() {
            n += 1;
            if it["transaction_status"] != "CommittedSuccess" {
                continue;
            }
            let ch: Vec<Value> = it["balance_changes"]["fungible_balance_changes"]
                .as_array()
                .map(|a| a.as_slice())
                .unwrap_or(&[])
                .iter()
                .filter(|c| c["entity_address"] == comp)
                .map(|c| json!([c["resource_address"], c["balance_change"]]))
                .collect();
            if ch.is_empty() {
                continue;
            }
            kept += 1;
            let line = json!({
                "sv": it["state_version"], "t": unix(it["round_timestamp"].as_str().unwrap()),
                "tx": it["intent_hash"], "c": ch
            });
            writeln!(w, "{line}").unwrap();
        }
        cursor = r["next_cursor"].as_str().map(String::from);
        if n % 2000 < 100 {
            eprintln!("{comp}: {n} txs read, {kept} with balance changes");
        }
        if cursor.is_none() || n >= max {
            break;
        }
        thread::sleep(Duration::from_millis(250));
    }
    w.flush().unwrap();
    eprintln!("{comp}: done, {n} txs read, {kept} kept -> {out}");
}

/// Deterministic xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

struct Row {
    comp: String,
    res: String,
    sv: u64,
    t: i64,
    tx: String,
    kind: &'static str,
    amount: u128,
    bal: u128,
    f: [i64; N_FEATURES],
    label: u8,
}

/// Synthetic attack starting from a copy of the state at time `t`: one-shot, burst or slow drain.
fn inject(rng: &mut Rng, flow: &Flow, bal: u128, t: i64, out: &mut Vec<(i64, u128, u128, [i64; N_FEATURES], &'static str)>) {
    let mut fl = flow.clone();
    let mut b = bal;
    let mut t = t + rng.range(1, 600) as i64;
    let kind = ["oneshot", "burst", "slow"][rng.range(0, 2) as usize];
    let (k, pct_lo, pct_hi, gap_lo, gap_hi) = match kind {
        "oneshot" => (1, 20, 95, 0, 0),
        "burst" => (rng.range(3, 20), 2, 15, 5, 120),
        _ => (rng.range(4, 30), 1, 5, 300, 1800),
    };
    for _ in 0..k {
        let a = b / 100 * rng.range(pct_lo, pct_hi) as u128;
        if a == 0 {
            break;
        }
        out.push((t, a, b, fl.features(t, a, b), kind));
        fl.withdraw(t, a);
        b -= a;
        t += rng.range(gap_lo, gap_hi.max(gap_lo)) as i64;
    }
}

fn features(args: &[String]) {
    let mut raws = vec![];
    let (mut out, mut exploits, mut n_inject, mut seed) = (None, HashSet::new(), 0usize, 1u64);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => (out, i) = (Some(args[i + 1].clone()), i + 1),
            "--exploits" => {
                // lines "tx component" (or just "tx": any component); '#' starts a comment
                exploits = fs::read_to_string(&args[i + 1])
                    .unwrap()
                    .lines()
                    .map(|l| l.split('#').next().unwrap().trim().to_string())
                    .filter(|l| !l.is_empty())
                    .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
                    .collect();
                i += 1
            }
            "--inject" => (n_inject, i) = (args[i + 1].parse().unwrap(), i + 1),
            "--seed" => (seed, i) = (args[i + 1].parse().unwrap(), i + 1),
            a => raws.push(a.to_string()),
        }
        i += 1;
    }
    let mut rng = Rng(seed.max(1));
    let mut rows: Vec<Row> = vec![];
    for raw in &raws {
        let comp = raw.rsplit('/').next().unwrap().trim_end_matches(".jsonl").to_string();
        // per resource: flow, balance, and the withdrawal row indices (attack starting points)
        let mut st: BTreeMap<String, (Flow, u128)> = BTreeMap::new();
        let mut starts: Vec<(String, Flow, u128, i64, u64)> = vec![];
        for line in BufReader::new(File::open(raw).unwrap()).lines() {
            let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let (sv, t, tx) = (v["sv"].as_u64().unwrap(), v["t"].as_i64().unwrap(), v["tx"].as_str().unwrap_or(""));
            for c in v["c"].as_array().unwrap() {
                let res = c[0].as_str().unwrap().to_string();
                let d = attos(c[1].as_str().unwrap());
                let (fl, bal) = st.entry(res.clone()).or_default();
                if d > 0 {
                    fl.deposit(t, d as u128);
                    *bal += d as u128;
                } else if d < 0 {
                    let a = d.unsigned_abs();
                    let before = (*bal).max(a); // history may start after the component's first deposit
                    if fl.n > 20 && rng.range(0, 99) < 2 {
                        starts.push((res.clone(), fl.clone(), before, t, sv));
                    }
                    let f = fl.features(t, a, before);
                    rows.push(Row {
                        comp: comp.clone(), res: res.clone(), sv, t, tx: tx.into(), kind: "real", amount: a,
                        bal: before, f, label: (exploits.contains(tx) || exploits.contains(&format!("{tx} {comp}"))) as u8,
                    });
                    fl.withdraw(t, a);
                    *bal = before - a;
                }
            }
        }
        // synthetic attacks, spread over the history of this component
        let per = if starts.is_empty() { 0 } else { n_inject.div_ceil(raws.len()) };
        for ep in 0..per {
            let (res, fl, bal, t, sv) = &starts[rng.range(0, starts.len() as u64 - 1) as usize];
            let mut ev = vec![];
            inject(&mut rng, fl, *bal, *t, &mut ev);
            for (t, a, b, f, kind) in ev {
                rows.push(Row {
                    comp: comp.clone(), res: res.clone(), sv: *sv, t, tx: format!("syn{ep}"), kind, amount: a, bal: b, f,
                    label: 1,
                });
            }
        }
    }
    let out = out.expect("--out");
    let mut w = BufWriter::new(File::create(&out).unwrap());
    writeln!(w, "component,resource,state_version,t,tx,kind,amount,balance_before,{},label", FEATURE_NAMES.join(",")).unwrap();
    for r in &rows {
        let f: Vec<String> = r.f.iter().map(|x| x.to_string()).collect();
        writeln!(w, "{},{},{},{},{},{},{},{},{},{}", r.comp, r.res, r.sv, r.t, r.tx, r.kind, r.amount, r.bal, f.join(","), r.label)
            .unwrap();
    }
    w.flush().unwrap();
    let pos = rows.iter().filter(|r| r.label == 1).count();
    eprintln!("{} rows ({} positive) -> {out}", rows.len(), pos);
}

const XRD_MAINNET: &str = "resource_rdx1tknxxxxxxxxxradxrdxxxxxxxxx009923554798xxxxxxxxxradxrd";

/// Swaps of pool components and their dynamic-fee features (tinymodel::dex). A swap is a transaction where the pool's
/// balance of exactly two resources moves in opposite directions; quote = XRD when present, else the first resource
/// by address. Target: the realized volatility of the next hour (sum of absolute log2 returns, Q16) after each swap.
/// Columns: component,quote,state_version,t,tx,size,buy,lp,<features>,target,next_n
fn dexfeatures(args: &[String]) {
    let out = args.iter().position(|a| a == "--out").map(|i| args[i + 1].clone()).expect("--out");
    let raws: Vec<&String> = args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || args[i - 1] != "--out")).map(|(_, a)| a).collect();
    let v2 = args.iter().any(|a| a == "--v2");
    let mut w = BufWriter::new(File::create(&out).unwrap());
    let names = if v2 { DEX2_FEATURE_NAMES.join(",") } else { DEX_FEATURE_NAMES.join(",") };
    // --lpm (honest re-evaluation): the price of each swap is the marginal price after it, without fee ("lpm", log2
    // Q16, from the pool's own swap events: tools/dex_honest/augment.py); swaps without it are skipped. Adds fee_obs and lpx (log2 execution price, Q16).
    let lpm = args.iter().any(|a| a == "--lpm");
    if lpm {
        writeln!(w, "component,quote,state_version,t,tx,size,buy,lp,{names},target,next_n,fee_obs,lpx").unwrap();
    } else {
        writeln!(w, "component,quote,state_version,t,tx,size,buy,lp,{names},target,next_n").unwrap();
    }
    let (mut total, mut skipped) = (0, 0);
    for raw in raws {
        let comp = raw.rsplit('/').next().unwrap().trim_end_matches(".jsonl").to_string();
        // swaps per (base, quote) pair: (sv, t, tx, size, buy, lp)
        let mut pairs: BTreeMap<(String, String), Vec<(u64, i64, String, u128, bool, i64, (i64, i64))>> = BTreeMap::new();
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
            // the pool receives quote and pays base: the trader buys base
            let buy = dq > 0;
            let lp = if lpm {
                match v.get("lpm").and_then(|x| x.as_i64()) {
                    Some(x) => x,
                    None => {
                        skipped += 1;
                        continue;
                    }
                }
            } else {
                log_price(sq, sb)
            };
            let fee = v.get("fee").and_then(|x| x.as_i64()).unwrap_or(-1);
            pairs.entry((b.to_string(), q.to_string())).or_default().push((v["sv"].as_u64().unwrap(), v["t"].as_i64().unwrap(),
                v["tx"].as_str().unwrap_or("").to_string(), sq, buy, lp, (fee, log_price(sq, sb))));
        }
        for ((_b, q), sw) in pairs {
            if sw.len() < 200 {
                continue;
            }
            let mut f = DexFlow::default();
            let mut f2 = DexFlow2::default();
            let mut feats: Vec<Vec<i64>> = Vec::with_capacity(sw.len());
            for (_, t, _, size, buy, lp, _) in &sw {
                if v2 {
                    feats.push(f2.features(*t, *buy).to_vec());
                    f2.record(*t, *lp, *size, *buy);
                } else {
                    feats.push(f.features(*t, *size, *buy).to_vec());
                    f.record(*t, *lp, *size, *buy);
                }
            }
            // realized volatility of the next hour: returns of the swaps after i within 3600 s
            let mut j = 0;
            let mut acc: i64 = 0; // sum of |r_k| for k in (i, j)
            for i in 0..sw.len() {
                if j < i + 1 {
                    j = i + 1;
                    acc = 0;
                }
                while j < sw.len() && sw[j].1 <= sw[i].1 + 3600 {
                    acc += (sw[j].5 - sw[j - 1].5).abs().min(1 << 24);
                    j += 1;
                }
                let (sv, t, tx, size, buy, lp, (fee, lpx)) = &sw[i];
                let x: Vec<String> = feats[i].iter().map(|v| v.to_string()).collect();
                if lpm {
                    writeln!(w, "{comp},{q},{sv},{t},{tx},{size},{},{lp},{},{acc},{},{fee},{lpx}", *buy as u8, x.join(","), j - i - 1).unwrap();
                } else {
                    writeln!(w, "{comp},{q},{sv},{t},{tx},{size},{},{lp},{},{acc},{}", *buy as u8, x.join(","), j - i - 1).unwrap();
                }
                total += 1;
                // drop the first return of the window when i advances
                if i + 1 < j {
                    acc -= (sw[i + 1].5 - sw[i].5).abs().min(1 << 24);
                }
            }
        }
    }
    w.flush().unwrap();
    eprintln!("{total} swaps -> {out} ({skipped} swaps without a marginal price skipped)");
}

fn score(model: &str, inp: &str, out: &str) {
    let bytes = fs::read(model).unwrap();
    let m = Model::parse(&bytes).expect("model");
    let mut w = BufWriter::new(File::create(out).unwrap());
    for (i, line) in BufReader::new(File::open(inp).unwrap()).lines().enumerate() {
        let line = line.unwrap();
        if i == 0 {
            writeln!(w, "{line},score").unwrap();
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        let f: Vec<i64> = cols[8..8 + m.in_dim as usize].iter().map(|x| x.parse().unwrap()).collect();
        writeln!(w, "{line},{}", m.score(&f)).unwrap();
    }
    w.flush().unwrap();
}

fn main() {
    let a: Vec<String> = env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("fetch") => fetch(&a[2], &a[3], a.get(4).map(|x| x.parse().unwrap()).unwrap_or(usize::MAX)),
        Some("features") => features(&a[2..]),
        Some("score") => score(&a[2], &a[3], &a[4]),
        Some("dexfeatures") => dexfeatures(&a[2..]),
        Some("attack") => attack::vault_attack(&a[2..]),
        Some("dexattack") => attack::dex_attack(&a[2..]),
        Some("gbdtcheck") => {
            // check.csv: f0,...,f6,expected_score per line (header first)
            let g = gbdt::Gbdt::load(&a[2]);
            let (mut n, mut bad) = (0, 0);
            for (i, line) in BufReader::new(File::open(&a[3]).unwrap()).lines().enumerate() {
                if i == 0 {
                    continue;
                }
                let v: Vec<i64> = line.unwrap().split(',').map(|x| x.parse().unwrap()).collect();
                let (x, want) = (&v[..v.len() - 1], v[v.len() - 1] as i32);
                n += 1;
                if g.score(x) != want {
                    bad += 1;
                }
            }
            println!("gbdt {}: {n} rows, {bad} mismatches", a[2]);
        }
        _ => eprintln!("usage: guard-data fetch|features|score ..."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_time_and_decimals() {
        assert_eq!(unix("1970-01-01T00:00:00Z"), 0);
        assert_eq!(unix("2024-02-29T12:00:01.5Z"), 1709208001);
        assert_eq!(attos("1"), 10i128.pow(18));
        assert_eq!(attos("-0.5"), -5 * 10i128.pow(17));
        assert_eq!(attos("12.000000000000000001"), 12 * 10i128.pow(18) + 1);
    }

    /// The shipped models give, natively, the score the Python trainer wrote next to each row of its check file
    /// (5,000 real mainnet rows per model: features in columns 8.., `py_score` last).
    #[test]
    fn shipped_models_match_the_python_reference() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        for (model, check) in [("guard.tm01", "guard.check.csv"), ("dex2.tm01", "dex2.check.csv")] {
            let blob = fs::read(root.join(model)).unwrap();
            let m = Model::parse(&blob).unwrap();
            let (mut n, mut bad) = (0, 0);
            for line in BufReader::new(File::open(root.join(check)).unwrap()).lines().skip(1) {
                let line = line.unwrap();
                let cols: Vec<&str> = line.split(',').collect();
                let f: Vec<i64> = cols[8..8 + m.in_dim as usize].iter().map(|x| x.parse().unwrap()).collect();
                let want: i32 = cols[cols.len() - 1].parse().unwrap();
                n += 1;
                bad += (m.score(&f) != want) as usize;
            }
            assert!(n >= 5000 && bad == 0, "{model}: {bad} of {n} rows differ");
        }
    }
}
