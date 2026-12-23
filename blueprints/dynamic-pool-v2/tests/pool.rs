//! DynamicPoolV2 in the Radix Engine: scores identical to the native engine with the v2 features, the
//! same through the registry, and the two attacks of the attacker bench replayed on ledger: the fee no longer depends on the size
//! of the trade, and dust swaps do not lower it.
//! Run with: cargo test --release --test pool -- --nocapture
use radix_engine::transaction::TransactionReceipt;
use scrypto_test::prelude::*;
use tinymodel::dex::N_DEX2 as N_DEX;

type Sim = LedgerSimulator<NoExtension, InMemorySubstateDatabase>;

#[derive(ScryptoSbor, Clone, Debug, ManifestSbor)]
pub struct FeeConfig {
    pub model_id: Hash,
    pub registry: Option<ComponentAddress>,
    pub fee_min_ppm: u32,
    pub fee_max_ppm: u32,
    pub score_lo: i32,
    pub score_hi: i32,
}

#[derive(ScryptoSbor, Debug)]
struct SwapScored {
    score: i32,
    fee_ppm: u32,
    features: Vec<i64>,
    amount_in: Decimal,
    amount_out: Decimal,
    buy: bool,
}

fn exec_k(r: &TransactionReceipt) -> f64 {
    r.fee_summary.total_execution_cost_units_consumed as f64 / 1e3
}

fn royalty_xrd(r: &TransactionReceipt) -> Decimal {
    r.fee_summary.total_royalty_cost_in_xrd
}

/// The trained model if it exists (../../models/dex2.tm01), else a random one of 7 inputs.
fn model() -> Vec<u8> {
    if let Ok(b) = std::fs::read("../../models/dex2.tm01") {
        return b;
    }
    let mut s = 7u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut v = b"TM01".to_vec();
    v.extend([N_DEX as u8, 3]);
    for _ in 0..N_DEX {
        v.extend(0i64.to_le_bytes());
        v.extend(1i32.to_le_bytes());
        v.push(8);
    }
    let mut inp = N_DEX;
    for (k, out) in [16usize, 16, 1].into_iter().enumerate() {
        let last = k == 2;
        v.extend([out as u8, (!last) as u8, if last { 0 } else { 10 }]);
        v.extend(1i32.to_le_bytes());
        for _ in 0..out {
            v.extend(((rnd() % 2001) as i32 - 1000).to_le_bytes());
        }
        v.extend((0..out * inp).map(|_| (rnd() % 255) as u8 ^ 0x80));
        inp = out;
    }
    v
}

struct Env {
    sim: Sim,
    pk: Secp256k1PublicKey,
    acc: ComponentAddress,
    tok: ResourceAddress,
}

impl Env {
    fn sig(&self) -> Vec<NonFungibleGlobalId> {
        vec![NonFungibleGlobalId::from_public_key(self.pk)]
    }
    fn advance(&mut self, secs: i64) {
        let round = self.sim.get_consensus_manager_state().round;
        let t = self.sim.get_current_time(TimePrecision::Second).seconds_since_unix_epoch * 1000 + secs * 1000;
        self.sim.advance_to_round_at_timestamp(Round::of(round.number() + 1), t).expect_commit_success();
    }
    fn pool(&mut self, pkg: PackageAddress, model: &[u8], cfg: FeeConfig) -> ComponentAddress {
        let owner = rule!(require(NonFungibleGlobalId::from_public_key(self.pk)));
        let m = ManifestBuilder::new().lock_fee(self.acc, 50)
            .withdraw_from_account(self.acc, self.tok, 2_000).withdraw_from_account(self.acc, XRD, 2_000)
            .take_all_from_worktop(self.tok, "b").take_all_from_worktop(XRD, "q")
            .call_function_with_name_lookup(pkg, "DynamicPoolV2", "instantiate", |l| (l.bucket("b"), l.bucket("q"), model.to_vec(), cfg, owner))
            .deposit_entire_worktop(self.acc).build();
        let r = self.sim.execute_manifest(m, self.sig());
        println!("instantiate pool: {:.0} k", exec_k(&r));
        r.expect_commit_success().new_component_addresses()[0]
    }
    fn quote(&mut self, pool: ComponentAddress, buy: bool) -> (i32, u32) {
        let r = self.sim.execute_manifest(ManifestBuilder::new().lock_fee(self.acc, 20).call_method(pool, "quote_fee", manifest_args!(buy)).build(), self.sig());
        r.expect_commit_success().output(1)
    }
    fn swap(&mut self, pool: ComponentAddress, buy: bool, amount: Decimal) -> (TransactionReceipt, SwapScored) {
        let res = if buy { XRD } else { self.tok };
        let m = ManifestBuilder::new().lock_fee(self.acc, 20).withdraw_from_account(self.acc, res, amount)
            .take_all_from_worktop(res, "i").call_method_with_name_lookup(pool, "swap", |l| (l.bucket("i"),))
            .deposit_entire_worktop(self.acc).build();
        let r = self.sim.execute_manifest(m, self.sig());
        let ev = r.expect_commit_success().application_events.iter().find(|e| e.0 .1 == "SwapScored").map(|e| scrypto_decode(&e.1).unwrap()).unwrap();
        (r, ev)
    }
}

#[test]
fn v2_native_registry_and_attacks() {
    let mut sim: Sim = LedgerSimulatorBuilder::new().with_cost_breakdown().without_kernel_trace().build();
    let (pk, _sk, acc) = sim.new_allocated_account();
    let tok = sim.create_fungible_resource(dec!(1_000_000), 18, acc);
    let mut env = Env { sim, pk, acc, tok };
    env.advance(1000);

    let reg_pkg = env.sim.compile_and_publish("../model-registry");
    let pool_pkg = env.sim.compile_and_publish(".");
    let owner = rule!(require(NonFungibleGlobalId::from_public_key(pk)));
    let r = env.sim.execute_manifest(
        ManifestBuilder::new().lock_fee(acc, 50).call_function(reg_pkg, "ModelRegistry", "instantiate", manifest_args!(owner, dec!("0.05"))).build(),
        env.sig(),
    );
    let registry = r.expect_commit_success().new_component_addresses()[0];
    let m = model();
    let native = tinymodel::Model::parse(&m).unwrap();
    let r = env.sim.execute_manifest(
        ManifestBuilder::new().lock_fee(acc, 50).call_method(registry, "publish", manifest_args!(m.clone(), "dex-vol-v2-16x16".to_string())).build(),
        env.sig(),
    );
    let model_id: Hash = r.expect_commit_success().output(1);
    let cfg = |registry: Option<ComponentAddress>| FeeConfig { model_id, registry, fee_min_ppm: 500, fee_max_ppm: 10_000, score_lo: 8730, score_hi: 29008 };
    let emb = env.pool(pool_pkg, &m, cfg(None));
    let viar = env.pool(pool_pkg, &[], cfg(Some(registry)));

    let trades = [(true, 50), (false, 40), (true, 200), (true, 30), (false, 500), (true, 10), (false, 60), (true, 800), (false, 20), (true, 45)];
    let (mut ce, mut cr) = (0.0, 0.0);
    for (i, (buy, x)) in trades.iter().enumerate() {
        env.advance(30 + 47 * i as i64);
        let (re, ee) = env.swap(emb, *buy, Decimal::from(*x));
        let (rr, er) = env.swap(viar, *buy, Decimal::from(*x));
        let f: [i64; N_DEX] = ee.features.clone().try_into().unwrap();
        assert_eq!(ee.score, native.score(&f), "ledger and native scores differ");
        assert_eq!((ee.score, ee.fee_ppm, ee.amount_out), (er.score, er.fee_ppm, er.amount_out), "embedded and registry differ");
        println!("swap {i}: buy {buy:<5} in {x:>4}  score {:>6} fee {:>5} ppm  embedded {:.0} k, via registry {:.0} k",
            ee.score, ee.fee_ppm, exec_k(&re), exec_k(&rr));
        ce += exec_k(&re);
        cr += exec_k(&rr);
    }
    let n = trades.len() as f64;
    println!("mean swap v2: embedded {:.0} k, via registry {:.0} k (+{:.0} k)", ce / n, cr / n, (cr - ce) / n);

    // attack 1, splitting: the quoted fee is the same whatever the size; a trade of 1 and of 1000 pay the same rate now
    env.advance(120);
    let q = env.quote(emb, true);
    let (_, small) = env.swap(emb, true, dec!(1));
    assert_eq!(small.fee_ppm, q.1, "fee of a tiny trade = quoted fee");
    println!("split: quoted {} ppm, a swap of 1 paid {} ppm", q.1, small.fee_ppm);

    // attack 2, dust: 30 swaps of 0.01 in a row do not lower the fee of the next trade. First let the volatility
    // cool until the fee is inside its range (not stuck at the maximum), so that a drop would show.
    let mut before = env.quote(emb, true).1;
    let mut waited = 0;
    while before > 9_000 && waited < 48 {
        env.advance(1800);
        waited += 1;
        before = env.quote(emb, true).1;
    }
    println!("fee after {:.1} h quiet: {before} ppm", waited as f64 / 2.0);
    assert!(before < 9_000, "fee did not come down from its maximum");
    for _ in 0..30 {
        env.advance(2);
        env.swap(emb, false, dec!("0.01"));
    }
    let after = env.quote(emb, true).1;
    println!("dust: fee before {before} ppm, after 30 dust swaps {after} ppm");
    assert!(after + 50 >= before, "dust swaps lowered the fee by more than 50 ppm");
}
