//! GuardedVault in the Radix Engine: deposits, a normal withdrawal, a held one released after the hold,
//! a held one cancelled by the guardian, refusals, the cost of the firewall, and (if the trained model
//! exists, ../../models/guard.tm01) bit-exact scores against the native tinymodel.
//! Run with: cargo test --release --test vault -- --nocapture
use radix_engine::transaction::TransactionReceipt;
use scrypto_test::prelude::*;
use tinymodel::flow::N_FEATURES;

type Sim = LedgerSimulator<NoExtension, InMemorySubstateDatabase>;

struct Acc {
    pk: Secp256k1PublicKey,
    addr: ComponentAddress,
}

fn sig(a: &Acc) -> Vec<NonFungibleGlobalId> {
    vec![NonFungibleGlobalId::from_public_key(a.pk)]
}

fn exec_k(r: &TransactionReceipt) -> f64 {
    r.fee_summary.total_execution_cost_units_consumed as f64 / 1e3
}

fn fails(r: &TransactionReceipt, needle: &str) {
    let why = match &r.result {
        TransactionResult::Commit(c) => match &c.outcome {
            TransactionOutcome::Failure(e) => format!("{e:?}"),
            TransactionOutcome::Success(_) => panic!("expected failure '{needle}', got success"),
        },
        other => format!("{other:?}"),
    };
    assert!(why.contains(needle), "expected '{needle}', got {}", &why[..why.len().min(300)]);
}

fn events<T: ScryptoDecode>(r: &TransactionReceipt, name: &str) -> Vec<T> {
    r.expect_commit_success().application_events.iter().filter(|e| e.0 .1 == name).map(|e| scrypto_decode(&e.1).unwrap()).collect()
}

#[derive(ScryptoSbor, Debug)]
struct WithdrawalScored {
    amount: Decimal,
    score: i32,
    features: Vec<i64>,
    drawdown_ppm: i64,
    held: bool,
}

#[derive(ScryptoSbor, Debug)]
struct WithdrawalHeld {
    id: u64,
    amount: Decimal,
    score: i32,
    release_at: i64,
}

/// Hand-made model: score = 4096 * clamp((out_1h_frac + 850) / 8): positive (held) when the outflow of
/// the last hour exceeds ~10 % of the balance (log2(0.1) * 256 = -850).
fn rule_model() -> Vec<u8> {
    let mut v = b"TM01".to_vec();
    v.extend([N_FEATURES as u8, 1]);
    for i in 0..N_FEATURES {
        let (off, mul, sh): (i64, i32, u8) = if i == 2 { (-850, 1, 3) } else { (0, 0, 0) };
        v.extend(off.to_le_bytes());
        v.extend(mul.to_le_bytes());
        v.push(sh);
    }
    v.extend([1, 0, 0]);
    v.extend(4096i32.to_le_bytes());
    v.extend(0i32.to_le_bytes());
    v.extend((0..N_FEATURES).map(|i| (i == 2) as u8));
    v
}

struct Env {
    sim: Sim,
    comp: ComponentAddress,
    shares: ResourceAddress,
    tickets: ResourceAddress,
}

impl Env {
    fn call(&mut self, who: &Acc, method: &str, args: impl ResolvableArguments) -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).call_method(self.comp, method, args).deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, sig(who))
    }
    fn deposit(&mut self, who: &Acc, amount: Decimal) -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).withdraw_from_account(who.addr, XRD, amount)
            .take_all_from_worktop(XRD, "b").call_method_with_name_lookup(self.comp, "deposit", |l| (l.bucket("b"),))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, sig(who))
    }
    fn withdraw(&mut self, who: &Acc, shares: Decimal) -> TransactionReceipt {
        let s = self.shares;
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).withdraw_from_account(who.addr, s, shares)
            .take_all_from_worktop(s, "b").call_method_with_name_lookup(self.comp, "withdraw", |l| (l.bucket("b"),))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, sig(who))
    }
    fn claim(&mut self, who: &Acc) -> TransactionReceipt {
        let t = self.tickets;
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).withdraw_from_account(who.addr, t, 1)
            .take_all_from_worktop(t, "b").call_method_with_name_lookup(self.comp, "claim", |l| (l.bucket("b"),))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, sig(who))
    }
    fn bal(&mut self, who: &Acc, r: ResourceAddress) -> Decimal {
        self.sim.get_component_balance(who.addr, r)
    }
    fn advance(&mut self, secs: i64) {
        let round = self.sim.get_consensus_manager_state().round;
        let t = self.sim.get_current_time(TimePrecision::Second).seconds_since_unix_epoch * 1000 + secs * 1000;
        self.sim.advance_to_round_at_timestamp(Round::of(round.number() + 1), t).expect_commit_success();
    }
}

const HOLD: i64 = 3600;

const NO_DRAIN_LIMIT: i64 = 1_000_000;

fn deploy(model: Vec<u8>, threshold: i32, frac_limit: i64) -> (Env, Acc, Acc, Acc) {
    deploy2(model, threshold, frac_limit, NO_DRAIN_LIMIT)
}

fn deploy2(model: Vec<u8>, threshold: i32, frac_limit: i64, drain_limit_ppm: i64) -> (Env, Acc, Acc, Acc) {
    let mut sim: Sim = LedgerSimulatorBuilder::new().with_cost_breakdown().without_kernel_trace().build();
    let mk = |sim: &mut Sim| {
        let (pk, _sk, addr) = sim.new_allocated_account();
        Acc { pk, addr }
    };
    let (owner, guardian, alice) = (mk(&mut sim), mk(&mut sim), mk(&mut sim));
    let r = sim.try_publish_package(Compile::compile(".", CompileProfile::Standard));
    let pkg = r.expect_commit_success().new_package_addresses()[0];
    let owner_rule = rule!(require(NonFungibleGlobalId::from_public_key(owner.pk)));
    let guard_rule = rule!(require(NonFungibleGlobalId::from_public_key(guardian.pk)));
    let m = ManifestBuilder::new().lock_fee(owner.addr, 50)
        .call_function(pkg, "GuardedVault", "instantiate", manifest_args!(XRD, model, threshold, frac_limit, drain_limit_ppm, HOLD, owner_rule, guard_rule))
        .build();
    let r = sim.execute_manifest(m, sig(&owner));
    println!("instantiate: {:.0} k exec units", exec_k(&r));
    let c = r.expect_commit_success();
    let comp = c.new_component_addresses()[0];
    let res = c.new_resource_addresses();
    let env = Env { sim, comp, shares: res[0], tickets: res[1] };
    (env, owner, guardian, alice)
}

#[test]
fn hold_claim_cancel_and_cost() {
    let (mut env, owner, guardian, alice) = deploy(rule_model(), 0, i64::MAX);
    env.advance(1000);
    let r = env.deposit(&alice, dec!(5000));
    println!("deposit: {:.0} k", exec_k(&r));
    r.expect_commit_success();
    assert_eq!(env.bal(&alice, env.shares), dec!(5000));

    // 2 % of the balance: paid at once
    let before = env.bal(&alice, XRD);
    let r = env.withdraw(&alice, dec!(100));
    let s: Vec<WithdrawalScored> = events(&r, "WithdrawalScored");
    println!("normal withdraw: {:.0} k exec units, score {}, features {:?}", exec_k(&r), s[0].score, s[0].features);
    assert!(!s[0].held && s[0].score <= 0);
    assert!(env.bal(&alice, XRD) > before + dec!(99));

    // another 40 % within the hour: held, ticket instead of funds
    let r = env.withdraw(&alice, dec!(2000));
    let h: Vec<WithdrawalHeld> = events(&r, "WithdrawalHeld");
    println!("held withdraw: {:.0} k, score {}", exec_k(&r), h[0].score);
    assert_eq!(h[0].amount, dec!(2000));
    assert_eq!(env.bal(&alice, env.tickets), dec!(1));
    fails(&env.claim(&alice), "still held");
    env.advance(HOLD + 5);
    let before = env.bal(&alice, XRD);
    env.claim(&alice).expect_commit_success();
    assert!(env.bal(&alice, XRD) > before + dec!(1999));
    assert_eq!(env.bal(&alice, env.tickets), dec!(0));

    // a held withdrawal cancelled by the guardian: funds back in the vault, shares to the guardian
    let r = env.withdraw(&alice, dec!(2500));
    let id = events::<WithdrawalHeld>(&r, "WithdrawalHeld")[0].id;
    fails(&env.call(&alice, "cancel", manifest_args!(id)), "Unauthorized");
    env.call(&guardian, "cancel", manifest_args!(id)).expect_commit_success();
    assert!(env.bal(&guardian, env.shares) > dec!(2499));
    env.advance(HOLD + 5);
    fails(&env.claim(&alice), "hold cancelled");

    // only the owner changes the model
    fails(&env.call(&alice, "set_model", manifest_args!(rule_model(), 0i32, 0i64, NO_DRAIN_LIMIT)), "Unauthorized");
    fails(&env.call(&owner, "set_model", manifest_args!(b"TM01".to_vec(), 0i32, 0i64, NO_DRAIN_LIMIT)), "invalid TM01");

    // the plain rule: with the model off, holding any withdrawal above half of the balance (log2 0.5 = -256)
    let never = rule_model().iter().enumerate().map(|(i, b)| if i == rule_model().len() - 6 { 0 } else { *b }).collect::<Vec<u8>>();
    env.call(&owner, "set_model", manifest_args!(never, 0i32, -256i64, NO_DRAIN_LIMIT)).expect_commit_success();
    env.advance(48 * 3600);
    // the vault now holds ~2900 XRD; the guardian owns 2500 shares
    let r = env.withdraw(&guardian, dec!(300));
    assert!(!events::<WithdrawalScored>(&r, "WithdrawalScored")[0].held, "~10 % passes");
    let r = env.withdraw(&guardian, dec!(2000));
    assert!(events::<WithdrawalScored>(&r, "WithdrawalScored")[0].held, "~77 % is held by the rule");

    // cost of the model alone: preview (features + score) against info
    let ri = env.call(&alice, "info", manifest_args!());
    let rp = env.call(&alice, "preview", manifest_args!(dec!(10)));
    println!("info {:.0} k, preview {:.0} k -> features + model ~ {:.0} k exec units", exec_k(&ri), exec_k(&rp),
        exec_k(&rp) - exec_k(&ri));
    let bd = |r: &TransactionReceipt| r.fee_details.as_ref().unwrap().execution_cost_breakdown.clone();
    let (bi, bp) = (bd(&ri), bd(&rp));
    let mut diff: Vec<(String, i64)> = bp.iter().map(|(k, v)| (k.clone(), *v as i64 - *bi.get(k).unwrap_or(&0) as i64)).collect();
    diff.sort_by_key(|d| -d.1.abs());
    for (k, v) in diff.iter().take(12) {
        println!("  preview - info: {k:<40} {:>8.1} k", *v as f64 / 1e3);
    }
    // the model alone, natively counted: multiply-adds of the hand model
    let rw = env.withdraw(&alice, dec!(1));
    let mut b: Vec<_> = bd(&rw).into_iter().collect();
    b.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (k, v) in b.iter().take(8) {
        println!("  withdraw: {k:<40} {:>8.1} k", *v as f64 / 1e3);
    }
}

/// Random TM01 model with the given hidden widths (deterministic LCG weights), 8 inputs, 1 output.
fn random_model(hidden: &[usize], seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut v = b"TM01".to_vec();
    v.extend([N_FEATURES as u8, hidden.len() as u8 + 1]);
    for _ in 0..N_FEATURES {
        v.extend(0i64.to_le_bytes());
        v.extend(1i32.to_le_bytes());
        v.push(4);
    }
    let mut inp = N_FEATURES;
    for (k, &out) in hidden.iter().chain([1usize].iter()).enumerate() {
        let last = k == hidden.len();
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

/// The other half of the size curve: what a model costs on ledger as it grows, up to the TinyModel
/// maximum (128 wide, 4 layers). Scores must match the native engine at every size.
#[test]
fn cost_vs_model_size() {
    let (mut env, owner, _guardian, alice) = deploy(rule_model(), i32::MAX, i64::MAX);
    env.advance(1000);
    env.deposit(&alice, dec!(9000)).expect_commit_success();
    let base_i = exec_k(&env.call(&alice, "info", manifest_args!()));
    let base_p = exec_k(&env.call(&alice, "preview", manifest_args!(dec!(10))));
    println!("hand rule model: info {base_i:.0} k, preview {base_p:.0} k");
    println!("{:<22} {:>7} {:>7} {:>9} {:>9} {:>9} {:>10} {:>9}", "hidden", "bytes", "MACs", "info k", "preview k", "model k", "withdraw k", "deposit k");
    let archs: [&[usize]; 9] = [&[], &[16, 16], &[32, 32], &[64], &[64, 64], &[128], &[128, 128], &[128, 128, 128], &[64, 64, 64]];
    for (i, h) in archs.iter().enumerate() {
        let m = random_model(h, 7 + i as u64);
        let native = tinymodel::Model::parse(&m).unwrap();
        let macs: usize = {
            let mut inp = N_FEATURES;
            h.iter().chain([1usize].iter()).map(|&o| { let x = o * inp; inp = o; x }).sum()
        };
        env.call(&owner, "set_model", manifest_args!(m.clone(), i32::MAX, i64::MAX, NO_DRAIN_LIMIT)).expect_commit_success();
        let ri = exec_k(&env.call(&alice, "info", manifest_args!()));
        let rp = exec_k(&env.call(&alice, "preview", manifest_args!(dec!(10))));
        env.advance(60);
        let rw = env.withdraw(&alice, dec!(10));
        let s: Vec<WithdrawalScored> = events(&rw, "WithdrawalScored");
        let f: [i64; N_FEATURES] = s[0].features.clone().try_into().unwrap();
        assert_eq!(s[0].score, native.score(&f), "ledger and native scores differ at {h:?}");
        let rd = exec_k(&env.deposit(&alice, dec!(10)));
        println!("{:<22} {:>7} {:>7} {:>9.0} {:>9.0} {:>9.0} {:>10.0} {:>9.0}", format!("{h:?}"), m.len(), macs, ri, rp,
            rp - ri - (base_p - base_i), exec_k(&rw), rd);
    }
}

#[test]
fn trained_model_is_bit_exact() {
    let Ok(blob) = std::fs::read("../../models/guard.tm01") else {
        println!("no trained model yet: skipped");
        return;
    };
    let native = tinymodel::Model::parse(&blob).unwrap();
    let (mut env, _owner, _guardian, alice) = deploy(blob.clone(), i32::MAX, i64::MAX);
    env.advance(1000);
    env.deposit(&alice, dec!(9000)).expect_commit_success();
    let mut n = 0;
    for (i, sh) in [1, 5, 30, 300, 900, 50, 2000, 3, 1500].iter().enumerate() {
        env.advance(7 + 400 * i as i64);
        let r = env.withdraw(&alice, Decimal::from(*sh));
        let s: Vec<WithdrawalScored> = events(&r, "WithdrawalScored");
        let f: [i64; N_FEATURES] = s[0].features.clone().try_into().unwrap();
        assert_eq!(s[0].score, native.score(&f), "ledger and native scores differ");
        println!("withdraw {sh:>5}: {:.0} k exec units, score {:>7}, features {:?}", exec_k(&r), s[0].score, f);
        n += 1;
    }
    println!("{n} scores identical on and off ledger ({} bytes model)", blob.len());
}

/// v2: the gradual drain that passed on Stokenet (6 x 130 every 20 s from ~2000) is held by the drawdown
/// guard, while deposits and withdrawals that roughly balance (normal turnover) keep passing, and so is a drain of
/// fresh deposits.
#[test]
fn drawdown_holds_gradual_drain() {
    // model and per-withdrawal rule off: only the cumulative guard, 25 % net in 24 h
    let (mut env, _owner, _guardian, alice) = deploy2(rule_model(), i32::MAX, i64::MAX, 250_000);
    env.advance(1000);
    env.deposit(&alice, dec!(2000)).expect_commit_success();
    // normal turnover: 300 out, 300 in, four times
    for _ in 0..4 {
        env.advance(600);
        let r = env.withdraw(&alice, dec!(300));
        assert!(!events::<WithdrawalScored>(&r, "WithdrawalScored")[0].held, "balanced turnover passes");
        env.deposit(&alice, dec!(300)).expect_commit_success();
    }
    // a day later the deposits above have left the 24 h window
    env.advance(25 * 3600);
    let mut held_at = None;
    for i in 0..6 {
        env.advance(20);
        let r = env.withdraw(&alice, dec!(130));
        let s = &events::<WithdrawalScored>(&r, "WithdrawalScored")[0];
        println!("gradual {i}: drawdown {} ppm, held {}", s.drawdown_ppm, s.held);
        if s.held && held_at.is_none() {
            held_at = Some(i);
        }
    }
    assert_eq!(held_at, Some(3), "the 4th withdrawal of 130 takes the drawdown over 25 %");

    // fresh deposits: a day later someone deposits 3 000; an hour later 1 000 leave at once (rule and model off).
    // The net drain would be negative (more in than out); the drawdown from the new peak is ~22 %, the next 300 ~28 %.
    env.advance(25 * 3600);
    env.deposit(&alice, dec!(3000)).expect_commit_success();
    env.advance(3600);
    let r = env.withdraw(&alice, dec!(1000));
    let s = &events::<WithdrawalScored>(&r, "WithdrawalScored")[0];
    println!("fresh deposits: 1000 out, drawdown {} ppm, held {}", s.drawdown_ppm, s.held);
    assert!(!s.held);
    let r = env.withdraw(&alice, dec!(300));
    let s = &events::<WithdrawalScored>(&r, "WithdrawalScored")[0];
    println!("fresh deposits: +300 out, drawdown {} ppm, held {}", s.drawdown_ppm, s.held);
    assert!(s.held, "draining fresh deposits is held");
}
