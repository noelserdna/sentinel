//! GuardedVault: a share vault whose withdrawals pass through a TinyModel firewall.
//!
//! Anyone deposits the guarded resource and receives shares; burning shares withdraws a pro-rata
//! amount. Every withdrawal is scored by a tiny integer model that reads the vault's own flow
//! statistics (`tinymodel::flow`). Below the threshold the funds are returned at once. Above it the
//! withdrawal is not refused but **held**: the funds move to a separate vault, the caller gets a claim
//! ticket (non-fungible), and `claim` releases them after `hold_secs` unless the guardian cancels first
//! (the funds go back to the vault and the matching shares to the guardian, to settle off ledger).
//! A wrong alarm costs a delay; a right one stops a drain before it completes. The model is a guard
//! rail, not the only key.
//!
//! A withdrawal is held if the model score exceeds `threshold` OR the plain rule fires: the amount is
//! larger than a share of the balance (`frac_limit`, log2 Q8 of amount / balance; `i64::MAX` disables it).
//! The rule catches the obvious one-shot drain, the model the gradual ones (measured on mainnet data).
//!
//! v2: a third, cumulative guard. A withdrawal is also held when the **drawdown** of the balance from its
//! hourly peak of the last 24 h (this withdrawal included) exceeds `drain_limit_ppm` (`Flow::drawdown_ppm`). The attacker bench
//! showed that an attacker who knows the weights splits a drain into withdrawals that each pass any per-withdrawal
//! classifier; normal turnover is replenished by deposits, a drain is not. With rule and model, calibrated per vault
//! (quantile 99.5 % of its own history) it raised the median time to drain 90 % from ~1 min to ~2 days at ~4.7 % false
//! alarms on mainnet data; unlike the net drain it also protects deposits made inside the window, and a flash deposit
//! does not widen it. It only buys time for what lies beyond the limit: calibrated limits are high (median ~68 % a day).
//! `1_000_000` disables it.
//! The model is public (`model`, `model_id` = Blake2b-256 of the TM01 bytes) and only the owner can
//! replace it or change the thresholds, with an event. Scores are integers (logit in Q12).
use scrypto::prelude::*;
use num_traits::ToPrimitive;
use tinymodel::flow::{Flow, N_FEATURES};
use tinymodel::Model;

#[derive(ScryptoSbor, Clone, Debug)]
pub struct FlowState {
    pub out: Vec<u128>,
    pub inn: Vec<u128>,
    pub cnt: Vec<u32>,
    pub hour: i64,
    pub cur: u8,
    pub ema_amt: u128,
    pub ema_cnt_q8: i64,
    pub last_t: i64,
    pub n: u64,
    pub started: bool,
}

impl From<&Flow> for FlowState {
    fn from(f: &Flow) -> Self {
        FlowState {
            out: f.out.to_vec(), inn: f.inn.to_vec(), cnt: f.cnt.to_vec(), hour: f.hour, cur: f.cur,
            ema_amt: f.ema_amt, ema_cnt_q8: f.ema_cnt_q8, last_t: f.last_t, n: f.n, started: f.started,
        }
    }
}

impl From<&FlowState> for Flow {
    fn from(s: &FlowState) -> Self {
        Flow {
            out: s.out.clone().try_into().unwrap(), inn: s.inn.clone().try_into().unwrap(),
            cnt: s.cnt.clone().try_into().unwrap(), hour: s.hour, cur: s.cur, ema_amt: s.ema_amt,
            ema_cnt_q8: s.ema_cnt_q8, last_t: s.last_t, n: s.n, started: s.started,
        }
    }
}

#[derive(ScryptoSbor, Clone, Debug)]
pub struct Held {
    pub amount: Decimal,
    pub release_at: i64,
    pub score: i32,
}

#[derive(ScryptoSbor, NonFungibleData)]
pub struct ClaimTicket {
    pub amount: Decimal,
    pub release_at: i64,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct WithdrawalScored {
    pub amount: Decimal,
    pub score: i32,
    pub features: Vec<i64>,
    pub drawdown_ppm: i64,
    pub held: bool,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct WithdrawalHeld {
    pub id: u64,
    pub amount: Decimal,
    pub score: i32,
    pub release_at: i64,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct HeldResolved {
    pub id: u64,
    pub released: bool,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct ModelChanged {
    pub model_id: Hash,
    pub threshold: i32,
    pub frac_limit: i64,
    pub drain_limit_ppm: i64,
}

fn attos(d: Decimal) -> u128 {
    d.attos().to_u128().expect("amount out of range")
}

fn now() -> i64 {
    Clock::current_time_rounded_to_seconds().seconds_since_unix_epoch
}

#[blueprint]
#[events(WithdrawalScored, WithdrawalHeld, HeldResolved, ModelChanged)]
mod guarded_vault {
    enable_method_auth! {
        roles { guardian => updatable_by: [OWNER]; },
        methods {
            deposit => PUBLIC;
            withdraw => PUBLIC;
            claim => PUBLIC;
            preview => PUBLIC;
            info => PUBLIC;
            cancel => restrict_to: [guardian];
            set_model => restrict_to: [OWNER];
        }
    }

    struct GuardedVault {
        funds: Vault,
        held: Vault,
        shares: FungibleResourceManager,
        tickets: NonFungibleResourceManager,
        flow: FlowState,
        /// The TM01 bytes live in a key-value store (key 0), not in the component state, so that only the
        /// methods that score (withdraw, preview) load them: deposits and info do not pay for the model size.
        model: KeyValueStore<u8, Vec<u8>>,
        model_id: Hash,
        threshold: i32,
        frac_limit: i64,
        drain_limit_ppm: i64,
        hold_secs: i64,
        holds: KeyValueStore<u64, Held>,
        next_hold: u64,
    }

    impl GuardedVault {
        pub fn instantiate(
            resource: ResourceAddress,
            model: Vec<u8>,
            threshold: i32,
            frac_limit: i64,
            drain_limit_ppm: i64,
            hold_secs: i64,
            owner: AccessRule,
            guardian: AccessRule,
        ) -> Global<GuardedVault> {
            assert!(Model::parse(&model).expect("invalid TM01 model").in_dim == N_FEATURES, "model must read the flow features");
            assert!(hold_secs >= 0, "hold_secs");
            let (reservation, me) = Runtime::allocate_component_address(GuardedVault::blueprint_id());
            let shares = ResourceBuilder::new_fungible(OwnerRole::None)
                .divisibility(DIVISIBILITY_MAXIMUM)
                .metadata(metadata! { init { "name" => "Guarded vault share", locked; } })
                .mint_roles(mint_roles! { minter => rule!(require(global_caller(me))); minter_updater => rule!(deny_all); })
                .burn_roles(burn_roles! { burner => rule!(require(global_caller(me))); burner_updater => rule!(deny_all); })
                .create_with_no_initial_supply();
            let tickets = ResourceBuilder::new_integer_non_fungible::<ClaimTicket>(OwnerRole::None)
                .metadata(metadata! { init { "name" => "Guarded vault claim ticket", locked; } })
                .mint_roles(mint_roles! { minter => rule!(require(global_caller(me))); minter_updater => rule!(deny_all); })
                .burn_roles(burn_roles! { burner => rule!(require(global_caller(me))); burner_updater => rule!(deny_all); })
                .create_with_no_initial_supply();
            let model_id = CryptoUtils::blake2b_256_hash(&model);
            let store = KeyValueStore::new();
            store.insert(0u8, model);
            Runtime::emit_event(ModelChanged { model_id, threshold, frac_limit, drain_limit_ppm });
            Self {
                funds: Vault::new(resource),
                held: Vault::new(resource),
                shares,
                tickets,
                flow: (&Flow::default()).into(),
                model: store,
                model_id,
                threshold,
                frac_limit,
                drain_limit_ppm,
                hold_secs,
                holds: KeyValueStore::new(),
                next_hold: 0,
            }
            .instantiate()
            .prepare_to_globalize(OwnerRole::Fixed(owner))
            .roles(roles! { guardian => guardian; })
            .with_address(reservation)
            .globalize()
        }

        /// Deposit the guarded resource; returns shares.
        pub fn deposit(&mut self, funds: Bucket) -> Bucket {
            let amount = funds.amount();
            assert!(amount.is_positive(), "empty deposit");
            let supply = self.shares.total_supply().unwrap();
            let balance = self.funds.amount();
            let minted = if supply.is_zero() || balance.is_zero() { amount } else { amount * supply / balance };
            let mut f: Flow = (&self.flow).into();
            f.deposit(now(), attos(amount));
            self.flow = (&f).into();
            self.funds.put(funds);
            self.shares.mint(minted).into()
        }

        /// Burn shares and withdraw the pro-rata amount. Returns the funds, or a claim ticket if the
        /// firewall holds the withdrawal.
        pub fn withdraw(&mut self, shares: Bucket) -> Bucket {
            assert!(shares.resource_address() == self.shares.address(), "not a share");
            let supply = self.shares.total_supply().unwrap();
            let balance = self.funds.amount();
            let amount = shares.amount() * balance / supply;
            shares.burn();
            assert!(amount.is_positive(), "nothing to withdraw");
            let t = now();
            let mut f: Flow = (&self.flow).into();
            let x = f.features(t, attos(amount), attos(balance));
            let score = Model::parse(&self.model.get(&0).unwrap()).unwrap().score(&x);
            let drawdown_ppm = f.drawdown_ppm(t, attos(amount), attos(balance));
            let held = score > self.threshold || x[0] > self.frac_limit || drawdown_ppm > self.drain_limit_ppm;
            f.withdraw(t, attos(amount));
            self.flow = (&f).into();
            Runtime::emit_event(WithdrawalScored { amount, score, features: x.to_vec(), drawdown_ppm, held });
            let out = self.funds.take(amount);
            if !held {
                return out;
            }
            let id = self.next_hold;
            self.next_hold += 1;
            let release_at = t + self.hold_secs;
            self.held.put(out);
            self.holds.insert(id, Held { amount, release_at, score });
            Runtime::emit_event(WithdrawalHeld { id, amount, score, release_at });
            self.tickets.mint_non_fungible(&NonFungibleLocalId::integer(id), ClaimTicket { amount, release_at }).into()
        }

        /// Release a held withdrawal with its ticket, once the hold has passed and if not cancelled.
        pub fn claim(&mut self, ticket: Bucket) -> Bucket {
            assert!(ticket.resource_address() == self.tickets.address() && ticket.amount() == dec!(1), "one ticket");
            let id = match ticket.as_non_fungible().non_fungible_local_id() {
                NonFungibleLocalId::Integer(i) => i.value(),
                _ => panic!("ticket id"),
            };
            let h = self.holds.get(&id).map(|h| h.clone()).expect("hold cancelled");
            assert!(now() >= h.release_at, "still held");
            ticket.burn();
            self.holds.remove(&id);
            Runtime::emit_event(HeldResolved { id, released: true });
            self.held.take(h.amount)
        }

        /// Guardian: cancel a hold and return the funds to the vault (shares are minted back to the guardian
        /// for off-ledger resolution with the depositor).
        pub fn cancel(&mut self, id: u64) -> Bucket {
            let h = self.holds.get(&id).map(|h| h.clone()).expect("no such hold");
            self.holds.remove(&id);
            let supply = self.shares.total_supply().unwrap();
            let balance = self.funds.amount();
            let minted = if supply.is_zero() || balance.is_zero() { h.amount } else { h.amount * supply / balance };
            self.funds.put(self.held.take(h.amount));
            // the funds came back: record them as an inflow so the net drain of the window stays exact
            let mut f: Flow = (&self.flow).into();
            f.deposit(now(), attos(h.amount));
            self.flow = (&f).into();
            Runtime::emit_event(HeldResolved { id, released: false });
            self.shares.mint(minted).into()
        }

        /// Score a hypothetical withdrawal of `amount` now, without changing anything.
        pub fn preview(&self, amount: Decimal) -> (i32, Vec<i64>) {
            let f: Flow = (&self.flow).into();
            let x = f.features(now(), attos(amount), attos(self.funds.amount()));
            (Model::parse(&self.model.get(&0).unwrap()).unwrap().score(&x), x.to_vec())
        }

        pub fn info(&self) -> (Decimal, Decimal, Hash, i32, i64, i64, i64, u64) {
            (self.funds.amount(), self.held.amount(), self.model_id, self.threshold, self.frac_limit, self.drain_limit_ppm, self.hold_secs, self.flow.n)
        }

        pub fn set_model(&mut self, model: Vec<u8>, threshold: i32, frac_limit: i64, drain_limit_ppm: i64) {
            let m = Model::parse(&model).expect("invalid TM01 model");
            assert!(m.in_dim == N_FEATURES, "model must read the flow features");
            self.model_id = CryptoUtils::blake2b_256_hash(&model);
            self.model.insert(0, model);
            self.threshold = threshold;
            self.frac_limit = frac_limit;
            self.drain_limit_ppm = drain_limit_ppm;
            Runtime::emit_event(ModelChanged { model_id: self.model_id, threshold, frac_limit, drain_limit_ppm });
        }
    }
}
