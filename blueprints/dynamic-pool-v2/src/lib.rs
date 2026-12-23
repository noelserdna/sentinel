//! DynamicPoolV2: DynamicPool with the v2 features (`tinymodel::dex::DexFlow2`). The attacker bench showed that the v1
//! fee could be gamed: it depended on the size of the trade (splitting lowered it ~3x) and its moving averages advanced
//! per swap (dust swaps cooled them). In v2 no feature depends on the size of the trade being priced, volatility levels
//! decay with time, and flows are weighted by volume. Same quality on unseen pools (R2 0.51).
//!
//! DynamicPool: a constant-product pool whose fee is set per swap by a TinyModel.
//!
//! Before each swap the pool computes its own market statistics (`tinymodel::dex`: recent volatility of its price,
//! swap rate, trade size, order-flow imbalance) and asks a model for the expected volatility of the next hour. The fee
//! of that swap is interpolated linearly between `fee_min_ppm` (score <= `score_lo`) and `fee_max_ppm`
//! (score >= `score_hi`): liquidity providers charge more when the price is about to move, which is when arbitrage
//! against a stale price costs them most. The model is either embedded (bytes in the pool's own key-value store) or
//! taken from a shared `ModelRegistry` component by its `model_id`, with a synchronous call between components that
//! pays the registry's royalty. Same features and same integer score either way. Fees stay in the pool (they accrue
//! to liquidity providers).
use num_traits::ToPrimitive;
use scrypto::prelude::*;
use tinymodel::dex::{log_price, DexFlow2, N_DEX2};
use tinymodel::Model;

#[derive(ScryptoSbor, Clone, Debug)]
pub struct DexState {
    pub absret: Vec<u64>,
    pub vol: Vec<u128>,
    pub net: Vec<i128>,
    pub hour: i64,
    pub cur: u8,
    pub last_lp: i64,
    pub lev_fast: i64,
    pub lev_slow: i64,
    pub ema_hvol: u128,
    pub last_t: i64,
    pub n: u64,
}

impl From<&DexFlow2> for DexState {
    fn from(f: &DexFlow2) -> Self {
        DexState {
            absret: f.absret.to_vec(), vol: f.vol.to_vec(), net: f.net.to_vec(), hour: f.hour, cur: f.cur, last_lp: f.last_lp,
            lev_fast: f.lev_fast, lev_slow: f.lev_slow, ema_hvol: f.ema_hvol, last_t: f.last_t, n: f.n,
        }
    }
}

impl From<&DexState> for DexFlow2 {
    fn from(s: &DexState) -> Self {
        DexFlow2 {
            absret: s.absret.clone().try_into().unwrap(), vol: s.vol.clone().try_into().unwrap(),
            net: s.net.clone().try_into().unwrap(), hour: s.hour, cur: s.cur, last_lp: s.last_lp, lev_fast: s.lev_fast,
            lev_slow: s.lev_slow, ema_hvol: s.ema_hvol, last_t: s.last_t, n: s.n,
        }
    }
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct SwapScored {
    pub score: i32,
    pub fee_ppm: u32,
    pub features: Vec<i64>,
    pub amount_in: Decimal,
    pub amount_out: Decimal,
    pub buy: bool,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct FeeModelChanged {
    pub model_id: Hash,
    pub registry: Option<ComponentAddress>,
    pub fee_min_ppm: u32,
    pub fee_max_ppm: u32,
    pub score_lo: i32,
    pub score_hi: i32,
}

#[derive(ScryptoSbor, Clone, Debug)]
pub struct FeeConfig {
    pub model_id: Hash,
    pub registry: Option<ComponentAddress>,
    pub fee_min_ppm: u32,
    pub fee_max_ppm: u32,
    pub score_lo: i32,
    pub score_hi: i32,
}

fn attos(d: Decimal) -> u128 {
    d.attos().to_u128().expect("amount out of range")
}

fn now() -> i64 {
    Clock::current_time_rounded_to_seconds().seconds_since_unix_epoch
}

pub fn fee_ppm(score: i32, c: &FeeConfig) -> u32 {
    if score <= c.score_lo || c.score_hi <= c.score_lo {
        return c.fee_min_ppm;
    }
    if score >= c.score_hi {
        return c.fee_max_ppm;
    }
    let span = (c.score_hi - c.score_lo) as i64;
    let pos = (score - c.score_lo) as i64;
    (c.fee_min_ppm as i64 + (c.fee_max_ppm as i64 - c.fee_min_ppm as i64) * pos / span) as u32
}

#[blueprint]
#[events(SwapScored, FeeModelChanged)]
mod dynamic_pool_v2 {
    enable_method_auth! {
        methods {
            swap => PUBLIC;
            add_liquidity => PUBLIC;
            remove_liquidity => PUBLIC;
            quote_fee => PUBLIC;
            info => PUBLIC;
            set_fee_model => restrict_to: [OWNER];
        }
    }

    struct DynamicPoolV2 {
        base: Vault,
        quote: Vault,
        lp: FungibleResourceManager,
        flow: DexState,
        cfg: FeeConfig,
        /// Embedded model (key 0), used when `cfg.registry` is None.
        model: KeyValueStore<u8, Vec<u8>>,
    }

    impl DynamicPoolV2 {
        /// Opens the pool with initial liquidity. With `registry` = None the model bytes are embedded and must hash to
        /// `model_id`; with a registry, `model` is ignored and the pool asks the registry for `model_id`.
        pub fn instantiate(
            base: Bucket,
            quote: Bucket,
            model: Vec<u8>,
            cfg: FeeConfig,
            owner: AccessRule,
        ) -> (Global<DynamicPoolV2>, Bucket) {
            assert!(base.amount().is_positive() && quote.amount().is_positive(), "empty liquidity");
            let (reservation, me) = Runtime::allocate_component_address(DynamicPoolV2::blueprint_id());
            let minted = ResourceBuilder::new_fungible(OwnerRole::None)
                .divisibility(DIVISIBILITY_MAXIMUM)
                .metadata(metadata! { init { "name" => "Dynamic pool v2 LP", locked; } })
                .mint_roles(mint_roles! { minter => rule!(require(global_caller(me))); minter_updater => rule!(deny_all); })
                .burn_roles(burn_roles! { burner => rule!(require(global_caller(me))); burner_updater => rule!(deny_all); })
                .mint_initial_supply(quote.amount());
            let lp_manager = minted.resource_manager();
            let store = KeyValueStore::new();
            Self::check_model(&model, &cfg);
            if cfg.registry.is_none() {
                store.insert(0u8, model);
            }
            Runtime::emit_event(FeeModelChanged {
                model_id: cfg.model_id, registry: cfg.registry, fee_min_ppm: cfg.fee_min_ppm, fee_max_ppm: cfg.fee_max_ppm,
                score_lo: cfg.score_lo, score_hi: cfg.score_hi,
            });
            let pool = Self {
                base: Vault::with_bucket(base),
                quote: Vault::with_bucket(quote),
                lp: lp_manager,
                flow: (&DexFlow2::default()).into(),
                cfg,
                model: store,
            }
            .instantiate()
            .prepare_to_globalize(OwnerRole::Fixed(owner))
            .with_address(reservation)
            .globalize();
            (pool, minted.into())
        }

        fn check_model(model: &[u8], cfg: &FeeConfig) {
            assert!(cfg.fee_min_ppm <= cfg.fee_max_ppm && cfg.fee_max_ppm < 1_000_000, "fees");
            if cfg.registry.is_none() {
                let m = Model::parse(model).expect("invalid TM01 model");
                assert!(m.in_dim == N_DEX2, "model must read the v2 dex features");
                assert!(CryptoUtils::blake2b_256_hash(model) == cfg.model_id, "model_id mismatch");
            }
        }

        fn score(&self, x: &[i64; N_DEX2]) -> i32 {
            match self.cfg.registry {
                Some(r) => {
                    let reg: Global<AnyComponent> = Global::from(r);
                    reg.call::<(Hash, Vec<i64>), i32>("score", &(self.cfg.model_id, x.to_vec()))
                }
                None => Model::parse(&self.model.get(&0).unwrap()).unwrap().score(x),
            }
        }

        /// Swap: put base to get quote, or quote to get base. Returns the output bucket.
        pub fn swap(&mut self, input: Bucket) -> Bucket {
            let a = input.resource_address();
            let buy = a == self.quote.resource_address();
            assert!(buy || a == self.base.resource_address(), "not a pool resource");
            let (rb, rq) = (self.base.amount(), self.quote.amount());
            let amount_in = input.amount();
            // size in quote units, before the fee: what the trade is worth at the pool price
            let size = if buy { amount_in } else { amount_in * rq / (rb + amount_in) };
            let t = now();
            let mut f: DexFlow2 = (&self.flow).into();
            let x = f.features(t, buy);
            let score = self.score(&x);
            let fee = fee_ppm(score, &self.cfg);
            let eff = amount_in * Decimal::from(1_000_000 - fee) / dec!(1_000_000);
            let (r_in, r_out) = if buy { (rq, rb) } else { (rb, rq) };
            let amount_out = r_out * eff / (r_in + eff);
            assert!(amount_out.is_positive() && amount_out < r_out, "bad amount");
            let (q, b) = if buy { (amount_in, amount_out) } else { (amount_out, amount_in) };
            f.record(t, log_price(attos(q), attos(b)), attos(size), buy);
            self.flow = (&f).into();
            Runtime::emit_event(SwapScored { score, fee_ppm: fee, features: x.to_vec(), amount_in, amount_out, buy });
            if buy {
                self.quote.put(input);
                self.base.take(amount_out)
            } else {
                self.base.put(input);
                self.quote.take(amount_out)
            }
        }

        /// Add liquidity in the pool ratio; returns LP tokens and the unused remainder.
        pub fn add_liquidity(&mut self, mut base: Bucket, mut quote: Bucket) -> (Bucket, Bucket, Bucket) {
            let (rb, rq) = (self.base.amount(), self.quote.amount());
            let supply = self.lp.total_supply().unwrap();
            let share = (base.amount() / rb).min(quote.amount() / rq);
            assert!(share.is_positive(), "empty liquidity");
            self.base.put(base.take_advanced(rb * share, WithdrawStrategy::Rounded(RoundingMode::ToZero)));
            self.quote.put(quote.take_advanced(rq * share, WithdrawStrategy::Rounded(RoundingMode::ToZero)));
            (self.lp.mint(supply * share).into(), base, quote)
        }

        pub fn remove_liquidity(&mut self, lp: Bucket) -> (Bucket, Bucket) {
            assert!(lp.resource_address() == self.lp.address(), "not LP");
            let share = lp.amount() / self.lp.total_supply().unwrap();
            lp.burn();
            (
                self.base.take_advanced(self.base.amount() * share, WithdrawStrategy::Rounded(RoundingMode::ToZero)),
                self.quote.take_advanced(self.quote.amount() * share, WithdrawStrategy::Rounded(RoundingMode::ToZero)),
            )
        }

        /// The fee a swap in direction `buy` would pay now, whatever its size: (score, fee in ppm).
        pub fn quote_fee(&self, buy: bool) -> (i32, u32) {
            let f: DexFlow2 = (&self.flow).into();
            let x = f.features(now(), buy);
            let s = self.score(&x);
            (s, fee_ppm(s, &self.cfg))
        }

        pub fn info(&self) -> (Decimal, Decimal, FeeConfig, u64) {
            (self.base.amount(), self.quote.amount(), self.cfg.clone(), self.flow.n)
        }

        pub fn set_fee_model(&mut self, model: Vec<u8>, cfg: FeeConfig) {
            Self::check_model(&model, &cfg);
            if cfg.registry.is_none() {
                self.model.insert(0, model);
            }
            Runtime::emit_event(FeeModelChanged {
                model_id: cfg.model_id, registry: cfg.registry, fee_min_ppm: cfg.fee_min_ppm, fee_max_ppm: cfg.fee_max_ppm,
                score_lo: cfg.score_lo, score_hi: cfg.score_hi,
            });
            self.cfg = cfg;
        }
    }
}
