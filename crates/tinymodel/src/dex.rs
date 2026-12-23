//! On-ledger statistics of a swap pool for a dynamic fee.
//!
//! The pool records every swap: its execution price (log2 in Q16 of quote/base), its size and its direction.
//! From that it keeps fast and slow moving averages of the absolute log return, 24 hourly buckets (sum of absolute
//! returns, swap count, net direction) and the moving average of trade size. Before each swap, `features` turns them
//! into `N_DEX` integers for a TinyModel that predicts the volatility of the next hour; the pool sets the fee of that
//! swap from the prediction. The same code produces the training data from mainnet swaps, so features match bit for bit.
//! Integers only: no floats, nothing random.
use crate::log2q8;

pub const N_DEX: usize = 9;
pub const DEX_FEATURE_NAMES: [&str; N_DEX] = [
    "vol_fast", "vol_slow", "vol_1h", "vol_24h", "rate_1h", "gap", "size_vs_typical", "imbalance_1h", "side",
];
const HOURS: usize = 24;

/// log2(x) in Q16 (x > 0), exact integer algorithm (repeated squaring of the normalized mantissa).
pub fn log2_q16(x: u128) -> i64 {
    if x == 0 {
        return 0;
    }
    let n = 127 - x.leading_zeros() as i64;
    // mantissa in Q62: [2^62, 2^63)
    let mut m: u128 = if n >= 62 { x >> (n - 62) } else { x << (62 - n) };
    let mut frac: i64 = 0;
    for _ in 0..16 {
        m = (m * m) >> 62;
        frac <<= 1;
        if m >= 1u128 << 63 {
            m >>= 1;
            frac |= 1;
        }
    }
    (n << 16) | frac
}

/// Log2 price of a swap, Q16: quote amount over base amount (both in attos).
pub fn log_price(quote: u128, base: u128) -> i64 {
    log2_q16(quote) - log2_q16(base)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DexFlow {
    pub absret: [u64; HOURS],
    pub cnt: [u32; HOURS],
    pub net: [i32; HOURS],
    pub hour: i64,
    pub cur: u8,
    pub last_lp: i64,
    pub ema_fast: i64,
    pub ema_slow: i64,
    pub ema_size: u128,
    pub last_t: i64,
    pub n: u64,
}

impl DexFlow {
    fn advance(&mut self, t: i64) {
        let h = t.div_euclid(3600);
        if self.n == 0 {
            self.hour = h;
            return;
        }
        let steps = (h - self.hour).clamp(0, HOURS as i64);
        for _ in 0..steps {
            self.cur = ((self.cur as usize + 1) % HOURS) as u8;
            let c = self.cur as usize;
            self.absret[c] = 0;
            self.cnt[c] = 0;
            self.net[c] = 0;
        }
        if h > self.hour {
            self.hour = h;
        }
    }

    fn last_hour<T: Copy + Into<i64>>(&self, v: &[T; HOURS]) -> i64 {
        let c = self.cur as usize;
        v[c].into() + v[(c + HOURS - 1) % HOURS].into()
    }

    /// Features for a swap of `size` (quote attos) in direction `buy` (true = the trader receives base) at time t,
    /// before it executes. Pure: does not change the state.
    pub fn features(&self, t: i64, size: u128, buy: bool) -> [i64; N_DEX] {
        let mut f = self.clone();
        f.advance(t);
        let tot24: i64 = f.absret.iter().map(|&x| x as i64).sum();
        let cnt1: i64 = f.last_hour(&f.cnt.map(|x| x as i64));
        [
            log2q8(f.ema_fast.max(0) as u128 + 1),
            log2q8(f.ema_slow.max(0) as u128 + 1),
            log2q8(f.last_hour(&f.absret.map(|x| x as i64)) as u128 + 1),
            log2q8((tot24 / 24) as u128 + 1),
            log2q8(cnt1 as u128 + 1),
            if f.n == 0 { 0 } else { log2q8((t - f.last_t).max(0) as u128 + 1) },
            if f.ema_size == 0 { 0 } else { log2q8(size + 1) - log2q8(f.ema_size + 1) },
            f.last_hour(&f.net.map(|x| x as i64)).clamp(-1 << 20, 1 << 20),
            if buy { 256 } else { -256 },
        ]
    }

    /// Record an executed swap with its log2 price (Q16), size (quote attos) and direction.
    pub fn record(&mut self, t: i64, lp: i64, size: u128, buy: bool) {
        self.advance(t);
        let c = self.cur as usize;
        if self.n > 0 {
            let r = (lp - self.last_lp).abs().min(1 << 24);
            self.absret[c] = self.absret[c].saturating_add(r as u64);
            self.ema_fast += (r - self.ema_fast) / 8;
            self.ema_slow += (r - self.ema_slow) / 64;
            self.ema_size = self.ema_size - self.ema_size / 16 + size / 16;
        } else {
            self.ema_size = size;
        }
        self.cnt[c] = self.cnt[c].saturating_add(1);
        self.net[c] = self.net[c].saturating_add(if buy { 1 } else { -1 });
        self.last_lp = lp;
        self.last_t = t;
        self.n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_is_exact_on_powers_and_close_elsewhere() {
        assert_eq!(log2_q16(1), 0);
        assert_eq!(log2_q16(1 << 40), 40 << 16);
        // log2(3) = 1.5849625 -> 103872.2 in Q16
        assert!((log2_q16(3) - 103872).abs() <= 1);
        // log2(10^18) = 59.794705707 -> 3918705.3
        assert!((log2_q16(10u128.pow(18)) - 3918705).abs() <= 1);
        let a = log2_q16(1_000_000_000);
        assert!(log2_q16(1_001_000_000) > a, "monotone at 0.1 % steps");
    }

    #[test]
    fn volatility_moves_with_returns() {
        let mut f = DexFlow::default();
        let p = |x: u128| log_price(x, 1_000_000);
        f.record(0, p(1_000_000), 100, true);
        for i in 1..50 {
            let px = if i % 2 == 0 { 1_000_000 } else { 1_010_000 };
            f.record(i * 60, p(px), 100, i % 2 == 0);
        }
        let x = f.features(3000, 100, true);
        assert!(x[0] > 0 && x[2] > 0, "{x:?}");
        let calm = {
            let mut g = DexFlow::default();
            for i in 0..50 {
                g.record(i * 60, p(1_000_000), 100, true);
            }
            g.features(3000, 100, true)
        };
        assert!(x[0] > calm[0] && x[2] > calm[2]);
        assert_eq!(calm[6], 0, "same size as typical");
    }
}

// ---------------------------------------------------------------- v2

/// Features of [`DexFlow2`]. No feature depends on the size of the trade being priced, and none moves with the number
/// of swaps: volatility levels decay with time and every flow is weighted by volume. Splitting a trade or sending dust
/// swaps cannot lower the fee (the attacker bench found both against [`DexFlow`]).
pub const N_DEX2: usize = 7;
pub const DEX2_FEATURE_NAMES: [&str; N_DEX2] = ["vol_10m", "vol_6h", "vol_1h", "vol_24h", "flow_1h", "imbalance_1h", "side"];
const HL_FAST: i64 = 600;
const HL_SLOW: i64 = 6 * 3600;

/// `v * 2^(-dt / hl)` with integers: whole half-lives by shifting, the rest by linear interpolation within one halving.
pub fn decay(v: i64, dt: i64, hl: i64) -> i64 {
    if dt <= 0 || v == 0 {
        return v;
    }
    let k = dt / hl;
    if k >= 62 {
        return 0;
    }
    let v = v >> k;
    v - v * (dt % hl) / (2 * hl)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DexFlow2 {
    /// sum of absolute log returns per hour (Q16)
    pub absret: [u64; HOURS],
    /// traded quote volume per hour (attos)
    pub vol: [u128; HOURS],
    /// signed quote volume per hour (buys positive)
    pub net: [i128; HOURS],
    pub hour: i64,
    pub cur: u8,
    pub last_lp: i64,
    /// leaky sums of absolute returns with half-lives of 10 min and 6 h, as of `last_t`
    pub lev_fast: i64,
    pub lev_slow: i64,
    /// EMA of the volume of completed hours (1/24 per hour)
    pub ema_hvol: u128,
    pub last_t: i64,
    pub n: u64,
}

impl DexFlow2 {
    fn advance(&mut self, t: i64) {
        let h = t.div_euclid(3600);
        if self.n == 0 {
            self.hour = h;
            return;
        }
        let steps = (h - self.hour).clamp(0, HOURS as i64 * 8);
        for _ in 0..steps {
            let closed = self.vol[self.cur as usize];
            if closed >= self.ema_hvol {
                self.ema_hvol += (closed - self.ema_hvol) / 24;
            } else {
                self.ema_hvol -= (self.ema_hvol - closed) / 24;
            }
            self.cur = ((self.cur as usize + 1) % HOURS) as u8;
            let c = self.cur as usize;
            self.absret[c] = 0;
            self.vol[c] = 0;
            self.net[c] = 0;
        }
        if h > self.hour {
            self.hour = h;
        }
    }

    fn two<T: Copy>(&self, v: &[T; HOURS]) -> (T, T) {
        let c = self.cur as usize;
        (v[c], v[(c + HOURS - 1) % HOURS])
    }

    /// Features of a swap in direction `buy` at time `t`, before it executes. Pure.
    pub fn features(&self, t: i64, buy: bool) -> [i64; N_DEX2] {
        let mut f = self.clone();
        f.advance(t);
        let dt = (t - f.last_t).max(0);
        let (a0, a1) = f.two(&f.absret);
        let (v0, v1) = f.two(&f.vol);
        let (n0, n1) = f.two(&f.net);
        let v1h = v0.saturating_add(v1);
        let net1h = n0.saturating_add(n1);
        let tot24: u64 = f.absret.iter().sum();
        [
            log2q8(decay(f.lev_fast, dt, HL_FAST).max(0) as u128 + 1),
            log2q8(decay(f.lev_slow, dt, HL_SLOW).max(0) as u128 + 1),
            log2q8((a0 + a1) as u128 + 1),
            log2q8((tot24 / 24) as u128 + 1),
            log2q8(v1h + 1) - log2q8(f.ema_hvol.saturating_mul(2) + 1),
            if v1h == 0 { 0 } else { (net1h.saturating_mul(256) / v1h as i128).clamp(-256, 256) as i64 },
            if buy { 256 } else { -256 },
        ]
    }

    /// Record an executed swap: log2 price (Q16), size (quote attos), direction.
    pub fn record(&mut self, t: i64, lp: i64, size: u128, buy: bool) {
        self.advance(t);
        let c = self.cur as usize;
        let dt = (t - self.last_t).max(0);
        let r = if self.n > 0 { (lp - self.last_lp).abs().min(1 << 24) } else { 0 };
        self.lev_fast = decay(self.lev_fast, dt, HL_FAST).saturating_add(r);
        self.lev_slow = decay(self.lev_slow, dt, HL_SLOW).saturating_add(r);
        self.absret[c] = self.absret[c].saturating_add(r as u64);
        self.vol[c] = self.vol[c].saturating_add(size);
        self.net[c] = self.net[c].saturating_add(if buy { size as i128 } else { -(size as i128) });
        self.last_lp = lp;
        self.last_t = t;
        self.n += 1;
    }
}

#[cfg(test)]
mod tests_v2 {
    use super::*;

    #[test]
    fn decay_halves_and_is_monotone() {
        assert_eq!(decay(1 << 20, 600, 600), 1 << 19);
        assert_eq!(decay(1 << 20, 1200, 600), 1 << 18);
        assert!(decay(1 << 20, 300, 600) < 1 << 20 && decay(1 << 20, 300, 600) > 1 << 19);
        assert_eq!(decay(5, 0, 600), 5);
    }

    #[test]
    fn dust_does_not_cool_volatility() {
        let mut f = DexFlow2::default();
        let t0 = 1_800_000_000;
        let mut lp = 0;
        for i in 0..40 {
            lp += if i % 2 == 0 { 3000 } else { -2500 };
            f.record(t0 + i * 30, lp, 1_000_000, i % 2 == 0);
        }
        let before = f.features(t0 + 1200, true);
        let mut g = f.clone();
        for j in 0..32 {
            g.record(t0 + 1200 + j, lp + (j % 2), 1, j % 2 == 0);
        }
        let after = g.features(t0 + 1232, true);
        assert!(after[0] >= before[0] - 8, "dust lowered vol_10m: {} -> {}", before[0], after[0]);
        assert!(after[1] >= before[1] - 2);
    }
}
