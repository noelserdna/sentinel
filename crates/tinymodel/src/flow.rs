//! Flow statistics of one resource in one vault, and the features a withdrawal firewall reads.
//!
//! The contract keeps a `Flow` per guarded resource and updates it on every deposit and withdrawal.
//! The same code replays the public ledger history offline, so training features and on-ledger
//! features are bit-identical. Amounts are raw integers (attos for Radix `Decimal`), time is seconds.
//!
//! Windows are 24 hourly buckets. "Last hour" is the current bucket plus the previous one, so it
//! covers between one and two hours: an approximation, but the same one on and off ledger.

use crate::log2q8;

pub const HOURS: usize = 24;
/// Number of features returned by [`Flow::features`].
pub const N_FEATURES: usize = 8;
/// Names, in order, for training tools and reports.
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "frac_tvl",     // log2(amount / balance before)
    "vs_typical",   // log2(amount / EMA of withdrawals)
    "out_1h_frac",  // log2(outflow last hour incl. this / balance before)
    "out_24h_frac", // log2(outflow last 24 h incl. this / balance before)
    "rate_1h",      // log2(withdrawals last hour / typical per hour)
    "gap",          // log2(seconds since the previous withdrawal)
    "net_1h",       // log2(inflow last hour / outflow last hour incl. this)
    "history",      // log2(withdrawals seen so far)
];

const EMA_AMT_DIV: u128 = 32;
const EMA_CNT_DIV: i64 = 24;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Flow {
    pub out: [u128; HOURS],
    pub inn: [u128; HOURS],
    pub cnt: [u32; HOURS],
    /// Hour index (t / 3600) of `out[cur]`.
    pub hour: i64,
    pub cur: u8,
    /// EMA of withdrawal amounts.
    pub ema_amt: u128,
    /// EMA of withdrawals per completed hour, Q8.
    pub ema_cnt_q8: i64,
    pub last_t: i64,
    pub n: u64,
    pub started: bool,
}

impl Flow {
    fn advance(&mut self, t: i64) {
        let h = t.div_euclid(3600);
        if !self.started {
            self.started = true;
            self.hour = h;
            return;
        }
        if h <= self.hour {
            return; // same hour, or clock not monotone: keep the current bucket
        }
        let gap = (h - self.hour).min(HOURS as i64 * 8);
        for _ in 0..gap {
            let c = self.cnt[self.cur as usize] as i64 * 256;
            self.ema_cnt_q8 += (c - self.ema_cnt_q8) / EMA_CNT_DIV;
            self.cur = ((self.cur as usize + 1) % HOURS) as u8;
            self.out[self.cur as usize] = 0;
            self.inn[self.cur as usize] = 0;
            self.cnt[self.cur as usize] = 0;
        }
        self.hour = h;
    }

    fn prev(&self) -> usize {
        (self.cur as usize + HOURS - 1) % HOURS
    }

    pub fn deposit(&mut self, t: i64, amount: u128) {
        self.advance(t);
        let c = self.cur as usize;
        self.inn[c] = self.inn[c].saturating_add(amount);
    }

    /// Features of a withdrawal of `amount` from a balance of `balance_before`, at time `t`.
    /// Does not change the state (call [`Flow::withdraw`] if the withdrawal goes ahead).
    pub fn features(&self, t: i64, amount: u128, balance_before: u128) -> [i64; N_FEATURES] {
        let mut s = self.clone();
        s.advance(t);
        let (c, p) = (s.cur as usize, s.prev());
        let la = log2q8(amount);
        let lb = log2q8(balance_before);
        let out1 = s.out[c].saturating_add(s.out[p]).saturating_add(amount);
        let out24 = s.out.iter().fold(amount, |a, x| a.saturating_add(*x));
        let in1 = s.inn[c].saturating_add(s.inn[p]);
        let cnt1 = (s.cnt[c] as u128 + s.cnt[p] as u128 + 1) * 256;
        let typical = (s.ema_cnt_q8.max(0) as u128) * 2 + 256;
        [
            la - lb,
            if s.n == 0 { 0 } else { la - log2q8(s.ema_amt) },
            log2q8(out1) - lb,
            log2q8(out24) - lb,
            log2q8(cnt1) - log2q8(typical),
            if s.n == 0 { log2q8(1 << 24) } else { log2q8((t - s.last_t).max(0) as u128 + 1) },
            log2q8(in1 + 1) - log2q8(out1 + 1),
            log2q8(s.n as u128 + 1),
        ]
    }

    /// Net drain of the last 24 h if a withdrawal of `amount` goes ahead now, in ppm of the balance 24 h ago:
    /// `(out - in) / start`, with `start = balance_before + out_prior - in_prior` reconstructed exactly from the flows
    /// in the window. Normal turnover is replenished by deposits; a drain is not. 0 when the net flow is inward.
    /// Deposits in the window offset outflows but never raise `start`: depositing C and withdrawing C + S (a flash
    /// deposit, even in the same transaction) drains exactly as much as withdrawing S.
    pub fn net_drain_ppm(&self, t: i64, amount: u128, balance_before: u128) -> i64 {
        let mut s = self.clone();
        s.advance(t);
        let out_prior = s.out.iter().fold(0u128, |a, x| a.saturating_add(*x)) as i128;
        let inn = s.inn.iter().fold(0u128, |a, x| a.saturating_add(*x)) as i128;
        let net = out_prior + amount as i128 - inn;
        if net <= 0 {
            return 0;
        }
        let start = balance_before as i128 + out_prior - inn;
        if start <= 0 {
            return 1_000_000;
        }
        (net.saturating_mul(1_000_000) / start).min(1_000_000) as i64
    }

    /// Drawdown from the hourly peak of the last 24 h if a withdrawal of `amount` goes ahead now, in ppm of that peak.
    /// The balance at each hour boundary is reconstructed from the flows (`balance_before` plus the net outflow since
    /// then), so no extra state is kept. Unlike [`Flow::net_drain_ppm`] it also protects deposits made inside the
    /// window: depositing D and draining it back shows as a drawdown from the higher balance. Peaks inside an hour are
    /// not seen (hour granularity, the same on and off ledger).
    pub fn drawdown_ppm(&self, t: i64, amount: u128, balance_before: u128) -> i64 {
        let mut s = self.clone();
        s.advance(t);
        let (mut suffix, mut best) = (0i128, 0i128);
        for k in 0..HOURS {
            let j = (s.cur as usize + HOURS - k) % HOURS;
            suffix += s.out[j] as i128 - s.inn[j] as i128;
            best = best.max(suffix);
        }
        let peak = balance_before as i128 + best;
        if peak <= 0 {
            return 0;
        }
        ((best + amount as i128).saturating_mul(1_000_000) / peak).clamp(0, 1_000_000) as i64
    }

    pub fn withdraw(&mut self, t: i64, amount: u128) {
        self.advance(t);
        let c = self.cur as usize;
        self.out[c] = self.out[c].saturating_add(amount);
        self.cnt[c] = self.cnt[c].saturating_add(1);
        if self.n == 0 {
            self.ema_amt = amount;
        } else if amount >= self.ema_amt {
            self.ema_amt += (amount - self.ema_amt) / EMA_AMT_DIV;
        } else {
            self.ema_amt -= (self.ema_amt - amount) / EMA_AMT_DIV;
        }
        self.last_t = t;
        self.n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_and_rotation() {
        let mut f = Flow::default();
        let t0 = 1_800_000_000;
        f.deposit(t0, 1000);
        f.withdraw(t0 + 10, 100);
        f.withdraw(t0 + 3600, 50); // next hour
        let x = f.features(t0 + 3700, 850, 850);
        assert_eq!(x[2], log2q8(1000) - log2q8(850)); // 100 + 50 + 850 over the last two buckets
        assert_eq!(x[6], log2q8(1001) - log2q8(1001));
        // two hours later the first bucket is out of the 1 h window but still in 24 h
        let y = f.features(t0 + 3 * 3600, 10, 850);
        assert_eq!(y[2], log2q8(10) - log2q8(850));
        assert_eq!(y[3], log2q8(160) - log2q8(850));
        // two days later everything is gone
        let z = f.features(t0 + 50 * 3600, 10, 850);
        assert_eq!(z[3], log2q8(10) - log2q8(850));
        assert!(f.features(t0, 1, 1) == f.clone().features(t0, 1, 1)); // features are pure
    }

    #[test]
    fn ema_moves_slowly() {
        let mut f = Flow::default();
        for i in 0..100 {
            f.withdraw(1000 + i * 60, 1000);
        }
        f.withdraw(10_000, 33_000);
        assert_eq!(f.ema_amt, 2000);
    }

    #[test]
    fn flash_deposit_does_not_raise_the_drain_allowance() {
        let mut f = Flow::default();
        let t = 1_000_000;
        f.deposit(t, 10_000);
        let b = 10_000u128;
        let plain = f.net_drain_ppm(t + 90_000, 2_000, b);
        // a flash deposit of 100 x the balance, then withdraw it back plus the same 2 000
        let mut g = f.clone();
        g.deposit(t + 90_000, 1_000_000);
        let flash = g.net_drain_ppm(t + 90_000, 1_002_000, b + 1_000_000);
        assert_eq!(plain, 200_000);
        assert_eq!(flash, plain, "a flash deposit changed the net drain");
    }

    #[test]
    fn drawdown_sees_fresh_deposits_and_flash() {
        let t = 1_000_000;
        let mut f = Flow::default();
        f.deposit(t, 10_000);
        // a day later 10 000 in the vault; someone deposits 10 000 more, then 12 000 leave an hour later
        let t1 = t + 90_000;
        f.deposit(t1, 10_000);
        let b = 20_000u128;
        // net drain: out 12 000 - in 10 000 = 2 000 over 10 000 = 20 %; drawdown: 12 000 from a peak of 20 000 = 60 %
        assert_eq!(f.net_drain_ppm(t1 + 3_600, 12_000, b), 200_000);
        assert_eq!(f.drawdown_ppm(t1 + 3_600, 12_000, b), 600_000);
        // normal turnover: 1 000 out, 1 000 in, then 1 000 out again: 10 % from the peak, not 20 %
        let mut g = Flow::default();
        g.deposit(t, 10_000);
        g.withdraw(t1, 1_000);
        g.deposit(t1 + 3_600, 1_000);
        assert_eq!(g.drawdown_ppm(t1 + 7_200, 1_000, 10_000), 100_000);
        // a flash deposit inside the current hour does not lower the drawdown of a drain
        let plain = g.drawdown_ppm(t1 + 7_200, 3_000, 10_000);
        let mut h = g.clone();
        h.deposit(t1 + 7_200, 1_000_000);
        assert!(h.drawdown_ppm(t1 + 7_200, 1_003_000, 1_010_000) >= plain);
    }
}
