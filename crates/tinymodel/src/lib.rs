//! TinyModel: integer-only inference for tiny decision models that run inside a contract call.
//!
//! A model reads a handful of numbers the contract already has (amounts, balances, rates, counters)
//! and returns a score. Same rules as `tinydecide-int`: no floats, fixed-width integers, explicit
//! saturation, arithmetic shift right (floor) for every rescale, little-endian data. The same bytes
//! give the same score natively (training, tests) and in the Radix Engine.
//!
//! Format `TM01` (little-endian):
//!
//! ```text
//! "TM01" | in_dim u8 | n_layers u8
//! in_dim x { offset i64 | mul i32 | shift u8 }            input normalization
//! n_layers x { out u8 | act u8 | shift u8 | mult i32 | bias i32[out] | w i8[out*in] }
//! ```
//!
//! Input i: `x = clamp(((f - offset) * mul) >> shift, -127, 127)`.
//! Layer:   `acc = bias + sum w * x` (i32), `acc = relu(acc)` if `act == 1`,
//!          hidden: `y = clamp((acc * mult) >> shift, -127, 127)`;
//!          last:   `y = (acc * mult) >> shift`, unclamped i32 (the score, a logit in Q12 by convention).
//! A logistic regression is a model with one layer.
#![cfg_attr(not(test), no_std)]

#[cfg(target_endian = "big")]
compile_error!("tinymodel reads little-endian data in place");

pub mod big;
pub mod dex;
pub mod flow;
pub mod trees;

pub const MAGIC: &[u8; 4] = b"TM01";
/// Largest width of any layer, input included.
pub const MAX_DIM: usize = 128;
/// Largest number of layers.
pub const MAX_LAYERS: usize = 4;
/// Score scale: a logit of 1.0 is `ONE`.
pub const ONE: i32 = 1 << 12;

#[derive(Clone, Copy)]
pub struct Layer<'a> {
    pub inp: usize,
    pub out: usize,
    pub relu: bool,
    pub shift: u32,
    pub mult: i32,
    bias: &'a [u8],
    w: &'a [u8],
}

#[derive(Clone, Copy)]
pub struct Model<'a> {
    pub in_dim: usize,
    norm: &'a [u8],
    layers: [Option<Layer<'a>>; MAX_LAYERS],
    pub n_layers: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Magic,
    Truncated,
    Dims,
    Trailing,
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if b.len() < n {
        return Err(Error::Truncated);
    }
    let (h, t) = b.split_at(n);
    *b = t;
    Ok(h)
}

#[inline]
fn i32_at(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

#[inline]
fn clamp8(v: i64) -> i8 {
    v.clamp(-127, 127) as i8
}

impl<'a> Model<'a> {
    /// Parse and validate a `TM01` blob. Every byte must be used.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut b = bytes;
        if take(&mut b, 4)? != MAGIC {
            return Err(Error::Magic);
        }
        let h = take(&mut b, 2)?;
        let (in_dim, n_layers) = (h[0] as usize, h[1] as usize);
        if in_dim == 0 || in_dim > MAX_DIM || n_layers == 0 || n_layers > MAX_LAYERS {
            return Err(Error::Dims);
        }
        let norm = take(&mut b, in_dim * 13)?;
        let mut layers = [None; MAX_LAYERS];
        let mut inp = in_dim;
        for slot in layers.iter_mut().take(n_layers) {
            let h = take(&mut b, 3)?;
            let (out, act, shift) = (h[0] as usize, h[1], h[2] as u32);
            if out == 0 || out > MAX_DIM || act > 1 || shift > 62 {
                return Err(Error::Dims);
            }
            let mult = i32_at(take(&mut b, 4)?, 0);
            let bias = take(&mut b, out * 4)?;
            let w = take(&mut b, out * inp)?;
            *slot = Some(Layer { inp, out, relu: act == 1, shift, mult, bias, w });
            inp = out;
        }
        if !b.is_empty() {
            return Err(Error::Trailing);
        }
        Ok(Model { in_dim, norm, layers, n_layers })
    }

    /// Width of the last layer.
    pub fn out_dim(&self) -> usize {
        self.layers[self.n_layers - 1].map(|l| l.out).unwrap_or(0)
    }

    /// Normalize the raw features into the int8 input of the first layer.
    pub fn normalize(&self, f: &[i64], x: &mut [i8]) {
        assert!(f.len() == self.in_dim && x.len() >= self.in_dim, "feature count");
        for i in 0..self.in_dim {
            let n = &self.norm[13 * i..13 * i + 13];
            let off = i64::from_le_bytes(n[0..8].try_into().unwrap());
            let mul = i32::from_le_bytes(n[8..12].try_into().unwrap()) as i64;
            let sh = n[12] as u32;
            let d = f[i].saturating_sub(off).clamp(-(1 << 40), 1 << 40);
            x[i] = clamp8(d.saturating_mul(mul) >> sh.min(62));
        }
    }

    /// Run the model on raw features; writes the scores of the last layer into `out`.
    pub fn eval(&self, f: &[i64], out: &mut [i32]) {
        assert!(out.len() >= self.out_dim(), "output size");
        let mut a = [0i8; MAX_DIM];
        let mut b = [0i8; MAX_DIM];
        self.normalize(f, &mut a);
        for k in 0..self.n_layers {
            let l = self.layers[k].unwrap();
            let last = k + 1 == self.n_layers;
            for r in 0..l.out {
                let row = &l.w[r * l.inp..(r + 1) * l.inp];
                let mut acc = i32_at(l.bias, r);
                for i in 0..l.inp {
                    acc = acc.wrapping_add(row[i] as i8 as i32 * a[i] as i32);
                }
                if l.relu && acc < 0 {
                    acc = 0;
                }
                let y = (acc as i64 * l.mult as i64) >> l.shift;
                if last {
                    out[r] = y.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                } else {
                    b[r] = clamp8(y);
                }
            }
            if !last {
                a[..l.out].copy_from_slice(&b[..l.out]);
            }
        }
    }

    /// Score of a single-output model.
    pub fn score(&self, f: &[i64]) -> i32 {
        let mut o = [0i32; MAX_DIM];
        self.eval(f, &mut o);
        o[0]
    }
}

/// Integer log2 in Q8 (`log2(v) * 256`), with `log2q8(0) = 0`. Piecewise-linear between powers of two,
/// monotone, exact at powers of two. Handy for amounts and ratios that span many orders of magnitude.
pub fn log2q8(v: u128) -> i64 {
    if v == 0 {
        return 0;
    }
    let e = 127 - v.leading_zeros() as i64;
    // fraction: the 8 bits after the leading one
    let frac = if e >= 8 { (v >> (e - 8)) & 0xff } else { (v << (8 - e)) & 0xff } as i64;
    e * 256 + frac
}

/// `a / b` as a ratio in Q12, saturating; `b == 0` gives the maximum.
pub fn ratio_q12(a: u128, b: u128) -> i64 {
    if b == 0 {
        return i64::MAX >> 1;
    }
    let q = (a.saturating_mul(1 << 12)) / b;
    q.min((i64::MAX >> 1) as u128) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    type L = (u8, u8, u8, i32, Vec<i32>, Vec<i8>);

    fn build(norm: &[(i64, i32, u8)], layers: &[L]) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        v.push(norm.len() as u8);
        v.push(layers.len() as u8);
        for (o, m, s) in norm {
            v.extend(o.to_le_bytes());
            v.extend(m.to_le_bytes());
            v.push(*s);
        }
        for (out, act, sh, mult, bias, w) in layers {
            v.extend([*out, *act, *sh]);
            v.extend(mult.to_le_bytes());
            for x in bias {
                v.extend(x.to_le_bytes());
            }
            v.extend(w.iter().map(|x| *x as u8));
        }
        v
    }

    #[test]
    fn logistic_regression() {
        // score = (2*x0 - 3*x1 + 10) with identity normalization
        let m = build(&[(0, 1, 0), (0, 1, 0)], &[(1, 0, 0, 1, vec![10], vec![2, -3])]);
        let m = Model::parse(&m).unwrap();
        assert_eq!(m.score(&[5, 1]), 17);
        assert_eq!(m.score(&[1000, 0]), 2 * 127 + 10); // input clamped to 127
        assert_eq!(m.score(&[-1000, 1000]), -2 * 127 - 3 * 127 + 10);
    }

    #[test]
    fn two_layers_relu_and_requant() {
        let m = build(
            &[(100, 1, 1)], // x = (f - 100) / 2
            &[
                (2, 1, 1, 1, vec![0, 0], vec![1, -1]), // h = clamp(relu(+-x) / 2)
                (1, 0, 0, 3, vec![1], vec![4, 5]),      // s = 3 * (1 + 4 h0 + 5 h1)
            ],
        );
        let m = Model::parse(&m).unwrap();
        assert_eq!(m.score(&[120]), 3 * (1 + 4 * 5)); // x = 10, h = (5, 0)
        assert_eq!(m.score(&[80]), 3 * (1 + 5 * 5)); // x = -10, h = (0, 5)
        assert_eq!(m.score(&[99]), 3); // x = floor(-0.5) = -1, h = (0, floor(0.5) = 0), s = 3 * 1
    }

    #[test]
    fn rejects_bad_blobs() {
        let good = build(&[(0, 1, 0)], &[(1, 0, 0, 1, vec![0], vec![1])]);
        assert!(Model::parse(&good).is_ok());
        assert_eq!(Model::parse(&good[..good.len() - 1]).err(), Some(Error::Truncated));
        let mut extra = good.clone();
        extra.push(0);
        assert_eq!(Model::parse(&extra).err(), Some(Error::Trailing));
        let mut magic = good.clone();
        magic[3] = b'2';
        assert_eq!(Model::parse(&magic).err(), Some(Error::Magic));
    }

    #[test]
    fn log2_and_ratio() {
        assert_eq!(log2q8(1), 0);
        assert_eq!(log2q8(2), 256);
        assert_eq!(log2q8(3), 256 + 128);
        assert_eq!(log2q8(1 << 100), 100 * 256);
        let mut prev = 0;
        for v in 1..5000u128 {
            let l = log2q8(v);
            assert!(l >= prev);
            prev = l;
        }
        assert_eq!(ratio_q12(1, 4), 1024);
        assert_eq!(ratio_q12(1, 0), i64::MAX >> 1);
    }
}
