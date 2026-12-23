//! TM02: larger models whose weights do not fit in one call or one store entry.
//!
//! Same arithmetic as TM01 (int8 weights and activations, i32 accumulators, multiplier and shift, ReLU), but widths
//! up to `MAX_DIM2` and the weights kept apart from the header, in parts of whole rows. A contract stores each part in
//! its own KeyValueStore entry and the model streams them, so memory holds one part at a time.
//!
//! Header (little-endian):
//!
//! ```text
//! "TM02" | in_dim u16 | n_layers u8 | part_bytes u32
//! in_dim x { offset i64 | mul i32 | shift u8 }
//! n_layers x { out u16 | act u8 | shift u8 | mult i32 | bias i32[out] }
//! ```
//!
//! Layer `l` has `out * in` weight bytes (row-major, i8), split into parts of `rows_per_part(l)` rows
//! (`part_bytes / in`, at least 1). `weights(l, p)` gives part `p` of layer `l`.
use crate::{clamp8, take, Error};

pub const MAGIC2: &[u8; 4] = b"TM02";
pub const MAX_DIM2: usize = 4096;
pub const MAX_LAYERS2: usize = 8;

#[derive(Clone, Copy)]
pub struct Layer2<'a> {
    pub inp: usize,
    pub out: usize,
    pub relu: bool,
    pub shift: u32,
    pub mult: i32,
    bias: &'a [u8],
}

pub struct Header<'a> {
    pub in_dim: usize,
    pub part_bytes: usize,
    norm: &'a [u8],
    pub layers: [Option<Layer2<'a>>; MAX_LAYERS2],
    pub n_layers: usize,
}

impl Layer2<'_> {
    pub fn rows_per_part(&self, part_bytes: usize) -> usize {
        (part_bytes / self.inp).max(1)
    }
    pub fn n_parts(&self, part_bytes: usize) -> usize {
        self.out.div_ceil(self.rows_per_part(part_bytes))
    }
}

/// `sum w[i] * x[i]` for one row, unrolled by 16 (no bounds checks inside the loop).
#[inline(always)]
pub fn dot_i8(w: &[u8], x: &[i8]) -> i32 {
    assert!(w.len() == x.len());
    let n = w.len();
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    let mut i = 0;
    unsafe {
        let (p, q) = (w.as_ptr(), x.as_ptr());
        while i + 16 <= n {
            macro_rules! m {
                ($k:expr) => {
                    (*p.add(i + $k) as i8 as i32) * (*q.add(i + $k) as i32)
                };
            }
            a0 = a0.wrapping_add(m!(0) + m!(4) + m!(8) + m!(12));
            a1 = a1.wrapping_add(m!(1) + m!(5) + m!(9) + m!(13));
            a2 = a2.wrapping_add(m!(2) + m!(6) + m!(10) + m!(14));
            a3 = a3.wrapping_add(m!(3) + m!(7) + m!(11) + m!(15));
            i += 16;
        }
        while i < n {
            a0 = a0.wrapping_add((*p.add(i) as i8 as i32) * (*q.add(i) as i32));
            i += 1;
        }
    }
    a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3)
}

impl<'a> Header<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut b = bytes;
        if take(&mut b, 4)? != MAGIC2 {
            return Err(Error::Magic);
        }
        let h = take(&mut b, 7)?;
        let in_dim = u16::from_le_bytes([h[0], h[1]]) as usize;
        let n_layers = h[2] as usize;
        let part_bytes = u32::from_le_bytes([h[3], h[4], h[5], h[6]]) as usize;
        if in_dim == 0 || in_dim > MAX_DIM2 || n_layers == 0 || n_layers > MAX_LAYERS2 || part_bytes == 0 {
            return Err(Error::Dims);
        }
        let norm = take(&mut b, in_dim * 13)?;
        let mut layers = [None; MAX_LAYERS2];
        let mut inp = in_dim;
        for slot in layers.iter_mut().take(n_layers) {
            let h = take(&mut b, 8)?;
            let out = u16::from_le_bytes([h[0], h[1]]) as usize;
            let (act, shift) = (h[2], h[3] as u32);
            let mult = i32::from_le_bytes([h[4], h[5], h[6], h[7]]);
            if out == 0 || out > MAX_DIM2 || act > 1 || shift > 62 {
                return Err(Error::Dims);
            }
            let bias = take(&mut b, out * 4)?;
            *slot = Some(Layer2 { inp, out, relu: act == 1, shift, mult, bias });
            inp = out;
        }
        if !b.is_empty() {
            return Err(Error::Trailing);
        }
        Ok(Header { in_dim, part_bytes, norm, layers, n_layers })
    }

    pub fn layer(&self, l: usize) -> Layer2<'a> {
        self.layers[l].unwrap()
    }

    /// Expected byte length of part `p` of layer `l`.
    pub fn part_len(&self, l: usize, p: usize) -> usize {
        let ly = self.layer(l);
        let rpp = ly.rows_per_part(self.part_bytes);
        let rows = rpp.min(ly.out - p * rpp);
        rows * ly.inp
    }

    /// Total number of weights.
    pub fn n_weights(&self) -> usize {
        (0..self.n_layers).map(|l| self.layer(l).inp * self.layer(l).out).sum()
    }

    /// Score of the first output. `weights(l, p, f)` must call `f` with part `p` of layer `l`.
    pub fn score<W: FnMut(usize, usize, &mut dyn FnMut(&[u8]))>(&self, feats: &[i64], mut weights: W) -> i32 {
        assert!(feats.len() == self.in_dim, "feature count");
        let mut a = alloc_vec(MAX_DIM2);
        let mut b = alloc_vec(MAX_DIM2);
        for i in 0..self.in_dim {
            let n = &self.norm[13 * i..13 * i + 13];
            let off = i64::from_le_bytes(n[0..8].try_into().unwrap());
            let mul = i32::from_le_bytes(n[8..12].try_into().unwrap()) as i64;
            let d = feats[i].saturating_sub(off).clamp(-(1 << 40), 1 << 40);
            a[i] = clamp8(d.saturating_mul(mul) >> (n[12] as u32).min(62));
        }
        let mut result = 0i32;
        for l in 0..self.n_layers {
            let ly = self.layer(l);
            let last = l + 1 == self.n_layers;
            let rpp = ly.rows_per_part(self.part_bytes);
            for p in 0..ly.n_parts(self.part_bytes) {
                let r0 = p * rpp;
                let expect = self.part_len(l, p);
                let x = &a[..ly.inp];
                let bo = &mut b;
                weights(l, p, &mut |w: &[u8]| {
                    assert!(w.len() == expect, "weight part size");
                    for (k, row) in w.chunks_exact(ly.inp).enumerate() {
                        let r = r0 + k;
                        let mut acc = i32::from_le_bytes(ly.bias[4 * r..4 * r + 4].try_into().unwrap()).wrapping_add(dot_i8(row, x));
                        if ly.relu && acc < 0 {
                            acc = 0;
                        }
                        let y = (acc as i64 * ly.mult as i64) >> ly.shift;
                        if last {
                            if r == 0 {
                                result = y.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                            }
                        } else {
                            bo[r] = clamp8(y);
                        }
                    }
                });
            }
            if !last {
                a[..ly.out].copy_from_slice(&b[..ly.out]);
            }
        }
        result
    }
}

impl Header<'_> {
    /// [`Header::score`] with the products of each part computed by `dots(l, p, x, out)`: `out[k]` must be the sum of
    /// row k of part p of layer l times `x`, modulo 2^32 (as [`dot_i8`]). Same result as `score` (for a host that
    /// computes the matrix-vector products itself; the weights then never enter the contract memory).
    pub fn score_dots<D: FnMut(usize, usize, &[i8], &mut [i32])>(&self, feats: &[i64], mut dots: D) -> i32 {
        assert!(feats.len() == self.in_dim, "feature count");
        let mut a = alloc_vec(MAX_DIM2);
        let mut b = alloc_vec(MAX_DIM2);
        for i in 0..self.in_dim {
            let n = &self.norm[13 * i..13 * i + 13];
            let off = i64::from_le_bytes(n[0..8].try_into().unwrap());
            let mul = i32::from_le_bytes(n[8..12].try_into().unwrap()) as i64;
            let d = feats[i].saturating_sub(off).clamp(-(1 << 40), 1 << 40);
            a[i] = clamp8(d.saturating_mul(mul) >> (n[12] as u32).min(62));
        }
        let mut result = 0i32;
        let mut acc = alloc::vec![0i32; MAX_DIM2];
        for l in 0..self.n_layers {
            let ly = self.layer(l);
            let last = l + 1 == self.n_layers;
            let rpp = ly.rows_per_part(self.part_bytes);
            for p in 0..ly.n_parts(self.part_bytes) {
                let r0 = p * rpp;
                let rows = self.part_len(l, p) / ly.inp;
                dots(l, p, &a[..ly.inp], &mut acc[..rows]);
                for (k, &d) in acc[..rows].iter().enumerate() {
                    let r = r0 + k;
                    let mut acc = i32::from_le_bytes(ly.bias[4 * r..4 * r + 4].try_into().unwrap()).wrapping_add(d);
                    if ly.relu && acc < 0 {
                        acc = 0;
                    }
                    let y = (acc as i64 * ly.mult as i64) >> ly.shift;
                    if last {
                        if r == 0 {
                            result = y.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                        }
                    } else {
                        b[r] = clamp8(y);
                    }
                }
            }
            if !last {
                a[..ly.out].copy_from_slice(&b[..ly.out]);
            }
        }
        result
    }
}

extern crate alloc;
fn alloc_vec(n: usize) -> alloc::vec::Vec<i8> {
    alloc::vec![0i8; n]
}

/// Build a random TM02 model (header, parts per layer) for cost measurements; weights are deterministic.
pub fn random(in_dim: usize, hidden: &[usize], part_bytes: usize, seed: u64) -> (alloc::vec::Vec<u8>, alloc::vec::Vec<alloc::vec::Vec<alloc::vec::Vec<u8>>>) {
    use alloc::vec::Vec;
    let mut s = seed;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut h: Vec<u8> = MAGIC2.to_vec();
    let dims: Vec<usize> = hidden.iter().copied().chain([1]).collect();
    h.extend((in_dim as u16).to_le_bytes());
    h.push(dims.len() as u8);
    h.extend((part_bytes as u32).to_le_bytes());
    for _ in 0..in_dim {
        h.extend(0i64.to_le_bytes());
        h.extend(1i32.to_le_bytes());
        h.push(0);
    }
    let mut parts = Vec::new();
    let mut inp = in_dim;
    for (k, &out) in dims.iter().enumerate() {
        let last = k + 1 == dims.len();
        // keep activations in range: shift ~ log2(inp) + 7
        let shift = 7 + (usize::BITS - inp.leading_zeros()) as u8;
        h.extend((out as u16).to_le_bytes());
        h.push((!last) as u8);
        h.push(shift);
        h.extend(1i32.to_le_bytes());
        for _ in 0..out {
            h.extend(((rnd() % 2001) as i32 - 1000).to_le_bytes());
        }
        let rpp = (part_bytes / inp).max(1);
        let w: Vec<u8> = (0..out * inp).map(|_| (rnd() % 255) as u8 ^ 0x80).collect();
        parts.push(w.chunks(rpp * inp).map(|c| c.to_vec()).collect());
        inp = out;
    }
    (h, parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        for n in [1, 15, 16, 17, 64, 100] {
            let w: Vec<u8> = (0..n).map(|i| (i * 37 % 256) as u8).collect();
            let x: Vec<i8> = (0..n).map(|i| ((i * 53 % 255) as i32 - 127) as i8).collect();
            let naive: i32 = w.iter().zip(&x).map(|(&a, &b)| a as i8 as i32 * b as i32).sum();
            assert_eq!(dot_i8(&w, &x), naive);
        }
    }

    #[test]
    fn score_dots_equals_score() {
        let f: Vec<i64> = (0..48).map(|i| (i * 11 % 60) as i64 - 30).collect();
        for part in [200usize, 1 << 20] {
            let (h, parts) = random(48, &[96, 64], part, 5);
            let hd = Header::parse(&h).unwrap();
            let s = hd.score(&f, |l, p, g| g(&parts[l][p]));
            let d = hd.score_dots(&f, |l, p, x, out| {
                for (k, row) in parts[l][p].chunks_exact(x.len()).enumerate() {
                    out[k] = dot_i8(row, x);
                }
            });
            assert_eq!(s, d);
        }
    }

    #[test]
    fn parts_give_same_score_as_one_part() {
        let f: Vec<i64> = (0..48).map(|i| (i * 7 % 50) as i64 - 25).collect();
        let (h1, p1) = random(48, &[96, 64], 1 << 20, 3);
        let (h2, p2) = random(48, &[96, 64], 200, 3);
        let s1 = Header::parse(&h1).unwrap().score(&f, |l, p, g| g(&p1[l][p]));
        let hd = Header::parse(&h2).unwrap();
        assert!(hd.layer(0).n_parts(200) > 1);
        let s2 = hd.score(&f, |l, p, g| g(&p2[l][p]));
        assert_eq!(s1, s2);
        assert_ne!(s1, 0);
    }
}
