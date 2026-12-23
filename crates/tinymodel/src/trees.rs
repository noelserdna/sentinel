//! TM03: integer ensembles of decision trees (gradient-boosted trees, random forests, a single tree).
//!
//! Format and rules in `TM03.md`. Same principles as TM01: no floats, no `unsafe`, no allocation while scoring,
//! little-endian data read in place, every rescale an arithmetic shift right (floor), explicit saturation.
//!
//! ```text
//! header  "TM03" | version u8 (1) | layout u8 | n_features u8 | n_classes u8 | n_trees u16 | max_depth u8 | flags u8 (0)
//! base    i32[n_classes]
//! norm    n_features x { offset i64 | mul i32 | shift u8 }
//! trees   layout 0 (explicit): n_trees x { n_internal u16 | n_internal x { feature u8 | threshold i32 | left u16 | right u16 }
//!                                          | (n_internal + 1) x leaf i32 }
//!         layout 1 (complete): n_trees x { (2^max_depth - 1) x { feature u8 | threshold i32 } | 2^max_depth x leaf i32 }
//! ```
//!
//! Input: `x[i] = clamp_i32(sat_mul(sat_sub(f[i], offset), mul) >> shift)`. A node sends `x[feature] <= threshold` to the
//! left. In layout 0 a child with bit 15 set is the leaf `child & 0x7fff`, otherwise an internal node. Tree `t` adds its
//! leaf to class `t % n_classes`; sums are i64 and the result is clamped to i32 once, at the end.
//!
//! `parse` is O(n_trees) and checks only sizes; `eval` checks every index it follows, so a blob that passes `parse`
//! never makes `eval` panic or loop (it returns an error). `validate` is the full O(nodes) check a contract runs once,
//! when a model is published: features in range, every node and leaf reached exactly once (no cycles, no sharing),
//! depth equal to `max_depth`.
extern crate alloc;

pub const MAGIC3: &[u8; 4] = b"TM03";
pub const VERSION3: u8 = 1;
pub const LAYOUT_EXPLICIT: u8 = 0;
pub const LAYOUT_COMPLETE: u8 = 1;
/// Feature indices are `u8`.
pub const MAX_FEATURES3: usize = 255;
pub const MAX_CLASSES3: usize = 32;
/// Internal nodes per tree in layout 0 (leaves: one more). Child references are 15 bits.
pub const MAX_NODES3: usize = 4095;
/// Longest root-to-leaf path (internal nodes on it).
pub const MAX_DEPTH3: usize = 24;
/// Child flag: the rest of the `u16` is a leaf index.
pub const LEAF: u16 = 0x8000;

const HDR: usize = 12;
const NORM: usize = 13;
const NODE0: usize = 9;
const NODE1: usize = 5;
const LEAF_BYTES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeError {
    Magic,
    Version,
    /// Fewer bytes than the header says.
    Truncated,
    /// More bytes than the header says.
    Trailing,
    /// A header field out of range.
    Dims,
    /// A child index out of range.
    Child,
    /// A feature index `>= n_features`.
    Feature,
    /// A path longer than `max_depth` (or, in `validate`, no path as long as `max_depth`).
    Depth,
    /// A node or leaf reached twice or never (cycle, sharing or garbage).
    Shape,
    /// Wrong number of features or output slots.
    Input,
}

/// A parsed TM03 blob; borrows the bytes.
#[derive(Clone, Copy)]
pub struct Forest<'a> {
    pub layout: u8,
    pub n_features: usize,
    pub n_classes: usize,
    pub n_trees: usize,
    pub max_depth: usize,
    /// Internal nodes and leaves, all trees.
    pub n_internal: usize,
    pub n_leaves: usize,
    base: &'a [u8],
    norm: &'a [u8],
    trees: &'a [u8],
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], TreeError> {
    if b.len() < n {
        return Err(TreeError::Truncated);
    }
    let (h, t) = b.split_at(n);
    *b = t;
    Ok(h)
}

#[inline(always)]
fn i32_at(b: &[u8], p: usize) -> i32 {
    i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}

#[inline(always)]
fn u16_at(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}

#[inline(always)]
fn clamp32(v: i64) -> i32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn bit(m: &mut [u64; 64], i: usize) -> bool {
    let (w, b) = (i / 64, 1u64 << (i % 64));
    let was = m[w] & b != 0;
    m[w] |= b;
    was
}

impl<'a> Forest<'a> {
    /// Parse a TM03 blob: header fields in range and sizes consistent, nothing else. O(n_trees).
    pub fn parse(bytes: &'a [u8]) -> Result<Self, TreeError> {
        let mut b = bytes;
        let h = take(&mut b, HDR)?;
        if &h[0..4] != MAGIC3 {
            return Err(TreeError::Magic);
        }
        if h[4] != VERSION3 {
            return Err(TreeError::Version);
        }
        let (layout, nf, nc) = (h[5], h[6] as usize, h[7] as usize);
        let nt = u16_at(h, 8) as usize;
        let (md, flags) = (h[10] as usize, h[11]);
        if layout > LAYOUT_COMPLETE || nf == 0 || nc == 0 || nc > MAX_CLASSES3 || nt == 0 || nt % nc != 0 || md > MAX_DEPTH3 || flags != 0 {
            return Err(TreeError::Dims);
        }
        let base = take(&mut b, nc * 4)?;
        let norm = take(&mut b, nf * NORM)?;
        if (0..nf).any(|i| norm[NORM * i + 12] > 63) {
            return Err(TreeError::Dims);
        }
        let trees = b;
        let (n_internal, n_leaves);
        if layout == LAYOUT_COMPLETE {
            let (ni, nl) = ((1usize << md) - 1, 1usize << md);
            let size = (ni * NODE1 + nl * LEAF_BYTES).checked_mul(nt).ok_or(TreeError::Truncated)?;
            if trees.len() < size {
                return Err(TreeError::Truncated);
            }
            if trees.len() > size {
                return Err(TreeError::Trailing);
            }
            n_internal = ni * nt;
            n_leaves = nl * nt;
        } else {
            let (mut off, mut ni_sum) = (0usize, 0usize);
            for _ in 0..nt {
                if trees.len() < off + 2 {
                    return Err(TreeError::Truncated);
                }
                let ni = u16_at(trees, off) as usize;
                if ni > MAX_NODES3 {
                    return Err(TreeError::Dims);
                }
                off += 2 + ni * NODE0 + (ni + 1) * LEAF_BYTES;
                if trees.len() < off {
                    return Err(TreeError::Truncated);
                }
                ni_sum += ni;
            }
            if trees.len() > off {
                return Err(TreeError::Trailing);
            }
            n_internal = ni_sum;
            n_leaves = ni_sum + nt;
        }
        Ok(Forest { layout, n_features: nf, n_classes: nc, n_trees: nt, max_depth: md, n_internal, n_leaves, base, norm, trees })
    }

    /// Full structural check, O(nodes), no allocation (two 4096-bit maps on the stack).
    pub fn validate(&self) -> Result<(), TreeError> {
        let nf = self.n_features;
        if self.layout == LAYOUT_COMPLETE {
            let ni = (1usize << self.max_depth) - 1;
            let per = ni * NODE1 + (ni + 1) * LEAF_BYTES;
            for t in 0..self.n_trees {
                let nodes = &self.trees[t * per..t * per + ni * NODE1];
                if (0..ni).any(|n| nodes[n * NODE1] as usize >= nf) {
                    return Err(TreeError::Feature);
                }
            }
            return Ok(());
        }
        let mut off = 0usize;
        let mut deepest = 0usize;
        for _ in 0..self.n_trees {
            let ni = u16_at(self.trees, off) as usize;
            let nodes = &self.trees[off + 2..off + 2 + ni * NODE0];
            off += 2 + ni * NODE0 + (ni + 1) * LEAF_BYTES;
            if ni == 0 {
                continue;
            }
            let (mut seen_n, mut seen_l) = ([0u64; 64], [0u64; 64]);
            let (mut cnt_n, mut cnt_l) = (0usize, 0usize);
            // DFS; each entry is (node, depth of node). Pushing two children per pop keeps the stack within depth + 2.
            let mut stack = [(0u16, 0u8); MAX_DEPTH3 + 2];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let (n, d) = (stack[sp].0 as usize, stack[sp].1 as usize);
                if bit(&mut seen_n, n) {
                    return Err(TreeError::Shape);
                }
                cnt_n += 1;
                let p = n * NODE0;
                if nodes[p] as usize >= nf {
                    return Err(TreeError::Feature);
                }
                for c in [u16_at(nodes, p + 5), u16_at(nodes, p + 7)] {
                    if c & LEAF != 0 {
                        let l = (c & !LEAF) as usize;
                        if l > ni {
                            return Err(TreeError::Child);
                        }
                        if bit(&mut seen_l, l) {
                            return Err(TreeError::Shape);
                        }
                        cnt_l += 1;
                        if d + 1 > self.max_depth {
                            return Err(TreeError::Depth);
                        }
                        deepest = deepest.max(d + 1);
                    } else {
                        if c as usize >= ni {
                            return Err(TreeError::Child);
                        }
                        // an internal child at depth d + 1 has leaves at depth >= d + 2
                        if d + 2 > self.max_depth || sp >= stack.len() {
                            return Err(TreeError::Depth);
                        }
                        stack[sp] = (c, (d + 1) as u8);
                        sp += 1;
                    }
                }
            }
            if cnt_n != ni || cnt_l != ni + 1 {
                return Err(TreeError::Shape);
            }
        }
        if deepest != self.max_depth {
            return Err(TreeError::Depth);
        }
        Ok(())
    }

    /// Raw features to the i32 inputs the thresholds are written in.
    pub fn normalize(&self, f: &[i64], x: &mut [i32]) -> Result<(), TreeError> {
        if f.len() != self.n_features || x.len() < self.n_features {
            return Err(TreeError::Input);
        }
        for i in 0..self.n_features {
            let n = &self.norm[NORM * i..NORM * i + NORM];
            let off = i64::from_le_bytes([n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]]);
            let mul = i32_at(n, 8) as i64;
            let d = f[i].saturating_sub(off).saturating_mul(mul) >> n[12];
            x[i] = clamp32(d);
        }
        Ok(())
    }

    /// Sum of the trees for every class: `out[k] = clamp_i32(base[k] + sum of leaves of trees t with t % n_classes == k)`.
    pub fn eval(&self, f: &[i64], out: &mut [i32]) -> Result<(), TreeError> {
        if out.len() < self.n_classes {
            return Err(TreeError::Input);
        }
        let mut x = [0i32; MAX_FEATURES3];
        self.normalize(f, &mut x)?;
        let nf = self.n_features;
        let nc = self.n_classes;
        let mut acc = [0i64; MAX_CLASSES3];
        for k in 0..nc {
            acc[k] = i32_at(self.base, 4 * k) as i64;
        }
        let md = self.max_depth;
        if self.layout == LAYOUT_COMPLETE {
            let ni = (1usize << md) - 1;
            let per = ni * NODE1 + (ni + 1) * LEAF_BYTES;
            let mut k = 0usize;
            for tree in self.trees.chunks_exact(per) {
                let (nodes, leaves) = tree.split_at(ni * NODE1);
                let mut n = 0usize;
                for _ in 0..md {
                    let p = n * NODE1;
                    let fi = nodes[p] as usize;
                    if fi >= nf {
                        return Err(TreeError::Feature);
                    }
                    n = 2 * n + 1 + (x[fi] > i32_at(nodes, p + 1)) as usize;
                }
                acc[k] += i32_at(leaves, (n - ni) * LEAF_BYTES) as i64;
                k += 1;
                if k == nc {
                    k = 0;
                }
            }
        } else {
            let mut off = 0usize;
            let mut k = 0usize;
            for _ in 0..self.n_trees {
                let ni = u16_at(self.trees, off) as usize;
                let nodes = &self.trees[off + 2..off + 2 + ni * NODE0];
                let leaves = &self.trees[off + 2 + ni * NODE0..off + 2 + ni * NODE0 + (ni + 1) * LEAF_BYTES];
                off += 2 + ni * NODE0 + (ni + 1) * LEAF_BYTES;
                let mut leaf = 0usize;
                if ni > 0 {
                    let mut n = 0usize;
                    let mut steps = 0usize;
                    loop {
                        if steps == md {
                            return Err(TreeError::Depth);
                        }
                        steps += 1;
                        let p = n * NODE0;
                        let fi = nodes[p] as usize;
                        if fi >= nf {
                            return Err(TreeError::Feature);
                        }
                        let c = if x[fi] <= i32_at(nodes, p + 1) { u16_at(nodes, p + 5) } else { u16_at(nodes, p + 7) };
                        if c & LEAF != 0 {
                            leaf = (c & !LEAF) as usize;
                            if leaf > ni {
                                return Err(TreeError::Child);
                            }
                            break;
                        }
                        n = c as usize;
                        if n >= ni {
                            return Err(TreeError::Child);
                        }
                    }
                }
                acc[k] += i32_at(leaves, leaf * LEAF_BYTES) as i64;
                k += 1;
                if k == nc {
                    k = 0;
                }
            }
        }
        for k in 0..nc {
            out[k] = clamp32(acc[k]);
        }
        Ok(())
    }

    /// Score of a single-output model (class 0 of a multi-class one).
    pub fn score(&self, f: &[i64]) -> Result<i32, TreeError> {
        let mut o = [0i32; MAX_CLASSES3];
        self.eval(f, &mut o)?;
        Ok(o[0])
    }

    /// Predicted class: `score > 0` for one output, otherwise the first index of the largest score.
    pub fn class(&self, f: &[i64]) -> Result<usize, TreeError> {
        let mut o = [0i32; MAX_CLASSES3];
        self.eval(f, &mut o)?;
        if self.n_classes == 1 {
            return Ok((o[0] > 0) as usize);
        }
        let mut best = 0;
        for k in 1..self.n_classes {
            if o[k] > o[best] {
                best = k;
            }
        }
        Ok(best)
    }
}

/// One tree for layout 0, LightGBM style: `left`/`right` are internal node indices, or `LEAF | leaf index`.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub feature: alloc::vec::Vec<u8>,
    pub threshold: alloc::vec::Vec<i32>,
    pub left: alloc::vec::Vec<u16>,
    pub right: alloc::vec::Vec<u16>,
    pub leaf: alloc::vec::Vec<i32>,
}

fn header(layout: u8, nf: usize, nc: usize, nt: usize, depth: usize, base: &[i32], norm: &[(i64, i32, u8)]) -> alloc::vec::Vec<u8> {
    assert!(base.len() == nc && norm.len() == nf);
    let mut v = MAGIC3.to_vec();
    v.extend([VERSION3, layout, nf as u8, nc as u8]);
    v.extend((nt as u16).to_le_bytes());
    v.extend([depth as u8, 0]);
    for b in base {
        v.extend(b.to_le_bytes());
    }
    for (o, m, s) in norm {
        v.extend(o.to_le_bytes());
        v.extend(m.to_le_bytes());
        v.push(*s);
    }
    v
}

/// Serialize a layout-0 model (no checks: run `parse` and `validate` on the result).
pub fn build_explicit(nc: usize, max_depth: usize, base: &[i32], norm: &[(i64, i32, u8)], trees: &[Tree]) -> alloc::vec::Vec<u8> {
    let mut v = header(LAYOUT_EXPLICIT, norm.len(), nc, trees.len(), max_depth, base, norm);
    for t in trees {
        v.extend((t.feature.len() as u16).to_le_bytes());
        for n in 0..t.feature.len() {
            v.push(t.feature[n]);
            v.extend(t.threshold[n].to_le_bytes());
            v.extend(t.left[n].to_le_bytes());
            v.extend(t.right[n].to_le_bytes());
        }
        for l in &t.leaf {
            v.extend(l.to_le_bytes());
        }
    }
    v
}

/// Serialize a layout-1 model: per tree `(feature, threshold)` of the `2^depth - 1` nodes in heap order, and the
/// `2^depth` leaves.
pub fn build_complete(nc: usize, depth: usize, base: &[i32], norm: &[(i64, i32, u8)], trees: &[(alloc::vec::Vec<(u8, i32)>, alloc::vec::Vec<i32>)]) -> alloc::vec::Vec<u8> {
    let mut v = header(LAYOUT_COMPLETE, norm.len(), nc, trees.len(), depth, base, norm);
    for (nodes, leaves) in trees {
        assert!(nodes.len() == (1 << depth) - 1 && leaves.len() == 1 << depth);
        for (f, t) in nodes {
            v.push(*f);
            v.extend(t.to_le_bytes());
        }
        for l in leaves {
            v.extend(l.to_le_bytes());
        }
    }
    v
}

/// A random model of full trees of `depth` (for cost measurements): identity normalization, thresholds and inputs in
/// [-4096, 4096], leaves in [-2^16, 2^16]. Layout 0 and 1 give the same scores for the same seed.
pub fn random(layout: u8, nf: usize, nc: usize, n_trees: usize, depth: usize, seed: u64) -> alloc::vec::Vec<u8> {
    use alloc::vec::Vec;
    let mut s = seed;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let norm: Vec<(i64, i32, u8)> = (0..nf).map(|_| (0, 1, 0)).collect();
    let base: Vec<i32> = (0..nc).map(|k| k as i32 * 100 - 50).collect();
    let ni = (1usize << depth) - 1;
    let mut heap = Vec::new();
    for _ in 0..n_trees {
        let nodes: Vec<(u8, i32)> = (0..ni).map(|_| ((rnd() % nf as u32) as u8, (rnd() % 8193) as i32 - 4096)).collect();
        let leaves: Vec<i32> = (0..=ni).map(|_| (rnd() % 131_073) as i32 - 65_536).collect();
        heap.push((nodes, leaves));
    }
    if layout == LAYOUT_COMPLETE {
        return build_complete(nc, depth, &base, &norm, &heap);
    }
    // the same full trees in layout 0: heap node n -> internal index n; heap children beyond the last level -> leaves
    let trees: Vec<Tree> = heap
        .iter()
        .map(|(nodes, leaves)| {
            let child = |c: usize| if c >= ni { LEAF | (c - ni) as u16 } else { c as u16 };
            Tree {
                feature: nodes.iter().map(|n| n.0).collect(),
                threshold: nodes.iter().map(|n| n.1).collect(),
                left: (0..ni).map(|n| child(2 * n + 1)).collect(),
                right: (0..ni).map(|n| child(2 * n + 2)).collect(),
                leaf: leaves.clone(),
            }
        })
        .collect();
    build_explicit(nc, depth, &base, &norm, &trees)
}

/// SplitMix64, the input generator shared with `tools/tm03.py` for the equality tests.
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// One test feature: extremes, full range, log-uniform magnitudes and a dense band around zero (where the
    /// thresholds are), so ties `x == threshold` and saturation both happen.
    pub fn feature(&mut self) -> i64 {
        let r = self.next();
        match r & 7 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => self.next() as i64,
            3 => {
                let v = self.next() as i64;
                v >> (self.next() % 64)
            }
            _ => (self.next() % 8193) as i64 - 4096,
        }
    }
}

/// FNV-1a 64 over bytes (digest of test outputs; no hash dependency in a `no_std` crate).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn stump_model() -> Vec<u8> {
        // x0 <= 10 ? (x1 <= -5 ? 1 : 2) : 3 ; plus a constant tree 100; base 7
        let t = Tree {
            feature: vec![0, 1],
            threshold: vec![10, -5],
            left: vec![1, LEAF],
            right: vec![LEAF | 2, LEAF | 1],
            leaf: vec![1, 2, 3],
        };
        let c = Tree { leaf: vec![100], ..Default::default() };
        build_explicit(1, 2, &[7], &[(0, 1, 0), (0, 1, 0)], &[t, c])
    }

    #[test]
    fn small_tree_by_hand() {
        let b = stump_model();
        let m = Forest::parse(&b).unwrap();
        m.validate().unwrap();
        assert_eq!(m.n_internal, 2);
        assert_eq!(m.n_leaves, 4);
        assert_eq!(m.score(&[10, -5]).unwrap(), 7 + 1 + 100); // ties go left
        assert_eq!(m.score(&[10, -4]).unwrap(), 7 + 2 + 100);
        assert_eq!(m.score(&[11, -100]).unwrap(), 7 + 3 + 100);
        assert_eq!(m.score(&[i64::MIN, i64::MAX]).unwrap(), 7 + 2 + 100);
        assert_eq!(m.class(&[11, 0]).unwrap(), 1);
    }

    #[test]
    fn normalization_saturates_and_floors() {
        let t = Tree { feature: vec![0], threshold: vec![-1], left: vec![LEAF], right: vec![LEAF | 1], leaf: vec![-1, 1] };
        let b = build_explicit(1, 1, &[0], &[(3, -5, 2)], &[t]);
        let m = Forest::parse(&b).unwrap();
        m.validate().unwrap();
        let mut x = [0i32; 1];
        m.normalize(&[4], &mut x).unwrap();
        assert_eq!(x[0], -2); // (4 - 3) * -5 = -5, >> 2 = floor(-1.25) = -2
        m.normalize(&[i64::MIN], &mut x).unwrap();
        assert_eq!(x[0], i32::MAX); // sat_sub -> MIN, * -5 -> MAX, >> 2, clamp
        m.normalize(&[i64::MAX], &mut x).unwrap();
        assert_eq!(x[0], i32::MIN);
    }

    #[test]
    fn sum_saturates_once_at_the_end() {
        let big = |v: i32| Tree { leaf: vec![v], ..Default::default() };
        let b = build_explicit(1, 0, &[i32::MAX], &[(0, 1, 0)], &[big(i32::MAX), big(i32::MIN), big(i32::MIN)]);
        let m = Forest::parse(&b).unwrap();
        m.validate().unwrap();
        // i64: MAX + MAX + MIN + MIN = -2, no clamping in between
        assert_eq!(m.score(&[0]).unwrap(), -2);
        let b = build_explicit(1, 0, &[i32::MAX], &[(0, 1, 0)], &[big(5)]);
        assert_eq!(Forest::parse(&b).unwrap().score(&[0]).unwrap(), i32::MAX);
    }

    #[test]
    fn layouts_agree_and_multiclass() {
        let mut g = SplitMix(9);
        for (nc, nt, d) in [(1, 16, 3), (3, 12, 5), (2, 8, 1), (1, 4, 0)] {
            let b0 = random(LAYOUT_EXPLICIT, 10, nc, nt, d, 42);
            let b1 = random(LAYOUT_COMPLETE, 10, nc, nt, d, 42);
            let (m0, m1) = (Forest::parse(&b0).unwrap(), Forest::parse(&b1).unwrap());
            m0.validate().unwrap();
            m1.validate().unwrap();
            for _ in 0..2000 {
                let f: Vec<i64> = (0..10).map(|_| g.feature()).collect();
                let (mut o0, mut o1) = ([0i32; 4], [0i32; 4]);
                m0.eval(&f, &mut o0).unwrap();
                m1.eval(&f, &mut o1).unwrap();
                assert_eq!(o0, o1);
            }
        }
    }

    #[test]
    fn validate_rejects_bad_structure() {
        let mk = |left: Vec<u16>, right: Vec<u16>, feat: Vec<u8>, depth: usize| {
            let n = feat.len();
            let t = Tree { feature: feat, threshold: vec![0; n], left, right, leaf: vec![0; n + 1] };
            build_explicit(1, depth, &[0], &[(0, 1, 0), (0, 1, 0)], &[t])
        };
        let check = |b: Vec<u8>| Forest::parse(&b).and_then(|m| m.validate());
        assert_eq!(check(mk(vec![1, LEAF], vec![LEAF | 1, LEAF | 2], vec![0, 1], 2)), Ok(()));
        // cycle: node 1 points back to 0
        assert_eq!(check(mk(vec![1, 0], vec![LEAF | 1, LEAF | 2], vec![0, 1], 2)), Err(TreeError::Depth));
        assert_eq!(check(mk(vec![1, 0], vec![LEAF | 1, LEAF | 2], vec![0, 1], 9)), Err(TreeError::Shape));
        // leaf used twice, leaf 2 never
        assert_eq!(check(mk(vec![1, LEAF], vec![LEAF | 1, LEAF | 1], vec![0, 1], 2)), Err(TreeError::Shape));
        // leaf out of range, node out of range, feature out of range
        assert_eq!(check(mk(vec![1, LEAF | 3], vec![LEAF | 1, LEAF | 2], vec![0, 1], 2)), Err(TreeError::Child));
        assert_eq!(check(mk(vec![2, LEAF], vec![LEAF | 1, LEAF | 2], vec![0, 1], 2)), Err(TreeError::Child));
        assert_eq!(check(mk(vec![1, LEAF], vec![LEAF | 1, LEAF | 2], vec![0, 2], 2)), Err(TreeError::Feature));
        // declared depth larger than the real one
        assert_eq!(check(mk(vec![1, LEAF], vec![LEAF | 1, LEAF | 2], vec![0, 1], 3)), Err(TreeError::Depth));
        // unreachable node 1 (root has two leaves; leaf 2 never reached either)
        assert_eq!(check(mk(vec![LEAF, LEAF], vec![LEAF | 1, LEAF | 2], vec![0, 1], 1)), Err(TreeError::Shape));
    }

    #[test]
    fn parse_rejects_bad_headers() {
        let good = stump_model();
        assert!(Forest::parse(&good).is_ok());
        assert_eq!(Forest::parse(&good[..good.len() - 1]).err(), Some(TreeError::Truncated));
        let mut v = good.clone();
        v.push(0);
        assert_eq!(Forest::parse(&v).err(), Some(TreeError::Trailing));
        let mut v = good.clone();
        v[3] = b'1';
        assert_eq!(Forest::parse(&v).err(), Some(TreeError::Magic));
        let mut v = good.clone();
        v[4] = 2;
        assert_eq!(Forest::parse(&v).err(), Some(TreeError::Version));
        for (i, val) in [(5, 2u8), (6, 0), (7, 0), (10, 25), (11, 1)] {
            let mut v = good.clone();
            v[i] = val;
            assert_eq!(Forest::parse(&v).err(), Some(TreeError::Dims), "byte {i}");
        }
        // huge complete tree count/depth: size check, no allocation, no overflow
        let mut v = random(LAYOUT_COMPLETE, 2, 1, 1, 2, 1);
        v[8] = 0xff;
        v[9] = 0xff;
        v[10] = 24;
        assert_eq!(Forest::parse(&v).err(), Some(TreeError::Truncated));
    }

    /// Mutated and truncated blobs: `parse`, `validate` and `eval` return errors, never panic or loop.
    #[test]
    fn fuzz_corrupt_blobs() {
        let mut g = SplitMix(7);
        let seeds: Vec<Vec<u8>> = vec![
            random(LAYOUT_EXPLICIT, 6, 1, 5, 4, 3),
            random(LAYOUT_COMPLETE, 6, 2, 6, 3, 4),
            stump_model(),
        ];
        let (mut parsed, mut valid, mut evals) = (0u32, 0u32, 0u32);
        for i in 0..60_000u32 {
            let mut b = seeds[(i % 3) as usize].clone();
            let k = 1 + g.next() % 6;
            for _ in 0..k {
                let p = (g.next() % b.len() as u64) as usize;
                match g.next() % 4 {
                    0 => b[p] = g.next() as u8,
                    1 => b[p] ^= 1 << (g.next() % 8),
                    2 => b.truncate(p),
                    _ => b[p] = [0u8, 0xff, 0x80, 0x7f][(g.next() % 4) as usize],
                }
                if b.is_empty() {
                    break;
                }
            }
            if let Ok(m) = Forest::parse(&b) {
                parsed += 1;
                if m.validate().is_ok() {
                    valid += 1;
                }
                let f: Vec<i64> = (0..m.n_features).map(|_| g.feature()).collect();
                let mut o = [0i32; MAX_CLASSES3];
                if m.eval(&f, &mut o).is_ok() {
                    evals += 1;
                }
                let _ = m.eval(&f[..f.len() - 1], &mut o);
            }
        }
        assert!(parsed > 1000 && valid > 100 && evals > 1000, "{parsed} {valid} {evals}");
    }

    /// Vectors written by `tools/tm03.py` (numpy reference): `testdata/tm03/<name>.tm03` and `<name>.expect`
    /// (`n seed fnv1a64`). Same inputs (SplitMix), same outputs bit for bit.
    #[test]
    fn python_reference_vectors() {
        extern crate std;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tm03");
        let mut checked = 0;
        for e in std::fs::read_dir(&dir).expect("testdata/tm03 missing: run tools/tm03.py synth") {
            let p = e.unwrap().path();
            if p.extension().map(|x| x != "expect").unwrap_or(true) {
                continue;
            }
            let exp = std::fs::read_to_string(&p).unwrap();
            let w: Vec<&str> = exp.split_whitespace().collect();
            let (n, seed, fnv) = (w[0].parse::<usize>().unwrap(), w[1].parse::<u64>().unwrap(), u64::from_str_radix(w[2], 16).unwrap());
            let blob = std::fs::read(p.with_extension("tm03")).unwrap();
            let m = Forest::parse(&blob).unwrap();
            m.validate().unwrap();
            let mut g = SplitMix(seed);
            let mut out = Vec::with_capacity(n * m.n_classes * 4);
            let mut o = [0i32; MAX_CLASSES3];
            let mut f = vec![0i64; m.n_features];
            for _ in 0..n {
                for v in f.iter_mut() {
                    *v = g.feature();
                }
                m.eval(&f, &mut o).unwrap();
                for v in &o[..m.n_classes] {
                    out.extend(v.to_le_bytes());
                }
            }
            assert_eq!(fnv1a64(&out), fnv, "{}", p.display());
            std::println!("{}: {} inputs x {} outputs equal to numpy (fnv {:016x})", p.display(), n, m.n_classes, fnv);
            checked += 1;
        }
        assert!(checked > 0);
    }
}
