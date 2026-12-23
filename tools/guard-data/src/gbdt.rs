//! Integer GBDT evaluator (GBT1 arrays: feature, threshold, left, right, leaf_value, roots), used for the fixed-price DEX re-evaluation. Tool-side only: the
//! on-ledger evaluator (TM03) is written separately; this one checks the export and runs the attack bench.
//! Node k: feature[k] >= 0 -> go to left[k] if x[feature[k]] <= threshold[k], else right[k]; feature[k] = -1 -> leaf
//! with value leaf_value[k]. score = base + sum of the leaves reached in each tree (roots.i32), i32 Q12 of y.
use std::fs;

pub struct Gbdt {
    pub feature: Vec<i32>,
    pub threshold: Vec<i32>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub leaf: Vec<i32>,
    pub roots: Vec<i32>,
    pub base: i32,
}

fn read(dir: &str, name: &str) -> Vec<i32> {
    let b = fs::read(format!("{dir}/{name}.i32")).unwrap_or_else(|e| panic!("{dir}/{name}.i32: {e}"));
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Gbdt {
    pub fn load(dir: &str) -> Gbdt {
        let base = read(dir, "base")[0];
        Gbdt {
            feature: read(dir, "feature"), threshold: read(dir, "threshold"), left: read(dir, "left"), right: read(dir, "right"),
            leaf: read(dir, "leaf_value"), roots: read(dir, "roots"), base,
        }
    }

    pub fn score(&self, x: &[i64]) -> i32 {
        let mut s = self.base;
        for &r in &self.roots {
            let mut k = r as usize;
            while self.feature[k] >= 0 {
                k = if x[self.feature[k] as usize] <= self.threshold[k] as i64 { self.left[k] } else { self.right[k] } as usize;
            }
            s = s.wrapping_add(self.leaf[k]);
        }
        s
    }
}
