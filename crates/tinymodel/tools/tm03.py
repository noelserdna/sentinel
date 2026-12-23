#!/usr/bin/env python3
"""TM03 (integer tree ensembles): writer, independent numpy reference and test vectors.

    python tm03.py synth  OUTDIR             synthetic models + vectors (testdata/tm03)
    python tm03.py export SRC.gbt OUTDIR NAME   GBT1 flat arrays (a LightGBM export) -> TM03 blob + vectors,
                                                checked against SRC.check.csv (int_score) and a GBT1 reference

The reference never parses the blob it checks against: it scores from the arrays the blob was written from.
Integer rules (TM03.md): x = clamp_i32(sat64(sat64(f - off) * mul) >> shift); go left if x <= threshold;
sum in int64, clamp to int32 once; tree t adds to class t % n_classes.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
LEAF = 0x8000
M64 = (1 << 64) - 1


# ---------------------------------------------------------------- inputs (same generator as trees::SplitMix)
class SplitMix:
    def __init__(self, seed):
        self.s = seed & M64

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def feature(self):
        r = self.next() & 7
        if r == 0:
            return I64_MIN
        if r == 1:
            return I64_MAX
        if r == 2:
            v = self.next()
            return v - (1 << 64) if v >> 63 else v
        if r == 3:
            v = self.next()
            v = v - (1 << 64) if v >> 63 else v
            return v >> (self.next() % 64)
        return self.next() % 8193 - 4096


def inputs(seed, n, nf):
    g = SplitMix(seed)
    return [[g.feature() for _ in range(nf)] for _ in range(n)]


# ---------------------------------------------------------------- model as arrays
class Model:
    """layout 0: trees = list of dict(feature, threshold, left, right, leaf) with LightGBM-style children
    (>= 0 internal node, < 0 leaf ~c). layout 1: trees = list of (feature[2^d-1], threshold[2^d-1], leaf[2^d])."""

    def __init__(self, layout, nc, depth, base, norm, trees):
        self.layout, self.nc, self.depth, self.base, self.norm, self.trees = layout, nc, depth, base, norm, trees
        self.nf = len(norm)

    def blob(self):
        b = bytearray(b"TM03")
        b += bytes([1, self.layout, self.nf, self.nc])
        b += struct.pack("<HBB", len(self.trees), self.depth, 0)
        b += struct.pack(f"<{self.nc}i", *self.base)
        for off, mul, sh in self.norm:
            b += struct.pack("<qiB", off, mul, sh)
        for t in self.trees:
            if self.layout == 0:
                ni = len(t["feature"])
                b += struct.pack("<H", ni)
                enc = lambda c: c if c >= 0 else LEAF | (~c)
                for n in range(ni):
                    b += struct.pack("<BiHH", t["feature"][n], t["threshold"][n], enc(t["left"][n]), enc(t["right"][n]))
                b += struct.pack(f"<{ni + 1}i", *t["leaf"])
            else:
                f, th, lv = t
                for n in range(len(f)):
                    b += struct.pack("<Bi", f[n], th[n])
                b += struct.pack(f"<{len(lv)}i", *lv)
        return bytes(b)

    # -------- numpy reference
    def normalize(self, X):
        """X: list of lists of Python ints -> (N, nf) int64 array, exact integer semantics."""
        sat = lambda v: max(I64_MIN, min(I64_MAX, v))
        cols = []
        for i, (off, mul, sh) in enumerate(self.norm):
            col = [max(I32_MIN, min(I32_MAX, sat(sat(r[i] - off) * mul) >> sh)) for r in X]
            cols.append(np.array(col, dtype=np.int64))
        return np.stack(cols, axis=1)

    def eval(self, X):
        x = self.normalize(X)
        N = x.shape[0]
        rows = np.arange(N)
        acc = np.zeros((N, self.nc), dtype=np.int64) + np.array(self.base, dtype=np.int64)
        for t_i, t in enumerate(self.trees):
            if self.layout == 1:
                f, th, lv = (np.array(a, dtype=np.int64) for a in t)
                n = np.zeros(N, dtype=np.int64)
                for _ in range(self.depth):
                    n = 2 * n + 1 + (x[rows, f[n]] > th[n])
                leaf = lv[n - (len(lv) - 1)]
            else:
                ni = len(t["feature"])
                lv = np.array(t["leaf"], dtype=np.int64)
                if ni == 0:
                    leaf = np.full(N, lv[0])
                else:
                    f = np.array(t["feature"], dtype=np.int64)
                    th = np.array(t["threshold"], dtype=np.int64)
                    L = np.array(t["left"], dtype=np.int64)
                    R = np.array(t["right"], dtype=np.int64)
                    c = np.zeros(N, dtype=np.int64)  # >= 0: internal node, < 0: leaf ~c
                    for _ in range(self.depth):
                        act = c >= 0
                        n = c[act]
                        c[act] = np.where(x[rows[act], f[n]] <= th[n], L[n], R[n])
                    assert (c < 0).all(), "tree deeper than max_depth"
                    leaf = lv[~c]
            acc[:, t_i % self.nc] += leaf
        return np.clip(acc, I32_MIN, I32_MAX).astype("<i4")


def digests(out):
    b = out.tobytes()
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & M64
    return h, hashlib.blake2b(b, digest_size=32).hexdigest()


def model_id(blob):
    return hashlib.blake2b(blob, digest_size=32).hexdigest()


# ---------------------------------------------------------------- synthetic models
def synth(rng, layout, nf, nc, n_trees, depth, max_leaves=None):
    norm = []
    for i in range(nf):
        if i % 3 == 0:
            norm.append((0, 1, 0))
        else:
            norm.append((int(rng.integers(-1000, 1001)), int(rng.integers(-3000, 3001)), int(rng.integers(0, 13))))
    base = [int(v) for v in rng.integers(-5000, 5001, nc)]

    def thr():
        r = rng.random()
        if r < 0.03:
            return I32_MIN
        if r < 0.06:
            return I32_MAX
        return int(rng.integers(-4096, 4097))

    def leafv():
        r = rng.random()
        if r < 0.02:
            return I32_MAX if rng.random() < 0.5 else I32_MIN
        return int(rng.integers(-(1 << 20), (1 << 20) + 1))

    trees = []
    if layout == 1:
        for _ in range(n_trees):
            ni = (1 << depth) - 1
            trees.append(([int(rng.integers(0, nf)) for _ in range(ni)], [thr() for _ in range(ni)], [leafv() for _ in range(ni + 1)]))
        return Model(1, nc, depth, base, norm, trees)
    deepest = 0
    for t in range(n_trees):
        # leaf-wise growth like LightGBM: splitting leaf L makes internal node s; left keeps L, right is a new leaf
        feat, th, L, R = [], [], [], []
        leaf_parent = {0: None}  # leaf -> (node, side)
        leaf_depth = {0: 0}
        target = 0 if t % 7 == 3 else int(rng.integers(1, max_leaves))
        for s in range(target):
            cand = [l for l, d in leaf_depth.items() if d < depth]
            if not cand:
                break
            lf = cand[int(rng.integers(0, len(cand)))]
            new = len(leaf_depth)
            feat.append(int(rng.integers(0, nf)))
            th.append(thr())
            L.append(~lf)
            R.append(~new)
            par = leaf_parent[lf]
            if par is not None:
                (L if par[1] == 0 else R)[par[0]] = s
            d = leaf_depth[lf] + 1
            leaf_depth[lf] = d
            leaf_depth[new] = d
            leaf_parent[lf] = (s, 0)
            leaf_parent[new] = (s, 1)
        deepest = max(deepest, max(leaf_depth.values()))
        trees.append(dict(feature=feat, threshold=th, left=L, right=R, leaf=[leafv() for _ in range(len(leaf_depth))]))
    return Model(0, nc, deepest, base, norm, trees)


def write_vectors(outdir, name, m, n, seed):
    blob = m.blob()
    X = inputs(seed, n, m.nf)
    out = m.eval(X)
    fnv, b2 = digests(out)
    _, b2_1000 = digests(out[:1000])
    with open(os.path.join(outdir, name + ".tm03"), "wb") as f:
        f.write(blob)
    with open(os.path.join(outdir, name + ".expect"), "w") as f:
        f.write(f"{n} {seed} {fnv:016x} {b2} {b2_1000} {model_id(blob)}\n")
    print(f"{name}: {len(blob)} bytes, {len(m.trees)} trees, depth {m.depth}, model_id {model_id(blob)[:16]}..., "
          f"fnv {fnv:016x}, blake2b(all) {b2[:16]}..., blake2b(first 1000) {b2_1000[:16]}...")


def cmd_synth(outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(2026)
    write_vectors(outdir, "synth_explicit_1c", synth(rng, 0, 12, 1, 64, 8, max_leaves=40), 100_000, 1)
    write_vectors(outdir, "synth_explicit_3c", synth(rng, 0, 9, 3, 30, 6, max_leaves=31), 100_000, 2)
    write_vectors(outdir, "synth_complete_1c", synth(rng, 1, 16, 1, 32, 6), 100_000, 3)
    write_vectors(outdir, "synth_complete_4c", synth(rng, 1, 5, 4, 8, 2), 100_000, 4)


# ---------------------------------------------------------------- real GBDT exports
def load_gbt1(path):
    """GBT1 (LightGBM flat-array export): "GBT1" | i32 x6 (version 1, n_features, n_trees, n_nodes, shift, 0) |
    i32 arrays roots[n_trees], feature, threshold, left, right, leaf_value [n_nodes]; feature -1 = leaf; go left if
    x <= threshold; score = sum of the reached leaf values (no base)."""
    b = open(path, "rb").read()
    assert b[:4] == b"GBT1", "not GBT1"
    ver, nf, nt, nn, shift, _ = struct.unpack_from("<6i", b, 4)
    assert ver == 1
    arr = np.frombuffer(b, dtype="<i4", offset=28)
    assert len(arr) == nt + 5 * nn, "size"
    roots = arr[:nt]
    feat, thr, left, right, leaf = (arr[nt + k * nn: nt + (k + 1) * nn].astype(np.int64) for k in range(5))
    return dict(nf=nf, roots=roots.astype(np.int64), feature=feat, threshold=thr, left=left, right=right, leaf=leaf, shift=shift)


def gbt1_eval(g, X):
    """Independent reference on the GBT1 arrays (global node ids), features used as given (identity scale)."""
    F = np.array(X, dtype=object)
    F = np.clip(F, I32_MIN, I32_MAX).astype(np.int64)  # identity norm: clamp_i32(f)
    out = np.zeros(len(F), dtype=np.int64)
    for r in g["roots"]:
        node = np.full(len(F), r, dtype=np.int64)
        while True:
            f = g["feature"][node]
            inner = f >= 0
            if not inner.any():
                break
            ii = np.nonzero(inner)[0]
            go = F[ii, f[ii]] <= g["threshold"][node[ii]]
            node[ii] = np.where(go, g["left"][node[ii]], g["right"][node[ii]])
        out += g["leaf"][node]
    return np.clip(out, I32_MIN, I32_MAX).astype("<i4").reshape(-1, 1)


def gbt1_to_model(g):
    """Renumber each tree: internal nodes in preorder (children after parents), leaves in visiting order."""
    trees, deepest = [], 0
    for r in g["roots"]:
        feat, th, L, R, lv = [], [], [], [], []

        def walk(n, d):
            nonlocal deepest
            if g["feature"][n] < 0:
                lv.append(int(g["leaf"][n]))
                deepest = max(deepest, d)
                return ~(len(lv) - 1)
            i = len(feat)
            feat.append(int(g["feature"][n])); th.append(int(g["threshold"][n])); L.append(0); R.append(0)
            L[i] = walk(int(g["left"][n]), d + 1)
            R[i] = walk(int(g["right"][n]), d + 1)
            return i

        walk(int(r), 0)
        trees.append(dict(feature=feat, threshold=th, left=L, right=R, leaf=lv))
    return Model(0, 1, deepest, [0], [(0, 1, 0)] * g["nf"], trees)


def cmd_export(src, outdir, name, n=100_000, seed=11):
    g = load_gbt1(src)
    m = gbt1_to_model(g)
    csv = src[: -len(".gbt")] + ".check.csv"
    if os.path.exists(csv):  # the exporter's own integer scores
        rows = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=range(g["nf"] + 1), dtype=np.int64)
        X = [[int(v) for v in r[: g["nf"]]] for r in rows]
        a, b = m.eval(X)[:, 0], gbt1_eval(g, X)[:, 0]
        assert (a == rows[:, -1]).all() and (b == rows[:, -1]).all(), "check.csv int_score differs"
        print(f"{name}: {len(rows)} rows of {os.path.basename(csv)}: TM03 reference = GBT1 reference = int_score")
    X = inputs(seed, n, m.nf)
    a, b = m.eval(X), gbt1_eval(g, X)
    assert (a == b).all(), "TM03 conversion changes the scores"
    write_vectors(outdir, name, m, n, seed)


if __name__ == "__main__":
    if sys.argv[1] == "synth":
        cmd_synth(sys.argv[2])
    elif sys.argv[1] == "export":
        cmd_export(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
        sys.exit(1)
