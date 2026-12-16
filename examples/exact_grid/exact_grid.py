"""Sums that do not depend on their order: exact fp32 arithmetic on a shared grid.

CPU only, numpy only. Every number below is fp32 unless it says fp64.

The idea. Truncate every input to a shared grid: one exponent E for the whole
reduction (the largest exponent among the inputs), and k bits after the
leading bit, so every input is a whole multiple of u = 2^(E - k) and at most
2^(k+1) units in size. A partial sum of any subset of n such numbers is then a
whole number of units below n * 2^(k+1), and fp32 holds it exactly when
k + ceil(log2 n) <= 23. No addition rounds, so every order, tree or ring gives
the same bits. For a dot product, a product of two grid values has at most
2(k+1) significant bits, and the budget is 2(k+1) - 1 + ceil(log2 K) <= 23.

Cases
  A  one sum of n = 4096 values, in many orders (sequential, reversed, random
     permutations, a pairwise tree, numpy's sum, and ranks that each sum a
     slice and then combine in ring or tree order):
       A0 plain fp32 inputs, A1 a shared grid within the budget, A2 two bits
       over the budget, A3 a grid each rank picks from its own slice, A4 the
       shared exponent found with a max over the ranks' local maxima.
  B  a dot product of length K = 131072 (a 1 x K row times K x M columns),
     where one level of truncation leaves k = 2 bits. Two levels: blocks of
     256 with k1 = 7 bits, and the 512 block sums truncated again with
     k2 = 14 bits. The single-device reference sums the blocks in order; the
     "TP" runs give each of C ranks a contiguous range of whole blocks and
     combine the rank sums in ring or tree order.
       B0 plain fp32, B1 two levels at C = 2, 4, 8 and several in-block
       orders, B2 one level with k = 2 (exact, but how accurate), B3 a
       level-1 grid from each rank's own slice, B4 a level-2 grid from each
       rank's own blocks, B5 rank boundaries that cut blocks in half, B6 rank
       sums rounded to bf16 before the cross-rank sum, B7 block sums put on a
       grid that bf16 holds, sent as bf16, and summed in fp32.
  C  a hierarchical norm: the square root of a sum of squares, where the
     lower level passes either its sum of squares s or its norm sqrt(s).

Run:  python exact_grid.py [--out results-cpu.json]
"""
import argparse
import json
import math
import platform

import numpy as np

F32 = np.float32
RNG = np.random.default_rng(20261209)
CHECKS = []
MEASURES = []


def vote(name, ok, expect="pass", **kw):
    CHECKS.append({"check": name, "result": "pass" if ok else "fail", "expect": expect,
                   "as_expected": (ok and expect == "pass") or (not ok and expect == "fail"), **kw})
    mark = "ok " if CHECKS[-1]["as_expected"] else "!! "
    print(f"{mark}[{CHECKS[-1]['result']:4s} expect {expect}] {name} {kw if kw else ''}")


def measure(name, value, **kw):
    MEASURES.append({"measure": name, "value": value, **kw})
    print(f"   {name}: {value} {kw if kw else ''}")


# ----------------------------------------------------------------------------- grid
def max_exp(x, axis=None):
    """floor(log2(max |x|)) along axis (exact: frexp gives x = m * 2^e with m in [0.5, 1))."""
    m = np.max(np.abs(x.astype(np.float64)), axis=axis, keepdims=axis is not None)
    _, e = np.frexp(m)
    return (e - 1).astype(np.int64)


def truncate(x, E, k):
    """Truncate x toward zero to whole multiples of 2^(E - k). E broadcasts against x."""
    u = np.ldexp(1.0, (E - k))
    return (np.trunc(x.astype(np.float64) / u) * u).astype(F32)


def bits(a):
    return np.ascontiguousarray(a, dtype=F32).view(np.uint32)


def same(a, b):
    return np.array_equal(bits(a), bits(b))


def bf16(a):
    """Round fp32 to bf16 (nearest even), returned as fp32."""
    u = bits(a).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(F32)


# ----------------------------------------------------------------------------- sum orders (axis 0)
def seq(x):
    acc = np.zeros(x.shape[1:], F32)
    for row in x:
        acc = (acc + row).astype(F32)
    return acc


def tree(x):
    x = x.astype(F32)
    while x.shape[0] > 1:
        if x.shape[0] % 2:
            x = np.concatenate([x, np.zeros((1,) + x.shape[1:], F32)])
        x = (x[0::2] + x[1::2]).astype(F32)
    return x[0]


def ring(parts):
    """parts: C x M rank sums. Column m is combined starting at rank (m % C) + 1, round the ring,
    the way a ring reduce-scatter gives each output chunk its own starting rank."""
    C, M = parts.shape
    out = np.empty(M, F32)
    for m in range(M):
        acc = F32(0)
        for j in range(C):
            acc = F32(acc + parts[((m % C) + 1 + j) % C, m])
        out[m] = acc
    return out


def slices(n, C, unit=1):
    """C contiguous ranges over n items, cut at multiples of unit (cuts rounded down)."""
    cuts = [((n * r // C) // unit) * unit for r in range(C)] + [n]
    return list(zip(cuts[:-1], cuts[1:]))


def orders_of_sum(x, rank_counts=(3, 4, 7)):
    """Every order of case A, each giving one result per column of x (n x V)."""
    n = x.shape[0]
    res = {"sequential": seq(x), "reversed": seq(x[::-1]), "tree": tree(x),
           "numpy_sum": np.sum(x, axis=0, dtype=F32)}
    for i in range(20):
        res[f"perm{i}"] = seq(x[RNG.permutation(n)])
    for C in rank_counts:
        parts = np.stack([seq(x[a:b]) for a, b in slices(n, C)])
        res[f"ranks{C}_ring"] = ring(parts)
        res[f"ranks{C}_tree"] = tree(parts)
    return res


def n_distinct(res):
    """Per column: how many different bit patterns the orders gave."""
    stack = np.stack([bits(v) for v in res.values()])
    return np.array([len(set(stack[:, j].tolist())) for j in range(stack.shape[1])])


# ----------------------------------------------------------------------------- case A
def case_a():
    print("\n== A: one sum of 4096 values in many orders")
    n, V = 4096, 256
    k_ok = 23 - math.ceil(math.log2(n))           # 11
    data = {
        "normal": RNG.standard_normal((n, V)).astype(F32),
        "wide": (RNG.choice([-1.0, 1.0], (n, V)) * np.exp(RNG.normal(0, 3, (n, V)))).astype(F32),
    }
    for dist, x in data.items():
        d0 = n_distinct(orders_of_sum(x))
        vote(f"A0 plain fp32 inputs: every order gives the same sum ({dist})", bool((d0 == 1).all()),
             expect="fail", dist=dist, columns_with_several_results=int((d0 > 1).sum()), columns=V,
             max_results_per_column=int(d0.max()))

        E = max_exp(x, axis=0)                       # one exponent per sum (per column)
        xt = truncate(x, E, k_ok)
        r1 = orders_of_sum(xt)
        d1 = n_distinct(r1)
        exact = np.sum(xt.astype(np.float64), axis=0)   # fp64 holds these sums exactly too
        vote(f"A1 shared grid, k = {k_ok}: every order gives the same sum ({dist})", bool((d1 == 1).all()),
             dist=dist, k=k_ok, orders=len(r1))
        vote(f"A1 that sum equals the exact sum of the truncated inputs ({dist})",
             bool(np.array_equal(r1["sequential"].astype(np.float64), exact)), dist=dist)
        ref = np.sum(x.astype(np.float64), axis=0)
        scale = np.sum(np.abs(x.astype(np.float64)), axis=0)
        measure("A1 error of the truncated sum against the fp64 sum of the original inputs, "
                "relative to sum |x| (median over columns)",
                float(np.median(np.abs(r1["sequential"] - ref) / scale)), dist=dist, k=k_ok)
        measure("A0 the same error for plain fp32 sequential summation (median over columns)",
                float(np.median(np.abs(seq(x) - ref) / scale)), dist=dist)

        # The budget is a worst case. With random signs the partial sums stay far below it, so two
        # bits over it can still be exact by luck; values of one sign reach it.
        d2 = n_distinct(orders_of_sum(truncate(x, E, k_ok + 2)))
        vote(f"A2 two bits over the budget, k = {k_ok + 2}, random signs: every order gives the same sum ({dist})",
             bool((d2 == 1).all()), expect="pass", dist=dist,
             columns_with_several_results=int((d2 > 1).sum()), columns=V, note="exact by luck, not by the budget")
        if dist == "normal":
            # values of one sign near the top of the grid, U(1, 2): the partial sums reach the bound
            xa = RNG.uniform(1, 2, (n, V)).astype(F32)
            Ea = max_exp(xa, axis=0)
            d2 = n_distinct(orders_of_sum(truncate(xa, Ea, k_ok + 2)))
            vote(f"A2 two bits over the budget, k = {k_ok + 2}, values in U(1, 2): every order gives the same sum",
                 bool((d2 == 1).all()), expect="fail", dist="uniform(1,2)",
                 columns_with_several_results=int((d2 > 1).sum()), columns=V)
            d3 = n_distinct(orders_of_sum(truncate(xa, Ea, k_ok)))
            vote(f"A2 within the budget, k = {k_ok}, values in U(1, 2): every order gives the same sum",
                 bool((d3 == 1).all()), dist="uniform(1,2)")

        # A3, A4: four ranks each hold a quarter of the values
        C = 4
        sl = slices(n, C)
        local = [truncate(x[a:b], max_exp(x[a:b], axis=0), k_ok) for a, b in sl]
        parts = np.stack([seq(t) for t in local])
        bad = ~np.equal(bits(tree(parts)), bits(r1["sequential"]))
        vote(f"A3 each rank picks its grid from its own slice: equals the single-device sum ({dist})",
             not bad.any(), expect="fail", dist=dist, columns_that_differ=int(bad.sum()), columns=V)
        Eg = np.max(np.stack([max_exp(x[a:b], axis=0) for a, b in sl]), axis=0)   # an all-reduce(MAX)
        shared = [truncate(x[a:b], Eg, k_ok) for a, b in sl]
        parts = np.stack([seq(t) for t in shared])
        vote(f"A4 the max of the ranks' local exponents is the global exponent ({dist})",
             bool(np.array_equal(Eg, E)), dist=dist)
        vote(f"A4 with that shared grid, ranks in ring and in tree order equal the single device ({dist})",
             same(ring(parts), r1["sequential"]) and same(tree(parts), r1["sequential"]), dist=dist)


# ----------------------------------------------------------------------------- case B
K, M, BLK = 131072, 64, 256
NB = K // BLK                                         # 512 blocks
K1 = (22 - math.ceil(math.log2(BLK))) // 2            # 2(k1+1) - 1 + 8 <= 23  ->  k1 = 7
K2 = 23 - math.ceil(math.log2(NB))                    # k2 + 9 <= 23          ->  k2 = 14
K_ONE = (22 - math.ceil(math.log2(K))) // 2           # one level: 2(k+1) - 1 + 17 <= 23 -> k = 2


def block_sums(xt, wt, lo, hi, order):
    """Sums of products over each block in [lo, hi): (number of blocks) x M, fp32."""
    out = []
    for b0 in range(lo, hi, BLK):
        b1 = min(b0 + BLK, hi)
        p = (xt[b0:b1, None] * wt[b0:b1]).astype(F32)   # exact: at most 2(k1+1) bits each
        if order == "sequential":
            out.append(seq(p))
        elif order == "reversed":
            out.append(seq(p[::-1]))
        elif order == "tree":
            out.append(tree(p))
        elif order == "blas":
            out.append((xt[b0:b1][None, :] @ wt[b0:b1]).astype(F32)[0])
    return np.stack(out)


def two_level(x, w, ranges, order="sequential", combine="tree", grid1="shared", grid2="shared",
              transport=None):
    """ranges: the K range of each rank. Returns the M outputs."""
    # level 1 grid: one exponent for x (the row) and one per column of w, over the whole K
    if grid1 == "shared":
        Ex = np.max([max_exp(x[a:b]) for a, b in ranges])                        # all-reduce(MAX)
        Ew = np.max(np.stack([max_exp(w[a:b], axis=0) for a, b in ranges]), axis=0)
        xs = [truncate(x[a:b], Ex, K1) for a, b in ranges]
        ws = [truncate(w[a:b], Ew, K1) for a, b in ranges]
    else:
        xs = [truncate(x[a:b], max_exp(x[a:b]), K1) for a, b in ranges]
        ws = [truncate(w[a:b], max_exp(w[a:b], axis=0), K1) for a, b in ranges]
    A = [block_sums(xs[i], ws[i], 0, b - a, order) for i, (a, b) in enumerate(ranges)]
    # level 2 grid: one exponent per column over all block sums
    if grid2 == "shared":
        E2 = np.max(np.stack([max_exp(a_, axis=0) for a_ in A]), axis=0)         # all-reduce(MAX)
        At = [truncate(a_, E2, K2 if transport != "bf16_grid" else 7) for a_ in A]
    else:
        At = [truncate(a_, max_exp(a_, axis=0), K2) for a_ in A]
    parts = np.stack([seq(a_) for a_ in At])
    if transport == "bf16_after_sum":
        parts = bf16(parts)
    if transport == "bf16_grid":
        # every block sum fits bf16 exactly; send the block sums as bf16, add them in fp32 on arrival
        sent = [bf16(a_) for a_ in At]
        assert all(same(s, a_) for s, a_ in zip(sent, At))
        parts = np.stack([seq(s) for s in sent])
    if combine == "tree":
        return tree(parts)
    if combine == "ring":
        return ring(parts)
    return seq(parts)


def case_b():
    print(f"\n== B: a dot product of length {K}; one level k = {K_ONE}; two levels k1 = {K1}, k2 = {K2}")
    x = RNG.standard_normal(K).astype(F32)
    w = (RNG.standard_normal((K, M)) * 0.02).astype(F32)
    one = [(0, K)]
    ref = two_level(x, w, one, order="sequential", combine="sequential")
    np.seterr(all="ignore")   # numpy 2.0 with macOS Accelerate raises spurious matmul warnings
    exact = (x.astype(np.float64)[None, :] @ w.astype(np.float64))[0]
    scale = (np.abs(x.astype(np.float64))[None, :] @ np.abs(w.astype(np.float64)))[0]

    # B0: plain fp32
    plain_single = seq((x[:, None] * w).astype(F32))
    diffs = {}
    for C in (2, 4, 8):
        parts = np.stack([seq((x[a:b, None] * w[a:b]).astype(F32)) for a, b in slices(K, C, BLK)])
        for name, r in (("ring", ring(parts)), ("tree", tree(parts))):
            diffs[f"C{C}_{name}"] = int((~np.equal(bits(r), bits(plain_single))).sum())
    vote("B0 plain fp32: TP sums equal the single-device sum", all(v == 0 for v in diffs.values()),
         expect="fail", columns_that_differ=diffs, columns=M)

    # B1: two levels, any in-block order, any degree, any cross-rank order
    ok, tried = True, 0
    for order in ("sequential", "reversed", "tree", "blas"):
        for C in (1, 2, 4, 8):
            for combine in ("ring", "tree", "sequential"):
                r = two_level(x, w, slices(K, C, BLK), order=order, combine=combine)
                ok &= same(r, ref)
                tried += 1
    vote("B1 two levels: every in-block order x C in {1,2,4,8} x ring/tree/sequential equals the single device",
         ok, runs=tried)
    measure("B1 error of the two-level result against fp64 of the original inputs, relative to sum |x*w| "
            "(median over columns)", float(np.median(np.abs(ref - exact) / scale)), k1=K1, k2=K2)
    measure("B0 the same error for plain fp32 sequential summation (median over columns)",
            float(np.median(np.abs(plain_single - exact) / scale)))

    # B2: one level, k = 2
    E_x, E_w = max_exp(x), max_exp(w, axis=0)
    xt, wt = truncate(x, E_x, K_ONE), truncate(w, E_w, K_ONE)
    p = (xt[:, None] * wt).astype(F32)
    r_one = {"sequential": seq(p), "reversed": seq(p[::-1]), "tree": tree(p)}
    vote(f"B2 one level, k = {K_ONE}: sequential, reversed and tree give the same bits",
         all(same(v, r_one["sequential"]) for v in r_one.values()), k=K_ONE)
    measure("B2 error of the one-level result against fp64 of the original inputs, relative to sum |x*w| "
            "(median over columns)", float(np.median(np.abs(r_one["sequential"] - exact) / scale)), k=K_ONE)

    for C in (2, 4, 8):
        rs = slices(K, C, BLK)
        r = two_level(x, w, rs, grid1="local")
        # a local grid equals the shared one wherever a slice's largest exponent is the global one
        moved = int(sum(max_exp(x[a:b]) != max_exp(x) for a, b in rs)) + \
            int(sum((max_exp(w[a:b], axis=0) != max_exp(w, axis=0)).sum() for a, b in rs))
        vote(f"B3 each rank picks the level-1 grid from its own slice (C = {C}): equals the single device",
             same(r, ref), expect="fail" if moved else "pass",
             columns_that_differ=int((~np.equal(bits(r), bits(ref))).sum()), columns=M,
             slice_exponents_below_global=moved)
        r = two_level(x, w, slices(K, C, BLK), grid2="local")
        vote(f"B4 each rank picks the level-2 grid from its own blocks (C = {C}): equals the single device",
             same(r, ref), expect="fail", columns_that_differ=int((~np.equal(bits(r), bits(ref))).sum()), columns=M)

    for C in (3, 5):
        cut = slices(K, C, BLK // 2)                       # some cuts fall in the middle of a block
        mid = sum(1 for a, _ in cut[1:] if a % BLK)
        r = two_level(x, w, cut)
        vote(f"B5 rank boundaries cut {mid} blocks in half (C = {C}): equals the single device",
             same(r, ref), expect="fail", columns_that_differ=int((~np.equal(bits(r), bits(ref))).sum()), columns=M)
        r = two_level(x, w, slices(K, C, BLK))
        vote(f"B5 the same C = {C} with boundaries on whole blocks: equals the single device", same(r, ref))

    r = two_level(x, w, slices(K, 4, BLK), transport="bf16_after_sum")
    vote("B6 rank sums rounded to bf16 before the cross-rank sum (C = 4): equals the single device",
         same(r, ref), expect="fail", columns_that_differ=int((~np.equal(bits(r), bits(ref))).sum()), columns=M)

    ref7 = two_level(x, w, one, combine="sequential", transport="bf16_grid")
    ok = all(same(two_level(x, w, slices(K, C, BLK), combine=c, transport="bf16_grid"), ref7)
             for C in (2, 4, 8) for c in ("ring", "tree"))
    vote("B7 block sums on a grid bf16 holds (k2 = 7), sent as bf16 and added in fp32: every C and order "
         "equals the single device", ok)
    measure("B7 error with k2 = 7, relative to sum |x*w| (median over columns)",
            float(np.median(np.abs(ref7 - exact) / scale)))


# ----------------------------------------------------------------------------- case C
def case_c():
    print("\n== C: a hierarchical norm passes s or sqrt(s)")
    two = F32(2)
    r = F32(np.sqrt(two))
    sq = F32(r * r)
    measure("C fp32 sqrt(2) squared", float(sq), bits=hex(int(bits(np.array([sq]))[0])))
    vote("C fp32 sqrt(2) squared is 2", sq == two, expect="fail")

    s = (RNG.random(1_000_000) * 100).astype(F32)
    back = (np.sqrt(s).astype(F32) ** 2).astype(F32)
    measure("C fraction of random fp32 s in (0, 100) with sqrt(s)^2 != s",
            float(np.mean(bits(back) != bits(s))))

    trials, slots, n_per = 2000, 64, 1024
    differ = 0
    for _ in range(trials):
        g = RNG.standard_normal((n_per, slots)).astype(F32)
        s_i = seq((g * g).astype(F32))                                        # per-slot s
        a = np.sqrt(tree(s_i[:, None])).astype(F32)                           # pass s, one sqrt
        n_i = np.sqrt(s_i).astype(F32)
        b = np.sqrt(tree((n_i * n_i).astype(F32)[:, None])).astype(F32)       # pass sqrt(s), square
        differ += int(not same(a, b))
    vote("C passing sqrt(s) and squaring it again gives the same norm as passing s "
         f"(same tree, {trials} random gradients of {slots} slots)", differ == 0, expect="fail",
         trials_that_differ=differ, trials=trials)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results-cpu.json")
    args = ap.parse_args()
    case_a()
    case_b()
    case_c()
    n_ok = sum(c["as_expected"] for c in CHECKS)
    print(f"\n{n_ok} of {len(CHECKS)} checks as expected")
    with open(args.out, "w") as f:
        json.dump({"env": {"python": platform.python_version(), "numpy": np.__version__,
                           "machine": platform.machine()},
                   "params": {"A_n": 4096, "K": K, "M": M, "block": BLK, "k_one_level": K_ONE,
                              "k1": K1, "k2": K2},
                   "summary": {"checks": len(CHECKS), "as_expected": n_ok},
                   "checks": CHECKS, "measures": MEASURES}, f, indent=1)


if __name__ == "__main__":
    main()
