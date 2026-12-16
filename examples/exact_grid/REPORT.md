# Sums that do not depend on their order: lab report

This is the record behind the section
[Making the order not matter](../../handbook/0-foundations/README.md#exact-sums-on-a-shared-grid)
in Part 0, and behind the warning on hierarchical norms in
[Data parallelism and FSDP](../../handbook/1-pretraining/data-parallel.md#what-can-go-wrong).
The page teaches the idea; this report keeps the setup, every case and its
numbers, and the limits.

## Summary

- Truncating every input to one shared grid makes each addition exact, so the
  sum no longer depends on its order. On a sum of 4096 values, 30 orders
  (sequential, reversed, 20 random permutations, a pairwise tree, numpy's sum,
  and 3, 4 or 7 ranks that combine in ring or tree order) gave one result per
  column, equal to the exact sum of the truncated inputs. Without truncation,
  every one of the 256 columns had several results, up to 29.
- For a dot product of length 131072, one level of truncation leaves 2 bits
  per input. Two levels (blocks of 256 with 7 bits, then the 512 block sums
  with 14 bits) gave the same bits for 4 in-block orders x 4 degrees (1, 2, 4,
  8) x 3 cross-rank orders, 48 runs. Its error against fp64 was about 25x
  smaller than one level's.
- Four ways to break it, each shown: a grid picked from a rank's own slice (up
  to 64 of 64 columns differ), rank boundaries that cut a block in half (61
  to 62 of 64), rank sums rounded to bf16 before the cross-rank sum (64 of
  64), and a bit budget exceeded on data that reaches the worst case (256 of
  256).
- The shared exponent can be found at run time: the max over the ranks' local
  exponents is the global exponent, exactly, because max does not round.
- A grid narrow enough for bf16 makes a bf16 transport exact: block sums sent
  as bf16 and added in fp32 on arrival equal the single-device result at
  every degree and order.
- A norm that passes sqrt(s) to the next level and squares it there is not the
  norm that passes s: fp32 sqrt(2) squared is 1.99999988, half of random fp32
  values s do not survive sqrt(s)^2, and the two norms differed in 236 of
  2000 trials with the same summation tree.
- 33 of 33 checks came out as expected, CPU only
  ([results-cpu.json](results-cpu.json)).

## The idea, with its bit budget

Let E be the largest exponent among the n inputs of a sum (so every input is
below 2^(E+1)), and keep k bits after the leading bit: round every input
toward zero to a whole multiple of the unit u = 2^(E−k). Each input is then a
whole number of units, at most 2^(k+1) of them. A partial sum of any subset
is a whole number of units below n·2^(k+1). fp32 has a 24-bit significand,
so every such partial sum is exact when

    k + ⌈log2 n⌉ ≤ 23.

No addition rounds, so every order, tree or ring gives the exact sum of the
truncated inputs.

For a dot product of length K, each product of two grid values has at most
2(k+1) significant bits, and the budget becomes 2(k+1) − 1 + ⌈log2 K⌉ ≤ 23.
At K = 131072 this leaves k = 2. Two levels split the sum: blocks of 256
products with k1 = 7 (2·8 − 1 + 8 = 23), then the 512 block sums truncated
again, on a grid of their own, with k2 = 14 (14 + 9 = 23).

The budget is a worst case. Random signs keep partial sums far below it, so a
test on random data can pass with too many bits (case A2): compute k from n,
not from a test.

## Setup

- [exact_grid.py](exact_grid.py), numpy only, fp32 throughout, run on a CPU
  (Python 3.9, numpy 2.0, arm64). One seed; the whole run takes a few seconds.
- Truncation is toward zero, computed in fp64 and cast to fp32 (exact, since
  the truncated values have at most k + 1 significant bits).
- "Ranks" are simulated: each holds a contiguous range of the inputs, sums its
  part, and the rank sums are combined. "Ring" combines column m starting at
  rank (m mod C) + 1 and going round, as a ring reduce-scatter gives each
  output chunk its own starting rank. "Tree" is a pairwise tree over ranks.

## Case A: one sum of 4096 values

Data: 256 columns, each a sum of 4096 values, drawn from a normal
distribution, and from a wide distribution (random signs, log-normal
magnitudes with σ = 3). k = 23 − 12 = 11.

| Check | Normal | Wide |
|---|---|---|
| A0 plain fp32: columns with more than one result over 30 orders | 256 of 256 (up to 29 results) | 256 of 256 (up to 29) |
| A1 shared grid, k = 11: one result per column over 30 orders | yes | yes |
| A1 that result equals the exact sum of the truncated inputs | yes | yes |
| A2 k = 13 (two bits over), random signs: one result per column | yes, by luck | yes, by luck |
| A3 4 ranks, each picks its grid from its own slice: columns that differ from the single device | 56 of 256 | 251 of 256 |
| A4 max of the ranks' local exponents equals the global exponent | yes | yes |
| A4 with that shared grid, ring and tree over 4 ranks equal the single device | yes | yes |

On values that reach the worst case, U(1, 2) of one sign, k = 13 gave several
results in 256 of 256 columns, and k = 11 gave one.

Accuracy, the median over columns of |result − fp64 sum of the original
inputs| / Σ|x|:

| | Normal | Wide |
|---|---|---|
| Plain fp32, sequential | 1.1e-8 | 1.1e-7 |
| Shared grid, k = 11 | 7.7e-6 | 6.4e-4 |

The wide distribution loses more: its many small values fall below the unit
of a grid set by its largest value.

## Case B: a dot product of length 131072

Data: one row x of 131072 values (normal) times 64 columns of w (normal ×
0.02). Level 1 uses one exponent for x and one per column of w, over the
whole K; level 2 uses one exponent per column over all 512 block sums. The
single-device reference sums its blocks in order.

| Check | Result |
|---|---|
| B0 plain fp32: TP sums (C = 2, 4, 8, ring and tree) equal the single device | no: 64 of 64 columns differ in every configuration |
| B1 two levels: in-block order (sequential, reversed, tree, BLAS) x C in {1, 2, 4, 8} x cross-rank order (ring, tree, sequential), 48 runs | all equal the single device |
| B2 one level, k = 2: sequential, reversed and tree | equal |
| B3 level-1 grid from each rank's slice, C = 2 and 4 | equal, because every slice had the global exponent |
| B3 the same, C = 8 | 64 of 64 differ (2 slice exponents were below the global one) |
| B4 level-2 grid from each rank's own blocks, C = 2, 4, 8 | 28, 39 and 40 of 64 differ |
| B5 C = 3 with a cut in the middle of 1 block / C = 5 with 2 such cuts | 62 and 61 of 64 differ |
| B5 the same C = 3 and C = 5 with cuts on whole blocks | equal |
| B6 rank sums rounded to bf16 before the cross-rank sum, C = 4 | 64 of 64 differ |
| B7 level 2 with k2 = 7, block sums sent as bf16 and added in fp32, C = 2, 4, 8, ring and tree | all equal the single device |

B3 at C = 2 and 4 is the trap the page warns about: a local grid agrees with
the shared one exactly while every slice happens to contain the global
largest exponent, and stops agreeing when one does not.

Accuracy, the median over columns of |result − fp64| / Σ|x·w|:

| | Error |
|---|---|
| Plain fp32, sequential | 1.3e-8 |
| One level, k = 2 | 1.7e-3 |
| Two levels, k1 = 7, k2 = 14 | 6.7e-5 |
| Two levels, k1 = 7, k2 = 7 (bf16-sized block sums) | 8.6e-5 |

So a shared grid trades accuracy for order independence, about 1e-4 relative
here with two levels. That is why it is a tool for checking equivalence, not
for training.

## Case C: a hierarchical norm

A two-level gradient norm can pass up either the sum of squares s of each
slot, or the slot's norm sqrt(s), which the next level squares again.

| Check | Result |
|---|---|
| fp32 sqrt(2) squared | 1.99999988 (0x3fffffff), not 2 |
| Random fp32 s in (0, 100) with sqrt(s)² ≠ s | 50% |
| Norms of 64 slots of 1024 values, passing s against passing sqrt(s), same tree | differ in 236 of 2000 trials |

So the square root may be taken once, at the top. Each lower level passes its
sum of squares.

## Limits

- CPU and numpy only. The arithmetic is IEEE fp32, so the same values give the
  same bits on a GPU, but no GPU kernel and no real collective was run: ranks
  are simulated, and "ring" and "tree" are orders of addition, not NCCL.
- The cases cover sums, one dot product shape and one norm. Softmax, norms
  with a division, attention and the backward pass were not built.
- Truncation toward zero only; rounding to nearest on the grid is an
  alternative that was not measured.
- The budget assumes fp32 accumulation. A kernel that accumulates in another
  format needs its own budget.
- Prior work: order-independent summation in floating point is the subject of
  ReproBLAS, by Ahrens, Nguyen and Demmel
  ([technical report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html),
  [project](https://bebop.cs.berkeley.edu/reproblas/)). This report does not
  reproduce their algorithm, which keeps a small accumulator of several
  words and loses far less accuracy than one truncated grid.
