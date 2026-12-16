# Initialization under any sharding

## Where we are

This page belongs to step 2 of the [pre-training workflow](README.md). The
[preflight](determinism-and-preflight.md) seeded every random source and
checked that both runs use the same settings. When the two runs shard the
model differently (DP against FSDP, or one TP degree against another), one
more thing can differ before the first step: the initial weights. With the
same seed, a tensor that is sharded differently at initialization receives
different random numbers. Every later comparison then starts from weights
that differ, so a gap in the loss curve cannot tell a parallelism bug from a
different initialization. This page makes the weights at step 0 equal to
what one GPU produces, whatever the sharding.

## The idea: a random number belongs to a coordinate, not to an element

PyTorch's CUDA generator (Philox) has no state that advances element by
element. It is a function: given a seed and three coordinates, a
*subsequence*, a counter *block* and a *lane* from 0 to 3, it returns one
32-bit number. Which element receives which coordinates is decided by the
kernel launch. The fill kernel starts G threads, where G depends on the
tensor's size and on the number of SMs of the GPU. Thread t takes
subsequence t, and in its k-th round it writes the four lanes of block k to
the elements t + (4k + lane) · G.

Here is a 4 × 4 tensor filled by a launch of G = 4 threads, starting from
block 0. Each cell shows the subsequence and lane its element receives:

| | column 0 | column 1 | column 2 | column 3 |
|---|---|---|---|---|
| row 0 | s0, lane 0 | s1, lane 0 | s2, lane 0 | s3, lane 0 |
| row 1 | s0, lane 1 | s1, lane 1 | s2, lane 1 | s3, lane 1 |
| row 2 | s0, lane 2 | s1, lane 2 | s2, lane 2 | s3, lane 2 |
| row 3 | s0, lane 3 | s1, lane 3 | s2, lane 3 | s3, lane 3 |

Now shard the rows over two ranks. Rank 1 holds rows 2 and 3, the global
elements 8 to 15. If it fills its shard with the same seed, its first
element receives subsequence 0 and lane 0, while on one GPU that element
receives subsequence 0 and lane 2. Moving the generator's offset forward
does not help, because the offset moves only the block, never the
subsequence or the lane. A column shard is worse: rank 0 of two column
shards holds the global elements 0, 1, 4, 5, 8, 9, 12, 13, which are not one
contiguous range.

**Rule.** Every rank fills only its own elements, but gives each one the
coordinates one GPU would give it. A rank computes them from the element's
global index, with G and the offset of the single-device launch. After every
tensor, every rank advances the generator's offset as one GPU would. This is
the principle of the [logical TP size](../3-kernels/collectives.md#3-fix-the-partial-sums-themselves-l5)
applied to random numbers: fix the coordinate system of one device, and let
the sharding decide only which rank computes which part.

## The steps

### 1. Compare the weights at step 0

Before comparing any training step, initialize the model under both
shardings with the same seed. Then put each sharded parameter back together
(for a DTensor, `full_tensor()`) and compare it with the parameter of a
single-GPU initialization, bit for bit. The check passes when no
bit differs in any parameter. If it fails, the rest of this page applies.

### 2. Choose how to initialize

| Option | What it gives | Cost class | When to choose it |
|---|---|---|---|
| One rank fills each whole tensor and sends every rank its shard | equal to one GPU | large: communication, and one rank must hold each whole tensor | small models, or to build the reference |
| Every rank fills its own shard, from the same seed or from an offset per shard (DTensor's offset tracker) | no communication | free | both runs use the same sharding |
| Every rank fills its own shard with the single-device coordinates | equal to one GPU at any sharding, no communication | a custom fill kernel, run once per job | the runs shard differently |

### 3. Give each element the single-device coordinates

For an element at global flat index `idx`, with `G` and `offset` taken from
the single-device launch:

```python
subseq = idx % G
step = idx // G
block = offset // 4 + step // 4
lane = step % 4
```

`G` is the number of threads one GPU would launch for the whole tensor,
`min(ceil(N / 256), SMs × (max threads per SM // 256)) × 256`. It is not the
number for the shard, which is smaller whenever a shard does not fill the
grid. Each thread of the fill kernel computes its element's global index
from the shard's place in the global tensor, calls the generator with these
coordinates, keeps the lane it needs and applies the same transform as
PyTorch. [sharded_init.py](../../examples/sharded_init/sharded_init.py)
(`coord_fill`) is such a kernel for `uniform_` and `normal_`, and
[philox_ref.py](../../examples/sharded_init/philox_ref.py) is a CPU model of
the mapping that you can check against your PyTorch version. A sharded
tensor then equals one GPU's tensor for row shards, column shards, a 2 × 2
mesh, uneven flat shards and an empty shard, in float32 and bf16 (measured,
ranks simulated on one GPU: see the
[report](../../examples/sharded_init/REPORT.md#cases)).

### 4. Advance the offset on every rank as one GPU does

After each tensor, one GPU advances the offset by four for every round of
its grid-stride loop, `4 × ceil(N / 4G)`, not by the number of elements.
Every rank advances it by the same amount, including a rank whose shard is
empty, so that the next tensor starts from the same offset everywhere. The
check passes when the offset after the last tensor equals the single-GPU
offset.

## What can go wrong

!!! warning "Moving only the offset"
    Starting each shard at an offset proportional to its position changes the
    block, but not the subsequence or the lane. Every rank but the first gets
    other numbers. Give each element its full coordinates (step 3).

!!! warning "The offset tracker advances by the element count"
    An offset per shard that ends by advancing the offset by the tensor's
    element count leaves the generator far past where one GPU leaves it. Every
    later tensor then differs, even a replicated one. Advance by one GPU's
    amount (step 4).

!!! warning "The shard's own G"
    A shard that does not fill the grid gets a smaller G from its own launch,
    and every coordinate after the first round moves. Use the G of the whole
    tensor on one GPU.

!!! warning "Tensors over 2 GiB"
    When a tensor's byte extent does not fit in a 32-bit index, PyTorch fills
    it in several launches. Each launch has its own G and takes the offset
    again, after the offset was already taken once for the whole tensor. A
    sharded fill that ignores this differs from that tensor on, and so does
    every later tensor. Replicate the same launch plan; `sharded_init.py`
    shows it ([report](../../examples/sharded_init/REPORT.md#cases)).

!!! warning "`normal_` uses lanes in pairs"
    The normal distribution turns two 32-bit numbers into two values at once
    (the Box-Muller transform), so lanes 0 and 1, and lanes 2 and 3, depend on
    each other. A fill that computes only its own lane's word gets the wrong
    value. Compute the whole Philox call and take the lane, as the generator's
    own normal function does.

!!! warning "Another GPU type"
    G depends on the number of SMs, so one GPU's result for a tensor larger
    than the grid differs between GPU types with the same seed. A sharded
    fill that reads the SM count of its own GPU matches its own GPU type only.
    Pass the reference device's limits explicitly when the runs use different
    GPUs. Not yet shown: this follows from PyTorch's launch rule and the CPU
    model, and was not measured on a second GPU type.

!!! warning "The mapping is an implementation detail"
    How PyTorch maps elements to coordinates is not part of its API, and a new
    version can change it. Keep the model check
    ([philox_ref.py](../../examples/sharded_init/philox_ref.py) against
    `uniform_`) in the regression suite and run it after every upgrade.

## Summary

- With the same seed, a tensor initialized under another sharding gets other
  random numbers, because the launch, not the element, decides the
  coordinates.
- Check the weights at step 0 before comparing any training step.
- Give every element the coordinates one GPU would give it: its global index,
  the single-device G, and the single-device offset.
- After every tensor, advance the offset on every rank as one GPU does.
- The single-device result itself depends on the GPU's SM count.

## Go deeper

- [Report: every case, its numbers, the cost and the limits](../../examples/sharded_init/REPORT.md).
- Code: [sharded_init.py](../../examples/sharded_init/sharded_init.py) (the
  fill kernel and the cases) and
  [philox_ref.py](../../examples/sharded_init/philox_ref.py) (the CPU model).
- [Determinism and preflight](determinism-and-preflight.md) seeds every random
  source; this page makes the same seed give the same weights.
- [Collectives](../3-kernels/collectives.md) applies the same principle to the
  partial sums of tensor parallelism.
- [Salmon et al., *Parallel Random Numbers: As Easy as 1, 2, 3* (SC 2011)](https://doi.org/10.1145/2063384.2063405)
  defines Philox and the counter-based design.
