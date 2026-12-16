# Sharded initialization equal to one GPU: lab report

This is the full record behind the handbook page [Initialization under any sharding](../../handbook/1-pretraining/sharded-init.md). The page teaches the idea and the steps; this report keeps the setup, every case with its numbers, the cost and the limits.

## Summary

- A NumPy model of PyTorch's CUDA `uniform_` ([philox_ref.py](philox_ref.py))
  reproduces torch's output bit for bit in float32 and bfloat16, and the
  generator's offset after each tensor, for sizes from 16 elements to 5
  million (1 to 10 grid-stride rounds).
- Filling each shard with the same seed, or with the generator offset moved
  to `shard index x shard size` (what DTensor's offset tracker does), gives
  other bits on every rank but rank 0: 512,000 of 1,024,000 elements differ
  at 2 shards, 768,000 at 4. The tracker also advances the offset by the
  tensor's element count (1,024,000), where one GPU advances it by 8, so the
  next tensor differs too.
- A kernel that gives every element the coordinates one GPU would use
  ([sharded_init.py](sharded_init.py), `coord_fill`) is bit-identical to one
  GPU in all 49 layout checks: `uniform_`, `normal_`, `uniform_(-b, b)` and
  `normal_(0, 0.02)`; float32 and bfloat16; row shards, column shards, a 2 x 2
  mesh, uneven flat shards and an empty shard; each after two earlier
  tensors, with the offset equal afterwards.
- A float32 tensor of 2^29 + 2^20 elements (over 2 GiB) is filled by PyTorch
  in two launches, each with its own thread count and offset. The kernel
  given the same launch plan is equal at 2 and 3 flat shards, and so is the
  next tensor.
- The model predicts that a GPU with another SM count gives other bits for
  any tensor larger than the smaller GPU's grid. This was not measured on a
  second GPU type (the hosts with one were unreachable).

## How

### What PyTorch does

Read from `ATen/native/cuda/DistributionTemplates.h` in the installed torch
2.5.1:

- `calc_execution_policy`: 256 threads per block; blocks =
  `min(ceil(N / 256), SMs * (maxThreadsPerMultiProcessor / 256))`; the
  generator's offset advances by `((N - 1) / (G * 4) + 1) * 4`, with
  `G = blocks * 256`.
- `distribution_elementwise_grid_stride_kernel`: thread `t` calls
  `curand_init(seed, t, offset)`; each round draws one `float4`
  (`curand_uniform4` or `curand_normal4`) and writes lane `ii` to element
  `linear_index + G * ii`; `linear_index` steps by `4G`.
- `distribution_nullary_kernel`: the offset is taken for the whole tensor
  first; then, if the tensor's byte extent does not fit in int32
  (`can_use_32bit_indexing`), it is split with `with_32bit_indexing` (halving
  the outermost dimension, first half first) and every piece is a launch
  of its own that takes the offset again.
- `uniform_kernel`: `value = scalar_t(rand * range + from)`, then a value
  equal to `to` becomes `from`. `normal_kernel`: `scalar_t(rand * std + mean)`.

`curand_normal4` turns the four words of one Philox call into two
Box-Muller pairs (x, y) and (z, w), so a lane's normal value depends on its
partner lane's word too.

### The model and the kernel

[philox_ref.py](philox_ref.py) implements curand's Philox4x32-10 in NumPy and
the coordinates of element `idx`: `subseq = idx % G`, `step = idx // G`,
`block = offset // 4 + step // 4`, `lane = step % 4`. It reproduces
`uniform_` only: its float32 transform is exact (a power-of-two scale and one
rounding), while reproducing `normal_` would need the device's `logf` and
`__sincosf`.

`coord_fill` in [sharded_init.py](sharded_init.py) runs one thread per local
element. It computes the element's global flat index from the shard's place
in the global tensor, then the coordinates with the single-device `G` and
offset, calls `curand_init` and `curand_uniform4` or `curand_normal4`, takes
the lane, and applies the same transform as ATen. Using curand's own
`curand_normal4` keeps the Box-Muller pairing. `SingleDeviceRNG` holds the
seed and offset on each rank and advances the offset exactly as one GPU does,
including the split plan, whether or not the rank's shard is empty.

Ranks are simulated in one process on one GPU: each shard is filled by its
own call that reads nothing from the other shards, so where it runs does not
change its bits. The offset-tracker scheme is emulated with
`Generator.set_offset`, following `_set_pre_op_offset` and
`_set_post_op_offset` in `torch/distributed/tensor/_random.py`; DTensor itself
was not run.

### Setup

One NVIDIA A40 (84 SMs, 1536 threads per SM, so G is at most 129,024),
driver 550.144.03, torch 2.5.1+cu121, CUDA 12.1 toolkit for the extension
(built with `load_inline`).

## Cases

All numbers from [results-a40.json](results-a40.json).

| # | Case | Result |
|---|---|---|
| 0 | Model vs torch `uniform_`, one generator, sizes 16, 1000, 4G − 1, 4G + 5, 12G + 7, 5,000,000 in sequence | float32 and bfloat16: 0 mismatches, offset equal after every tensor |
| 1 | Same seed on every rank, `normal_` on a [1024, 1000] tensor, row shards | 2 shards: 512,000 of 1,024,000 differ; 4 shards: 768,000 (rank 0 alone is right) |
| 2 | Offset per shard (`4 * ceil(r * local numel / 4)`), same tensor | the same counts as case 1 |
| 2b | Offset after that tensor | one GPU: 8; tracker: 1,024,000 |
| 3 | `coord_fill`, 4 ops x 2 dtypes x 6 layouts, shapes (4, 4), (257, 33), (1024, 1000), (1000, 4096), each after a (64, 64) `normal_` and a (3, 7) `uniform_` | 48 of 48 checks: 0 mismatches, offset equal |
| 3b | An empty shard: 3 rows over 4 ranks, `normal_` | 0 mismatches, offset equal |
| 4 | float32 [2^29 + 2^20], `uniform_`, then a [1000] tensor | PyTorch launches 2 pieces of 268,959,744; the model without the split differs on a probe of 212,251 indices; `coord_fill` with the plan, 2 and 3 flat shards: 0 mismatches in both tensors, offset equal |
| 5 | Model: 84 SMs vs 10 SMs (same threads per SM), seed 5 | differing elements by size: 256: 0; 15,360: 0; 15,361: 1; 50,000: 34,640; 129,024: 113,664; 1,000,000: 984,640 |

Layouts in case 3: row shards over 2 and 3 ranks (the last shorter, as
`torch.chunk`), column shards over 2 and 4, a 2 x 2 mesh (rows and columns),
and the flattened tensor cut in proportions 5 : 5 : 6.

Case 1 and 2 leave rank 0 correct because on this GPU a 512,000-element shard
fills the whole grid, so its local G equals the global one; every other rank
starts at the wrong subsequence and lane.

## Cost

| Fill of a bf16 [8192, 8192] tensor, one GPU | ms |
|---|---|
| torch `uniform_` | 0.25 |
| `coord_fill` `uniform_`, whole tensor | 0.85 |
| torch `normal_` | 0.27 |
| `coord_fill` `normal_`, whole tensor | 1.23 |

`coord_fill` recomputes a whole Philox call (and for `normal_`, both
Box-Muller pairs) for every element, four times the work of PyTorch's kernel,
which uses all four lanes of each call. A kernel that walks a thread's lanes
in order, as PyTorch's does, would remove most of the gap. A rank fills only
its shard, so per rank the time shrinks with the shard; no communication is
needed.

## Limits

- Ranks simulated in one process on one GPU; DTensor's tracker emulated, not
  run.
- One GPU type. The cross-GPU prediction (case 5) comes from the model, which
  matched torch on this GPU; it was not measured on a second GPU type.
- `normal_` checked through curand's own `curand_normal4`, compiled with the
  CUDA 12.1 toolkit that matches torch's build. A different toolkit could
  compile `logf` or `__sincosf` differently; not tested.
- float64 (two words per value, `curand_uniform2_double`), `half`, and
  other distributions (`bernoulli_`, `exponential_`, `randint`) are not
  covered by the kernel.
- The mapping is PyTorch's implementation, not its API. Case 0 is the check to
  rerun after a PyTorch upgrade.

## Reproduce

```bash
cd examples/sharded_init
python philox_ref.py                                   # CPU self-test of the model
python sharded_init.py --quick --json results-quick.json
python sharded_init.py --big --json results-a40.json   # needs ~5 GiB of GPU memory
```

The kernel is built with `torch.utils.cpp_extension.load_inline`, which needs
`nvcc` and `ninja` on `PATH`. The full run took about four minutes including
the build.
