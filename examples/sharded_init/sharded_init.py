"""sharded_init: initialize a sharded tensor so that the shards, put back together,
equal one GPU's ``uniform_()`` / ``normal_()`` bit for bit, with no communication.

Every rank fills only its own elements. For each element it takes the global
index, and from it the coordinates one GPU would have used (Philox subsequence,
counter block and lane; see philox_ref.py), with the single-device thread count
G. After every tensor, every rank (also one whose shard is empty) advances the
generator's offset as one GPU would.

Ranks are simulated in one process on one GPU: a rank's work needs nothing from
the other ranks, so where it runs does not change its bits.

Cases
 0. model       philox_ref's NumPy model equals torch's CUDA uniform_ (float32, bfloat16),
                over sizes with 1 to many grid-stride rounds and a sequence of tensors
 1. naive       every rank seeds the same and fills its shard: differs from one GPU
 2. offset      the offset-per-shard scheme (each rank starts the generator at
                shard index x shard size, as DTensor's offset tracker does; emulated with
                set_offset): differs, and the offset after a tensor differs too
 3. fixed       the coordinate kernel: Shard(0), Shard(1), a 2 x 2 mesh, uneven flat shards,
                an empty shard; uniform_, normal_, uniform_(-b, b); float32 and bfloat16;
                a sequence of tensors: equal to one GPU
 4. split       (--big) a tensor over 2 GiB, which PyTorch fills in two launches with
                their own G and offset: the fixed kernel with the same split plan is equal
 5. hardware    the model with another GPU's SM count: which sizes give other bits
 6. cost        ms per fill of a large tensor: torch on one GPU and the coordinate kernel

    python philox_ref.py                                  # CPU self-test
    python sharded_init.py --json results-<gpu>.json [--big]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "tools"))
import philox_ref as pr  # noqa: E402
from bi_report import Results  # noqa: E402

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <curand_kernel.h>

// One thread per local element. The element's global flat index is
//   lin_off + (r0 + i) * gcols + c0 + j,  with (i, j) its position in the local [rows, cols] block.
// Only elements whose global index lies in [seg_lo, seg_hi) are written: one launch of the
// single-device fill, with its own thread count `threads` and offset `base`.
template <typename scalar_t, int DIST>
__global__ void coord_fill(scalar_t* out, int64_t n_local, int64_t cols, int64_t lin_off,
                           int64_t r0, int64_t c0, int64_t gcols, int64_t seg_lo, int64_t seg_hi,
                           int64_t threads, uint64_t seed, uint64_t base, float a, float b,
                           scalar_t lo, scalar_t hi) {
  int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_local) return;
  int64_t i = t / cols, j = t % cols;
  int64_t gidx = lin_off + (r0 + i) * gcols + c0 + j;
  if (gidx < seg_lo || gidx >= seg_hi) return;
  int64_t idx = gidx - seg_lo;
  uint64_t subseq = idx % threads;
  uint64_t step = idx / threads;
  uint64_t block = base / 4 + step / 4;
  int lane = (int)(step % 4);
  curandStatePhilox4_32_10_t st;
  curand_init(seed, subseq, block * 4, &st);
  if (DIST == 0) {  // uniform_(lo, hi): the transform of ATen's uniform_kernel
    float4 r = curand_uniform4(&st);
    float rand = (&r.x)[lane];
    scalar_t value = static_cast<scalar_t>(rand * a + static_cast<float>(lo));
    out[t] = value == hi ? lo : value;
  } else {          // normal_(mean = b, std = a): the transform of ATen's normal_kernel
    float4 r = curand_normal4(&st);
    float rand = (&r.x)[lane];
    out[t] = static_cast<scalar_t>(rand * a + b);
  }
}

void fill(torch::Tensor out, int64_t dist, int64_t lin_off, int64_t r0, int64_t c0, int64_t gcols,
          int64_t seg_lo, int64_t seg_hi, int64_t threads, int64_t seed, int64_t base,
          double a, double b) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous());
  int64_t n = out.numel();
  if (n == 0) return;
  int64_t cols = out.dim() >= 2 ? out.size(-1) : n;
  const at::cuda::CUDAGuard guard(out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  int blocks = (int)((n + 255) / 256);
  AT_DISPATCH_FLOATING_TYPES_AND(at::ScalarType::BFloat16, out.scalar_type(), "coord_fill", [&] {
    scalar_t lo = static_cast<scalar_t>(dist == 0 ? b : 0.0);
    scalar_t hi = static_cast<scalar_t>(dist == 0 ? a : 0.0);
    float range = dist == 0 ? static_cast<float>(hi - lo) : (float)a;
    float shift = dist == 0 ? 0.f : (float)b;
    if (dist == 0)
      coord_fill<scalar_t, 0><<<blocks, 256, 0, stream>>>(out.data_ptr<scalar_t>(), n, cols, lin_off,
          r0, c0, gcols, seg_lo, seg_hi, threads, (uint64_t)seed, (uint64_t)base, range, shift, lo, hi);
    else
      coord_fill<scalar_t, 1><<<blocks, 256, 0, stream>>>(out.data_ptr<scalar_t>(), n, cols, lin_off,
          r0, c0, gcols, seg_lo, seg_hi, threads, (uint64_t)seed, (uint64_t)base, range, shift, lo, hi);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t max_threads_per_sm() {
  return at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
}
"""
CPP_SRC = """
void fill(torch::Tensor out, int64_t dist, int64_t lin_off, int64_t r0, int64_t c0, int64_t gcols,
          int64_t seg_lo, int64_t seg_hi, int64_t threads, int64_t seed, int64_t base, double a, double b);
int64_t max_threads_per_sm();
"""

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline("coord_fill_ext", CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["fill", "max_threads_per_sm"], verbose=False)
    return _EXT


# ----------------------------------------------------------------------------- single-device plan
def split_plan(shape, itemsize):
    """The launches PyTorch makes for one fill, as [(flat start, numel)], in launch order.

    A tensor whose byte extent does not fit in int32 is halved along its outermost dim,
    first half first, until every piece fits (TensorIterator's SplitUntil32Bit)."""
    rows = shape[0]
    inner = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    limit = 2**31 - 1

    def fits(nrows):
        return nrows * inner <= limit and nrows * inner * itemsize <= limit

    out = []

    def rec(r0, nrows):
        if fits(nrows):
            out.append((r0 * inner, nrows * inner))
            return
        first = nrows // 2
        rec(r0, first)
        rec(r0 + first, nrows - first)

    rec(0, rows)
    return out


class SingleDeviceRNG:
    """The per-rank generator: seed, offset, and the device's launch limits."""

    def __init__(self, seed, sm_count, max_threads):
        self.seed, self.offset = seed, 0
        self.sm_count, self.max_threads = sm_count, max_threads

    def _launches(self, shape, itemsize):
        """[(seg_lo, seg_hi, threads, base)] for one fill, advancing the offset as one GPU does."""
        numel = int(np.prod(shape))
        g = pr.launch_threads(numel, self.sm_count, self.max_threads)
        self.offset += pr.offset_increment(numel, g)  # taken once for the whole tensor
        plan = split_plan(shape, itemsize)
        if len(plan) == 1:
            return [(0, numel, g, self.offset - pr.offset_increment(numel, g))]
        out = []
        for lo, n in plan:  # each piece is a launch of its own
            gp = pr.launch_threads(n, self.sm_count, self.max_threads)
            out.append((lo, lo + n, gp, self.offset))
            self.offset += pr.offset_increment(n, gp)
        return out

    def fill_(self, shards, global_shape, dist, a, b):
        """Fill every rank's shard. ``shards``: [(local tensor, lin_off, r0, c0)]."""
        gcols = global_shape[-1] if len(global_shape) > 1 else 1
        itemsize = shards[0][0].element_size()
        for lo, hi, g, base in self._launches(global_shape, itemsize):
            for t, lin_off, r0, c0 in shards:
                ext().fill(t, dist, lin_off, r0, c0, gcols, lo, hi, g, self.seed, base, a, b)


# ----------------------------------------------------------------------------- shard layouts
def shard_rows(shape, p):
    rows = shape[0]
    step = -(-rows // p)  # torch.chunk sizes: the last ranks may be short or empty
    out = []
    for r in range(p):
        lo, hi = min(r * step, rows), min((r + 1) * step, rows)
        out.append(((hi - lo,) + tuple(shape[1:]), 0, lo, 0))
    return out


def shard_cols(shape, p):
    cols = shape[1]
    step = -(-cols // p)
    return [((shape[0], min((r + 1) * step, cols) - min(r * step, cols)), 0, 0, min(r * step, cols))
            for r in range(p)]


def shard_mesh(shape, pr_, pc):
    out = []
    for (rs, _, r0, _) in shard_rows(shape, pr_):
        for (cs, _, _, c0) in shard_cols((rs[0], shape[1]), pc):
            out.append(((rs[0], cs[1]), 0, r0, c0))
    return out


def shard_flat(shape, weights):
    """Uneven flat shards: the flattened tensor cut in proportion to ``weights``."""
    n = int(np.prod(shape))
    cuts = np.round(np.cumsum([0] + list(weights)) / sum(weights) * n).astype(int)
    return [((int(cuts[i + 1] - cuts[i]),), int(cuts[i]), 0, 0) for i in range(len(weights))]


def assemble(shape, layout, tensors):
    full = torch.empty(shape, dtype=tensors[0].dtype, device=tensors[0].device)
    flat = full.view(-1)
    for (lshape, lin_off, r0, c0), t in zip(layout, tensors):
        if t.numel() == 0:
            continue
        if lin_off or len(lshape) == 1:
            flat[lin_off:lin_off + t.numel()] = t.view(-1)
        else:
            full[r0:r0 + lshape[0], c0:c0 + lshape[1]] = t
    return full


def mismatches(x, y):
    xb = x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)
    yb = y.contiguous().view(-1).view(torch.int16 if y.element_size() == 2 else torch.int32)
    return int((xb != yb).sum().item())


def digest(t):
    return hashlib.sha256(t.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
OPS = {  # name: (dist, a, b, torch call)
    "uniform_": (0, 1.0, 0.0, lambda t: t.uniform_()),
    "normal_": (1, 1.0, 0.0, lambda t: t.normal_()),
    "uniform_(-b,b)": (0, 0.0625, -0.0625, lambda t: t.uniform_(-0.0625, 0.0625)),
    "normal_(0,0.02)": (1, 0.02, 0.0, lambda t: t.normal_(0.0, 0.02)),
}


def reference(seed, shapes_ops, dtype):
    """One GPU: seed once, fill the tensors in order. Returns the tensors and the final offset."""
    torch.cuda.manual_seed(seed)
    out = []
    for shape, op in shapes_ops:
        t = torch.empty(shape, dtype=dtype, device="cuda")
        OPS[op][3](t)
        out.append(t)
    return out, torch.cuda.default_generators[0].get_offset()


# ----------------------------------------------------------------------------- cases
def case_model(res, dev, quick):
    seed = 1234
    sizes = [16, 1000, 4 * dev["G_max"] - 1, 4 * dev["G_max"] + 5, 3 * 4 * dev["G_max"] + 7]
    if not quick:
        sizes.append(5_000_000)
    for dname in ("float32", "bfloat16"):
        ok_all, detail = True, {}
        torch.cuda.manual_seed(seed)
        base = 0
        for n in sizes:  # one generator, a sequence of tensors: also checks the offset advance
            t = torch.empty(n, dtype=DTYPES[dname], device="cuda").uniform_()
            bits, base = pr.single_device_uniform(seed, n, base, dev["sm_count"], dev["max_threads"], dname)
            got = t.view(torch.int16 if dname == "bfloat16" else torch.int32).cpu().numpy()
            got = got.view(np.uint16 if dname == "bfloat16" else np.uint32)
            bad = int((got != bits).sum())
            off_ok = torch.cuda.default_generators[0].get_offset() == base
            detail[str(n)] = {"mismatches": bad, "offset_equal": off_ok}
            ok_all &= bad == 0 and off_ok
        res.check(f"model == torch uniform_ ({dname})", ok_all, level="other", impl="philox_ref",
                  detail=detail)


def run_layout(rng_seed, dev, shape, layout, op, dtype, sequence=None):
    """Fixed kernel vs one GPU for one layout. ``sequence`` adds tensors before this one."""
    seq = (sequence or []) + [(shape, op)]
    ref, ref_off = reference(rng_seed, seq, dtype)
    rng = SingleDeviceRNG(rng_seed, dev["sm_count"], dev["max_threads"])
    got = None
    for s, o in seq:
        lay = layout if (s, o) == (shape, op) else [((s[0],) + tuple(s[1:]), 0, 0, 0)]
        tensors = [torch.empty(ls, dtype=dtype, device="cuda") for ls, *_ in lay]
        dist, a, b, _ = OPS[o]
        rng.fill_([(t, lo, r0, c0) for t, (_, lo, r0, c0) in zip(tensors, lay)], s, dist, a, b)
        got = assemble(s, lay, tensors)
    return mismatches(got, ref[-1]), rng.offset == ref_off


def case_naive_and_offset(res, quick):
    seed = 99
    shape = (1024, 1000)
    for p in (2, 4):
        layout = shard_rows(shape, p)
        ref, _ = reference(seed, [(shape, "normal_")], torch.float32)
        # naive: every rank seeds the same and fills its own shard
        parts = []
        for ls, *_ in layout:
            torch.cuda.manual_seed(seed)
            parts.append(torch.empty(ls, device="cuda").normal_())
        bad = mismatches(assemble(shape, layout, parts), ref[0])
        res.check(f"naive same seed, Shard(0) x{p}", bad == 0, level="L5", impl="naive", expect="fail",
                  detail={"mismatches": bad, "numel": ref[0].numel()})
        # offset-per-shard: rank r starts at offset 4 * ceil(r * local numel / 4)
        parts = []
        local = int(np.prod(layout[0][0]))
        for r, (ls, *_) in enumerate(layout):
            torch.cuda.manual_seed(seed)
            torch.cuda.default_generators[0].set_offset((r * local + 3) // 4 * 4)
            parts.append(torch.empty(ls, device="cuda").normal_())
        bad = mismatches(assemble(shape, layout, parts), ref[0])
        res.check(f"offset per shard, Shard(0) x{p}", bad == 0, level="L5", impl="offset_tracker",
                  expect="fail", detail={"mismatches": bad, "numel": ref[0].numel()})
    # the offset after one tensor: one GPU advances by 4 per grid-stride round, the tracker by numel
    torch.cuda.manual_seed(seed)
    torch.empty(shape, device="cuda").normal_()
    one_gpu = torch.cuda.default_generators[0].get_offset()
    tracker = (int(np.prod(shape)) + 3) // 4 * 4
    res.check("offset after a tensor: one GPU == offset tracker", one_gpu == tracker, level="L5",
              impl="offset_tracker", expect="fail", detail={"one_gpu": one_gpu, "tracker": tracker})


def case_fixed(res, dev, quick):
    seed = 2026
    layouts = {
        "Shard(0) x2": lambda s: shard_rows(s, 2),
        "Shard(0) x3": lambda s: shard_rows(s, 3),
        "Shard(1) x2": lambda s: shard_cols(s, 2),
        "Shard(1) x4": lambda s: shard_cols(s, 4),
        "mesh 2x2": lambda s: shard_mesh(s, 2, 2),
        "flat [5,5,6]": lambda s: shard_flat(s, [5, 5, 6]),
    }
    shapes = [(4, 4), (257, 33), (1024, 1000)] + ([] if quick else [(1000, 4096)])
    seq = [((64, 64), "normal_"), ((3, 7), "uniform_")]  # earlier tensors move the offset
    for dname in ("float32", "bfloat16"):
        for op in OPS:
            for lname, mk in layouts.items():
                detail, ok = {}, True
                for shape in shapes:
                    bad, off_ok = run_layout(seed, dev, shape, mk(shape), op, DTYPES[dname], sequence=seq)
                    detail[str(shape)] = {"mismatches": bad, "offset_equal": off_ok}
                    ok &= bad == 0 and off_ok
                res.check(f"fixed {op} {dname} {lname}", ok, level="L5", impl="coord_kernel", detail=detail)
    # an empty shard: 3 rows over 4 ranks
    bad, off_ok = run_layout(seed, dev, (3, 100), shard_rows((3, 100), 4), "normal_", torch.float32, sequence=seq)
    res.check("fixed normal_ float32 empty shard (3 rows over 4)", bad == 0 and off_ok, level="L5",
              impl="coord_kernel", detail={"mismatches": bad, "offset_equal": off_ok})


def case_split(res, dev):
    seed = 31
    shape = (2**29 + 2**20,)  # float32: over 2 GiB, so PyTorch fills it in two launches
    plan = split_plan(shape, 4)
    ref, ref_off = reference(seed, [(shape, "uniform_"), ((1000,), "uniform_")], torch.float32)
    # the model without the split (one launch over all of it) differs
    g = pr.launch_threads(shape[0], dev["sm_count"], dev["max_threads"])
    probe = np.unique(np.concatenate([np.arange(0, 4096), np.arange(plan[0][1] - 4096, plan[0][1] + 4096),
                                      np.random.default_rng(0).integers(0, shape[0], 200_000)]))
    got = ref[0].view(torch.int32).cpu().numpy().view(np.uint32)[probe]
    no_split = pr.uniform_bits(seed, probe, g, 0, "float32")
    res.check("model without the split == torch (probe)", bool(np.array_equal(got, no_split)), level="other",
              impl="philox_ref", expect="fail", detail={"launches": plan, "probe": int(len(probe))})
    del got
    for p in (2, 3):
        layout = shard_flat(shape, [1] * p)
        rng = SingleDeviceRNG(seed, dev["sm_count"], dev["max_threads"])
        tensors = [torch.empty(ls, device="cuda") for ls, *_ in layout]
        rng.fill_([(t, lo, r0, c0) for t, (_, lo, r0, c0) in zip(tensors, layout)], shape, 0, 1.0, 0.0)
        bad = mismatches(assemble(shape, layout, tensors), ref[0])
        del tensors
        t2 = torch.empty(1000, device="cuda")
        rng.fill_([(t2, 0, 0, 0)], (1000,), 0, 1.0, 0.0)
        bad2 = mismatches(t2, ref[1])
        res.check(f"fixed uniform_ over 2 GiB, flat x{p}, then a small tensor", bad == 0 and bad2 == 0
                  and rng.offset == ref_off, level="L5", impl="coord_kernel",
                  detail={"mismatches": bad, "next_tensor_mismatches": bad2, "offset_equal": rng.offset == ref_off})
        torch.cuda.empty_cache()


def case_hardware(res, dev):
    """Which sizes give other bits on a GPU with another SM count (same seed)."""
    other = {"sm_count": 10 if dev["sm_count"] != 10 else 84, "max_threads": dev["max_threads"]}
    g_here = 4 * dev["G_max"]
    rows = {}
    for n in (256, 15_360, 15_361, 50_000, 129_024, 1_000_000):
        a, _ = pr.single_device_uniform(5, n, 0, dev["sm_count"], dev["max_threads"], "float32")
        b, _ = pr.single_device_uniform(5, n, 0, other["sm_count"], other["max_threads"], "float32")
        rows[str(n)] = int((a != b).sum())
    res.check(f"model: SM count {dev['sm_count']} vs {other['sm_count']}, all sizes equal",
              all(v == 0 for v in rows.values()), level="other", impl="philox_ref", expect="fail",
              detail={"mismatches_by_numel": rows, "elements_per_round_here": g_here})
    # digests of torch's own output, to compare across machines
    dig = {}
    for n in (256, 15_360, 15_361, 1_000_000):
        torch.cuda.manual_seed(5)
        dig[str(n)] = digest(torch.empty(n, device="cuda").uniform_())
    res.check("torch uniform_ digests (compare across GPUs)", True, level="other", impl="torch",
              expect="info", detail=dig)


def case_cost(res, dev):
    shape = (8192, 8192)
    t = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    rng = SingleDeviceRNG(1, dev["sm_count"], dev["max_threads"])

    def timeit(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps * 1e3

    for op in ("uniform_", "normal_"):
        dist, a, b, call = OPS[op]
        res.measure(f"{op} bf16 8192x8192, torch one GPU", timeit(lambda: call(t)), "ms", impl="torch")
        res.measure(f"{op} bf16 8192x8192, coordinate kernel (whole tensor)",
                    timeit(lambda: rng.fill_([(t, 0, 0, 0)], shape, dist, a, b)), "ms", impl="coord_kernel")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--big", action="store_true", help="also the over-2-GiB case (needs ~5 GiB)")
    ap.add_argument("--json")
    args = ap.parse_args()
    res = Results("sharded_init", quick=args.quick)
    pr._selftest()
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    dev = {"sm_count": props.multi_processor_count, "max_threads": ext().max_threads_per_sm()}
    dev["G_max"] = dev["sm_count"] * (dev["max_threads"] // 256) * 256
    res.check("device limits", True, level="other", impl="torch", expect="info", detail=dev)
    case_model(res, dev, args.quick)
    case_naive_and_offset(res, args.quick)
    case_fixed(res, dev, args.quick)
    if args.big:
        case_split(res, dev)
    case_hardware(res, dev)
    if not args.quick:
        case_cost(res, dev)
    res.write(args.json)
    sys.exit(res.exit_code())


if __name__ == "__main__":
    main()
