"""A NumPy model of how PyTorch's CUDA ``uniform_`` picks a random number for each
element, so that the mapping can be checked and inverted on the CPU.

PyTorch fills a tensor of N elements with a grid-stride kernel
(``ATen/native/cuda/DistributionTemplates.h``):

* the launch has ``G = min(ceil(N / 256), SMs * (max threads per SM // 256)) * 256``
  threads;
* thread ``t`` calls Philox4x32-10 with ``subsequence = t`` and, in its k-th
  round, counter block ``base / 4 + k``; the call returns four 32-bit words
  (lanes 0..3);
* lane ``l`` of round ``k`` goes to element ``t + (4k + l) * G``;
* the generator's offset then advances by ``4 * ceil(N / (4G))``.

So element ``idx`` uses ``subseq = idx % G``, ``step = idx // G``,
``block = base // 4 + step // 4`` and ``lane = step % 4``. These two functions
are all a sharded initializer needs: every rank computes the coordinates of its
own elements from their global index and the single-device ``G``.

    python philox_ref.py          # CPU self-test of the model
"""
from __future__ import annotations

import numpy as np

M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
W0, W1 = np.uint32(0x9E3779B9), np.uint32(0xBB67AE85)
MASK = np.uint64(0xFFFFFFFF)
BLOCK_THREADS = 256
OFFSETS_PER_CALL = 4


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """curand's Philox4x32-10 on uint32 arrays; returns the four output words."""
    c = [np.asarray(x, dtype=np.uint32) for x in (c0, c1, c2, c3)]
    k0 = np.asarray(k0, dtype=np.uint32)
    k1 = np.asarray(k1, dtype=np.uint32)
    for r in range(10):
        a = M0 * c[0].astype(np.uint64)
        b = M1 * c[2].astype(np.uint64)
        hi0, lo0 = (a >> np.uint64(32)).astype(np.uint32), (a & MASK).astype(np.uint32)
        hi1, lo1 = (b >> np.uint64(32)).astype(np.uint32), (b & MASK).astype(np.uint32)
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
        if r < 9:
            with np.errstate(over="ignore"):  # the key bump wraps modulo 2**32
                k0 = k0 + W0
                k1 = k1 + W1
    return c


def launch_threads(numel: int, sm_count: int, max_threads_per_sm: int) -> int:
    """G: the number of threads PyTorch launches for a tensor of ``numel`` elements."""
    blocks = -(-numel // BLOCK_THREADS)
    max_blocks = sm_count * (max_threads_per_sm // BLOCK_THREADS)
    return min(blocks, max_blocks) * BLOCK_THREADS


def offset_increment(numel: int, threads: int) -> int:
    """How far the generator's offset advances after filling ``numel`` elements."""
    return ((numel - 1) // (threads * OFFSETS_PER_CALL) + 1) * OFFSETS_PER_CALL


def coordinates(idx, threads: int, base_offset: int):
    """(subsequence, block, lane) of the elements at global indices ``idx``."""
    idx = np.asarray(idx, dtype=np.int64)
    subseq = idx % threads
    step = idx // threads
    block = base_offset // 4 + step // 4
    lane = step % 4
    return subseq, block, lane


def raw_words(seed: int, idx, threads: int, base_offset: int) -> np.ndarray:
    """The 32-bit Philox word that element ``idx`` receives."""
    subseq, block, lane = coordinates(idx, threads, base_offset)
    k0 = np.uint32(seed & 0xFFFFFFFF)
    k1 = np.uint32((seed >> 32) & 0xFFFFFFFF)
    out = philox4x32_10(
        (block & 0xFFFFFFFF).astype(np.uint32), (block >> 32).astype(np.uint32),
        (subseq & 0xFFFFFFFF).astype(np.uint32), (subseq >> 32).astype(np.uint32),
        k0, k1,
    )
    words = np.stack(out, axis=-1)
    return np.take_along_axis(words, lane[..., None], axis=-1)[..., 0]


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 to bfloat16 with round-to-nearest-even, returned as uint16 bits."""
    b = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    b = (b + np.uint64(0x7FFF) + ((b >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)
    return b.astype(np.uint16)


def uniform_bits(seed: int, idx, threads: int, base_offset: int, dtype: str) -> np.ndarray:
    """Bits of ``uniform_()`` (from 0, to 1) at ``idx``, as uint32 (float32) or uint16 (bf16)."""
    w = raw_words(seed, idx, threads, base_offset)
    inv = np.float32(2.0 ** -32)
    u = w.astype(np.float32) * inv + np.float32(2.0 ** -33)  # curand_uniform: in (0, 1]
    if dtype == "float32":
        u = np.where(u == np.float32(1.0), np.float32(0.0), u)  # PyTorch maps 1 back to 0
        return u.view(np.uint32)
    if dtype == "bfloat16":
        bits = to_bf16_bits(u)
        return np.where(bits == np.uint16(0x3F80), np.uint16(0), bits)
    raise ValueError(dtype)


def single_device_uniform(seed: int, numel: int, base_offset: int, sm_count: int,
                          max_threads_per_sm: int, dtype: str):
    """What one GPU's ``uniform_()`` writes, and the offset after it (no 32-bit split)."""
    g = launch_threads(numel, sm_count, max_threads_per_sm)
    bits = uniform_bits(seed, np.arange(numel), g, base_offset, dtype)
    return bits, base_offset + offset_increment(numel, g)


def _selftest() -> None:
    # The inverse coordinates reproduce the forward grid-stride loop.
    n, g, base = 1000, 256, 8
    seen = {}
    for t in range(g):
        k = 0
        while t + 4 * k * g < n:
            for lane in range(4):
                i = t + (4 * k + lane) * g
                if i < n:
                    seen[i] = (t, base // 4 + k, lane)
            k += 1
    s, b, l = coordinates(np.arange(n), g, base)
    assert all(seen[i] == (s[i], b[i], l[i]) for i in range(n))
    # The 4 x 4 example: 16 elements, G = 4 (a GPU with one 4-thread block).
    s, b, l = coordinates(np.arange(16), 4, 0)
    assert list(s[8:12]) == [0, 1, 2, 3] and list(l[8:12]) == [2, 2, 2, 2]
    # Shards: each rank computes its own elements; the concatenation is the whole tensor.
    full = uniform_bits(7, np.arange(5000), 1024, 0, "float32")
    parts = [uniform_bits(7, np.arange(a, z), 1024, 0, "float32") for a, z in ((0, 1667), (1667, 3334), (3334, 5000))]
    assert np.array_equal(np.concatenate(parts), full)
    # Starting a shard at local index 0 does not.
    assert not np.array_equal(uniform_bits(7, np.arange(1667), 1024, 0, "float32"), full[1667:3334])
    print("philox_ref selftest: ok")


if __name__ == "__main__":
    _selftest()
