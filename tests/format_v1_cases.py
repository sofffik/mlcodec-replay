"""Inputs of the frozen-format test (tests/test_format_frozen.py): fixed arrays built from integer random numbers only,
so every machine builds the same bits.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import numpy as np

N = 30_000                       # values a case: above every switch-on point that matters, small enough to store


def _g(seed):
    return np.random.Generator(np.random.PCG64(20261203 + seed))


def f32_weights(seed, n=N):
    r = _g(seed); sign = (r.integers(0, 2, n).astype(np.uint32) << 31)
    e = (118 + np.minimum(r.integers(0, 8, n), r.integers(0, 8, n))).astype(np.uint32)
    return (sign | (e << 23) | r.integers(0, 1 << 23, n).astype(np.uint32)).astype(np.uint32)


def steps(x, frac, step, seed):
    """x with a share `frac` of its values moved by up to `step` representable values (ordered integers, as fdl4 reads them)"""
    r = _g(seed); bits = 32 if x.dtype == np.uint32 else 16; mag = (1 << (bits - 1)) - 1; full = (1 << bits) - 1
    u = x.astype(np.int64); o = u ^ np.where(u >> (bits - 1), mag, 0)            # magnitude bits of negative values flipped
    o = np.where(o >> (bits - 1), o - (1 << bits), o)                              # read as a signed number
    m = r.integers(0, 1 << 20, x.size) < int(frac * (1 << 20)); d = r.integers(1, step + 1, x.size) * np.where(r.integers(0, 2, x.size) == 0, 1, -1)
    o = np.clip(np.where(m, o + d, o), -(1 << (bits - 1)), mag) & full
    return (o ^ np.where(o >> (bits - 1), mag, 0)).astype(x.dtype)
