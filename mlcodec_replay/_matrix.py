"""Gradients of matrices: zero rows, a few common vectors, and the exact rest.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).

Rows of a gradient matrix are often close to multiples of the same few vectors. The clearest case is the output
table of a language model: the rows of all words that did not occur are almost proportional. The writer finds such
vectors with ordinary floating point (any result is valid), stores them as bfloat16 and codes the exact difference
between the gradient and a prediction that every CPU computes with the same bits (mlr_lowrank).

Another case is clipping: it multiplies bfloat16 gradients by one float32 number and so fills their low bits.
unscale() finds that number from the values and returns the bfloat16 gradient, or None if any value disagrees.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import struct

import numpy as np

from ._backend import DecodeError, _decompress_numpy, as_bf16, compress
from ._native import _L

_HEAD = struct.Struct("<BBQQQ")          # version, rank, bytes of the row mask, of U and of V
_MIN = 1 << 14                           # smaller matrices cannot repay the header and the search
_RANKS = (1, 2, 4, 8, 16)
_PIECE = 1 << 20                         # values per thread task


def _bf16(x):
    """float32 to the nearest bfloat16 word."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _widen(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _pieces(count, size, threads, work):
    """Run work(first, last) over count items of the given size each."""
    threads = threads or os.cpu_count() or 1
    step = max(1, _PIECE // max(1, size))
    jobs = [(i, min(count, i + step)) for i in range(0, count, step)]
    if threads < 2 or len(jobs) < 2:
        return [work(*job) for job in jobs]
    with ThreadPoolExecutor(min(threads, len(jobs))) as pool:
        return list(pool.map(lambda job: work(*job), jobs))


def predict(U, V, rows, cols, dtype, threads):
    out = np.empty(rows * cols, dtype)
    rank, width = V.shape[0], out.itemsize

    def work(a, b):
        tmp = np.empty(cols, np.float32)
        _L().mlr_lowrank(U.ctypes.data + a * rank * 2, V.ctypes.data, b - a, cols, rank, width,
                         tmp.ctypes.data, out.ctypes.data + a * cols * width)
    _pieces(rows, cols, threads, work)
    return out


def _values(words):
    return _widen(words) if words.dtype.itemsize == 2 else words.view(np.float32)


def _wrap(words):
    return as_bf16(words) if words.dtype.itemsize == 2 else words.view(np.float32)


def _vectors(train):
    """The strongest directions of the rows, each row counted equally. One row per vector, strongest first."""
    norm = np.sqrt(np.einsum("ij,ij->i", train, train))
    keep = (norm > 0) & np.isfinite(norm)
    if keep.sum() < 2:
        return None
    x = train[keep] / norm[keep, None]
    k = min(max(_RANKS) + 8, *x.shape)
    q = np.random.default_rng(0).standard_normal((x.shape[1], k)).astype(np.float32)
    for _ in range(3):
        q = np.linalg.qr(x.T @ (x @ q))[0]
    _, _, r = np.linalg.svd(x @ q, full_matrices=False)
    basis = (r @ q.T)[:max(_RANKS)]
    return basis.astype(np.float32) if np.isfinite(basis).all() else None


def _fit(rows, V):
    """Coefficients of the rows for the stored (rounded) vectors, as bfloat16."""
    v = _widen(V)
    with np.errstate(over="ignore", invalid="ignore"):
        u = rows @ np.linalg.solve(v @ v.T, v).T
    return _bf16(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0))


def _choose(words, threads):
    """Pick the number of vectors by coding a sample of rows. Returns the vectors as bfloat16, or None."""
    rows, cols = words.shape
    if min(rows, cols) < 32:
        return None
    train = np.ascontiguousarray(words[::max(1, rows // 2048)][:2048])
    test = np.ascontiguousarray(words[max(1, rows // 2048) // 2::max(1, rows // 256)][:256])
    basis = _vectors(_values(train))
    if basis is None:
        return None
    flat = test.reshape(-1)
    best, best_cost = None, len(compress(_wrap(flat), level=0, threads=1)) * (rows / len(test))
    worse = 0
    for rank in _RANKS:
        if rank > min(len(basis), min(rows, cols) // 4):
            break
        V = _bf16(basis[:rank])
        try:
            U = _fit(_values(test), V)
        except np.linalg.LinAlgError:
            break
        ref = predict(U, V, len(test), cols, words.dtype, 1)
        cost = (len(compress(_wrap(flat), ref=_wrap(ref), level=0, threads=1)) * (rows / len(test))
                + 2 * rank * (rows + cols))
        if cost < best_cost:
            best, best_cost, worse = V, cost, 0
        else:
            worse += 1
            if worse == 2:
                break
    return best


def encode(words, rows, threads):
    """Integer words of one gradient (uint16 or uint32) as a matrix with this many rows. None: use another codec."""
    n = words.size
    if n < _MIN or rows < 32 or n // rows < 32:
        return None
    cols = n // rows
    a = words.reshape(rows, cols)
    kept = np.concatenate(_pieces(rows, cols, threads, lambda i, j: a[i:j].any(axis=1)))
    mask = b""
    if not kept.all():
        mask = np.packbits(kept).tobytes()
        a = a[kept]
    if not len(a):
        return _HEAD.pack(1, 0, len(mask), 0, 0) + mask
    V = _choose(a, threads)
    if V is None and not mask:
        return None
    flat = np.ascontiguousarray(a).reshape(-1)
    if V is None:
        return b"".join((_HEAD.pack(1, 0, len(mask), 0, 0), mask, compress(_wrap(flat), level=0, threads=threads)))
    U = np.concatenate(_pieces(len(a), cols, threads, lambda i, j: _fit(_values(a[i:j]), V)))
    ref = predict(U, V, len(a), cols, words.dtype, threads)
    u = compress(as_bf16(np.ascontiguousarray(U.T).reshape(-1)), level=0, threads=threads)
    v = compress(as_bf16(V.reshape(-1)), level=0, threads=threads)
    rest = compress(_wrap(flat), ref=_wrap(ref), level=0, threads=threads)
    return b"".join((_HEAD.pack(1, len(V), len(mask), len(u), len(v)), mask, u, v, rest))


def decode(blob, rows, n, dtype, threads):
    """Inverse of encode(). dtype is bfloat16 or float32. Returns integer words."""
    word = np.dtype(np.uint16 if dtype == "bfloat16" else np.uint32)
    if len(blob) < _HEAD.size or not rows or n % rows:
        raise DecodeError("malformed matrix gradient")
    version, rank, m, nu, nv = _HEAD.unpack_from(blob)
    cols, at = n // rows, _HEAD.size
    if version != 1 or rank > max(_RANKS) or at + m + nu + nv > len(blob) or bool(rank) != bool(nu and nv):
        raise DecodeError("malformed matrix gradient")
    kept, count = None, rows
    if m:
        bits = np.frombuffer(blob, np.uint8, count=m, offset=at)
        if m != (rows + 7) // 8:
            raise DecodeError("malformed matrix gradient")
        kept = np.unpackbits(bits, count=rows).astype(bool)
        count = int(kept.sum())
    at += m
    if not count:
        if at + nu + nv != len(blob):
            raise DecodeError("malformed matrix gradient")
        return np.zeros(n, word)
    ref = None
    if rank:
        U = _decompress_numpy(blob[at:at + nu], "bfloat16", (rank * count,), threads=threads).view(np.uint16)
        V = _decompress_numpy(blob[at + nu:at + nu + nv], "bfloat16", (rank * cols,), threads=threads).view(np.uint16)
        U = np.ascontiguousarray(U.reshape(rank, count).T)
        ref = _wrap(predict(U, np.ascontiguousarray(V.reshape(rank, cols)), count, cols, word, threads))
    x = _decompress_numpy(blob[at + nu + nv:], dtype, (count * cols,), ref=ref, threads=threads).view(word)
    if kept is None:
        return x
    out = np.zeros((rows, cols), word)
    out[kept] = x.reshape(count, cols)
    return out.reshape(-1)


def unscale(g, hint, threads):
    """float32 values as (bfloat16 words, factor), or None. hint: the factor of the previous tensor of this step."""
    found = np.empty(16, np.float32)
    count = _L().mlr_find_scale(g.ctypes.data, g.size, found.ctypes.data, found.size)
    if not count and hint is None:
        return None
    out = np.empty(g.size, np.uint16)
    probe = min(g.size, 4096)
    middle = (g.size - probe) // 2

    def part(factor, a, b):
        """Position of the first block that disagrees, or None."""
        done = _L().mlr_unscale(g.ctypes.data + 4 * a, b - a, ctypes.c_float(factor), out.ctypes.data + 2 * a)
        return None if done == b - a else a + done

    for factor in ([] if hint is None else [hint]) + list(map(float, found[:count])):
        # A power of two can move between the factor and normal values, so the search returns [0.5, 1). It does
        # matter for subnormal products, which have fewer bits: there the first block that disagrees decides.
        for _ in range(8):
            if part(factor, middle, middle + probe) is not None:
                break
            bad = [x for x in _pieces(g.size, 1, threads, lambda a, b: part(factor, a, b)) if x is not None]
            if not bad:
                return out, factor
            at = bad[0]
            end = min(g.size, at + 4096)
            factor = next((f for f in (factor * 0.5 ** k for k in range(1, 64))
                           if f >= 2.0 ** -126 and part(f, at, end) is None), None)
            if factor is None:
                break
    return None


def rescale(words, factor, threads):
    g = np.empty(words.size, np.float32)
    _pieces(words.size, 1, threads, lambda a, b: _L().mlr_rescale(
        words.ctypes.data + 2 * a, b - a, ctypes.c_float(factor), g.ctypes.data + 4 * a))
    return g
