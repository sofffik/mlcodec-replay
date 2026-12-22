"""The gradient stream: one form for bfloat16, accumulated and float32 gradients, written by a CPU or by a GPU.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).

The bit format is described in _gpu/codec.h. A matrix may store a few common vectors. Rows of a gradient are often close
to multiples of them. The clearest case is the output table of a language model: the rows of all words that did not
occur are almost proportional. The writer finds vectors with ordinary floating point (any result is valid) and stores
them as bfloat16. The prediction from them has the same bits on every CPU and GPU, and the exact difference is coded.

Another case is clipping: it multiplies bfloat16 gradients by one float32 number and so fills their low bits.
unscale() finds that number from the values and returns the bfloat16 gradient, or None if any value disagrees.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import struct
import threading

import numpy as np

from ._backend import DecodeError, _decompress_numpy, as_bf16, compress
from ._native import _L

HEAD = struct.Struct("<BB6xQQQQ")        # version, rank, checksum of the values, payload words, bytes of U and of V
CHUNK, WORST, NSYM, LOOKUP = 1024, 1409, 280, (1 << 11) + (1 << 8)
RANKS = (1, 2, 4, 8, 16)
_PART = 512                              # chunks per thread task
_PIECE = 1 << 20                         # values per thread task of simple loops


def bf16(x):
    """float32 to the nearest bfloat16 word."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def widen(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _values(words):
    return widen(words) if words.dtype.itemsize == 2 else words.view(np.float32)


def _wrap(words):
    return as_bf16(words) if words.dtype.itemsize == 2 else words.view(np.float32)


def _pieces(count, threads, work, step=_PIECE):
    """Run work(first, last) over count items."""
    threads = threads or os.cpu_count() or 1
    jobs = [(i, min(count, i + step)) for i in range(0, count, step)]
    if threads < 2 or len(jobs) < 2:
        return [work(*job) for job in jobs]
    with ThreadPoolExecutor(min(threads, len(jobs))) as pool:
        return list(pool.map(lambda job: work(*job), jobs))


def checksum(words, threads):
    """The checksum a GPU also computes: a sum over positions, so parts can be added."""
    width = words.dtype.itemsize
    return sum(_pieces(words.size, threads, lambda a, b: _L().mls_hash(words.ctypes.data, a, b, width))) % 2 ** 64


def tables(hist=None, lens=None, encoder=False, decoder=False):
    """Histograms or stored code lengths of T tensors -> lengths, encoder tables, decoder lookups."""
    source = hist if hist is not None else lens
    count = len(source)
    enc = np.empty((count, NSYM), np.uint32) if encoder else None
    dec = np.empty((count, LOOKUP), np.uint32) if decoder else None
    if hist is not None:
        hist, lens = np.ascontiguousarray(hist, np.uint32), np.empty((count, NSYM), np.uint8)
    else:
        lens = np.ascontiguousarray(lens, np.uint8)
    at = lambda a: None if a is None else a.ctypes.data
    if _L().mls_tables(at(hist), count, lens.ctypes.data, at(enc), at(dec)):
        raise DecodeError("invalid code lengths")
    return lens, enc, dec


def pack_lengths(lens):
    lens = lens.reshape(-1, 2)
    return (lens[:, 0] | lens[:, 1] << 4).astype(np.uint8).tobytes()


def unpack_lengths(blob):
    b = np.frombuffer(blob, np.uint8)
    return np.stack([b & 15, b >> 4], 1).reshape(-1, NSYM)


def _shape(words, cols, U, V):
    at = lambda a: None if a is None else a.ctypes.data
    return words.ctypes.data, words.size, cols, words.dtype.itemsize, 0 if V is None else len(V), at(U), at(V)


def _payload(words, cols, U, V, threads):
    """Return code lengths, chunk lengths, payload pieces and the share of zeros inside nonzero chunks."""
    chunks = -(-words.size // CHUNK)
    shape = _shape(words, cols, U, V)
    step = max(1, chunks // 256)
    hist = np.zeros((1, NSYM), np.uint32)
    _L().mls_count(*shape, 0, chunks, step, hist.ctypes.data)
    lens, enc, _ = tables(hist, encoder=True)
    sizes = np.empty(chunks, np.uint16)

    room = threading.local()                         # one work buffer per thread: new memory is slower than the coding

    def part(a, b):
        out = getattr(room, "out", None)
        if out is None or out.size < (b - a) * WORST:
            out = room.out = np.empty((b - a) * WORST, np.uint32)
        used = _L().mls_encode(*shape, a, b, enc.ctypes.data, sizes.ctypes.data, out.ctypes.data)
        return out[:used].tobytes()
    pieces = _pieces(chunks, threads, part, _PART)
    return lens, sizes, pieces, int(hist[0, 0]) / max(1, int(hist[0, :256].sum()))


def _times(a, b, turned=False):
    """a @ b, or a.T @ b with turned, in float32 on this thread only: BLAS threads would fight with those of the coder."""
    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    out = np.empty((a.shape[turned], b.shape[1]), np.float32)
    assert a.shape[not turned] == b.shape[0]
    _L().mls_matmul(a.ctypes.data, *a.shape, b.ctypes.data, b.shape[1], turned, out.ctypes.data)
    return out


def vectors(train, count=max(RANKS)):
    """The strongest directions of the rows, each row counted equally. One row per vector, strongest first."""
    norm = np.sqrt(np.einsum("ij,ij->i", train, train))
    keep = (norm > 0) & np.isfinite(norm)
    if keep.sum() < 2:
        return None
    x = train[keep] / norm[keep, None]
    q = np.random.default_rng(0).standard_normal((len(x), min(count + 8, *x.shape))).astype(np.float32)
    for _ in range(3):                               # subspace iteration; only the short side is orthogonalized
        q = np.linalg.qr(_times(x, _times(x, q, True)))[0]
    b = _times(x, q, True).T
    power, turn = np.linalg.eigh(np.einsum("ik,jk->ij", b, b, dtype=np.float64))
    power, turn = power[::-1][:count], turn[:, ::-1][:, :count]
    good = power > 1e-8 * power[0]
    basis = _times(turn[:, good] / np.sqrt(power[good]), b, True)
    return basis if len(basis) and np.isfinite(basis).all() else None


def fit(rows, V):
    """Coefficients of the rows for the stored (rounded, nearly orthonormal) vectors, as bfloat16."""
    with np.errstate(over="ignore", invalid="ignore"):
        u = _times(rows, widen(V).T)
    return bf16(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0))


def _promising(basis, rows, shape):
    """Ranks whose expected saving on unseen rows pays for the vectors, by the length of what the prediction leaves."""
    norm = np.einsum("ij,ij->i", rows, rows)
    keep = (norm > 0) & np.isfinite(norm)
    if not keep.any():
        return []
    x = rows[keep]
    left = 1 - np.cumsum(_times(x, basis.T) ** 2, axis=1) / norm[keep, None]
    bits = -0.5 * np.log2(np.clip(left, 1e-6, 1)).mean(axis=0)
    price = 16 * (shape[0] + shape[1]) / (shape[0] * shape[1])
    return [r for r in RANKS if r <= min(len(basis), min(shape) // 4) and bits[r - 1] > 1.1 * r * price]


def choose(words, rows):
    """Number of vectors with the smallest cost on a sample of rows, and the vectors (bfloat16), or 0 and None."""
    cols = words.size // max(1, rows)
    if min(rows, cols) < 32 or words.size < 1 << 14:
        return 0, None
    a = words.reshape(rows, cols)
    seen = a[::max(1, rows // 8192)]
    a = seen[seen.any(axis=1)]                       # rows without gradient say nothing
    if len(a) < 32:
        return 0, None
    live = rows * len(a) / len(seen)
    gap = max(1, len(a) // 192)
    test = np.ascontiguousarray(a[gap // 2::gap][:192])
    # Most matrices gain nothing. A small sample of rows and columns shows that before any row is coded.
    train, few = a[::max(1, len(a) // 384)][:384], _values(test[::3])
    thin = cols // 384 or 1
    basis = vectors(_values(np.ascontiguousarray(train[:, ::thin])))
    if basis is None or not _promising(basis, few[:, ::thin], (live, cols)):
        return 0, None
    if thin > 1 or len(a) > 768:
        basis = vectors(_values(np.ascontiguousarray(a[::max(1, len(a) // 2048)][:2048])))
        if basis is None:
            return 0, None
    scale = live / len(test)

    def cost(U, V):
        pieces = _payload(test.reshape(-1), cols, U, V, 1)[2]
        return sum(map(len, pieces)) * scale + (0 if V is None else 2 * len(V) * (rows + cols))
    best, best_cost, worse = (0, None), cost(None, None), 0
    for rank in _promising(basis, few, (live, cols)):
        V = bf16(basis[:rank])
        now = cost(fit(_values(test), V), V)
        if now < best_cost:
            best, best_cost, worse = (rank, V), now, 0
        else:
            worse += 1
            if worse == 2:
                break
    return best


def parts(rank, check, lens, U, V, sizes, pieces, threads=None):
    """The stored form in pieces. U: rows x rank, V: rank x cols, both bfloat16 words or None."""
    code = lambda a: compress(as_bf16(np.ascontiguousarray(a).reshape(-1)), level=0, threads=threads)
    u, v = (code(U.T), code(V)) if rank else (b"", b"")
    return [HEAD.pack(1, rank, check, int(sizes.sum(dtype=np.int64)), len(u), len(v)),
            pack_lengths(lens), u, v, sizes.tobytes(), *pieces]


def encode(words, rows, threads):
    """Integer words of one gradient (uint16 or uint32). Also returns the share of single zeros."""
    n = words.size
    rank, V = choose(words, rows) if rows else (0, None)
    cols, U = n // rows if rank else n, None
    if rank:
        U = np.concatenate(_pieces(rows, threads, lambda a, b: fit(_values(words[a * cols:b * cols]).reshape(-1, cols), V),
                                   max(1, _PIECE // cols)))
    lens, sizes, pieces, zeros = _payload(words, cols, U, V, threads)
    return b"".join(parts(rank, checksum(words, threads), lens, U, V, sizes, pieces, threads)), zeros


def decode(blob, rows, n, dtype, threads):
    """Inverse of encode(). dtype is bfloat16 or float32. Returns integer words."""
    word = np.dtype(np.uint16 if dtype == "bfloat16" else np.uint32)
    chunks, at = -(-n // CHUNK), HEAD.size + NSYM // 2
    if len(blob) < at:
        raise DecodeError("truncated gradient stream")
    version, rank, check, total, nu, nv = HEAD.unpack_from(blob)
    if (version != 1 or rank > max(RANKS) or bool(rank) != bool(nu and nv) or (rank and (not rows or n % rows))
            or at + nu + nv + 2 * chunks + 4 * total != len(blob)):
        raise DecodeError("malformed gradient stream")
    lookup = tables(lens=unpack_lengths(blob[HEAD.size:at]), decoder=True)[2]
    U = V = None
    cols = n
    if rank:
        cols = n // rows
        U = _decompress_numpy(blob[at:at + nu], "bfloat16", (rank * rows,), threads=threads).view(np.uint16)
        V = _decompress_numpy(blob[at + nu:at + nu + nv], "bfloat16", (rank * cols,), threads=threads).view(np.uint16)
        U, V = np.ascontiguousarray(U.reshape(rank, rows).T), np.ascontiguousarray(V.reshape(rank, cols))
    at += nu + nv
    sizes = np.frombuffer(blob[at:at + 2 * chunks], np.uint16)
    ends = np.cumsum(sizes, dtype=np.uint64)
    if chunks and int(ends[-1]) != total:
        raise DecodeError("malformed gradient stream")
    data = np.frombuffer(blob, np.uint8, offset=at + 2 * chunks)
    if data.ctypes.data % 4:                          # the C reader loads aligned words
        data = np.frombuffer(data.tobytes(), np.uint32)
    out = np.empty(n, word)
    shape = _shape(out, cols, U, V)
    if any(_pieces(chunks, threads, lambda a, b: _L().mls_decode(
            *shape, a, b, lookup.ctypes.data, sizes.ctypes.data, ends.ctypes.data, data.ctypes.data, total), _PART)):
        raise DecodeError("damaged gradient stream")
    if checksum(out, threads) != check:
        raise DecodeError("gradient checksum mismatch: damaged data")
    return out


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
            bad = [x for x in _pieces(g.size, threads, lambda a, b: part(factor, a, b)) if x is not None]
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
    _pieces(words.size, threads, lambda a, b: _L().mlr_rescale(
        words.ctypes.data + 2 * a, b - a, ctypes.c_float(factor), g.ctypes.data + 4 * a))
    return g
