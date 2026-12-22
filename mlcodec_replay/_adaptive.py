"""Lossless, per-stream choices for MLRSTEP2. No gradient pruning or rounding.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import ctypes
import struct

import numpy as np

from ._backend import DecodeError, _decompress_numpy, _lib, compress
from . import _stream
from ._native import _L, _equal_bytes

_hash = _lib.fdl4_hash64
_hash.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_hash.restype = ctypes.c_uint64
_STREAM = 4096  # values; below, the fixed header of a stream weighs too much


def _checksum(a):
    # Same raw-value checksum as an FDL4 block. Arrays are contiguous here.
    return struct.pack("<Q", _hash(a.ctypes.data, a.nbytes))


def _check(a, saved):
    if _checksum(a) != saved:
        raise DecodeError("adaptive checksum mismatch: damaged data or wrong reference")
    return a


def gradient(a, threads, rows=0):
    """Try a bounded gap list for very sparse data, then the gradient stream. FDL4 handles the rest.

    rows=None leaves out the stream, which Replay 1.3 cannot read.
    """
    width = a.dtype.itemsize
    # Bail out early on dense tensors. Use integer views to count -0 as a literal.
    words = a.view(np.uint16 if width == 2 else np.uint32)
    if a.size < 64 or np.count_nonzero(words[::max(1, a.size // 64)][:64]) <= 8:
        # 1/32 of raw size permits roughly 2% nonzero entries. Limit the
        # speculative work even when the entire prefix consists of zeros.
        buf = np.empty(max(16, a.nbytes // 32), np.uint8)
        used = _L().mlr_pack_sparse(a.ctypes.data, a.size, width, buf.ctypes.data, buf.size)
        if used:
            return "sparse", _checksum(a) + buf[:used - 1].tobytes()
    if a.size >= _STREAM and rows is not None:
        blob, zeros = _stream.encode(np.asarray(words), rows, threads)
        if zeros < 0.25:
            return "stream", blob
        # Many single zeros: the bitmap of FDL4 may be smaller than one code per value.
        other = compress(a, level=0, threads=threads)
        return ("stream", blob) if len(blob) <= len(other) else ("dense", other)
    return "dense", compress(a, level=0, threads=threads)


def state(x, predicted, prior, threads):
    """Exact predictions cost one checksum. Otherwise choose a reference.

    Prefer the old state for a mostly unchanged tensor when a sample shows
    more exact hits than the optimizer prediction. Check every word before
    omitting a payload. Sampling alone can never discard a correction.
    """
    if _equal_bytes(x, predicted):
        return "predicted", _checksum(x)
    if prior is not None:
        old = np.ascontiguousarray(prior, np.float32).reshape(-1)
        if old.size != x.size:
            raise ValueError("adaptive delta reference size mismatch")
        stride = max(1, x.size // 512)
        sample = x.view(np.uint32)[::stride]
        hits = np.count_nonzero(sample == old.view(np.uint32)[::stride])
        if hits == sample.size and _equal_bytes(x, old):
            return "unchanged", _checksum(x)
        if hits * 2 >= sample.size and hits > np.count_nonzero(
                sample == predicted.view(np.uint32)[::stride]):
            return "delta", compress(x, ref=old, level=0, threads=threads)
    return "correction", compress(x, ref=predicted, level=0, threads=threads)


def validate(t):
    codecs = t.get("codecs")
    if not isinstance(codecs, dict) or codecs.keys() != t["parts"].keys():
        raise DecodeError("adaptive codec map does not match tensor parts")
    for part, codec in codecs.items():
        length = t["parts"][part][1]
        if part == "g":
            if codec not in ("sparse", "dense", "stream"):
                raise DecodeError("unknown gradient codec")
            if codec != "dense" and length < 8:
                raise DecodeError("truncated gradient")
        elif codec in ("unchanged", "predicted", "replayed"):
            if length != 8:
                raise DecodeError("invalid reference checksum length")
        elif codec not in ("delta", "correction"):
            raise DecodeError("unknown state codec")


def _fdl(blob, dtype, n, threads, ref=None):
    if len(blob) < 7 or blob[6] != 1:
        raise DecodeError("adaptive streams require FDL4 checksums")
    return _decompress_numpy(blob, dtype, (n,), ref=ref, threads=threads)


def read_gradient(codec, blob, dtype, n, threads, rows=0):
    if codec == "dense":
        return _fdl(blob, dtype, n, threads)
    if codec == "stream":
        return _stream.decode(bytes(blob), rows, n, dtype, threads).view(np.int16 if dtype == "bfloat16" else np.float32)
    data = np.frombuffer(blob, np.uint8, offset=8)
    out = np.zeros(n, np.int16 if dtype == "bfloat16" else np.float32)
    if _L().mlr_unpack_sparse(data.ctypes.data, data.size, out.ctypes.data, n, out.itemsize):
        raise DecodeError("malformed sparse gradient")
    return _check(out, blob[:8])


def read_state(codec, blob, n, predicted, prior, threads):
    if codec in ("unchanged", "delta"):
        if prior is None:
            raise DecodeError("missing adaptive delta reference")
        ref = np.ascontiguousarray(prior, np.float32).reshape(-1)
        if ref.size != n:
            raise DecodeError("adaptive delta reference size mismatch")
        if codec == "unchanged":
            # Updated tensors must never alias the caller's previous state.
            return _check(ref.copy(), blob)
    else:
        ref = predicted
        if codec == "predicted":
            return _check(ref, blob)
        if codec == "replayed":                      # the same, with the checksum a GPU computes
            if struct.pack("<Q", _stream.checksum(ref.view(np.uint32), threads)) != blob:
                raise DecodeError("adaptive checksum mismatch: damaged data or wrong reference")
            return ref
    return _fdl(blob, "float32", n, threads, ref)
