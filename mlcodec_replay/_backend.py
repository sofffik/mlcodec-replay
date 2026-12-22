"""The single-tensor codec of mlcodec-replay (the same code as in mlcodec).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import ctypes
import os
import threading

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
def _load():
    names = ["fdl4.dll"] if os.name == "nt" else ["libfdl4.so", "libfdl4.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p): return ctypes.CDLL(p)
    raise OSError("mlcodec: the fdl4 library was not found next to the package; reinstall, or build it with build_lib.py")
_lib = _load()
_lib.fdl4_bound.restype = ctypes.c_size_t; _lib.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
_lib.fdl4_encode2.restype = ctypes.c_size_t; _lib.fdl4_encode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
_lib.fdl4_trim.restype = None; _lib.fdl4_trim.argtypes = []
_lib.fdl4_encode3.restype = ctypes.c_size_t; _lib.fdl4_encode3.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.fdl4_decode2.restype = ctypes.c_int; _lib.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
THREADS = os.cpu_count() or 1
_W = {"float32": 32, "float16": 16, "bfloat16": 16}
_SMALL = 1 << 18                                            # tensors below this many values are coded on one thread
_HDR, _MAXBLK = 24, 1 << 20
_IDX_BY_VERSION = {0: 12, 1: 20}                            # index entry: offset u64, length u32 (+ 64-bit checksum of the decoded block in version 1)
_IDX = _IDX_BY_VERSION[0]                                   # entry size of the version-0 one-block streams the streaming container builds

class DecodeError(ValueError):
    """The coded data is damaged, or (for delta data) the reference is not the tensor it was saved against."""

def _check_blob(blob, dtype, shape, ref=None):
    """Validate an fdl4 bitstream header before handing it to C (never guess on corrupt input)."""
    b = np.frombuffer(blob, np.uint8)
    if dtype not in _W: raise TypeError("mlcodec.decompress/decode needs float32, float16 or bfloat16; got %s" % dtype)
    if b.size < _HDR or bytes(b[:4]) != b"FDL4": raise ValueError("not an mlcodec fdl4 bitstream")
    w = int(b[4]); n = int.from_bytes(bytes(b[8:16]), "little"); blk = int.from_bytes(bytes(b[16:24]), "little")
    want = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    if w != _W[dtype]: raise ValueError("bitstream width %d does not match dtype %s (%d)" % (w, dtype, _W[dtype]))
    if n != want: raise ValueError("bitstream has %d values, but the requested shape has %d" % (n, want))
    if not blk or blk > _MAXBLK: raise ValueError("invalid fdl4 block size %d" % blk)
    if int(b[6]) not in _IDX_BY_VERSION: raise ValueError("unsupported fdl4 format version %d" % int(b[6]))
    idx = _IDX_BY_VERSION[int(b[6])]
    if b.size < _HDR + ((n + blk - 1) // blk) * idx:
        raise ValueError("truncated fdl4 bitstream: %d bytes, need at least %d" %
                         (b.size, _HDR + ((n + blk - 1) // blk) * idx))
    if ref is not None:
        r, rdt = _as_numpy(ref)
        if rdt != dtype or r.shape != tuple(shape) or r.size != want:
            raise ValueError("reference must have the same dtype and shape as the decoded tensor")

class Bf16Array(np.ndarray):
    """bfloat16 values held as a numpy int16 array (numpy has no bfloat16); make one with as_bf16(int16_array)"""

def _contig(a):
    """C-contiguous view/copy that preserves 0-d shape (np.ascontiguousarray promotes () to (1,))."""
    a = np.asarray(a)
    return a if a.flags.c_contiguous else np.array(a, order="C", copy=True)

def as_bf16(a): return _contig(a).view(np.int16).view(Bf16Array)

def _as_numpy(t):
    """numpy array or torch tensor -> (contiguous numpy array sharing memory where possible, dtype name)"""
    if hasattr(t, "_mlcodec_decode"): t = t._mlcodec_decode()   # a reference tensor kept coded (torch_ckpt._CodedRef)
    if isinstance(t, Bf16Array): return _contig(t.view(np.ndarray)), "bfloat16"
    if isinstance(t, np.ndarray): return _contig(t), str(t.dtype)
    import torch                                            # only needed when torch tensors are passed
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16: return _contig(t.view(torch.int16).numpy()), "bfloat16"
    return _contig(t.numpy()), str(t.dtype).replace("torch.", "")
def _from_numpy(a, dtype):
    if dtype == "bfloat16":
        try:
            import torch
            return torch.from_numpy(a).view(torch.bfloat16)
        except ImportError: return a.view(Bf16Array)
    return a
def _np_dtype(dtype): return np.dtype("int16") if dtype == "bfloat16" else np.dtype(dtype)

_tls = threading.local()
def _scratch(cap):
    """one output buffer per thread, reused from tensor to tensor (the result is copied or written out before the next call)"""
    b = getattr(_tls, "buf", None)
    if b is None or b.size < cap: b = np.empty(cap + cap // 8 + 4096, np.uint8); _tls.buf = b
    return b
def _auto_kb(level):
    """level -> (C level, kb). 0 fast, 1 compact; "auto" or "auto:<storage MB/s>" or "auto:<storage MB/s>:<decode threads>":
    every block takes the profile with the smaller estimated load time (stored bytes / storage speed + decode work / threads).
    Defaults: 200 MB/s and this machine's thread count."""
    if isinstance(level, str):
        parts = level.split(":")
        if parts[0] != "auto" or len(parts) > 3: raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
        mbps = float(parts[1]) if len(parts) > 1 and parts[1] else 200.0; th = float(parts[2]) if len(parts) > 2 else float(THREADS)
        if not (mbps > 0) or not (th >= 1): raise ValueError("auto: storage speed and threads must be positive")
        return 0, th * 1e9 / (mbps * 1e6)
    if level not in (0, 1, 2): raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
    return level, 0.0
def _encode_into(a, w, ref, threads, level):
    n = a.size; cap = _lib.fdl4_bound(w, n); out = _scratch(cap); lv, kb = _auto_kb(level)
    ln = _lib.fdl4_encode3(w, a.ctypes.data, ref.ctypes.data if ref is not None else None, n, out.ctypes.data, cap, threads, lv, kb)
    if not ln: raise RuntimeError("mlcodec: encode failed")
    return out, ln
_DECODE_ERRORS = {
    1: "not an fdl4 stream of a version this library reads",
    2: "the stream holds a different number of values than requested",
    3: "the stream's value width or block index does not match",
    4: "damaged data: a block could not be decoded",
    5: "checksum mismatch after decoding: the data is damaged, or the reference (prev / base) is not the tensor this was saved against",
}
def _decode_into(buf, a, ref, threads):
    """Decode into a (an array of 2- or 4-byte items). The C decoder checks its input and verifies a 64-bit checksum of every
    decoded block, so damaged data and a wrong reference are reported here instead of being returned as values."""
    rc = _lib.fdl4_decode2(a.dtype.itemsize * 8, buf.ctypes.data, buf.size, ref.ctypes.data if ref is not None else None, a.ctypes.data, a.size, threads)
    if rc: raise DecodeError("mlcodec: %s (code %d)" % (_DECODE_ERRORS.get(rc, "decode failed"), rc))

def compress(a, ref=None, threads=None, level=0):
    """one tensor -> bytes. ref: an earlier version of the same tensor (same dtype and shape)."""
    a, dt = _as_numpy(a)
    if dt not in _W: raise TypeError("mlcodec.compress handles float32, float16 and bfloat16; got %s" % dt)
    if ref is not None:
        ref, rdt = _as_numpy(ref)
        if rdt != dt or ref.shape != a.shape: raise ValueError("reference must have the same dtype and shape")
    out, ln = _encode_into(a, _W[dt], ref, threads or THREADS, level); return out[:ln].tobytes()


def _decompress_numpy(blob, dtype, shape, ref=None, threads=None):
    """Decode into NumPy, keeping bfloat16 bits as int16 without importing torch."""
    dtype = str(dtype).replace("torch.", "")
    shape = tuple(int(x) for x in shape)
    _check_blob(blob, dtype, shape, ref)
    a = np.empty(shape, _np_dtype(dtype)); buf = np.frombuffer(blob, np.uint8)
    r = _as_numpy(ref)[0] if ref is not None else None
    _decode_into(buf, a, r, threads or THREADS)
    return a


def decompress(blob, dtype, shape, ref=None, threads=None):
    dtype = str(dtype).replace("torch.", "")
    return _from_numpy(_decompress_numpy(blob, dtype, shape, ref, threads), dtype)
