"""Deterministic CPU replay of one optimizer step and selection of a matching recipe.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os

import numpy as np

from ._backend import _here

KINDS = {"adamw_fused": (np.float64, 8, ("w", "m", "v")), "adamw_fused32": (np.float32, 8, ("w", "m", "v")),
         "adamw_foreach": (np.float32, 7, ("w", "m", "v")),
         "sgd_fused": (np.float64, 6, ("w", "buf")), "sgd_foreach": (np.float32, 6, ("w", "buf"))}
# KINDS describes the frozen v1 wire format. Only v2 may use newer recipes.
ADAPTIVE_KINDS = dict(KINDS, adamw_cpu=KINDS["adamw_foreach"])


def _load():
    names = ["mlreplay.dll"] if os.name == "nt" else ["libmlreplay.so", "libmlreplay.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                lib = ctypes.CDLL(p); P = ctypes.c_void_p
                if not hasattr(lib, "mls_matmul") or not all(hasattr(lib, "mlr_" + suffix) for suffix in
                           ("adamw_cpu", "pack_sparse", "unpack_sparse", "equal_bytes", "find_scale", "unscale", "rescale")):
                    continue  # An older FDL4_LIB_DIR may precede the packaged library.
                for f in (lib.mlr_adamw_fused, lib.mlr_adamw_fused32, lib.mlr_adamw_foreach, lib.mlr_adamw_cpu):
                    f.argtypes = [ctypes.c_size_t, P, P, P, P, P, P, P, P]; f.restype = None
                for f in (lib.mlr_sgd_fused, lib.mlr_sgd_foreach):
                    f.argtypes = [ctypes.c_size_t, P, P, P, P, P, P]; f.restype = None
                size = ctypes.c_size_t
                lib.mlr_equal_bytes.argtypes = [P, P, size]
                lib.mlr_equal_bytes.restype = ctypes.c_int
                lib.mlr_pack_sparse.argtypes = [P, size, size, P, size]
                lib.mlr_pack_sparse.restype = size
                lib.mlr_unpack_sparse.argtypes = [P, size, P, size, size]
                lib.mlr_unpack_sparse.restype = ctypes.c_int
                u64, integer = ctypes.c_uint64, ctypes.c_int
                shape = [P, u64, u64, integer, integer, P, P]
                lib.mls_count.argtypes = shape + [u64, u64, u64, P]
                lib.mls_count.restype = None
                lib.mls_encode.argtypes = shape + [u64, u64, P, P, P]
                lib.mls_encode.restype = u64
                lib.mls_decode.argtypes = shape + [u64, u64, P, P, P, P, u64]
                lib.mls_decode.restype = integer
                lib.mls_hash.argtypes = [P, u64, u64, integer]
                lib.mls_hash.restype = u64
                lib.mls_tables.argtypes = [P, integer, P, P, P]
                lib.mls_tables.restype = integer
                lib.mls_matmul.argtypes = [P, u64, u64, P, u64, integer, P]
                lib.mls_matmul.restype = None
                lib.mlr_find_scale.argtypes = [P, size, P, size]
                lib.mlr_find_scale.restype = size
                lib.mlr_unscale.argtypes = [P, size, ctypes.c_float, P]
                lib.mlr_unscale.restype = size
                lib.mlr_rescale.argtypes = [P, size, ctypes.c_float, P]
                lib.mlr_rescale.restype = None
                return lib
    raise OSError("mlcodec.replay: missing or outdated mlreplay library; reinstall, or run build_lib.py")
_lib = None
def _L():
    global _lib
    if _lib is None: _lib = _load()
    return _lib


def _equal_bytes(a, b):
    """Compare tensor bits. Raw pointer access requires contiguous storage."""
    if a.nbytes != b.nbytes:
        return False
    if a.nbytes <= 16384 or not (a.flags.c_contiguous and b.flags.c_contiguous):
        return a.tobytes() == b.tobytes()
    return bool(_L().mlr_equal_bytes(a.ctypes.data, b.ctypes.data, a.nbytes))


def scalars(kind, hp, step=None, first=False):
    """The per-step numbers of one parameter group, computed once by the writer and stored in the file.
    hp: lr, betas, eps, weight_decay (AdamW) or lr, momentum, dampening, weight_decay, nesterov (SGD).
    step: the optimizer's step count AFTER this update (AdamW). first: SGD has no momentum buffer yet."""
    if kind.startswith("adamw") and (step is None or step < 1):
        raise ValueError("Adam needs the positive step count after the update")
    f32 = np.float32
    if kind == "adamw_fused":
        lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
        bc1 = f32(1 - b1 ** step); bc2s = f32(np.sqrt(1 - b2 ** step)); ss = f32(lr / np.float64(bc1))
        return np.array([lr * wd, b1, 1 - b1, b2, 1 - b2, eps, float(bc2s), float(ss)], np.float64)
    if kind == "adamw_fused32":                          # newer torch: float throughout, hyper-parameters as floats
        lf, (b1, b2), ef, wf = f32(hp["lr"]), (f32(hp["betas"][0]), f32(hp["betas"][1])), f32(hp["eps"]), f32(hp["weight_decay"])
        bc1 = f32(1) - b1 ** f32(step); bc2s = f32(np.sqrt(f32(1) - b2 ** f32(step)))
        return np.array([lf * wf, b1, f32(1) - b1, b2, f32(1) - b2, ef, bc2s, lf / bc1], np.float32)
    if kind in ("adamw_foreach", "adamw_cpu"):
        lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
        return np.array([1 - lr * wd, 1 - b1, b2, 1 - b2, (1 - b2 ** step) ** 0.5, -(lr / (1 - b1 ** step)), eps], np.float32)
    if kind in ("sgd_fused", "sgd_foreach"):
        v = [hp["lr"], hp.get("momentum", 0.0), 1 - hp.get("dampening", 0.0), hp.get("weight_decay", 0.0),
             1.0 if hp.get("nesterov") else 0.0, 1.0 if first else 0.0]
        return np.array(v, np.float64 if kind == "sgd_fused" else np.float32)
    raise ValueError("unknown replay kind %r" % (kind,))


def _spans(n, threads):
    """Independent pieces of an elementwise loop, aligned so that no two threads write one cache line."""
    threads = threads or os.cpu_count() or 1
    step = max(1 << 18, -(-n // threads) + 15 & ~15)
    return [(i, min(n, i + step)) for i in range(0, n, step)] or [(0, 0)]


def _run(f, n, threads, fixed, *arrays):
    """Call f(count, arrays..., scalars, outputs...) on every span. None entries stay NULL."""
    before, scalars = arrays[:fixed], arrays[fixed]
    after = arrays[fixed + 1:]

    def work(span):
        a, b = span
        move = lambda x: None if x is None else x.ctypes.data + 4 * a
        f(b - a, *map(move, before), scalars.ctypes.data, *map(move, after))
    spans = _spans(n, threads)
    if len(spans) == 1:
        work(spans[0])
    else:
        with ThreadPoolExecutor(len(spans)) as pool:
            list(pool.map(work, spans))


def replay(kind, sc, prev, g, threads=1):
    """Predict float32 arrays for a gradient g. Adam starts with zero moments if both are absent."""
    dt, ns, _ = ADAPTIVE_KINDS[kind]
    sc = np.ascontiguousarray(sc, dt).reshape(-1)
    if sc.size != ns: raise ValueError("%s needs %d scalars, got %d" % (kind, ns, sc.size))
    w = np.ascontiguousarray(prev["w"], np.float32).reshape(-1); n = w.size
    g = np.ascontiguousarray(g, np.float32).reshape(-1)
    if g.size != n: raise ValueError("gradient has %d values, parameter %d" % (g.size, n))
    out = {"w": np.empty(n, np.float32)}
    if kind.startswith("adamw"):
        # Adam initializes both moments lazily, on this parameter's first gradient.
        if ("m" in prev) != ("v" in prev):
            raise ValueError("Adam needs both moments or neither")
        if "m" in prev:
            m = np.ascontiguousarray(prev["m"], np.float32).reshape(-1)
            v = np.ascontiguousarray(prev["v"], np.float32).reshape(-1)
        else:
            if np.any(prev.get("step", 0)):
                raise ValueError("missing Adam moments after the first update")
            m = v = np.zeros(n, np.float32)  # both inputs are read-only
        if m.size != n or v.size != n: raise ValueError("optimizer state does not match the parameter's size")
        out["m"] = np.empty(n, np.float32); out["v"] = np.empty(n, np.float32)
        f = getattr(_L(), "mlr_" + kind)
        _run(f, n, threads, 4, w, m, v, g, sc, out["w"], out["m"], out["v"])
    else:
        mom, first = float(sc[1]), float(sc[5]) != 0.0
        b = None
        if mom != 0.0:
            out["buf"] = np.empty(n, np.float32)
            if not first:
                b = np.ascontiguousarray(prev["buf"], np.float32).reshape(-1)
                if b.size != n: raise ValueError("momentum buffer does not match the parameter's size")
        f = _L().mlr_sgd_fused if kind == "sgd_fused" else _L().mlr_sgd_foreach
        _run(f, n, threads, 3, w, b, g, sc, out["w"], out.get("buf"))
    return out


def choose_kind(candidates, meta, prev, grads, new, sample=1 << 16):
    """The candidate recipe that reproduces the most values of the real new state, tried on a sample of the largest
    tensor. Any choice gives exact files (the correction carries the rest); the right one makes the correction empty."""
    best, best_hits = candidates[0], -1
    names = [(n, m) for m in meta for n in m["names"]]
    if not names: return best
    name, m = max(names, key=lambda nm: np.size(new[nm[0]]["w"]))
    n = np.size(new[name]["w"]); idx = slice(0, min(n, sample))
    p = {k: np.asarray(x, np.float32).reshape(-1)[idx] for k, x in prev[name].items()}
    g = np.asarray(grads[name], np.float32).reshape(-1)[idx]
    for kind in candidates:
        rp = replay(kind, scalars(kind, m["hp"], m["step"], m["first"]), p, g)
        hits = sum(int(np.sum(rp[k].view(np.int32) == np.asarray(new[name][k], np.float32).reshape(-1)[idx].view(np.int32))) for k in rp)
        if hits > best_hits: best, best_hits = kind, hits
    return best
