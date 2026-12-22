"""Persist a replay starting point without torch or pickled Python objects.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from concurrent.futures import ThreadPoolExecutor
import os
from zipfile import BadZipFile

import numpy as np

from ._backend import DecodeError
from ._step import _adam_counter, _atomic_write, load_step


def _validate(name, parts):
    if not isinstance(name, str) or "\0" in name:
        raise ValueError("expected a string parameter name without NUL")
    if set(parts) not in ({"w"}, {"w", "buf"}, {"w", "step"}, {"w", "m", "v"}, {"w", "m", "v", "step"}):
        raise ValueError("invalid replay state parts for %r" % name)
    if not isinstance(parts["w"], np.ndarray):
        raise ValueError("expected a NumPy array for %s/w" % name)
    for key, a in parts.items():
        if not isinstance(a, np.ndarray):
            raise ValueError("expected a NumPy array for %s/%s" % (name, key))
        if key == "step":
            _adam_counter(parts)
        elif a.dtype != np.float32 or a.shape != parts["w"].shape:
            raise ValueError("expected matching float32 arrays for %r" % name)


def save_base(path, state, fsync=False, *, adaptive=False):
    """Atomically save a NumPy archive, optionally compressing redundant states."""
    # Keep user names outside ZIP paths. An index identifies each parameter's arrays.
    arrays = {}
    for index, (name, parts) in enumerate(state.items()):
        _validate(name, parts)
        for key, array in parts.items():
            arrays["%s_%d" % (key, index)] = array
    with _atomic_write(path, fsync) as f:
        save = np.savez
        if adaptive:
            import zlib
            # Bound sampling work and avoid costly DEFLATE for dense noisy weights.
            largest = max(arrays.values(), key=lambda a: a.nbytes, default=None)
            if largest is not None and largest.size:
                sample = largest.ravel()[:8192].tobytes()
                if len(zlib.compress(sample, 1)) < len(sample) * 0.8:
                    save = np.savez_compressed
        save(f, names=np.asarray(list(state), dtype=np.str_), **arrays)
        return f.tell()


def _arrays(path, fields):
    """Read the arrays with a few threads: the checksums of a ZIP file take longer than the reading."""
    def some(first):
        with np.load(path, allow_pickle=False) as archive:
            return [archive[field] for field in fields[first::count]]
    count = min(8, os.cpu_count() or 1, len(fields)) if isinstance(path, (str, os.PathLike)) else 1
    if count < 2:
        with np.load(path, allow_pickle=False) as archive:
            return [archive[field] for field in fields]
    out = [None] * len(fields)
    with ThreadPoolExecutor(count) as pool:
        for first, arrays in enumerate(pool.map(some, range(count))):
            out[first::count] = arrays
    return out


def load_base(path):
    """Read a starting point saved by save_base, including any per-parameter counters."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            names = archive["names"]
            if names.ndim != 1 or names.dtype.kind != "U":
                raise ValueError("invalid parameter list")
            names = names.tolist()
            state = {name: {} for name in names}
            if len(state) != len(names) or len(set(archive.files)) != len(archive.files):
                raise ValueError("duplicate entry")
            fields = [field for field in archive.files if field != "names"]
            for field, array in zip(fields, _arrays(path, fields)):
                key, _, number = field.partition("_")
                index = int(number)
                if str(index) != number or not 0 <= index < len(names):
                    raise ValueError("invalid parameter index")
                state[names[index]][key] = array
            for name, parts in state.items():
                _validate(name, parts)
            return state
    except (BadZipFile, EOFError, TypeError, ValueError, KeyError, AttributeError) as e:
        raise DecodeError("invalid replay base: %s" % e) from e


def restore(base, steps, threads=None):
    """Load a base file and apply an ordered iterable of step paths or blobs, one at a time."""
    state = load_base(base)
    for index, src in enumerate(steps, 1):
        try:
            state = load_step(src, state, threads=threads)
        except DecodeError as e:
            raise DecodeError("cannot restore step %d after base: %s" % (index, e)) from e
    return state
