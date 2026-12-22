"""Compare replay weights and optimizer state in bounded memory.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import numpy as np


def _part_diff(a, b):
    total = max(a.size if a is not None else 0, b.size if b is not None else 0)
    if a is None or b is None or a.dtype != b.dtype or a.shape != b.shape:
        status = "added" if a is None else "removed" if b is None else "incompatible"
        return {"status": status, "total": total, "changed": total, "max_abs": None, "mean_abs": None}

    # Integer views distinguish -0 from +0 and preserve NaN payloads.
    bits = np.dtype("u%d" % a.itemsize)
    changed = finite = 0
    peak = summed = 0.0
    chunks = np.nditer((a, b), flags=["buffered", "external_loop", "zerosize_ok"], buffersize=65536)
    with np.errstate(invalid="ignore", over="ignore"):
        for left, right in chunks:
            changed += int(np.count_nonzero(left.view(bits) != right.view(bits)))
            delta = np.subtract(left, right, dtype=np.float64)
            np.abs(delta, out=delta)
            valid = np.isfinite(delta)
            finite += int(np.count_nonzero(valid))
            delta[~valid] = 0
            summed += float(delta.sum())
            peak = max(peak, float(delta.max()))
    return {"status": "modified" if changed else "unchanged", "total": total, "changed": changed,
            "max_abs": peak if finite else None, "mean_abs": summed / finite if finite else None}


def diff_states(before, after):
    """Summarize exact changes by tensor and part, counting only weights in the top-level totals.

    Absolute differences include all finite deltas, even zeros. A missing part or
    incompatible layout counts as entirely changed, using the larger element count.
    """
    tensors = {}
    parameters = changed = 0
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name, {}), after.get(name, {})
        parts = {k: _part_diff(old.get(k), new.get(k)) for k in sorted(old.keys() | new.keys())}
        tensors[name] = parts
        parameters += parts["w"]["total"]
        changed += parts["w"]["changed"]
    return {"parameters": parameters, "changed": changed, "tensors": tensors}
