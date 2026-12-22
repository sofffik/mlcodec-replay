"""MLRSTEP1 and opt-in MLRSTEP2. Keep the format-v1 fixtures byte-identical.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
import math
import os
import struct
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np

from ._backend import DecodeError, _decompress_numpy, as_bf16, compress
from . import _adaptive, _stream
from ._native import KINDS, ADAPTIVE_KINDS, replay

MAGIC = b"MLRSTEP1"
FORMAT = 1
_MAGIC_V2 = b"MLRSTEP2"
_MAX_HEADER = 64 << 20
_LIGHT = "recompute"  # kind of a step without gradient: only the checksums of the state after it
_LARGE = 1 << 23  # values; smaller tensors are coded side by side, one thread each


class NeedsRecompute(DecodeError):
    """A step that was recorded without its gradient. Replay.recompute() returns to it."""


@contextmanager
def _atomic_write(path, fsync):
    """Publish a completed file in one rename. Keep an existing file on failure."""
    path = os.path.abspath(os.fsdecode(path))
    directory = os.path.dirname(path)
    f = tempfile.NamedTemporaryFile(dir=directory, prefix=".replay-", delete=False)
    try:
        with f:
            yield f
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(f.name, path)
    except BaseException:
        try:
            os.unlink(f.name)
        except FileNotFoundError:
            pass
        raise


def _adam_counter(parts):
    """MLRSTEP1 keeps scalars for prediction but has no absolute step field."""
    c = np.asarray(parts["step"])
    if c.shape != (1,) or c.dtype not in (np.float32, np.float64):
        raise ValueError("expected one floating-point Adam counter")
    if not float(c[0]).is_integer() or c[0] < 0 or (c[0] and "m" not in parts):
        raise ValueError("invalid Adam step or missing moments")
    return c


def _next_counter(parts):
    c = _adam_counter(parts)
    new = c + 1
    if int(new[0]) != int(c[0]) + 1:
        raise ValueError("exhausted Adam counter")
    return new


def _encode_parts(kind, groups, prev, grads, new, level, threads, adaptive=False):
    v2 = level in ("adaptive", "adaptive2")
    old = level == "adaptive2"  # continue a history of Replay 1.3 with the forms that version reads
    kinds = ADAPTIVE_KINDS if v2 else KINDS
    if kind not in kinds:
        raise ValueError("unknown replay kind %r" % (kind,))
    dt, ns, parts = kinds[kind]
    header = {"format": 2 if v2 else FORMAT, "kind": kind, "groups": [], "tensors": []}
    balanced = level == "balanced"
    if balanced:
        level = 1
    blobs, off = [], 0
    seen = set()
    rows = {}  # first dimension of tensors that arrive flattened
    factor = None  # clipping scales every gradient of a step by the same number

    def append(blob):
        nonlocal off
        blobs.append(blob)
        entry = [off, len(blob)]
        off += len(blob)
        return entry

    def add(a, ref=None, *, fast=False):
        profile = level
        if fast:
            # Level 0 tries the sparse bitmap directly. Level 1 also encodes
            # the full array and compares multiple complete representations.
            profile = 0
        elif adaptive:
            # Legacy adaptive=True storage policy for v1 histories. The v2
            # codecs handle their own profiles and never call this helper.
            # Dense gradients favor fast encoding. Use the compact profile for
            # structured low-precision gradients and mostly exact predictions.
            profile = 0
            if ref is not None and a.size:
                stride = max(1, a.size // 1024)
                target = a.view(np.uint32)[::stride]
                same = np.count_nonzero(target == ref.view(np.uint32)[::stride])
                profile = int(same * 2 >= target.size)
            elif a.dtype.itemsize == 2:
                profile = 1
        return compress(a, ref=ref, level=profile, threads=threads)

    def check(name):
        if not isinstance(name, str) or name in seen:
            raise ValueError("expected a unique tensor name, got %r" % (name,))
        seen.add(name)
        p, q = prev[name], new[name]
        if "m" in parts and "step" in q:
            if "step" not in p:
                raise ValueError("cannot store an Adam counter without its starting value")
            expected = _next_counter(p)
            actual = _adam_counter(q)
            if actual.dtype != expected.dtype or actual[0] != expected[0]:
                raise ValueError("expected exactly one Adam update for %r" % name)

    def encode(gi, sc, name, threads, factor):
        """One tensor: its header entry, its payloads in file order and its clipping factor."""
        p, q = prev[name], new[name]
        g = np.ascontiguousarray(grads[name], np.float32).reshape(-1)
        rp = replay(kind, sc, p, g, threads or os.cpu_count() or 1)
        ent = {"name": name, "group": gi, "shape": list(np.shape(q["w"])), "n": int(g.size), "parts": {}}
        payloads = []
        # Only drop a low half when every bit is zero, including NaN payloads.
        # Reduce first to avoid a temporary uint32 array as large as the gradient.
        bits = g.view(np.uint32)
        # Most full-precision gradients fail the low-half test immediately.
        # A successful test still checks every word, including the tail.
        if not g.size or not ((bits[0] & 0xFFFF) or (np.bitwise_or.reduce(bits) & 0xFFFF)):
            ent["grad_dtype"] = "bfloat16"
            grad = as_bf16((bits >> 16).astype(np.uint16))
        else:
            ent["grad_dtype"] = "float32"
            grad = g
            found = _stream.unscale(g, factor, threads) if v2 and not old else None
            if found is not None:
                # A new name, so that a reader without this form refuses the file.
                grad, factor = as_bf16(found[0]), found[1]
                ent["grad_dtype"], ent["grad_scale"] = "scaled-bfloat16", factor.hex()
            del found
        if v2:
            if len(ent["shape"]) > 1 and g.size:
                ent["rows"] = ent["shape"][0]
            elif rows.get(name) and not old:
                ent["rows"] = rows[name]
            codec, blob = _adaptive.gradient(grad, threads, None if old else ent.get("rows", 0))
            ent["codecs"] = {"g": codec}
            payloads.append(("g", blob))
        else:
            payloads.append(("g", add(grad)))
        del grad
        fast = balanced and g.size >= 4096 and ent["grad_dtype"] == "float32"
        for k in parts:
            if k not in rp:
                continue
            x = np.ascontiguousarray(q[k], np.float32).reshape(-1)
            if x.size != g.size:
                raise ValueError("%s/%s has %d values, expected %d" % (name, k, x.size, g.size))
            if v2:
                codec, blob = _adaptive.state(x, rp.pop(k), p.get(k), threads)
                ent["codecs"][k] = codec
                payloads.append((k, blob))
            else:
                payloads.append((k, add(x, ref=rp.pop(k), fast=fast)))
        return ent, payloads, factor

    def store(ent, payloads):
        for k, blob in payloads:
            ent["parts"][k] = append(blob)
        header["tensors"].append(ent)

    jobs = []
    for gi, grp in enumerate(groups):
        sc = np.ascontiguousarray(grp["scalars"], dt).reshape(-1)
        if sc.size != ns:
            raise ValueError("%s needs %d scalars, got %d" % (kind, ns, sc.size))
        header["groups"].append({"scalars": [float(x).hex() for x in sc]})
        rows.update(grp.get("rows", {}))
        for name in grp["names"]:
            check(name)
            jobs.append((gi, sc, name))
    if not v2:
        for job in jobs:
            store(*encode(*job, threads, None)[:2])
    else:
        # Large tensors one by one with all threads, then the others side by side. The clipping factor comes from
        # the largest tensor that has one and is then fixed, so the bytes do not depend on thread timing.
        order = sorted(range(len(jobs)), key=lambda i: (-np.size(grads[jobs[i][2]]), i))
        done, at = {}, 0
        while at < len(order) and (np.size(grads[jobs[order[at]][2]]) >= _LARGE or (factor is None and not old and at < 2)):
            ent, payloads, factor = encode(*jobs[order[at]], threads, factor)
            done[order[at]] = ent, payloads
            at += 1
        for i, result in zip(order[at:], _each(lambda i: encode(*jobs[i], 1, factor)[:2], order[at:], threads)):
            done[i] = result
        for i in range(len(jobs)):
            store(*done.pop(i))
    return [_prefix(header), *blobs]


def _prefix(header):
    hb = json.dumps(header, separators=(",", ":")).encode()
    if len(hb) > _MAX_HEADER:
        raise ValueError("replay step header exceeds %d bytes" % _MAX_HEADER)
    magic = _MAGIC_V2 if header["format"] == 2 else MAGIC
    return magic + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest()


def light_step(sums):
    """The file of a step without gradient. sums: the list of digest_of()."""
    return [_prefix({"format": 2, "kind": _LIGHT, "sums": sums})]


def light_sums(path):
    """The checksums of a step without gradient, or None for any other step file."""
    with open(path, "rb") as f:
        start = f.read(12)
        if start[:8] != _MAGIC_V2 or len(start) < 12:
            return None
        size = struct.unpack_from("<I", start, 8)[0]
        if size > _MAX_HEADER:
            return None
        body = f.read(size + 8)
    if hashlib.blake2b(body[:size], digest_size=8).digest() != body[size:]:
        raise DecodeError("replay step file: header checksum mismatch")
    try:
        h = json.loads(body[:size])
        return h["sums"] if h.get("kind") == _LIGHT else None
    except (ValueError, KeyError, AttributeError, RecursionError) as e:
        raise DecodeError("replay step file: malformed header") from e


def encode_step(kind, groups, prev, grads, new, level=1, threads=None):
    """Encode one step as bytes. Each group has scalars from scalars() and a list of names."""
    return b"".join(_encode_parts(kind, groups, prev, grads, new, level, threads))


def save_step(path, kind, groups, prev, grads, new, level=1, threads=None, fsync=False):
    """Atomically save one step. Return the total bytes without joining another full copy."""
    parts = _encode_parts(kind, groups, prev, grads, new, level, threads)
    return _write_parts(path, parts, fsync)


def _write_parts(path, parts, fsync):
    with _atomic_write(path, fsync) as f:
        f.writelines(parts)
        return f.tell()


def _each(work, items, threads):
    """map() over tensors on a pool, in order. An exception of any item is raised."""
    count = min(threads or os.cpu_count() or 1, len(items))
    if count < 2:
        return [work(item) for item in items]
    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(work, items))


def _unsigned(x):
    return type(x) is int and x >= 0


def _parse(buf, size=None):
    """Validate the header and index against the total file size, without reading payloads."""
    if size is None:
        size = len(buf)
    if len(buf) < 20 or bytes(buf[:8]) not in (MAGIC, _MAGIC_V2):
        raise DecodeError("not an mlcodec replay step file")
    hl = struct.unpack_from("<I", buf, 8)[0]
    data = 20 + hl
    if hl > _MAX_HEADER or data > len(buf) or data > size:
        raise DecodeError("replay step file: header length %d out of range" % hl)
    hb = bytes(buf[12:12 + hl])
    if hashlib.blake2b(hb, digest_size=8).digest() != bytes(buf[12 + hl:data]):
        raise DecodeError("replay step file: header checksum mismatch")
    try:
        h = json.loads(hb)
    except (ValueError, RecursionError) as e:
        raise DecodeError("replay step file: header is not valid JSON") from e
    v2 = bytes(buf[:8]) == _MAGIC_V2
    if v2 and isinstance(h, dict) and h.get("kind") == _LIGHT:
        raise NeedsRecompute("this step was recorded without its gradient: use Replay.recompute()")
    kinds = ADAPTIVE_KINDS if v2 else KINDS
    if (not isinstance(h, dict) or type(h.get("format")) is not int or h["format"] != (2 if v2 else FORMAT)
            or not isinstance(h.get("kind"), str) or h["kind"] not in kinds):
        raise DecodeError("replay step file: unsupported format or kind")
    dt, ns, parts = kinds[h["kind"]]
    if not isinstance(h.get("groups"), list) or not isinstance(h.get("tensors"), list):
        raise DecodeError("replay step file: malformed header")
    scs = []
    for grp in h["groups"]:
        s = grp.get("scalars") if isinstance(grp, dict) else None
        if not isinstance(s, list) or len(s) != ns:
            raise DecodeError("replay step file: wrong number of scalars")
        try:
            scs.append(np.array([float.fromhex(x) for x in s], dt))
        except (TypeError, ValueError, OverflowError) as e:
            raise DecodeError("replay step file: bad scalar") from e

    seen = set()
    ranges = []
    for t in h["tensors"]:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not _unsigned(t.get("n")):
            raise DecodeError("replay step file: malformed tensor entry")
        if t["name"] in seen:
            raise DecodeError("replay step file: duplicate tensor name")
        seen.add(t["name"])
        if not _unsigned(t.get("group")) or t["group"] >= len(scs):
            raise DecodeError("replay step file: bad group index")
        scaled = v2 and t.get("grad_dtype") == "scaled-bfloat16"
        if scaled != ("grad_scale" in t):
            raise DecodeError("replay step file: malformed gradient scale")
        if scaled:
            try:
                factor = float.fromhex(t["grad_scale"])
            except (TypeError, ValueError, OverflowError) as e:
                raise DecodeError("replay step file: malformed gradient scale") from e
            if not 2.0 ** -126 <= factor <= 1 or float(np.float32(factor)) != factor:
                raise DecodeError("replay step file: malformed gradient scale")
        if not scaled and t.get("grad_dtype") not in ("bfloat16", "float32") or not isinstance(t.get("parts"), dict):
            raise DecodeError("replay step file: malformed tensor entry")
        shape = t.get("shape")
        if (not isinstance(shape, list) or not all(_unsigned(d) for d in shape)
                or math.prod(shape) != t["n"]):
            raise DecodeError("replay step file: shape does not match the value count")
        expected = {"g", *parts}
        if "buf" in expected and scs[t["group"]][1] == 0:
            expected.remove("buf")
        if set(t["parts"]) != expected:
            raise DecodeError("replay step file: missing or unexpected tensor parts")
        for entry in t["parts"].values():
            if (not isinstance(entry, list) or len(entry) != 2 or not all(_unsigned(x) for x in entry)
                    or not entry[1] or data + sum(entry) > size):
                raise DecodeError("replay step file: part outside the file")
            ranges.append(entry)
        if v2:
            _adaptive.validate(t)
        elif "codecs" in t:
            raise DecodeError("adaptive streams require MLRSTEP2")
    offset = 0
    for start, length in sorted(ranges):
        if start != offset:
            raise DecodeError("replay step file: overlapping or missing payloads")
        offset += length
    if data + offset != size:
        raise DecodeError("replay step file: unexpected trailing data")
    return h, scs, data


@contextmanager
def _source(src):
    """Byte sources use views. Disk sources read a bounded header, then one stream at a time."""
    if isinstance(src, (bytes, bytearray, memoryview)):
        buf = memoryview(src).cast("B")
        h, scs, data = _parse(buf)
        yield h, scs, data, lambda off, n: buf[data + off:data + off + n]
        return

    with open(src, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        prefix = f.read(12)
        if len(prefix) != 12 or prefix[:8] not in (MAGIC, _MAGIC_V2):
            raise DecodeError("not an mlcodec replay step file")
        hl = struct.unpack_from("<I", prefix, 8)[0]
        if hl > _MAX_HEADER or 20 + hl > size:
            raise DecodeError("replay step file: header length %d out of range" % hl)
        h, scs, data = _parse(prefix + f.read(hl + 8), size)

        def read(off, n):
            f.seek(data + off)
            blob = f.read(n)
            if len(blob) != n:
                raise DecodeError("replay step file: truncated payload")
            return blob

        yield h, scs, data, read


def step_info(src):
    """Return the verified header from a path or bytes. Does not read or decode disk payloads."""
    with _source(src) as (h, _, _data, _read):
        return h


def step_stats(src):
    """Account for the bytes of a step from its verified header alone.

    Only updated parameters contribute to the count. Gradient values are
    grouped by their storage dtype. Corrections include stream overhead even
    when the prediction is exact. Payload integrity requires load_step().
    """
    with _source(src) as (header, _, header_bytes, _read):
        values = {"float32": 0, "bfloat16": 0}
        corrections = {}
        codecs = {}
        gradient_bytes = 0
        for tensor in header["tensors"]:
            dtype = tensor["grad_dtype"]
            values[dtype] = values.get(dtype, 0) + tensor["n"]
            for key, (_, size) in tensor["parts"].items():
                if "codecs" in tensor:
                    codec = tensor["codecs"][key]
                    codecs[codec] = codecs.get(codec, 0) + size
                if key == "g":
                    gradient_bytes += size
                else:
                    corrections[key] = corrections.get(key, 0) + size
        correction_bytes = sum(corrections.values())
        stats = {
            "kind": header["kind"], "parameters": sum(values.values()),
            "gradient_values": values, "gradient_bytes": gradient_bytes,
            "corrections": corrections, "correction_bytes": correction_bytes,
            "header_bytes": header_bytes,
            "total_bytes": header_bytes + gradient_bytes + correction_bytes,
        }
        if header["format"] == 2:
            stats["codec_bytes"] = codecs
        return stats


def _restore_tensor(kind, sc, t, read, prev, threads, inspect):
    n = t["n"]
    if np.size(prev["w"]) != n:
        raise DecodeError("previous parameter size does not match the step")
    parts = t["parts"]
    codecs = t.get("codecs")
    if codecs is not None:
        dtype = "float32" if t["grad_dtype"] == "float32" else "bfloat16"
        rows = t.get("rows", 0)
        if type(rows) is not int or rows < 0 or (rows and n % rows):
            raise DecodeError("invalid number of rows")
        g = _adaptive.read_gradient(codecs["g"], read(*parts["g"]), dtype, n, threads, rows)
    else:
        g = _decompress_numpy(read(*parts["g"]), t["grad_dtype"], (n,), threads=threads)
    if t["grad_dtype"] == "scaled-bfloat16":
        g = _stream.rescale(np.ascontiguousarray(g).view(np.uint16), float.fromhex(t["grad_scale"]), threads)
    elif t["grad_dtype"] == "bfloat16":
        # Keep raw bits in NumPy. Importing torch to expand a bfloat16 costs
        # more than decoding the first step on some hosts.
        bits = g.view(np.uint16).astype(np.uint32)
        bits <<= 16
        g = bits.view(np.float32)
        del bits
    if inspect is not None:
        inspect(kind, sc, t, prev, g)
    need_prediction = codecs is None or any(c in ("predicted", "replayed", "correction") for c in codecs.values())
    predicted = replay(kind, sc, prev, g, threads or os.cpu_count() or 1) if need_prediction else {}
    del g
    state = {}
    for k in parts:
        if k == "g":
            continue
        if codecs is None:
            x = _decompress_numpy(read(*parts[k]), "float32", (n,), ref=predicted.pop(k), threads=threads)
        else:
            x = _adaptive.read_state(codecs[k], read(*parts[k]), n, predicted.pop(k, None), prev.get(k), threads)
        state[k] = x.reshape(t["shape"])
    if "m" in state and "step" in prev:
        # MLRSTEP1 has no counter field. Exactly one update was recorded
        # for this parameter. No-gradient parameters keep their old counter.
        state["step"] = _next_counter(prev)
    if kind.startswith("sgd") and "buf" not in state and "buf" in prev:
        state["buf"] = prev["buf"]  # torch retains a buffer when momentum is temporarily zero
    return state


def load_step(src, prev, threads=None):
    """Restore one file or byte string. Parameters without gradients are shared with prev."""
    return _decode_step(src, prev, threads)


def _decode_step(src, prev, threads, inspect=None):
    """An optional observer can reuse a gradient before it is discarded."""
    out = dict(prev)
    with _source(src) as (h, scs, _data, read):
        lock = threading.Lock()

        def take(offset, length):
            with lock:  # one file position for all threads
                return read(offset, length)

        def restore(t, threads):
            name = t["name"]
            if name not in prev:
                raise DecodeError("replay step file: the previous state has no tensor %r" % (name,))
            try:
                return _restore_tensor(h["kind"], scs[t["group"]], t, take, prev[name], threads, inspect)
            except (ValueError, TypeError, OSError, KeyError, OverflowError) as e:
                raise DecodeError("replay step file: %s: %s" % (name, e)) from e

        small = [t for t in h["tensors"] if t["n"] < _LARGE and inspect is None and h["format"] == 2]
        together = {t["name"] for t in small}
        for t in h["tensors"]:
            if t["name"] not in together:
                out[t["name"]] = restore(t, threads)
        for t, state in zip(small, _each(lambda t: restore(t, 1), small, threads)):
            out[t["name"]] = state
    return out
