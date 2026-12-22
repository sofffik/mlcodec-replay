"""Going forward from a full state on the GPU: the recorded gradients are decoded and applied there.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).

Two threads read the next step files while the GPU works on the present one. Steps that carry corrections, or another recipe,
are done by the CPU in between. Every checksum in the files is compared. If the GPU cannot confirm a step, the CPU applies just
this one to the confirmed state before it and names the reason.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from .. import _adaptive, _stream
from .._backend import DecodeError, _decompress_numpy
from .._step import _next_counter, _source, load_step
from .._store import digest_of
from . import ANY, BF16, CHUNK, KEYS, KINDS, NAMES, SCALED, TENSOR
from ._cuda import kernels

PLAIN = 5                                            # a gradient that the CPU has decoded
FORM = {"bfloat16": BF16, "scaled-bfloat16": SCALED, "float32": ANY}
PIECE = 8 << 20
AHEAD = 2                                            # step files read at the same time
Mismatch = type("Mismatch", (Exception,), {})


class Reader:
    """The state of a history on the GPU. The arrays are padded to whole chunks."""

    def __init__(self, state, device, threads=None):
        self.device, self.threads = torch.device(device), threads
        self.names = list(state)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.n = [state[name]["w"].size for name in self.names]
        self.first = np.cumsum([0] + [-(-n // CHUNK) for n in self.n])
        self.chunks = int(self.first[-1])
        self.shapes = [state[name]["w"].shape for name in self.names]
        self.counted = ["step" in state[name] for name in self.names]
        self.arena = None

    def _views(self, i):
        return [self.arena[k, int(self.first[i]) * CHUNK:][:self.n[i]] for k in range(3)]

    def push(self, state):
        if self.arena is None:
            self.kernels = kernels(self.device, NAMES)
            self.arena = torch.zeros((3, max(1, self.chunks) * CHUNK), dtype=torch.float32, device=self.device)
            self.owner = torch.from_numpy(np.repeat(np.arange(len(self.n), dtype=np.int32), np.diff(self.first))).to(self.device)
        self.moments = ["m" in state[name] for name in self.names]
        self.steps = [state[name].get("step") for name in self.names]
        for i, name in enumerate(self.names):
            for key, to in zip(KEYS, self._views(i)):
                a = state[name].get(key)
                to.zero_() if a is None else to.copy_(torch.from_numpy(np.ascontiguousarray(a).reshape(-1)))

    def pull(self):
        out = {}
        for i, name in enumerate(self.names):
            out[name] = {key: x.cpu().numpy().reshape(self.shapes[i])
                         for key, x in zip(KEYS, self._views(i)) if key == "w" or self.moments[i]}
            if self.steps[i] is not None:
                out[name]["step"] = self.steps[i]
        return out

    # ---- the reading thread

    def load(self, path, buffer):
        """Read one step file into page-locked memory. Returns None for a step that needs the CPU."""
        with _source(path) as (h, scs, data, read), open(path, "rb") as f:
            if h["format"] != 2 or h["kind"] not in KINDS:
                return None
            T, table = len(self.names), np.zeros(len(self.names), TENSOR)
            table["n"], table["first"] = self.n, self.first[:-1]
            sizes, lens = np.zeros(self.chunks, np.uint32), np.zeros((T, _stream.NSYM), np.uint8)
            lens[:, [0, 1, 256 + 23, 257]] = 1       # a valid table for tensors without a stream
            extra, plain, streams, expected, many = [], [], [], [], 0
            for t in h["tensors"]:
                i = self.index.get(t["name"])
                codecs = t.get("codecs", {})
                if (i is None or t["n"] != self.n[i] or tuple(t["shape"]) != self.shapes[i] or not self.counted[i]
                        or any(codecs.get(k) not in ("predicted", "replayed") for k in KEYS)):
                    return None
                n, rows, row = self.n[i], t.get("rows", 0), table[i]
                if type(rows) is not int or rows < 0 or (rows and n % rows):
                    raise DecodeError("invalid number of rows")
                row["every"], row["group"], row["cols"], row["form"] = 1, t["group"], n, FORM[t["grad_dtype"]]
                row["factor"] = float.fromhex(t["grad_scale"]) if "grad_scale" in t else 1
                known = [int.from_bytes(read(*t["parts"][k]), "little") if codecs[k] == "replayed" else None for k in KEYS]
                off, length = t["parts"]["g"]
                if codecs["g"] != "stream":
                    dtype = "float32" if t["grad_dtype"] == "float32" else "bfloat16"
                    g = np.ascontiguousarray(_adaptive.read_gradient(codecs["g"], read(off, length), dtype, n, self.threads, rows))
                    if dtype == "bfloat16":
                        g = _stream.widen(g.view(np.uint16)) if row["factor"] == 1 else _stream.rescale(
                            g.view(np.uint16), float(row["factor"]), self.threads)
                    row["form"], row["g"], row["factor"] = PLAIN, many, 1
                    plain.append(g.view(np.uint32))
                    many += n
                    expected.append((i, known + [None]))
                    continue
                chunks, head = int(self.first[i + 1] - self.first[i]), _stream.HEAD.size + _stream.NSYM // 2
                blob = read(off, min(length, head))
                if len(blob) < head:
                    raise DecodeError("truncated gradient stream")
                version, rank, check, total, nu, nv = _stream.HEAD.unpack_from(blob)
                if (version != 1 or rank > max(_stream.RANKS) or bool(rank) != bool(nu and nv) or (rank and not rows)
                        or head + nu + nv + 2 * chunks + 4 * total != length):
                    raise DecodeError("malformed gradient stream")
                lens[i] = _stream.unpack_lengths(blob[_stream.HEAD.size:])[0]
                mine = np.frombuffer(read(off + head + nu + nv, 2 * chunks), np.uint16)
                if int(mine.sum(dtype=np.int64)) != total:
                    raise DecodeError("malformed gradient stream")
                sizes[self.first[i]:self.first[i + 1]] = mine
                if rank:
                    row["rank"], row["cols"] = rank, n // rows
                    for key, count, place, m in (("U", rows, head, nu), ("V", n // rows, head + nu, nv)):
                        a = np.asarray(_decompress_numpy(read(off + place, m), "bfloat16", (rank * count,), threads=self.threads))
                        a = a.view(np.uint16).reshape(rank, count)
                        row[key] = sum(x.size for x in extra)
                        extra.append(np.ascontiguousarray(a.T if key == "U" else a).reshape(-1))
                streams.append((i, data + off + length - 4 * total, total))
                expected.append((i, known + [check]))
            # In the order of the chunks, as the running sums need it. Payloads of a file may have any order.
            streams.sort()
            sc = np.zeros((max(1, len(scs)), 8), np.float64)
            for i, x in enumerate(scs):
                sc[i] = x
            lookup = _stream.tables(lens=lens, decoder=True)[2]
            join = lambda a, dt: np.concatenate(a) if a else np.zeros(1, dt)
            blocks = [table, sizes, lookup, sc, join(extra, np.uint16), join(plain, np.uint32)]
            offsets = np.cumsum([0] + [a.nbytes + 15 & ~15 for a in blocks])
            need = int(offsets[-1]) + 4 * sum(x[2] for x in streams) + 16
            if buffer is None or len(buffer) < need:
                buffer = torch.empty(need + need // 8, dtype=torch.uint8, pin_memory=True)
            out = buffer.numpy()
            for a, to in zip(blocks, offsets):
                out[to:to + a.nbytes] = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
            at = int(offsets[-1])
            for _, source, total in streams:
                f.seek(source)
                view, at = memoryview(out)[at:at + 4 * total], at + 4 * total
                while len(view):
                    got = f.readinto(view[:PIECE])
                    if not got:
                        raise DecodeError("replay step file: truncated payload")
                    view = view[got:]
            return SimpleNamespace(buffer=buffer, need=need, offsets=offsets, table=table, expected=expected,
                                   kind=KINDS.index(h["kind"]), done=None)

    # ---- the calling thread

    def apply(self, job):
        """Start one step on the GPU."""
        for i, _ in job.expected:
            self.steps[i] = _next_counter({"step": self.steps[i], **({"m": 0} if self.moments[i] else {})})
            self.moments[i] = True
        job.steps = list(self.steps)
        there = torch.empty(job.need, dtype=torch.uint8, device=self.device)
        at, base = job.offsets, there.data_ptr()
        for k, key in enumerate(KEYS):
            job.table[key] = self.arena[k].data_ptr() + 4 * CHUNK * self.first[:-1].astype(np.uint64)
        for key, block, width in (("U", 4, 2), ("V", 4, 2), ("g", 5, 4)):
            used = job.table["rank"] > 0 if key != "g" else job.table["form"] == PLAIN
            job.table[key][used] = base + int(at[block]) + width * job.table[key][used]
        job.buffer.numpy()[:job.table.nbytes] = job.table.view(np.uint8)
        there.copy_(job.buffer[:job.need], non_blocking=True)
        words = there[int(at[1]):][:4 * self.chunks].view(torch.int32)
        ends = torch.cumsum(words, 0, dtype=torch.int64)
        job.out = torch.zeros(8 * len(self.names), dtype=torch.int64, device=self.device)
        self.kernels("restore", -(-self.chunks // 256), there, self.owner, there[int(at[3]):], there[int(at[2]):], self.chunks,
                     job.kind, words, ends, there[int(at[6]):], job.out)
        job.done = torch.cuda.Event(blocking=True)
        job.done.record()

    def check(self, job):
        """Compare the checksums of a finished step. Returns them, and the number of values that are not finite."""
        out = job.out.cpu().numpy().view(np.uint64).reshape(-1, 8)
        for i, known in job.expected:
            if out[i, 4] or any(x is not None and x != int(y) for x, y in zip(known, out[i])):
                raise Mismatch(self.names[i])
        return out


class Digests:
    """The digests of all states on the way, from the checksums of the GPU. A quick form of Store.fingerprint()."""

    def __init__(self, state, threads=None):
        self.threads = threads
        self.start(state)

    def start(self, state):
        self.order = [(name, key) for name, parts in state.items() for key in parts]
        self.odd = {(name, key) for name, parts in state.items() for key, a in parts.items() if not np.isfinite(a).all()}
        self.sums = {}
        for name, parts in state.items():
            for key, a in parts.items():
                self._set(name, key, a.shape, a)

    def _set(self, name, key, shape, a):
        plain = np.ascontiguousarray(a).reshape(-1)
        value = _stream.checksum(plain.view(np.uint32), self.threads) if a.dtype.itemsize == 4 else plain.tobytes().hex()
        self.sums[name, key] = [name, key, shape, a.dtype.str, value]

    def update(self, reader, job, out):
        for i, _ in job.expected:
            name = reader.names[i]
            for k, key in enumerate(KEYS):
                if (name, key) not in self.sums:
                    self.order.append((name, key))
                self.sums[name, key] = [name, key, reader.shapes[i], "<f4", int(out[i, k])]
                (self.odd.add if out[i, 5 + k] else self.odd.discard)((name, key))
            self._set(name, "step", job.steps[i].shape, job.steps[i])

    def digest(self, step, settings):
        return digest_of(step, settings, [self.sums[key] for key in sorted(self.sums)])

    def not_finite(self):
        """The first array with a value that is not finite, or None."""
        return next((key for key in self.order if key in self.odd), None) if self.odd else None


class StepFailed(Exception):
    """The GPU could not confirm a step. position: its place in the list of files; all before it are confirmed."""

    def __init__(self, position, reason):
        self.position = position
        super().__init__(reason)


def follow(state, paths, device, threads=None, seen=None):
    """The state after the steps in these files. Raises StepFailed for the first step that cannot be confirmed.

    seen(reader, job, checksums) or seen(None, None, state) is called after every step, in order.
    """
    if not paths:
        return state
    with torch.no_grad(), torch.cuda.device(device), ThreadPoolExecutor(AHEAD) as pool:
        reader, buffers, running = Reader(state, device, threads), [], []

        def finish(count):
            while len(running) > count:
                job = running.pop(0)
                job.done.synchronize()
                try:
                    out = reader.check(job)
                except Mismatch as exc:
                    raise StepFailed(job.position, "checksums of %s disagree" % exc) from exc
                if seen is not None:
                    seen(reader, job, out)
                buffers.append(job.buffer)

        load = lambda path: pool.submit(reader.load, path, buffers.pop() if buffers else None)
        waiting = deque(map(load, paths[:AHEAD]))
        for number, path in enumerate(paths):
            try:
                job = waiting.popleft().result()
                if job is None:
                    finish(0)
                    state = load_step(path, reader.pull() if state is None else state, threads)
            except (DecodeError, OSError, ValueError, TypeError, KeyError, OverflowError) as exc:    # what damage can cause
                finish(0)
                raise StepFailed(number, str(exc)) from exc
            if job is None:
                if seen is not None:
                    seen(None, None, state)
            else:
                if state is not None:
                    reader.push(state)
                    state = None
                job.position = number
                reader.apply(job)
                running.append(job)
                finish(1)
            if number + AHEAD < len(paths):
                waiting.append(load(paths[number + AHEAD]))
        finish(0)
        return reader.pull() if state is None else state


def explain(state, paths, position, device, threads, decode, entry=None):
    """After StepFailed: the CPU applies this one step to the confirmed state before it. decode(state) raises the reason. If it
    does not, the digest in entry (step, digest, settings) decides. If that is right too, the GPU is wrong."""
    after = decode(follow(state, paths[:position], device, threads))
    if entry is not None and Digests(after, threads).digest(entry[0], entry[2]) != entry[1]:
        raise DecodeError("history checksum mismatch at step %d" % entry[0])
    raise RuntimeError("the CPU reads a step that the GPU could not confirm")


def inspect(state, entries, paths, device, threads, decode):
    """Check a full state and the steps after it. entries: (step, digest, settings), the first one for the state itself.
    decode(i, state) reads step i on the CPU. Returns a reason or None for every entry, and whether the chain broke."""
    digests, found, failed = Digests(state, threads), [], None

    class Wrong(Exception):
        pass

    def one():
        step, digest, settings = entries[len(found)]
        if digests.digest(step, settings) != digest:
            raise Wrong
        odd = digests.not_finite()
        found.append(None if odd is None else "non-finite %s/%s at step %d" % (*odd, step))

    def seen(reader, job, out):
        if reader is None:
            digests.start(out)
        else:
            digests.update(reader, job, out)
        one()
    try:
        one()
        follow(state, paths, device, threads, seen)
    except Wrong:                                    # also a step written on the CPU, whose checksums the GPU cannot compute
        failed = len(found)
    except StepFailed as exc:
        failed = exc.position + 1
    if failed == 0:
        found.append("history checksum mismatch at step %d" % entries[0][0])
    elif failed is not None:
        try:
            explain(state, paths, failed - 1, device, threads, lambda before: decode(failed, before), entries[failed])
        except DecodeError as reason:
            found.append(str(reason))
    if failed is not None:
        found += ["broken history before step %d" % step for step, *_ in entries[len(found):]]
    return found
