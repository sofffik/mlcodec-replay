"""Going forward from a full state on the GPU: the recorded gradients are decoded and applied there.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).

If the whole state does not fit into the free video memory, it is cut into slices. Each slice goes through all steps before the
next one starts, and reads only its own part of every file. A parameter can be cut between two chunks: the coded chunks do not
depend on each other, and the checksums of the parts add up.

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
NEED = 17 * CHUNK                                    # video memory per chunk: 12 bytes a value for the state, the rest for a gradient
SMALLEST = (1 << 20) // CHUNK                        # chunks in a slice; with less memory the CPU is the better place
DAMAGE = (DecodeError, OSError, ValueError, TypeError, KeyError, OverflowError)          # what a damaged file can cause
WRAP = 1 << 64


def cut(chunks, most):
    """Cut tensors with these numbers of chunks into slices of at most `most` chunks: lists of (tensor, first chunk, end)."""
    slices, room = [[]], most
    for i, count in enumerate(chunks):
        at = 0
        while at < count:
            if not room:
                slices.append([])
                room = most
            end = min(count, at + room)
            slices[-1].append((i, at, end))
            room -= end - at
            at = end
    return slices


def free_chunks(device):
    """How many chunks fit into the video memory that is free now, or cached by PyTorch without use."""
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(free * 0.9) // NEED


class Record:
    """One step: the checksums in its file, and those of the GPU, added up over the slices."""

    def __init__(self, known, steps):
        self.known, self.steps = known, steps        # tensor: checksums of w, m, v or None; tensor: counter after the step
        self.coded, self.sums = {}, np.zeros((len(steps), 8), np.uint64)

    def confirm(self, names):
        for i, known in self.known.items():
            if self.sums[i, 4] or any(x is not None and x != int(y) for x, y in zip(known + [self.coded.get(i)], self.sums[i])):
                raise DecodeError("checksums of %s disagree" % names[i])


class Slice:
    """A part of the state on the GPU, padded to whole chunks. The first slice (lead) also starts the records of the steps."""

    def __init__(self, state, pieces, device, threads, lead, strict):
        self.state, self.pieces, self.device, self.threads, self.lead = state, pieces, device, threads, lead
        self.forms = ("replayed",) if strict else ("replayed", "predicted")    # the GPU cannot compute the checksum of "predicted"
        self.names = list(state)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.mine = {piece[0]: k for k, piece in enumerate(pieces)}
        self.first = np.cumsum([0] + [end - a for _, a, end in pieces])
        self.chunks = int(self.first[-1])

    def _views(self):
        """(name, key, values of the piece, its place in the tensor) for every piece and array."""
        for (i, a, end), at in zip(self.pieces, self.first.tolist()):
            place = slice(a * CHUNK, min(end * CHUNK, self.state[self.names[i]]["w"].size))
            for k, key in enumerate(KEYS):
                yield self.names[i], key, self.arena[k, at * CHUNK:][:place.stop - place.start], place

    def push(self):
        self.kernels = kernels(self.device, NAMES)
        self.arena = torch.zeros((3, max(1, self.chunks) * CHUNK), dtype=torch.float32, device=self.device)
        self.owner = torch.from_numpy(np.repeat(np.arange(len(self.pieces), dtype=np.int32), np.diff(self.first))).to(self.device)
        for name, key, there, place in self._views():
            a = self.state[name].get(key)
            if a is not None:
                there.copy_(torch.from_numpy(np.ascontiguousarray(a).reshape(-1)[place]))

    def pull(self, out):
        for name, key, there, place in self._views():
            if key in out[name]:
                torch.from_numpy(out[name][key].reshape(-1)[place]).copy_(there)

    # ---- the reading threads

    def load(self, path, buffer):
        """Read the part of one step file into page-locked memory. Returns None for a step that needs the CPU."""
        with _source(path) as (h, scs, data, read), open(path, "rb") as f:
            if h["format"] != 2 or h["kind"] not in KINDS:
                return None
            for t in h["tensors"]:
                parts, codecs = self.state.get(t["name"]), t.get("codecs", {})
                if (parts is None or not t["n"] or t["n"] != parts["w"].size or tuple(t["shape"]) != parts["w"].shape or "step" not in parts
                        or any(codecs.get(k) not in self.forms for k in KEYS)):
                    return None
            P, table = len(self.pieces), np.zeros(len(self.pieces), TENSOR)
            table["n"] = [self.state[self.names[i]]["w"].size for i, *_ in self.pieces]
            table["first"] = [(at - a) % WRAP for (_, a, _), at in zip(self.pieces, self.first.tolist())]
            sizes, lens = np.zeros(self.chunks, np.uint32), np.zeros((P, _stream.NSYM), np.uint8)
            lens[:, [0, 1, 256 + 23, 257]] = 1       # a valid table for tensors without a stream
            extra, plain, streams, known, coded, many = [], [], [], {}, {}, 0
            for t in h["tensors"]:
                i, codecs = self.index[t["name"]], t["codecs"]
                if self.lead:
                    known[i] = [int.from_bytes(read(*t["parts"][k]), "little") if codecs[k] == "replayed" else None for k in KEYS]
                if i not in self.mine:
                    continue
                k = self.mine[i]
                (_, a, end), n, rows, row = self.pieces[k], t["n"], t.get("rows", 0), table[k]
                if type(rows) is not int or rows < 0 or (rows and n % rows):
                    raise DecodeError("invalid number of rows")
                row["every"], row["group"], row["cols"], row["form"] = 1, t["group"], n, FORM[t["grad_dtype"]]
                row["factor"] = float.fromhex(t["grad_scale"]) if "grad_scale" in t else 1
                off, length = t["parts"]["g"]
                if codecs["g"] != "stream":
                    dtype = "float32" if t["grad_dtype"] == "float32" else "bfloat16"
                    g = np.ascontiguousarray(_adaptive.read_gradient(codecs["g"], read(off, length), dtype, n, self.threads, rows))
                    if dtype == "bfloat16":
                        g = _stream.widen(g.view(np.uint16)) if row["factor"] == 1 else _stream.rescale(
                            g.view(np.uint16), float(row["factor"]), self.threads)
                    g = g.view(np.uint32)[a * CHUNK:end * CHUNK]
                    row["form"], row["g"], row["factor"] = PLAIN, (many - a * CHUNK) % WRAP, 1
                    plain.append(g)
                    many += g.size
                    continue
                chunks, head = -(-n // CHUNK), _stream.HEAD.size + _stream.NSYM // 2
                blob = read(off, min(length, head))
                if len(blob) < head:
                    raise DecodeError("truncated gradient stream")
                version, rank, check, total, nu, nv = _stream.HEAD.unpack_from(blob)
                if (version != 1 or rank > max(_stream.RANKS) or bool(rank) != bool(nu and nv) or (rank and not rows)
                        or head + nu + nv + 2 * chunks + 4 * total != length):
                    raise DecodeError("malformed gradient stream")
                lens[k] = _stream.unpack_lengths(blob[_stream.HEAD.size:])[0]
                words = np.frombuffer(read(off + head + nu + nv, 2 * chunks), np.uint16)
                if int(words.sum(dtype=np.int64)) != total:
                    raise DecodeError("malformed gradient stream")
                sizes[self.first[k]:self.first[k + 1]] = words[a:end]
                if rank:
                    row["rank"], row["cols"] = rank, n // rows
                    for key, count, place, m in (("U", rows, head, nu), ("V", n // rows, head + nu, nv)):
                        x = np.asarray(_decompress_numpy(read(off + place, m), "bfloat16", (rank * count,), threads=self.threads))
                        x = x.view(np.uint16).reshape(rank, count)
                        row[key] = sum(y.size for y in extra)
                        extra.append(np.ascontiguousarray(x.T if key == "U" else x).reshape(-1))
                before, inside = (int(words[p].sum(dtype=np.int64)) for p in (slice(0, a), slice(a, end)))
                streams.append((k, data + off + length - 4 * (total - before), inside))
                coded[i] = check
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
            return SimpleNamespace(buffer=buffer, need=need, offsets=offsets, table=table, known=known, coded=coded,
                                   kind=KINDS.index(h["kind"]))

    # ---- the calling thread

    def apply(self, job):
        """Start one step on the GPU."""
        there = torch.empty(job.need, dtype=torch.uint8, device=self.device)
        at, base = job.offsets, there.data_ptr()
        for k, key in enumerate(KEYS):               # first is negative (mod 2^64) for the later parts of a tensor: addresses, too
            job.table[key] = self.arena[k].data_ptr() + 4 * CHUNK * job.table["first"]
        for key, block, width in (("U", 4, 2), ("V", 4, 2), ("g", 5, 4)):
            used = job.table["rank"] > 0 if key != "g" else job.table["form"] == PLAIN
            job.table[key][used] = base + int(at[block]) + width * job.table[key][used]
        job.buffer.numpy()[:job.table.nbytes] = job.table.view(np.uint8)
        there.copy_(job.buffer[:job.need], non_blocking=True)
        words = there[int(at[1]):][:4 * self.chunks].view(torch.int32)
        ends = torch.cumsum(words, 0, dtype=torch.int64)
        job.out = torch.zeros(8 * len(self.pieces), dtype=torch.int64, device=self.device)
        self.kernels("restore", -(-self.chunks // 256), there, self.owner, there[int(at[3]):], there[int(at[2]):], self.chunks,
                     job.kind, words, ends, there[int(at[6]):], job.out)
        job.done = torch.cuda.Event(blocking=True)
        job.done.record()

    def _start(self, job, last):
        """The record of a step. last: the one before it, or None."""
        steps = list(last.steps) if last else [self.state[name].get("step") for name in self.names]
        for i in job.known:
            moments = "m" in self.state[self.names[i]] or (last and i in last.moments)
            steps[i] = _next_counter({"step": steps[i], **({"m": 0} if moments else {})})
        record = Record(job.known, steps)
        record.moments = set(job.known) | (last.moments if last else set())
        return record

    def run(self, paths, records):
        """Apply the steps in these files. Returns how many, and why the next one failed. None: it needs the CPU, or was the last."""
        running, buffers = [], []

        def finish(count):
            while len(running) > count:
                number, job = running.pop(0)
                job.done.synchronize()
                records[number].coded.update(job.coded)
                records[number].sums[[i for i, *_ in self.pieces]] += job.out.cpu().numpy().view(np.uint64).reshape(-1, 8)
                buffers.append(job.buffer)

        with ThreadPoolExecutor(AHEAD) as pool:
            load = lambda path: pool.submit(self.load, path, buffers.pop() if buffers else None)
            waiting = deque(map(load, paths[:AHEAD]))
            for number, path in enumerate(paths):
                try:
                    job = waiting.popleft().result()
                    if job is not None and self.lead:
                        records.append(self._start(job, records[-1] if records else None))
                except DAMAGE as exc:
                    finish(0)
                    return number, str(exc)
                if job is None:
                    finish(0)
                    return number, None if self.lead else "the file has changed"
                if number == 0:
                    self.push()
                self.apply(job)
                running.append((number, job))
                finish(1)
                if number + AHEAD < len(paths):
                    waiting.append(load(paths[number + AHEAD]))
            finish(0)
        return len(paths), None


class StepFailed(Exception):
    """The GPU could not confirm a step. position: its place in the list of files; all before it are confirmed."""

    def __init__(self, position, reason):
        self.position = position
        super().__init__(reason)


def _room(state, last):
    """Arrays for the state after a step, with its counters. numpy.empty() would take three times as long to fill."""
    out = {}
    for i, (name, parts) in enumerate(state.items()):
        out[name] = {key: torch.empty(parts["w"].shape, dtype=torch.float32).numpy() for key in KEYS if key in parts or i in last.moments}
        if last.steps[i] is not None:
            out[name]["step"] = last.steps[i]
    return out


def stretch(state, paths, device, threads, most, strict=False):
    """Apply steps until one needs the CPU, with at most `most` chunks on the GPU at a time.

    Returns the new state, the records of the steps, and why the next step failed, or None. After a failure there is no state."""
    records, out, reason, chunks = [], None, None, [-(-parts["w"].size // CHUNK) for parts in state.values()]
    for number, pieces in enumerate(cut(chunks, most)):
        part = Slice(state, pieces, device, threads, not number, strict)
        count, why = part.run(paths, records)
        if number == 0 or why is not None:           # later slices stop where the first one did, or before
            paths, reason = paths[:count], why
        if not count:
            return state, [], reason
        if reason is None:
            if out is None:
                out = _room(state, records[-1])
            part.pull(out)
        del part                                     # its memory is needed for the next one
    return out, records[:len(paths)], reason


def follow(state, paths, device, threads=None, seen=None, strict=False):
    """The state after the steps in these files. Raises StepFailed for the first step that cannot be confirmed.

    seen(record, state) is called after every step, in order. One of the two is None: the record of a step on the GPU, or the
    state after a step on the CPU. strict: leave steps to the CPU if they have a checksum that the GPU cannot compute. Without it
    only the checksum of the state after the last step, which the caller compares, covers them.
    """
    device, at = torch.device(device), 0
    if device.index is None:                         # mem_get_info() of older versions needs a number
        device = torch.device(device.type, torch.cuda.current_device())
    with torch.no_grad(), torch.cuda.device(device):
        most = max(SMALLEST, free_chunks(device)) if paths else 0
        while at < len(paths):
            done = None
            try:
                done = stretch(state, paths[at:], device, threads, most, strict)
            except torch.cuda.OutOfMemoryError:
                most = min(most, sum(-(-parts["w"].size // CHUNK) for parts in state.values())) // 2
                if most < SMALLEST:
                    raise
            if done is None:                         # outside of except, which keeps the tensors of the failed attempt alive
                torch.cuda.empty_cache()
                continue
            after, records, reason = done
            names = list(state)
            for record in records:
                try:
                    record.confirm(names)
                except DecodeError as exc:
                    raise StepFailed(at, str(exc)) from exc
                at += 1
                if seen is not None:
                    seen(record, None)
            if reason is not None:
                raise StepFailed(at, reason)
            state = after
            if at < len(paths):
                try:
                    state = load_step(paths[at], state, threads)
                except DAMAGE as exc:
                    raise StepFailed(at, str(exc)) from exc
                at += 1
                if seen is not None:
                    seen(None, state)
    return state


class Digests:
    """The digests of all states on the way, from the checksums of the GPU. A quick form of Store.fingerprint()."""

    def __init__(self, state, threads=None):
        self.threads = threads
        self.start(state)

    def start(self, state):
        self.names = list(state)
        self.odd = {(name, key) for name, parts in state.items() for key, a in parts.items() if not np.isfinite(a).all()}
        self.sums = {}
        for name, parts in state.items():
            for key, a in parts.items():
                self._set(name, key, a.shape, a)

    def _set(self, name, key, shape, a):
        plain = np.ascontiguousarray(a).reshape(-1)
        value = _stream.checksum(plain.view(np.uint32), self.threads) if a.dtype.itemsize == 4 else plain.tobytes().hex()
        self.sums[name, key] = [name, key, shape, a.dtype.str, value]

    def update(self, record):
        for i in record.known:
            name = self.names[i]
            shape = self.sums[name, "w"][2]
            for k, key in enumerate(KEYS):
                self.sums[name, key] = [name, key, shape, "<f4", int(record.sums[i, k])]
                (self.odd.add if record.sums[i, 5 + k] else self.odd.discard)((name, key))
            self._set(name, "step", record.steps[i].shape, record.steps[i])

    def digest(self, step, settings):
        return digest_of(step, settings, [self.sums[key] for key in sorted(self.sums)])

    def not_finite(self):
        """The first array with a value that is not finite, in the order of the CPU, or None."""
        return next(((name, key) for name in self.names for key in KEYS + ("buf", "step") if (name, key) in self.odd), None) if self.odd else None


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

    def seen(record, after):
        if record is None:
            digests.start(after)
        else:
            digests.update(record)
        one()
    try:
        one()
        follow(state, paths, device, threads, seen, strict=True)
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
