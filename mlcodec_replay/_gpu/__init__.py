"""Recording from the GPU: in a settled run little more than the coded gradient crosses the bus.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).

Before an update one kernel reads the state and the gradient once. It computes checksums of the present state and of the
state that the recorded recipe gives, and the size of the coded gradient. A second one writes the gradient. After the
update a third one computes the checksums of the real state. If they agree, the step is stored without corrections, as an
ordinary step that any CPU restores. If they ever differ, the full state is stored instead. So a history does
not depend on the version of PyTorch, and recording is only fast when the recipe is right. The comparison is by 64-bit
checksums: a difference in one value is always found, a larger one is missed with a probability of about 2^-32.

The training thread waits for the GPU once per step for the scan, and once more each for the clipping factor and for the
common vectors where a model has them. The code tables come from the preceding step, so a wait for the
symbol counts is not needed; symbols without a code are written raw.
"""
from collections import deque
from concurrent.futures import Future
import ctypes
import json
from threading import Condition, Thread, current_thread
from types import SimpleNamespace
import warnings

import numpy as np
import torch

from .. import _stream
from .._metadata import prepare_metrics, save_annotation
from .._native import _L, scalars
from .._step import _prefix, light_step
from .._store import check_number, digest_of, quick_fingerprint
from ._cuda import kernels

KINDS = ("adamw_fused", "adamw_fused32")
KEYS = ("w", "m", "v")
NAMES = ("scan", "sums", "encode", "restore")
CHUNK, NSYM = _stream.CHUNK, _stream.NSYM
SPAN = 4
TENSOR = np.dtype([("w", "u8"), ("m", "u8"), ("v", "u8"), ("g", "u8"), ("U", "u8"), ("V", "u8"),
                   ("n", "u8"), ("cols", "u8"), ("first", "u8"), ("rank", "u4"), ("form", "u4"), ("group", "u4"),
                   ("every", "u4"), ("factor", "f4"), ("pad", "u4")])
BF16, SCALED, ANY = 2, 3, 4                          # forms of a gradient, see kernels.cu
DTYPE = {BF16: "bfloat16", SCALED: "scaled-bfloat16", ANY: "float32"}


def _flat(t, p, what):
    if t.dtype != torch.float32 or t.device != p.device or t.shape != p.shape or not t.is_contiguous():
        raise ValueError("gpu_writer needs contiguous float32 tensors on one device (%s)" % what)
    return t.data_ptr()


def _idle(opt, p):
    """Whether this parameter has never been updated, a frozen one for example. It has no moments then."""
    return not opt.state.get(p)


def sums_list(names, sizes, sums, counts, idle):
    """idle[i]: tensor i has no moments, and its state is only the weights and a counter of zero."""
    out = []
    for i in sorted(range(len(names)), key=names.__getitem__):
        w, m, v = (int(x) for x in sums[i])
        count = _stream.checksum(np.array([counts[i]], np.float32).view(np.uint32), 1)
        shape = (sizes[i],)
        step = [names[i], "step", (1,), "<f4", count]
        out += [step] if idle[i] else [[names[i], "m", shape, "<f4", m], step, [names[i], "v", shape, "<f4", v]]
        out.append([names[i], "w", shape, "<f4", w])
    return out


def _point(table, names, params, opt, idle):
    """Fill in where the state is now. The kernels read three arrays, so a tensor without moments gives its weights again."""
    for i, p in enumerate(params):
        table[i]["w"] = table[i]["m"] = table[i]["v"] = _flat(p, p, names[i])
        if not idle[i]:
            table[i]["m"], table[i]["v"] = (_flat(opt.state[p][k], p, names[i]) for k in ("exp_avg", "exp_avg_sq"))


def _counters(params, opt, idle):
    none = torch.zeros((), device=params[0].device)
    return torch.stack([none if off else opt.state[p]["step"].float().reshape(()) for p, off in zip(params, idle)])


def live_sums(names, params, opt):
    """The checksums of the live state of a CUDA model, as digest_of() takes them."""
    sizes = [p.numel() for p in params]
    first = np.cumsum([0] + [-(-n // CHUNK) for n in sizes])
    chunks, device, T = int(first[-1]), params[0].device, len(params)
    table = np.zeros(T, TENSOR)
    table["n"], table["first"] = sizes, first[:-1]
    idle = [_idle(opt, p) for p in params]
    _point(table, names, params, opt, idle)
    with torch.no_grad(), torch.cuda.device(device):
        up = lambda a: torch.from_numpy(a).to(device)
        out = torch.zeros(T * 3, dtype=torch.int64, device=device)
        kernels(device, NAMES)("sums", -(-chunks // SPAN), up(table.view(np.uint8)),
                               up(np.repeat(np.arange(T, dtype=np.int32), np.diff(first))), chunks, out)
        counts = [int(x) for x in _counters(params, opt, idle).cpu()]
        return sums_list(names, sizes, out.cpu().numpy().view(np.uint64).reshape(T, 3), counts, idle)


def supported(run):
    """None, or the reason why this history and optimizer cannot be recorded from the GPU."""
    params = [p for _, p in run._names]
    if run._store.version < 3:
        return "the history needs level=\"adaptive\" of Replay 1.4 or newer"
    if not run._rec.candidates or not set(run._rec.candidates) <= set(KINDS):
        return "the optimizer must be AdamW(fused=True), or Adam(fused=True) without weight decay"
    if len({p.device for p in params}) != 1 or params[0].device.type != "cuda":
        return "all parameters must be on one CUDA device"
    empty = [name for name, p in run._names if not p.numel()]
    if empty:
        return "parameter %s has no elements: leave it out of the optimizer, or use record() or async_writer()" % empty[0]
    return None


class GpuWriter:
    """Use Replay.gpu_writer() to create and drain a writer."""

    def __init__(self, run, limit, parent, gradient=True):
        reason = supported(run)
        if reason:
            raise ValueError("gpu_writer: " + reason)
        self._run, self._limit, self._owner, self._gradient = run, limit, current_thread(), gradient
        self._opt = run._rec.opt
        self._names = [name for name, _ in run._names]
        self._params = [p for _, p in run._names]
        self._device = self._params[0].device
        self._n = [p.numel() for p in self._params]
        self._first = np.cumsum([0] + [-(-n // CHUNK) for n in self._n])
        self._chunks = int(self._first[-1])
        T = len(self._names)
        self._kernels = kernels(self._device, NAMES)
        self._chunk_owner = self._up(np.repeat(np.arange(T, dtype=np.int32), np.diff(self._first)))
        self._words, self._scales = torch.zeros((2, self._chunks), dtype=torch.int32, device=self._device)
        self._found = torch.zeros(T * 16 + T * NSYM, dtype=torch.int32, device=self._device)
        self._form, self._factor, self._clipped = np.full(T, BF16, np.uint32), 1.0, np.zeros(T, bool)
        self._rank, self._basis = {}, {}
        self._lens = self._table = None
        self._counts = None                          # Adam counters on the host
        self._planned = False
        self._idle = None                            # which tensors have no moments
        self._misses, self._plain, self._slow = 0, False, 0
        self._last = None                            # the latest job, until its update is confirmed
        self._step = self._committed = run.step
        self._digest, self._settings = parent["digest"], parent["settings"]
        self._chain = None
        self._jobs, self._pins, self._condition = deque(), [], Condition()
        self._closing = False
        self._failure = None
        self._broken = False
        self._stream = torch.cuda.Stream(self._device)
        self._thread = Thread(target=self._write, name="mlcodec-replay-gpu", daemon=True)
        self._thread.start()

    # -------------------------------------------------------------- the training thread

    @property
    def step(self):
        """Latest accepted update. It may still be in memory."""
        return self._step

    @property
    def committed_step(self):
        """Latest step committed by this writer, or its starting point."""
        with self._condition:
            return self._committed

    @property
    def pending(self):
        """Updates awaiting commit, including the active write."""
        with self._condition:
            return len(self._jobs)

    @property
    def fast(self):
        """Whether the next step can be recorded from the GPU."""
        return not self._plain and self._ready()

    def record(self, *, metrics=None, after_step=None, gradient=None):
        """Update once and return the step number. The step is stored in the background.

        gradient=False stores only checksums of the new state: see Replay.gpu_writer(). The first step always has its gradient.
        """
        if current_thread() is not self._owner:
            raise RuntimeError("use the writer on its training thread")
        if self._closing or self._broken:
            raise RuntimeError("the writer is closed or failed")
        metrics = prepare_metrics(metrics, after_step)
        self._confirm()
        self._wait(self._limit)
        settings = self._run._before_update()
        number = check_number(self._step + 1)
        light = not (self._gradient if gradient is None else gradient) and self._ready()
        if not light and (self._plain or not self._ready()):
            return self._record_on_cpu(metrics, after_step)
        with torch.no_grad(), torch.cuda.device(self._device), torch.autocast("cuda", enabled=False):
            job = self._prepare_light(number, metrics) if light else self._prepare(number, settings, metrics)
        try:
            self._update(job, settings, after_step)
        except BaseException:
            self._return_to_history()
            raise
        with self._condition:
            self._jobs.append(job)
            self._step, self._last = number, job
            self._condition.notify_all()
        return number

    def flush(self):
        """Wait until all accepted steps are stored. Return the last one."""
        self._confirm()
        self._wait(1)
        return self.committed_step

    def _wait(self, limit):
        with self._condition:
            self._condition.wait_for(lambda: len(self._jobs) < limit or self._failure is not None)
        if self._failure is not None:
            self._recover()

    def _recover(self):
        failure, self._failure = self._failure, None
        self._return_to_history()
        raise failure

    def _return_to_history(self):
        """Select the last stored step after an error. Only it is known to be complete."""
        self._broken, run = True, self._run
        if self._last is not None:
            self._last.rescue.cancel()
            self._last = None
        with self._condition:
            self._condition.wait_for(lambda: not self._jobs or self._failure is not None or not self._thread.is_alive())
        with run._store.transaction() as db:
            entry = run._store.read(db, run.name, None, run._threads)
        run._select(run.name, entry)

    def _ready(self):
        """The recipe is chosen, and no parameter gets its first update. Such steps, the first of a run too, take the CPU path."""
        return self._waits_for() is None

    def _waits_for(self):
        """The reason why the next step cannot be recorded from the GPU, or None."""
        if len(self._run._rec.candidates) != 1:
            return "the recipe of the optimizer is not certain yet"
        for name, p in zip(self._names, self._params):
            state = self._opt.state.get(p) or {}
            if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys() and (state or p.grad is not None):
                return "parameter %s gets its first update" % name
        return None

    def _record_on_cpu(self, metrics, after_step):
        self._slow += not self._plain
        if self._slow == 5:
            warnings.warn("Replay: five steps of this writer took the slower CPU path. The reason for the last one: %s."
                          % self._waits_for(), RuntimeWarning, stacklevel=3)
        self.flush()
        run = self._run
        number = run._record(None, metrics, after_step)
        cursor, self._digest, self._settings, _ = run._cache
        if not self._plain:
            run._cache = None                        # frees a full copy of the state
        self._step = self._committed = number
        self._counts = self._chain = self._idle = None
        return number

    def _up(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).pin_memory().to(self._device, non_blocking=True)

    def _confirm(self):
        """Before the state changes again: was the last update the predicted one? If not, keep the whole state."""
        job = self._last
        if job is None:
            return
        try:
            job.done.synchronize()
            missed = job.state is None and not job.exact()
            if missed:
                state = self._run._rec.state()
                if quick_fingerprint(state, job.number, job.settings) != job.digest():
                    raise RuntimeError("the state changed after record(), and this step could only be stored as a full state: "
                                       "make such changes in after_step")
                job.rescue.set_result(state)
        except BaseException as exc:                 # the writing thread may be waiting for this state
            if not job.rescue.done():
                job.rescue.set_exception(exc)
            self._return_to_history()
            raise
        self._last = None
        if missed:
            self._misses += 1
            if self._misses == 2:
                self._plain = True
                warnings.warn("Replay: PyTorch's update differs from the known recipes. This run continues on the slower "
                              "CPU path, which stores exact corrections.", RuntimeWarning, stacklevel=3)
        self._digest, self._settings = job.digest(), job.settings

    # ---- what the gradient looks like

    def _values(self, i):
        return self._params[i].grad.reshape(-1)

    def _find_factor(self, i):
        """The clipping factor from scattered values of one gradient, or 1.0 if they are bfloat16, or None."""
        g = self._values(i)
        step = max(1, g.numel() // 65536) | 1
        x = np.ascontiguousarray(g[g.numel() // 3 % step::step][:65536].cpu().numpy())
        x = x[x != 0][:4096]
        if not len(x):
            return None
        if not (x.view(np.uint32) & 0xFFFF).any():
            return 1.0
        found = np.empty(16, np.float32)
        count = _L().mlr_find_scale(x.ctypes.data, x.size, found.ctypes.data, found.size)
        for f in map(float, found[:count]):
            if self._undoes(x, f):
                # The search returns a factor in [0.5, 1), up to a power of two. Start near the previous one. A factor
                # above 1 is not clipping, and a step file does not allow it.
                old = self._factor if self._factor != 1.0 else f
                return max(f * 2.0 ** min(0, round(np.log2(old / f))), f * 2.0 ** -125)
        return None

    @staticmethod
    def _undoes(x, factor):
        out = np.empty(x.size, np.uint16)
        return _L().mlr_unscale(x.ctypes.data, x.size, ctypes.c_float(factor), out.ctypes.data) == x.size

    def _move_factor(self, i):
        """Products below the normal range tell which power of two belongs to the factor."""
        g = self._values(i)
        x = g[(g != 0) & (g.abs() < 2.0 ** -118)][:65536].cpu().numpy()
        for k in range(64):
            for f in {self._factor * 0.5 ** k, self._factor * 2.0 ** k}:
                if 2.0 ** -126 <= f <= 1 and self._undoes(x, f):
                    return f
        return None

    def _reform(self, wrong):
        """Choose other forms after a scan found values that do not have the assumed one."""
        was = self._form.copy()
        fresh = [i for i in wrong if was[i] == BF16]
        if fresh:
            factor = self._search(fresh)
            self._form[fresh] = ANY if factor in (None, 1.0) else SCALED
            self._factor = factor or self._factor
        # A tensor that does not follow the factor either needs another power of two, seen in its smallest values, or it
        # was never bfloat16: summed rows of an embedding, the scales of a normalization.
        for i in sorted((i for i in wrong if was[i] == SCALED), key=lambda i: -self._n[i]):
            factor = self._move_factor(i)
            if factor is not None and factor != self._factor:
                self._factor = factor
                break
            self._form[i] = ANY

    def _search(self, tensors):
        """The first factor that one of the largest tensors shows, or None. A single one may be no product at all."""
        for i in sorted(tensors, key=lambda i: -self._n[i])[:8]:
            factor = self._find_factor(i)
            if factor is not None:
                return factor
        return None

    def _follow_clipping(self, active):
        """The factor of clipping is new in every step, and 1 when the norm is small."""
        seen = [i for i in active if self._clipped[i]]
        if not seen:
            return
        factor = self._search(seen)
        self._form[seen] = ANY if factor is None else BF16 if factor == 1.0 else SCALED
        self._factor = factor or self._factor

    # ---- common vectors of matrices

    def _plan(self, active):
        """Which matrices gain from common vectors, by the CPU encoder's own choice on a sample of rows."""
        for i in active:
            p = self._params[i]
            rows = len(p) if p.dim() > 1 else 0
            if self._planned and self._n[i] < 1 << 22:
                continue
            self._rank.pop(i, None)
            if not rows or min(rows, self._n[i] // rows) < 32 or self._n[i] < 1 << 14:
                continue
            x = np.ascontiguousarray(p.grad.reshape(rows, -1)[::max(1, rows // 8192)].cpu().numpy())
            if self._form[i] == ANY:
                words = x.reshape(-1).view(np.uint32)
            else:
                with np.errstate(all="ignore"):
                    words = _stream.bf16(x.reshape(-1) / np.float32(self._factor if self._form[i] == SCALED else 1))
            rank, V = _stream.choose(words, len(x))
            if rank:
                self._rank[i] = rank
                self._basis[i] = self._up(_stream.widen(V).reshape(rank, -1))
        self._planned = True

    def _vectors(self, active):
        """Refine the vectors of the preceding step for this gradient and fit every row. Returns {i: (U, V)}."""
        work = []
        for i in active:
            if i not in self._rank:
                continue
            a = self._values(i).reshape(len(self._params[i]), -1)
            x = torch.nan_to_num(a[::max(1, len(a) // 4096)], nan=0.0, posinf=0.0, neginf=0.0)
            size = torch.linalg.vector_norm(x, dim=1, keepdim=True)
            x = x * torch.where(size > 0, 1 / size, 0)
            b = torch.cat([self._basis[i].T, x[torch.linspace(0, len(x) - 1, 4, device=x.device).long()].T], 1)
            for _ in range(2):
                b = x.T @ (x @ b)
                b = b / torch.linalg.vector_norm(b, dim=0, keepdim=True).clamp_min(1e-30)
            y = x @ b
            work.append((i, a, b, torch.stack([b.T @ b, y.T @ y])))
        if not work:
            return {}
        grams = torch.cat([g.reshape(-1) for *_, g in work]).cpu().numpy().astype(np.float64)
        out, at = {}, 0
        for i, a, b, g in work:
            k = b.shape[1]
            G, H = grams[at:at + 2 * k * k].reshape(2, k, k)
            at += 2 * k * k
            if not (np.isfinite(G).all() and np.isfinite(H).all()):
                continue
            try:
                power, turn = np.linalg.eigh(G)      # an orthonormal basis of the span, then its strongest directions
                if not power[-1] > 0:
                    continue                         # a gradient of zeros has no directions
                half = turn / np.sqrt(np.maximum(power, 1e-6 * power[-1]))
                strong = np.linalg.eigh(half.T @ H @ half)[1][:, ::-1][:, :self._rank[i]]
            except np.linalg.LinAlgError:
                continue
            v = b @ self._up((half @ strong).astype(np.float32))
            V = v.T.contiguous().to(torch.bfloat16)
            wide = V.float()
            scale = 1 / self._factor if self._form[i] == SCALED else 1.0
            U = torch.nan_to_num((a @ wide.T) * scale, nan=0.0, posinf=0.0, neginf=0.0).to(torch.bfloat16)
            self._basis[i] = wide
            out[i] = U, V
        return out

    # ---- one step

    def _recipe(self, active):
        """Scalars of each group of equal hyperparameters and counters, and the group of each tensor."""
        rec, keys, group = self._run._rec, {}, np.zeros(len(self._names), np.uint32)
        i, active, found = 0, set(active), []
        for g in rec.opt.param_groups:
            hp = {k: float(g[k]) for k in ("lr", "eps", "weight_decay")}
            hp["betas"] = tuple(map(float, g["betas"]))
            for _ in g["params"]:
                if i in active:
                    key = (json.dumps(hp), self._counts[i] + 1)
                    if key not in keys:
                        keys[key] = len(keys)
                        found.append([float(x) for x in scalars(rec.kind, hp, self._counts[i] + 1)])
                    group[i] = keys[key]
                i += 1
        return np.array(found, np.float64).reshape(-1, 8), group

    def _scan(self, table, vectors, active, sc):
        """Launch the first kernel and fetch its results: sums [T][8], symbol counts [T][NSYM], ends, all words."""
        T = len(self._names)
        for i in range(T):
            t = table[i]
            t["form"], t["factor"], t["rank"], t["U"], t["V"] = self._form[i], self._factor, 0, 0, 0
            if i in vectors:
                U, V = vectors[i]
                t["rank"], t["U"], t["V"] = len(V), U.data_ptr(), V.data_ptr()
        self._found.zero_()
        ids = self._up(table.view(np.uint8))
        self._kernels("scan", self._chunks, ids, self._chunk_owner, sc, self._table, self._chunks,
                      KINDS.index(self._run._rec.kind), self._words, self._scales, self._found[T * 16:], self._found)
        ends = torch.cumsum(self._words, 0, dtype=torch.int64)
        got = torch.cat([ends[-1:].view(torch.int32), self._found]).cpu().numpy()       # the only regular wait
        sums = got[2:2 + 16 * T].copy().view(np.uint64).reshape(T, 8)
        hist = got[2 + 16 * T:].view(np.uint32).reshape(T, NSYM)
        return ids, sums, hist, ends, int(got[:2].copy().view(np.int64)[0])

    def _tables(self, hist):
        self._lens, table, _ = _stream.tables(hist, encoder=True)
        self._table = self._up(table.view(np.int32))

    def _point(self, table):
        _point(table, self._names, self._params, self._opt, self._idle)

    def _start(self):
        """The parameters with a gradient, and the table of all tensors."""
        if self._counts is None:
            self._idle = [_idle(self._opt, p) for p in self._params]
            self._counts = [int(x) for x in _counters(self._params, self._opt, self._idle).cpu()]
        active = [i for i, p in enumerate(self._params) if p.grad is not None and p.numel()]
        if not active:
            raise RuntimeError("record() needs gradients: call backward() first")
        if self._chain is None:
            with self._run._store.transaction() as db:
                self._chain = self._run._store.chain_bytes(db, self._run._cursor[1])
        table = np.zeros(len(self._names), TENSOR)
        self._point(table)
        table["n"], table["first"] = self._n, self._first[:-1]
        return active, table

    def _prepare_light(self, number, metrics):
        """A step without gradient has nothing to prepare: only the state after it is read."""
        active, table = self._start()
        job = SimpleNamespace(number=number, metrics=metrics, active=active, light=True, state=None, rescue=Future(),
                              table=self._up(table.view(np.uint8)), layout=table, base=self._run._checkpoint(number))
        self._run._cache = None
        self._chain = 0 if job.base else self._chain
        return job

    def _prepare(self, number, settings, metrics):
        """Everything that must happen before the update."""
        run, T = self._run, len(self._names)
        active, table = self._start()
        for i, p in enumerate(self._params):
            table[i]["cols"] = self._n[i]
            if p.dim() > 1 and p.numel():
                table[i]["cols"] = self._n[i] // len(p)
            table[i]["every"] = max(1, (self._first[i + 1] - self._first[i]) // 256)
        for i in active:
            table[i]["g"] = _flat(self._params[i].grad, self._params[i], self._names[i])
        numbers, table["group"] = self._recipe(active)
        sc = self._up(numbers)
        fresh = self._table is None
        if fresh:
            self._table = torch.zeros((T, NSYM), dtype=torch.int32, device=self._device)
        self._follow_clipping(active)
        vectors = self._vectors(active) if self._planned else {}
        for _ in range(16):
            forms = self._form.copy()
            ids, sums, hist, ends, total = self._scan(table, vectors, active, sc)
            wrong = [i for i in active if sums[i, 7]]
            if wrong:
                self._reform(wrong)
                fresh |= bool((forms != self._form).any())
                if self._planned:
                    vectors = self._vectors(active)
                continue
            if not self._planned:
                self._plan(active)
                vectors = self._vectors(active)
                fresh = True
                if vectors:
                    continue                         # count the symbols of the distances first
            if not fresh:
                break
            self._tables(hist)
            fresh = False
        else:
            raise RuntimeError("Replay could not settle on a form of these gradients")
        self._clipped |= self._form == SCALED        # only what the whole tensor confirmed
        now = digest_of(self._step, self._settings, self._list(sums[:, :3], self._counts))
        if now != self._digest:
            raise RuntimeError("unrecorded tensor changes: restore() before recording")
        job = SimpleNamespace(number=number, metrics=metrics, active=active, scalars=numbers, group=table["group"].copy(),
                              forms=self._form.copy(), factor=self._factor, lens=self._lens, total=total, hist=hist,
                              expected=sums[:, :3].copy(), check=sums[:, 6].copy(), vectors=vectors, payload=None,
                              kind=run._rec.kind, state=None, light=False, rescue=Future(), table=ids, layout=table)
        job.expected[active] = sums[active, 3:6]
        size = (4 * total + 2 * self._chunks + sum(600 + len(json.dumps(self._names[i])) for i in active)
                + sum(2 * (U.numel() + V.numel()) for U, V in vectors.values()))
        limit = run._store.max_chain_bytes
        job.base = run._checkpoint(number) or (limit is not None and self._chain + size > limit)
        self._chain = 0 if job.base else self._chain + size
        if not job.base:
            job.payload = torch.empty(max(1, total), dtype=torch.int32, device=self._device)
            job.words = self._words.clone()
            self._kernels("encode", self._chunks, ids, self._chunk_owner, self._table, self._chunks,
                          self._words, self._scales, ends, job.payload)
        return job

    def _update(self, job, settings, after_step):
        run, T = self._run, len(self._names)
        self._opt.step()
        if after_step is not None:
            after_step()
        with torch.no_grad(), torch.cuda.device(self._device):
            actual = torch.zeros(T * 3, dtype=torch.int64, device=self._device)
            # The optimizer or after_step may have put new tensors in place of the old ones.
            now = job.layout.copy()
            self._point(now)
            if (now != job.layout).any():
                job.table = self._up(now.view(np.uint8))
            self._kernels("sums", -(-self._chunks // SPAN), job.table, self._chunk_owner, self._chunks, actual)
            counters = _counters(self._params, self._opt, self._idle)
            job.actual = torch.empty(T * 3, dtype=torch.int64, pin_memory=True)
            job.counters = torch.empty(T, dtype=torch.float32, pin_memory=True)
            job.actual.copy_(actual, non_blocking=True)
            job.counters.copy_(counters.reshape(-1), non_blocking=True)
            job.done = torch.cuda.Event(blocking=True)
            job.done.record()
        for i in job.active:
            self._counts[i] += 1
        job.counts = list(self._counts)
        job.training = run._training.capture() if run._training is not None else None
        from .._history import _settings
        job.settings = _settings(run._rec)
        job.update_settings = settings if after_step is not None else None

        def exact():
            return (job.light or np.array_equal(job.actual.numpy().view(np.uint64).reshape(T, 3), job.expected)
                    and job.counters.tolist() == job.counts)
        job.exact = exact
        job.sums = lambda: self._list(job.actual.numpy().view(np.uint64).reshape(T, 3), [int(x) for x in job.counters.tolist()])
        job.digest = lambda: digest_of(job.number, job.settings, job.sums())
        if job.base:
            job.state = run._rec.state()
            if not job.light:
                with torch.no_grad(), torch.cuda.device(self._device):
                    self._plan(job.active)           # the ranks may drift; a checkpoint waits for the GPU anyway
        if job.light:
            return
        # The GPU is busy with this step's work, so the tables for the next one cost it no time.
        self._tables(job.hist)

    def _list(self, sums, counts):
        """The checksum list of a state, in the order of digest_of()."""
        return sums_list(self._names, self._n, sums, counts, self._idle)

    # -------------------------------------------------------------- the writing thread

    def _write(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._jobs or self._closing)
                if not self._jobs:
                    return
                job = self._jobs[0]
            try:
                node = self._store_job(job)
            except BaseException as exc:
                with self._condition:
                    self._failure = exc
                    self._jobs.clear()
                    self._condition.notify_all()
                return
            with self._condition:
                self._run._cursor, self._run._training_blob = (job.number, node), job.training
                self._committed = job.number
                self._jobs.popleft()
                self._condition.notify_all()

    def _store_job(self, job):
        run = self._run
        job.done.synchronize()
        state, payload, pin = job.state, None, None
        if state is None and not job.exact():
            job.payload = job.words = None
            state = job.rescue.result()              # the training thread hands over the state before it changes
        if state is None:
            payload, pin = (light_step(job.sums()), None) if job.light else self._payload(job)
        try:
            with run._store.transaction(write=True) as db:
                parent = run._parent(db)
                node = run._store.insert(db, run.name, job.number, run._cursor[1],
                                         parent["base"] if state is None else job.number, job.digest(), job.settings,
                                         state, payload, raw=sum((4 if off else 12) * n + 4 for n, off in zip(self._n, self._idle)))
                save_annotation(db, node, job.metrics, job.training, job.update_settings)
        finally:
            if pin is not None:
                self._pins.append(pin)
        job.state = None
        return node

    def _payload(self, job):
        """Copy the coded gradient to the host and return the parts of an ordinary step file."""
        extra = {i: (U.view(torch.int16).reshape(-1), V.view(torch.int16).reshape(-1)) for i, (U, V) in job.vectors.items()}
        need = job.total + self._chunks
        pin = self._pins.pop() if self._pins else None
        if pin is None or len(pin) < need:
            pin = torch.empty(need + need // 8, dtype=torch.int32, pin_memory=True)
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            pin[:self._chunks].copy_(job.words, non_blocking=True)
            pin[self._chunks:need].copy_(job.payload[:job.total], non_blocking=True)
            done = torch.cuda.Event(blocking=True)
            done.record()
            extra = {i: (U.cpu().numpy().view(np.uint16), V.cpu().numpy().view(np.uint16)) for i, (U, V) in extra.items()}
            done.synchronize()
        job.payload = job.words = job.vectors = job.table = None
        a = pin.numpy()
        sizes, data = a[:self._chunks].astype(np.uint16), memoryview(a[self._chunks:need]).cast("B")
        ends = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])
        header = {"format": 2, "kind": job.kind, "tensors": [],
                  "groups": [{"scalars": [x.hex() for x in s]} for s in job.scalars.tolist()]}
        parts, off = [], 0

        def add(blobs):
            nonlocal off
            size = sum(len(b) for b in blobs)
            parts.extend(blobs)
            off += size
            return [off - size, size]
        for i in job.active:
            c0, c1, U, V, rank, p = self._first[i], self._first[i + 1], None, None, 0, self._params[i]
            if i in extra:
                rows = len(p)
                rank = extra[i][0].size // rows
                U, V = extra[i][0].reshape(rows, rank), extra[i][1].reshape(rank, -1)
            entry = {"name": self._names[i], "group": int(job.group[i]), "shape": [self._n[i]], "n": self._n[i],
                     "parts": {}, "grad_dtype": DTYPE[int(job.forms[i])], "codecs": dict.fromkeys(KEYS, "replayed")}
            if job.forms[i] == SCALED:
                entry["grad_scale"] = float(np.float32(job.factor)).hex()
            if p.dim() > 1:
                entry["rows"] = len(p)
            entry["codecs"]["g"] = "stream"
            entry["parts"]["g"] = add(_stream.parts(rank, int(job.check[i]), job.lens[i:i + 1], U, V, sizes[c0:c1],
                                                    [data[4 * ends[c0]:4 * ends[c1]]], 1))
            for k, x in zip(KEYS, job.expected[i]):
                entry["parts"][k] = add([int(x).to_bytes(8, "little")])
            header["tensors"].append(entry)
        return [_prefix(header), *parts], pin

    def _close(self):
        try:
            if not self._broken:
                self._confirm()
        finally:
            with self._condition:
                self._closing = True
                self._condition.notify_all()
            self._thread.join()
            failure, self._failure = self._failure, None
            run, self._run = self._run, None
            self._pins.clear()
        if failure is not None:
            self._run, self._failure = run, failure
            try:
                self._recover()
            finally:
                self._run = None
