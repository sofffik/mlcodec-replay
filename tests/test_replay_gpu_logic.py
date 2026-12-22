"""The Python side of the GPU writer without a GPU: the kernels are replaced by the C library on the CPU.

This checks the decisions of the writer (forms, factors, vectors, failures), not the CUDA code. test_replay_gpu.py does that.
"""
import contextlib
import ctypes as C
import threading
import types
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mlcodec_replay as R
from mlcodec_replay import _gpu, _stream
from mlcodec_replay._native import _L, replay, scalars

NSYM = _stream.NSYM


def view(pointer, n, dtype):
    if not n:
        return np.empty(0, dtype)
    return np.frombuffer((C.c_char * (int(n) * np.dtype(dtype).itemsize)).from_address(int(pointer)), dtype)


def words_of(t):
    """The coded words of a gradient and whether it lacks the assumed form."""
    g = view(t["g"], t["n"], np.uint32)
    if t["form"] == _gpu.ANY:
        return g, False
    if t["form"] == _gpu.BF16:
        return (g >> 16).astype(np.uint16), bool((g & 0xFFFF).any())
    out = np.empty(g.size, np.uint16)
    return out, _L().mlr_unscale(g.ctypes.data, g.size, C.c_float(float(t["factor"])), out.ctypes.data) != g.size


def shape_of(t, y):
    k, cols = int(t["rank"]), int(t["cols"])
    U, V = (t["U"], t["V"]) if k else (None, None)
    return y.ctypes.data, y.size, cols, y.itemsize, k, U and int(U), V and int(V)


def coded(t, y, table):
    chunks = -(-y.size // _stream.CHUNK)
    sizes, out = np.empty(chunks, np.uint16), np.empty(chunks * _stream.WORST, np.uint32)
    table = np.ascontiguousarray(table)
    used = _L().mls_encode(*shape_of(t, y), 0, chunks, table.ctypes.data, sizes.ctypes.data, out.ctypes.data)
    return sizes, out[:used]


def emulate(name, blocks, *a, block=256):
    tensors = a[0].numpy().view(_gpu.TENSOR)
    if name == "sums":
        out = a[3].numpy().view(np.uint64).reshape(-1, 3)
        for t, o in zip(tensors, out):
            o[:] = [_stream.checksum(view(t[k], t["n"], np.uint32), 1) for k in "wmv"]
        return
    if name == "encode":
        table, out, at = a[2].numpy().view(np.uint32), a[7].numpy().view(np.uint32), 0
        for i, t in enumerate(tensors):
            if t["g"] and t["n"]:
                data = coded(t, words_of(t)[0], table[i])[1]
                out[at:at + data.size] = data
                at += data.size
        return
    _, _, sc, table, _, kind, words, _, hist, out = a
    sc, table, words = sc.numpy(), table.numpy().view(np.uint32), words.numpy()
    hist = hist.numpy().view(np.uint32).reshape(-1, NSYM)
    out = out.numpy()[:16 * len(tensors)].view(np.uint64).reshape(-1, 8)
    for i, t in enumerate(tensors):
        n, first = int(t["n"]), int(t["first"])
        chunks = -(-n // _stream.CHUNK)
        state = [view(t[k], n, np.float32) for k in "wmv"]
        out[i, :3] = [_stream.checksum(x.view(np.uint32), 1) for x in state]
        words[first:first + chunks] = 0
        if not n or not t["g"]:
            continue
        new = replay(_gpu.KINDS[kind], sc[t["group"]], dict(zip("wmv", state), step=1), view(t["g"], n, np.float32))
        out[i, 3:6] = [_stream.checksum(new[k].view(np.uint32), 1) for k in "wmv"]
        y, out[i, 7] = words_of(t)
        if out[i, 7]:
            continue
        out[i, 6] = _stream.checksum(y, 1)
        words[first:first + chunks] = coded(t, y, table[i])[0]
        _L().mls_count(*shape_of(t, y), 0, chunks, int(t["every"]), hist[i].ctypes.data)


class Event:
    def __init__(self, **options):
        pass

    def record(self):
        pass

    synchronize = record


class Torch:
    """torch, with a CUDA device that does everything at once in host memory."""
    cuda = types.SimpleNamespace(device=lambda d: contextlib.nullcontext(), stream=lambda s: contextlib.nullcontext(),
                                 Stream=lambda d: None, Event=Event)

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *a, pin_memory=False, **k):
        return torch.empty(*a, **k)

    def autocast(self, *a, **k):
        return contextlib.nullcontext()


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(_gpu, "torch", Torch())
    monkeypatch.setattr(_gpu, "kernels", lambda device, names: emulate)
    monkeypatch.setattr(_gpu, "supported", lambda run: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)


class Job:
    """Parameters with random gradients and an optimizer that follows a known recipe, except in the steps `other`."""

    def __init__(self, path, shapes=((64, 96), (300, 50), (5000,)), names=None, **options):
        torch.manual_seed(0)
        self.path, self.count, self.other, self.want = path, 0, (), {}
        self.p = [torch.nn.Parameter(torch.randn(*s) * 0.1) for s in shapes]
        self.opt = torch.optim.AdamW(self.p, lr=1e-3)
        self.names = names or ["t%d" % i for i in range(len(shapes))]
        self.run = R.Replay.create(path, self.opt, list(zip(self.names, self.p)), level="adaptive", **options)
        self.run._rec.candidates, self.run._rec.kind = list(_gpu.KINDS), _gpu.KINDS[0]
        self.opt.step = self.step

    def step(self):
        self.count += 1
        group = self.opt.param_groups[0]
        hp = {k: float(group[k]) for k in ("lr", "eps", "weight_decay")}
        hp["betas"] = group["betas"]
        with torch.no_grad():
            for p in self.p:
                if p.grad is None:
                    continue
                s = self.opt.state[p]
                if not s:
                    s.update(step=torch.zeros(()), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                old = {"w": p.detach().numpy(), "m": s["exp_avg"].numpy(), "v": s["exp_avg_sq"].numpy(), "step": 1}
                new = replay(_gpu.KINDS[0], scalars(_gpu.KINDS[0], hp, int(s["step"]) + 1), old, p.grad.numpy())
                for t, k in ((p, "w"), (s["exp_avg"], "m"), (s["exp_avg_sq"], "v")):
                    t.copy_(torch.from_numpy(new[k]).reshape(p.shape))
                s["step"] += 1
            if self.count in self.other:
                self.p[0].copy_(torch.nextafter(self.p[0], torch.ones_like(self.p[0])))

    def backward(self, seed, factor=None, low_rank=False):
        r = np.random.default_rng(seed)
        for p in self.p:
            x = r.normal(size=tuple(p.shape))
            if low_rank and p.dim() == 2:
                x = r.normal(size=(len(p), 1)) @ r.normal(size=(1, p.shape[1]))
            x = _stream.widen(_stream.bf16((x * 1e-3).astype(np.float32)))
            p.grad = torch.from_numpy(np.array(x * np.float32(factor or 1), np.float32).reshape(tuple(p.shape)))

    def record(self, writer, **k):
        writer.record(**k)
        self.want[writer.step] = self.bits()

    def bits(self):
        s = self.opt.state
        return {n: [x.detach().numpy().tobytes() for x in (p, s[p]["exp_avg"], s[p]["exp_avg_sq"])] for n, p in zip(self.names, self.p)}

    def check(self, last=None):
        reader = R.Replay.open(self.path)
        assert reader.head == (max(self.want) if last is None else last)
        for step, want in self.want.items():
            if step <= reader.head:
                got = reader.restore(step)
                assert all([got[n][k].tobytes() for k in "wmv"] == x for n, x in want.items()), step
        return reader


@pytest.mark.parametrize("factors", [(0.9, 0.9, 0.51, 0.51, 0.9), (None, 0.8, 0.26, 0.5), (0.02, 0.9, 1e-4, None, 0.3), None])
def test_any_sequence_of_clipping_factors(tmp_path, factors):
    job = Job(tmp_path / "run", checkpoint_interval=0)
    with job.run.gpu_writer() as writer:
        for i, factor in enumerate(factors or np.random.default_rng(1).uniform(0.05, 1, 12)):
            job.backward(i, factor)
            job.record(writer)
        assert writer.fast and writer._misses == 0
    job.check()


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf"), 1e-30, 1e-42])
def test_a_matrix_with_common_vectors_gets_a_strange_gradient(tmp_path, value):
    job = Job(tmp_path / "run", ((256, 128), (3000,)), checkpoint_interval=0)
    with job.run.gpu_writer() as writer:
        for i in range(6):
            job.backward(i, low_rank=True)
            if i == 3:
                job.p[0].grad.fill_(value)
            job.record(writer)
        assert writer._rank
    job.check()


def test_a_change_after_an_unknown_update_is_reported(tmp_path):
    job = Job(tmp_path / "run", checkpoint_interval=0)
    job.other = (4,)
    with pytest.raises(RuntimeError, match="after_step"):
        with job.run.gpu_writer() as writer:
            for i in range(6):
                job.backward(i)
                job.record(writer)
                if i == 3:
                    with torch.no_grad():
                        job.p[1].clamp_(-0.05, 0.05)
    job.check(last=3)
    assert job.run.step == 3 and job.bits() == job.want[3]


def test_a_failed_copy_of_the_state_does_not_hang(tmp_path):
    job, seen = Job(tmp_path / "run", checkpoint_interval=0), []
    job.other = (4,)

    def body():
        keep = job.run._rec.state

        def full():
            raise MemoryError("no host memory")
        try:
            with job.run.gpu_writer() as writer:
                for i in range(6):
                    job.backward(i)
                    if i == 4:
                        job.run._rec.state = full
                    job.record(writer)
        except MemoryError as e:
            seen.append(str(e))
        job.run._rec.state = keep
    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(60)
    assert not thread.is_alive() and seen == ["no host memory"]
    job.check(last=3)


def test_after_step_may_replace_a_tensor(tmp_path):
    job = Job(tmp_path / "run", checkpoint_interval=0)

    def halve():
        job.p[1].data = job.p[1].data * 0.5
    with warnings.catch_warnings(), job.run.gpu_writer() as writer:
        warnings.simplefilter("ignore")
        for i in range(5):
            job.backward(i)
            job.record(writer, after_step=halve if i in (2, 4) else None)
    job.check()


def test_the_byte_limit_holds_with_long_names(tmp_path):
    job = Job(tmp_path / "run", [(8,)] * 40, ["block.%d.\u00e9" % i + "n" * 300 for i in range(40)], checkpoint_interval=0,
              max_chain_bytes=100_000)
    with job.run.gpu_writer() as writer:
        for i in range(8):
            job.backward(i)
            job.record(writer)
    reader = job.check()
    with reader._store.transaction() as db:
        assert max(x for x, in db.execute("SELECT chain_bytes FROM replay_sizes")) <= 100_000


def test_random_runs(tmp_path):
    special = np.array([0x80000000, 1, 0x7F800000, 0x7FC00000, 0x7FFFFFFF, 0x00010000, 0x007F0000, 0x7F7F0000, 3], np.uint32)
    for seed in range(12):
        r = np.random.default_rng(seed)
        shapes = [tuple(r.integers(32, 200, 2)), (r.integers(1, 4000),), (r.integers(1, 9), r.integers(1, 2000)), (1,), (40, 17, 3)]
        job = Job(tmp_path / str(seed), [tuple(map(int, s)) for s in shapes], checkpoint_interval=int(r.choice([0, 0, 3])),
                  max_chain_bytes=None if r.random() < 0.6 else 60_000)
        job.other = tuple(int(i) for i in range(1, 9) if r.random() < 0.08)
        with warnings.catch_warnings(), job.run.gpu_writer(max_pending=int(r.integers(1, 4))) as writer:
            warnings.simplefilter("ignore")
            for i in range(6):
                factor = None if r.random() < 0.4 else r.uniform(0.05, 1)
                scale = 2.0 ** r.choice([0, 0, -100, -115])
                job.backward(100 * seed + i, factor, r.random() < 0.6)
                for j, p in enumerate(job.p):
                    p.grad *= scale
                    flat = p.grad.numpy().reshape(-1)
                    if r.random() < 0.15:
                        flat.view(np.uint32)[r.integers(0, flat.size, 3)] = r.choice(special, 3)
                    if r.random() < 0.1:
                        flat[:] = 0
                    if i and j and r.random() < 0.15:
                        p.grad = None
                job.record(writer)
        job.check()
