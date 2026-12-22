"""The floating-point mode of the calling thread must not change what a replay computes."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mlcodec_replay as R
from mlcodec_replay import _stream
from mlcodec_replay._native import replay, scalars


@pytest.fixture
def flush():
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU has no flush-to-zero mode")
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


def run(path, level, steps=4):
    torch.manual_seed(0)
    p, q = torch.nn.Parameter(torch.randn(200, 100) * 1e-3), torch.nn.Parameter(torch.randn(50))
    opt = torch.optim.AdamW([p, q], lr=1e-3)
    history, want = R.Replay.create(path, opt, level=level, checkpoint_interval=0, threads=1), {}
    for i in range(steps):
        r = torch.Generator().manual_seed(i)
        p.grad, q.grad = torch.randn(200, 100, generator=r) * 1e-20, torch.randn(50, generator=r) * 1e-3
        history.record()
        want[i + 1] = p.detach().numpy().tobytes(), opt.state[p]["exp_avg_sq"].numpy().tobytes()
    return want


def check(path, want):
    reader = R.Replay.open(path, threads=1)
    assert all(x["valid"] for x in reader.verify())
    for step, (w, v) in want.items():
        got = reader.restore(step)["p0.0"]
        assert (got["w"].tobytes(), got["v"].tobytes()) == (w, v)


@pytest.mark.parametrize("level", ["adaptive", "balanced"])
def test_written_with_flush_to_zero(tmp_path, flush, level):
    want = run(tmp_path / "h", level)
    torch.set_flush_denormal(False)
    check(tmp_path / "h", want)


@pytest.mark.parametrize("level", ["adaptive", "balanced"])
def test_read_with_flush_to_zero(tmp_path, level):
    want = run(tmp_path / "h", level)
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU has no flush-to-zero mode")
    try:
        check(tmp_path / "h", want)
        assert float(torch.tensor([1e-40]) * 1) == 0       # the caller's mode is left as it was
    finally:
        torch.set_flush_denormal(False)


def test_kernels_agree(flush):
    r = np.random.default_rng(0)
    g = _stream.widen(_stream.bf16(r.normal(size=5000).astype(np.float32)))
    state = {"w": g * np.float32(2.0 ** -120), "m": g * np.float32(2.0 ** -125), "v": abs(g), "step": 1}
    sc = scalars("adamw_fused", {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}, 2)
    here = replay("adamw_fused", sc, state, g)
    torch.set_flush_denormal(False)
    there = replay("adamw_fused", sc, state, g)
    assert all(here[k].tobytes() == there[k].tobytes() for k in "wmv")
