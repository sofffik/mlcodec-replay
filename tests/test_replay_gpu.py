"""Recording from a CUDA device. Every step must be restored exactly by the CPU reader."""
import contextlib
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

import mlcodec_replay as R
from mlcodec_replay import _gpu


class Net(torch.nn.Module):
    def __init__(self, vocab=3000, width=96):
        super().__init__()
        self.table = torch.nn.Embedding(vocab, width)
        self.a, self.b = torch.nn.Linear(width, 4 * width), torch.nn.Linear(4 * width, width)
        self.norm = torch.nn.LayerNorm(width)
        self.out = torch.nn.Linear(width, vocab, bias=False)
        self.idle = torch.nn.Linear(5, 7)              # never gets a gradient

    def forward(self, x):
        h = self.table(x)
        return self.out(self.norm(h + self.b(torch.nn.functional.gelu(self.a(h)))))


def setup(tmp_path, **options):
    torch.manual_seed(0)
    model = Net().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    # A parameter that never gets a gradient has no moments, so give it some once.
    for p in model.idle.parameters():
        opt.state[p] = dict(step=torch.zeros((), device="cuda"), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    run = R.Replay.create(tmp_path / "run", opt, model.named_parameters(), level="adaptive", **options)
    return model, opt, run


def backward(model, opt, seed, mode="bf16"):
    opt.zero_grad(set_to_none=True)
    gen = torch.Generator().manual_seed(seed)
    parts = 4 if mode == "accum" else 1
    for _ in range(parts):
        x = torch.randint(0, 200, (4, 65), generator=gen).cuda()
        cast = contextlib.nullcontext() if mode == "fp32" else torch.autocast("cuda", torch.bfloat16)
        with cast:
            y = model(x[:, :-1])
            loss = torch.nn.functional.cross_entropy(y.flatten(0, 1).float(), x[:, 1:].flatten())
        (loss / parts).backward()
    if mode == "clip":
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05)


def bits(model, opt):
    out = {}
    for name, p in model.named_parameters():
        s = opt.state[p]
        out[name] = [t.detach().cpu().numpy().tobytes() for t in (p, s["exp_avg"], s["exp_avg_sq"], s["step"])]
    return out


def same(state, want):
    return all([state[n][k].tobytes() for k in ("w", "m", "v", "step")] == x for n, x in want.items())


def check(tmp_path, want):
    reader = R.Replay.open(tmp_path / "run")
    assert reader.head == max(want)
    for step, state in want.items():
        assert same(reader.restore(step), state), step
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert same(reader.restore(step, device="cuda"), state), step
    report = reader.verify()
    assert all(x["valid"] for x in report)
    from mlcodec_replay._recovery import _healthy
    reader._store.device = torch.device("cuda")
    with reader._store.transaction() as db:
        assert _healthy(reader, db, "main") == [x["step"] for x in report]
    reader._store.device = None
    return reader


@pytest.mark.parametrize("mode", ["bf16", "clip", "accum", "fp32"])
def test_steps_are_exact_and_coded_on_the_gpu(tmp_path, mode):
    model, opt, run = setup(tmp_path, checkpoint_interval=5)
    want = {}
    with run.gpu_writer() as writer:
        for i in range(8):
            backward(model, opt, i, mode)
            if i == 6:                                 # settled: one pass over the state is enough
                launch, seen = writer._kernels, []
                writer._kernels = lambda name, *a, **k: (seen.append(name), launch(name, *a, **k))
            assert writer.record(metrics={"i": i}) == i + 1
            want[i + 1] = bits(model, opt)
        assert writer.fast and writer._misses == 0
        assert seen == ["scan", "encode", "sums"] * 2
    reader = check(tmp_path, want)
    assert reader.metrics(3) == {"i": 2}
    files = [f for f in sorted(reader._store.objects.glob("*.mlrs"))]
    assert len(files) == 7
    info = R.step_info(files[-1])
    assert all(t["codecs"] == dict(g="stream", w="replayed", m="replayed", v="replayed") for t in info["tensors"])
    kinds = {t["grad_dtype"] for t in info["tensors"]}
    assert ("scaled-bfloat16" in kinds) == (mode == "clip") and ("bfloat16" in kinds) == (mode == "bf16")
    # The GPU writes about as compactly as the CPU encoder.
    state = reader.restore(6)
    backward(model, opt, 7, mode)
    run.restore(8)
    backward(model, opt, 8, mode)
    run.record()
    cpu = sorted(reader._store.objects.glob("*.mlrs"))[-1].stat().st_size
    assert files[-1].stat().st_size < 1.1 * cpu


def test_gradients_that_are_views_into_one_buffer(tmp_path):
    """As with gradient_as_bucket_view of DDP: they start at any multiple of four bytes. Tensors may also be replaced."""
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    ps, want = [p for n, p in model.named_parameters() if "idle" not in n], {}

    def halve():
        model.b.weight.data = model.b.weight.data * 0.5
    with run.gpu_writer() as writer:
        for i in range(5):
            backward(model, opt, i)
            flat, at = torch.empty(sum(p.numel() + 1 for p in ps) + 1, device="cuda"), 1
            for p in ps:
                part = flat[at:at + p.numel()].view(p.shape)
                part.copy_(p.grad)
                p.grad = part
                at += p.numel() + 1
            assert {p.grad.data_ptr() % 16 for p in ps} > {4}
            writer.record(after_step=halve if i > 2 else None)
            want[i + 1] = bits(model, opt)
        writer.flush()
        assert writer._misses == 2                     # halve() is not part of the recipe
    check(tmp_path, want)


def test_clipping_that_comes_and_goes(tmp_path):
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    want = {}
    with run.gpu_writer() as writer:
        for i in range(8):
            backward(model, opt, i, "clip" if i % 3 else "bf16")
            writer.record()
            want[i + 1] = bits(model, opt)
    check(tmp_path, want)


def test_reopen_schedule_and_missing_gradients(tmp_path):
    model, opt, run = setup(tmp_path, checkpoint_interval=0, max_chain_bytes=3_000_000)
    want = {}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 / (1 + i))
    for part in range(2):
        with run.gpu_writer(max_pending=1) as writer:
            for i in range(4):
                backward(model, opt, i)
                if i == 2:
                    model.a.weight.grad = None
                writer.record(after_step=sched.step)
                want[writer.step] = bits(model, opt)
            assert writer.flush() == writer.step == 4 * part + 4
        run = R.Replay.resume(tmp_path / "run", opt, model.named_parameters())
        assert bits(model, opt) == want[run.step]
    check(tmp_path, want)


def test_another_recipe_is_still_exact(tmp_path):
    """A PyTorch version with other rounding: corrections or full states keep the history exact."""
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    want, step = {}, opt.step

    def other():
        step()
        if other.on:
            with torch.no_grad():
                p = model.a.weight
                p.copy_(torch.nextafter(p, torch.ones_like(p)))
    other.on = False
    opt.step = other
    with warnings.catch_warnings(record=True) as seen, run.gpu_writer() as writer:
        warnings.simplefilter("always")
        for i in range(7):
            other.on = i >= 2
            backward(model, opt, i)
            writer.record()
            want[i + 1] = bits(model, opt)
        assert not writer.fast
    assert any("slower CPU path" in str(w.message) for w in seen)
    check(tmp_path, want)


def test_unrecorded_changes_and_failures(tmp_path):
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    with run.gpu_writer() as writer:
        for i in range(3):
            backward(model, opt, i)
            writer.record()
        writer.flush()
        with torch.no_grad():
            model.a.weight[0, 0] += 1
        backward(model, opt, 3)
        with pytest.raises(RuntimeError, match="unrecorded"):
            writer.record()
        with torch.no_grad():
            model.a.weight[0, 0] -= 1
    run.restore()
    good = bits(model, opt)
    step = opt.step
    with pytest.raises(OSError, match="broken"):
        with run.gpu_writer() as writer:
            backward(model, opt, 4)

            def fail():
                step()
                raise OSError("broken")
            opt.step = fail
            writer.record()
    opt.step = step
    assert bits(model, opt) == good and run.step == 3
    with pytest.raises(OSError, match="disk"):
        with run.gpu_writer() as writer:
            def full(*a, **k):
                raise OSError("disk")
            run._store.insert, keep = full, run._store.insert
            for i in range(4):
                backward(model, opt, i)
                writer.record()
    run._store.insert = keep
    assert bits(model, opt) == good and run.step == 3
    with run.gpu_writer() as writer:
        backward(model, opt, 5)
        assert writer.record() == 4
    check(tmp_path, {3: good, 4: bits(model, opt)})


def test_refuses_what_it_cannot_record(tmp_path):
    model, opt, _ = setup(tmp_path)
    run = R.Replay.create(tmp_path / "old", opt, model.named_parameters(), level="balanced")
    with pytest.raises(ValueError, match="adaptive"):
        with run.gpu_writer():
            pass
    opt = torch.optim.AdamW(model.parameters(), foreach=True)
    run = R.Replay.create(tmp_path / "foreach", opt, level="adaptive")
    with pytest.raises(ValueError, match="fused"):
        with run.gpu_writer():
            pass
    assert np.dtype(_gpu.TENSOR).itemsize == 96


def test_damage_is_left_to_the_cpu(tmp_path):
    """The GPU only confirms. The CPU names the reason, and the live tensors stay as they were."""
    from mlcodec_replay._recovery import _healthy
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    want = {}
    with run.gpu_writer() as writer:
        for step in range(1, 7):
            backward(model, opt, step)
            writer.record()
            want[step] = bits(model, opt)
    files = sorted(run._store.objects.glob("*.mlrs"))
    good = files[4].read_bytes()                     # step 5
    for at in (len(good) // 2, len(good) - 9, len(good) // 3):
        bad = bytearray(good)
        bad[at] ^= 4
        files[4].write_bytes(bad)
        with pytest.raises(R.DecodeError), pytest.warns(RuntimeWarning, match="CPU"):
            run.restore(6)
        assert bits(model, opt) == want[6]
        with run._store.transaction() as db:
            assert _healthy(run, db, "main") is None
        assert [x["step"] for x in run.verify() if x["valid"]] == [0, 1, 2, 3, 4]
    files[4].write_bytes(good)
    reopened = R.Replay.resume(tmp_path / "run", opt, model.named_parameters())
    assert reopened.step == 6 and reopened.recovery.reason is None and bits(model, opt) == want[6]
