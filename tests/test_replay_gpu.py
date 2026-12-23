"""Recording from a CUDA device. Every step must be restored exactly by the CPU reader."""
import contextlib
import hashlib
import json
from pathlib import Path
import re
import struct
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
        s = opt.state.get(p) or {"step": torch.zeros(1)}          # a parameter without updates has no moments
        out[name] = {k: t.detach().cpu().numpy().tobytes() for k, t in
                     (("w", p), ("m", s.get("exp_avg")), ("v", s.get("exp_avg_sq")), ("step", s["step"])) if t is not None}
    return out


def same(state, want):
    return {n: {k: a.tobytes() for k, a in parts.items()} for n, parts in state.items()} == want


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
    reader._store.device = torch.device("cuda")
    assert reader.verify() == report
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
    reader.restore(6)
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


def recorded(tmp_path, steps, **options):
    model, opt, run = setup(tmp_path, **options)
    want = {}
    with run.gpu_writer() as writer:
        for step in range(1, steps + 1):
            backward(model, opt, step)
            writer.record()
            want[step] = bits(model, opt)
    return model, opt, run, want


def test_the_gpu_finds_damage_like_the_cpu(tmp_path, monkeypatch):
    """The GPU finds the damaged step, one step on the CPU names the reason. The live tensors stay as they were."""
    from mlcodec_replay import _store
    model, opt, run, want = recorded(tmp_path, 10, checkpoint_interval=7)
    files = sorted(run._store.objects.glob("*.mlrs"))
    good, cuda = files[4].read_bytes(), run._store.device        # step 5; step 7 is a full state
    real, count = _store.load_step, [0]

    def counted(*args, **options):
        count[0] += 1
        return real(*args, **options)
    monkeypatch.setattr(_store, "load_step", counted)
    places = [len(good) // 2, len(good) - 9, len(good) // 3, 30, None]    # payload, a checksum of the state, a header, no file
    for at in places:
        if at is None:
            files[4].unlink()
        else:
            files[4].write_bytes(good[:at] + bytes([good[at] ^ 4]) + good[at + 1:])
        errors, reports = [], []
        for device in ("cpu", cuda):
            run._store.device = None if device == "cpu" else device
            count[0] = 0
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(R.DecodeError) as error:
                    run.restore(6)
                errors.append(str(error.value))
                assert count[0] == (5 if device == "cpu" else 1)
                reports.append(run.verify())
        assert errors[0] == errors[1] and "step 5" in errors[0]
        assert reports[0] == reports[1]
        assert [x["step"] for x in reports[0] if not x["valid"]] == [5, 6]
        assert bits(model, opt) == want[10]
    resumed = R.Replay.resume(tmp_path / "run", opt, model.named_parameters())
    assert resumed.step == 10 and resumed.recovery.reason is None and bits(model, opt) == want[10]
    files[-1].unlink()                               # now the tip is lost as well
    resumed = R.Replay.resume(tmp_path / "run", opt, model.named_parameters())
    assert resumed.step == 9 and "step 10" in resumed.recovery.reason and bits(model, opt) == want[9]


@pytest.mark.parametrize("gpu", [True, False])
def test_damage_behind_a_valid_header_has_the_same_words(tmp_path, gpu):
    """A changed constant or stream head. In steps that the CPU wrote only the digest of the state shows a changed constant."""
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    with run.gpu_writer() if gpu else contextlib.nullcontext(run) as writer:
        for step in range(1, 7):
            backward(model, opt, step)
            writer.record()
    cuda, path = run._store.device, sorted(run._store.objects.glob("*.mlrs"))[2]
    good = path.read_bytes()
    size = struct.unpack_from("<I", good, 8)[0]
    header, body = json.loads(good[12:12 + size]), good[20 + size:]
    place = next(t["parts"]["g"][0] for t in header["tensors"] if t["codecs"]["g"] == "stream" and t.get("rows"))
    changed = json.loads(good[12:12 + size])
    changed["groups"][0]["scalars"][2] = "0x1p-3"
    cases = [(changed, body)]
    for at in (0, 1, 8, 16, 24, 32):                 # every field of the stream head
        cases.append((header, body[:place + at] + bytes([body[place + at] ^ 2]) + body[place + at + 1:]))
    for head, data in cases:
        text = json.dumps(head, separators=(",", ":")).encode()
        path.write_bytes(good[:8] + struct.pack("<I", len(text)) + text + hashlib.blake2b(text, digest_size=8).digest() + data)
        errors, reports = [], []
        for device in (None, cuda):
            run._store.device = device
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(R.DecodeError) as error:
                    run.restore(6)
                errors.append(str(error.value))
                reports.append(run.verify())
        assert errors[0] == errors[1] and "step 3" in errors[0]
        assert reports[0] == reports[1] and [x["step"] for x in reports[0] if not x["valid"]] == [3, 4, 5, 6]


def test_the_gpu_finds_values_that_are_not_finite(tmp_path):
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    with run.gpu_writer() as writer:
        for step in range(1, 7):
            backward(model, opt, step)
            if step == 5:
                model.a.weight.grad[3, 4] = float("inf")
            writer.record()
    reports = [run.verify()]
    run._store.device = None
    reports.append(run.verify())
    assert reports[0] == reports[1] and [x["step"] for x in reports[0] if not x["valid"]] == [5, 6]
    assert "non-finite a.weight/" in reports[0][5]["reason"]


def test_the_first_value_that_is_not_finite_has_the_same_name(tmp_path):
    """The moments of the first tensor appear in the same step as an infinite weight of the second one."""
    a, b = (torch.nn.Parameter(torch.full((50,), x, device="cuda")) for x in (1., -3e38))
    opt = torch.optim.AdamW([dict(params=[a]), dict(params=[b], lr=1e38)], lr=1e-3, weight_decay=0., fused=True)
    run = R.Replay.create(tmp_path / "run", opt, level="adaptive", checkpoint_interval=0)
    for i in range(4):
        a.grad, b.grad = torch.full((50,), 1. if i else 1e25, device="cuda"), torch.ones(50, device="cuda")
        run.record()
    reports = [run.verify()]
    run._store.device = None
    assert reports[0] == run.verify() and "non-finite" in reports[0][1]["reason"]


@pytest.mark.parametrize("light", [False, True])
def test_frozen_parameters_stay_on_the_fast_path(tmp_path, light):
    """A frozen layer inside the optimizer, thawed in step 6: only the first steps of a parameter take the CPU path."""
    torch.manual_seed(0)
    model = Net().cuda()
    model.a.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    run = R.Replay.create(tmp_path / "run", opt, model.named_parameters(), level="adaptive", checkpoint_interval=0)
    want, slow = {}, []

    def train(number):
        model.a.requires_grad_(number >= 6)
        backward(model, opt, number)
    with run.gpu_writer(gradient=not light) as writer:
        real = writer._record_on_cpu
        writer._record_on_cpu = lambda *a: slow.append(writer.step + 1) or real(*a)
        for number in range(1, 11):
            train(number)
            assert writer.record() == number
            want[number] = bits(model, opt)
    assert slow == [1, 6]
    assert not opt.state.get(model.idle.weight)                  # looking at the state must not create one
    for number in (3, 5, 8, 10):
        if light:
            run.recompute(number, train_step=train)
        else:
            run.restore(number, device="cuda" if number % 2 else "cpu")
        assert bits(model, opt) == want[number]
    if not light:
        reports = [run.verify()]
        run._store.device = None
        assert reports[0] == run.verify() and all(x["valid"] for x in reports[0])


def test_a_writer_that_stays_slow_says_why(tmp_path):
    model, opt, run = setup(tmp_path)
    with run.gpu_writer() as writer:
        writer._waits_for = lambda: "a test"
        with pytest.warns(RuntimeWarning, match="slower CPU path.*a test") as seen:
            for i in range(8):
                backward(model, opt, i)
                writer.record()
    assert len(seen) == 1


def test_documented_examples(tmp_path, monkeypatch):
    """Both examples of docs/recording.md that need a GPU train like the usual loop, and can go back."""
    page = (Path(__file__).resolve().parents[1] / "docs" / "recording.md").read_text(encoding="utf-8")
    examples = [x for x in re.findall(r"^```python\n(.*?)^```", page, re.S | re.M) if "batches" in x and "gpu_writer" in x]
    assert len(examples) == 2
    data = [torch.randn(16, 40, generator=torch.Generator().manual_seed(i)).cuda() for i in range(40)]

    def new():
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(40, 300), torch.nn.ReLU(), torch.nn.Linear(300, 40)).cuda()
        return model, torch.optim.AdamW(model.parameters(), fused=True)
    want = []
    model, opt = new()
    for x in data:
        opt.zero_grad()
        (model(x) - x).square().mean().backward()
        opt.step()
        want.append(bits(model, opt))
    for i, code in enumerate(examples):
        (tmp_path / str(i)).mkdir()
        monkeypatch.chdir(tmp_path / str(i))
        model, opt = new()
        names = dict(model=model, opt=opt, batches=data, loss=lambda x: (model(x) - x).square().mean(), Replay=R.Replay,
                     TrainingState=R.TrainingState)
        exec(code, names)
        if i == 0:
            assert bits(model, opt) == want[-1]
            names["run"].restore(35)
        assert bits(model, opt) == want[34]


def test_an_infinite_momentum_is_reported_on_both_paths(tmp_path):
    p = torch.nn.Parameter(torch.ones(50, device="cuda"))
    opt = torch.optim.SGD([p], lr=1e-3, momentum=.9)
    opt.state[p]["momentum_buffer"] = torch.full((50,), float("inf"), device="cuda")
    run = R.Replay.create(tmp_path / "run", opt, level="adaptive", checkpoint_interval=0)
    p.grad = torch.ones_like(p)
    run.record()
    reports = [run.verify()]
    run._store.device = None
    assert reports[0] == run.verify() and "buf" in reports[0][0]["reason"]


def test_refuses_empty_parameters_and_unknown_devices(tmp_path):
    ps = [torch.nn.Parameter(torch.ones(n, device="cuda")) for n in (9, 0)]
    opt = torch.optim.AdamW(ps, fused=True)
    run = R.Replay.create(tmp_path / "run", opt, level="adaptive")
    with pytest.raises(ValueError, match="no elements"):
        with run.gpu_writer():
            pass
    for p in ps:
        p.grad = torch.ones_like(p)
    run.record()
    for device in ("nonsense", "meta"):
        with pytest.raises(ValueError, match="device"):
            run.restore(1, device=device)
    assert run.restore(1, device="cuda")["p0.0"]["w"].size == 9


def test_a_wrong_gpu_does_not_count(tmp_path, monkeypatch):
    from mlcodec_replay._gpu import _reader
    model, opt, run, want = recorded(tmp_path, 5, checkpoint_interval=0)
    confirm = _reader.Record.confirm

    def wrong(self, names):
        if self.steps[0][0] == 4:
            raise R.DecodeError("x")
        return confirm(self, names)
    monkeypatch.setattr(_reader.Record, "confirm", wrong)
    with pytest.warns(RuntimeWarning, match="CPU"):
        assert same(run.restore(5), want[5])
    with pytest.warns(RuntimeWarning, match="CPU"):
        assert all(x["valid"] for x in run.verify())


def test_steps_without_gradient(tmp_path):
    from mlcodec_replay._recompute import NotRepeatable
    model, opt, run = setup(tmp_path, checkpoint_interval=6)
    want, seen = {}, []

    def schedule():
        opt.param_groups[0]["lr"] *= 0.9

    def train_step(number):
        seen.append(number)
        backward(model, opt, number, "clip" if number % 3 == 0 else "bf16")
    with run.gpu_writer(gradient=False) as writer:
        for step in range(1, 12):
            backward(model, opt, step, "clip" if step % 3 == 0 else "bf16")
            writer.record(after_step=schedule, gradient=True if step in (3, 9) else None)
            want[step] = bits(model, opt), opt.param_groups[0]["lr"]
    sizes = [f.stat().st_size for f in sorted(run._store.objects.glob("*.mlrs"))]
    assert sum(x < 5000 for x in sizes) == 7         # not 1 (the CPU path), 3 and 9; 6 is a full state
    with pytest.raises(R.DecodeError, match="recompute"):
        run.restore(5)
    assert bits(model, opt) == want[11][0]
    for step, trained in ((5, [2, 4, 5]), (11, [7, 8, 10, 11]), (3, [2]), (6, [])):
        seen.clear()
        assert run.recompute(step, train_step=train_step) == step == run.step
        assert (bits(model, opt), opt.param_groups[0]["lr"]) == want[step] and seen == trained
    seen.clear()
    again = R.Replay.open(tmp_path / "run", opt, model.named_parameters(), train_step=train_step)
    assert again.step == 11 and bits(model, opt) == want[11][0]
    with again.gpu_writer() as writer:               # and training goes on
        backward(model, opt, 12)
        writer.record()
    assert again.step == 12

    def other(number):
        backward(model, opt, number + (number == 8))
    with pytest.raises(NotRepeatable) as error:
        run.recompute(11, train_step=other)
    assert error.value.step == 8 and "out.weight/w" in error.value.tensors
    assert bits(model, opt) == want[6][0] and run.step == 6


def test_cutting_covers_every_chunk_once():
    from mlcodec_replay._gpu._reader import cut
    for chunks in ([5], [0, 3, 0, 7, 1], [4, 4], [0], []):
        for most in (1, 3, 4, 100):
            slices = cut(chunks, most)
            seen = [(i, c) for pieces in slices for i, a, end in pieces for c in range(a, end)]
            assert seen == [(i, c) for i, count in enumerate(chunks) for c in range(count)]
            sizes = [sum(end - a for _, a, end in pieces) for pieces in slices]
            assert max(sizes) <= most and len(slices) == max(1, -(-sum(chunks) // most))


@pytest.fixture
def small_card(monkeypatch):
    """A card with room for some chunks only. Counts the slices, and refuses larger ones like a real card."""
    from mlcodec_replay._gpu import _reader
    push, real, card = _reader.Slice.push, _reader.free_chunks, dict(room=None, honest=True, slices=0, refused=0)

    def limited(self):
        if card["room"] and self.chunks > card["room"]:
            card["refused"] += 1
            raise torch.cuda.OutOfMemoryError("a test")
        card["slices"] += 1
        push(self)
    monkeypatch.setattr(_reader.Slice, "push", limited)
    monkeypatch.setattr(_reader, "free_chunks", lambda device: card["room"] if card["honest"] else real(device))
    monkeypatch.setattr(_reader, "SMALLEST", 1)
    return card


@pytest.mark.parametrize("mode", ["bf16", "clip", "accum", "fp32"])
def test_slices_give_the_same_states_and_reports(tmp_path, mode, small_card):
    """Slices that hold several parameters, and parameters cut into several slices. Step 4 has corrections: the CPU applies it."""
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    want = {}

    def nudge():
        with torch.no_grad():
            model.b.weight.copy_(torch.nextafter(model.b.weight, torch.ones_like(model.b.weight)))
    for steps in (1, 2, 3), (4,), (5, 6, 7, 8):
        with contextlib.nullcontext(run) if 4 in steps else run.gpu_writer() as writer:
            for step in steps:
                backward(model, opt, step, mode)
                writer.record(after_step=nudge if step == 4 else None)
                want[step] = bits(model, opt)
    total = sum(-(-p.numel() // _gpu.CHUNK) for p in model.parameters())
    path = sorted(run._store.objects.glob("*.mlrs"))[5]
    good = path.read_bytes()
    corrected = [set(c for t in R.step_info(f)["tensors"] for c in t["codecs"].values()) - {"stream", "replayed", "predicted"}
                 for f in sorted(run._store.objects.glob("*.mlrs"))]
    assert len(corrected) == 8 and corrected[3], corrected
    for room in (total // 2 + 1, total // 7, 23):
        small_card.update(room=room, slices=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for step in (3, 8):
                assert same(run.restore(step), want[step]), (room, step)
            assert small_card["slices"] >= 3 * -(-total // room) and not small_card["refused"]
            assert all(x["valid"] for x in run.verify())
    small_card["room"] = total // 3
    cuda = run._store.device
    for at in (len(good) // 4, len(good) // 2, len(good) - 9, 30):
        path.write_bytes(good[:at] + bytes([good[at] ^ 4]) + good[at + 1:])
        errors, reports = [], []
        for device in (None, cuda):
            run._store.device = device
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(R.DecodeError) as error:
                    run.restore(8)
                errors.append(str(error.value))
                reports.append(run.verify())
        assert errors[0] == errors[1] and reports[0] == reports[1]


def test_a_full_card_makes_the_slices_smaller(tmp_path, small_card):
    """The free memory is only an estimate. A refused slice is halved; the CPU is the last resort."""
    model, opt, run, want = recorded(tmp_path, 6, checkpoint_interval=0)
    small_card.update(honest=False, room=40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert same(run.restore(6), want[6])
        assert small_card["refused"] > 2 and small_card["slices"] > 10
        assert all(x["valid"] for x in run.verify())
    small_card["room"] = 0.5
    with pytest.warns(RuntimeWarning, match="OutOfMemoryError.*CPU"):
        assert same(run.restore(6), want[6])
    assert bits(model, opt) == want[6]


def test_verify_reads_the_checksums_of_steps_from_the_cpu(tmp_path):
    """Each checksum in a step that record() wrote, changed by one bit: the same report from both. The state itself is right."""
    model, opt, run = setup(tmp_path, checkpoint_interval=0)
    for step in range(1, 6):
        backward(model, opt, step)
        run.record()
    want, cuda, path = bits(model, opt), run._store.device, sorted(run._store.objects.glob("*.mlrs"))[2]
    good = path.read_bytes()
    start = 20 + struct.unpack_from("<I", good, 8)[0]
    tensor = next(t for t in R.step_info(path)["tensors"] if t["codecs"]["w"] == "predicted")
    for key in ("w", "m", "v"):
        at = start + tensor["parts"][key][0]
        path.write_bytes(good[:at] + bytes([good[at] ^ 1]) + good[at + 1:])
        assert same(run.restore(5, device="cuda"), want)
        reports = []
        for device in (None, cuda):
            run._store.device = device
            reports.append(run.verify())
        assert reports[0] == reports[1] and [x["step"] for x in reports[0] if not x["valid"]] == [3, 4, 5]


def test_a_cut_matrix_with_common_vectors(tmp_path, small_card):
    """Gradients that are coded against a product of two small matrices, in a parameter that is cut into many slices."""
    from mlcodec_replay._stream import HEAD
    gen = torch.Generator("cuda").manual_seed(1)
    ps = [torch.nn.Parameter(torch.randn(700, 384, generator=gen, device="cuda")), torch.nn.Parameter(torch.randn(77, generator=gen, device="cuda"))]
    opt = torch.optim.AdamW(ps, lr=1e-3, fused=True)
    run, want = R.Replay.create(tmp_path / "run", opt, level="adaptive", checkpoint_interval=0), None
    with run.gpu_writer() as writer:
        for _ in range(8):
            g = torch.randn(700, 2, generator=gen, device="cuda") @ torch.randn(2, 384, generator=gen, device="cuda")
            ps[0].grad = (g + 0.02 * torch.randn(g.shape, generator=gen, device="cuda")).bfloat16().float()
            ps[1].grad = torch.randn(77, generator=gen, device="cuda")
            writer.record()
    want = [p.detach().cpu().numpy().tobytes() for p in ps]
    data = sorted(run._store.objects.glob("*.mlrs"))[-1].read_bytes()
    start = 20 + struct.unpack_from("<I", data, 8)[0]
    info = R.step_info(data)["tensors"][0]
    assert HEAD.unpack_from(data, start + info["parts"]["g"][0])[1] > 0      # the number of common vectors
    for room in (10**6, 300, 41, 7):
        small_card.update(room=room, slices=0)
        state = run.restore(8, device="cuda")
        assert [state[name]["w"].tobytes() for name in ("p0.0", "p0.1")] == want and not small_card["refused"]
    assert small_card["slices"] == -(-264 // 7)            # 263 chunks of the matrix and one of the vector
