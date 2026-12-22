"""pytest tests/  (or: python tests/test_replay.py)
Exact per-step checkpoints (mlcodec_replay): round trips for every kind, chains of steps, a damaged-input test, a wrong
previous state, a cross-machine reference of the replay bits, and (with torch) a real optimizer recorded and restored."""
import hashlib, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import mlcodec_replay                                       # noqa: E402
import mlcodec_replay as R                             # noqa: E402

HPA = {"lr": 3e-4, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1}
HPS = {"lr": 1e-2, "momentum": 0.9, "dampening": 0.0, "weight_decay": 1e-4, "nesterov": False}
HPN = dict(HPS, nesterov=True)

def bf16_valued(rng, n, scale):
    x = (rng.standard_normal(n) * scale).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)

def state(rng, kind, shapes):
    st = {}
    for name, shp in shapes.items():
        n = int(np.prod(shp)); d = {"w": (rng.standard_normal(n) * 0.02).astype(np.float32)}
        if kind.startswith("adamw"):
            d["m"] = (rng.standard_normal(n) * 1e-4).astype(np.float32); d["v"] = (rng.random(n) * 1e-7).astype(np.float32)
        else: d["buf"] = (rng.standard_normal(n) * 1e-3).astype(np.float32)
        st[name] = d
    return st

def step_data(kind, seed=0, perturb=0.01, hp=None):
    """prev, grads, groups and a 'GPU' new state: the replay with some values moved by 1 ulp (as another kernel would)."""
    rng = np.random.default_rng(seed); shapes = {"emb": (300, 64), "w1": (64, 128), "b1": (128,), "w2": (128, 10)}
    prev = state(rng, kind, shapes); grads = {k: bf16_valued(rng, int(np.prod(s)), 1e-3) for k, s in shapes.items()}
    grads["b1"] = (rng.standard_normal(128) * 1e-3).astype(np.float32)         # one gradient that is NOT bf16-valued
    hp = hp or (HPA if kind.startswith("adamw") else HPS)
    groups = [{"scalars": R.scalars(kind, hp, 11), "names": ["emb", "w1"]},
              {"scalars": R.scalars(kind, dict(hp, weight_decay=0.0), 11), "names": ["b1", "w2"]}]
    new = {}
    for grp in groups:
        for name in grp["names"]:
            rp = R.replay(kind, grp["scalars"], prev[name], grads[name]); d = {}
            for k, x in rp.items():
                x = x.copy(); idx = rng.random(x.size) < perturb; x.view(np.int32)[idx] += 1; d[k] = x.reshape(shapes[name])
            new[name] = d
    return prev, grads, groups, new

def same(a, b):
    return set(a) == set(b) and all(set(a[n]) == set(b[n]) and all(np.array_equal(np.asarray(a[n][k]).view(np.uint8), np.asarray(b[n][k]).view(np.uint8)) for k in a[n]) for n in a)

def test_roundtrip_all_kinds():
    for kind in R.KINDS:
        for perturb in (0.0, 0.01, 0.5):
            prev, grads, groups, new = step_data(kind, perturb=perturb)
            blob = R.encode_step(kind, groups, prev, grads, new)
            back = R.load_step(blob, prev)
            assert same(back, new), (kind, perturb)
        prev, grads, groups, new = step_data(kind, perturb=0.0)
        raw = sum(x.nbytes for d in new.values() for x in d.values())
        size = len(R.encode_step(kind, groups, prev, grads, new))
        assert size < raw / 4, (kind, size, raw)                 # exact replay: little more than the gradient

def test_sgd_nesterov_first_step_and_no_momentum():
    for kind in ("sgd_fused", "sgd_foreach"):
        for hp, first in ((HPN, False), (HPS, True), (dict(HPS, momentum=0.0), False)):
            rng = np.random.default_rng(3); n = 5000
            prev = {"x": {"w": (rng.standard_normal(n) * 0.02).astype(np.float32)}}
            if hp["momentum"] and not first: prev["x"]["buf"] = (rng.standard_normal(n) * 1e-3).astype(np.float32)
            g = {"x": (rng.standard_normal(n) * 1e-3).astype(np.float32)}
            groups = [{"scalars": R.scalars(kind, hp, None, first), "names": ["x"]}]
            new = {"x": R.replay(kind, groups[0]["scalars"], prev["x"], g["x"])}
            assert ("buf" in new["x"]) == bool(hp["momentum"])
            assert same(R.load_step(R.encode_step(kind, groups, prev, g, new), prev), new)

def test_chain_of_steps():
    for kind in ("adamw_fused", "sgd_foreach"):
        rng = np.random.default_rng(7); cur = state(rng, kind, {"a": (1000,), "b": (37, 11)}); files = []; truth = [cur]
        for s in range(4):
            g = {k: bf16_valued(rng, d["w"].size, 1e-3) for k, d in cur.items()}
            sc = R.scalars(kind, HPA if kind.startswith("adamw") else HPS, 20 + s)
            groups = [{"scalars": sc, "names": list(cur)}]
            nxt = {k: R.replay(kind, sc, cur[k], g[k]) for k in cur}
            files.append(R.encode_step(kind, groups, cur, g, nxt)); truth.append(nxt); cur = nxt
        st = truth[0]
        for f, want in zip(files, truth[1:]):
            st = R.load_step(f, st); assert same(st, want)

def test_recipe_choice():
    """The recorder's choice between the two fused-AdamW recipes picks the one that reproduces the data."""
    rng = np.random.default_rng(9); n = 70000
    prev = {"x": {"w": (rng.standard_normal(n) * 0.02).astype(np.float32), "m": (rng.standard_normal(n) * 1e-4).astype(np.float32),
                  "v": (rng.random(n) * 1e-7).astype(np.float32)}}
    g = {"x": bf16_valued(rng, n, 1e-3)}; meta = [{"hp": HPA, "names": ["x"], "step": 30, "first": False}]
    for truth in ("adamw_fused", "adamw_fused32"):
        new = {"x": R.replay(truth, R.scalars(truth, HPA, 30), prev["x"], g["x"])}
        assert R.choose_kind(["adamw_fused", "adamw_fused32"], meta, prev, g, new) == truth

def test_damaged_input():
    rng = np.random.default_rng(11); bad = 0; rejected = 0; harmless = 0
    for kind in R.KINDS:
        prev, grads, groups, new = step_data(kind, seed=5, perturb=0.02)
        blob = bytearray(R.encode_step(kind, groups, prev, grads, new))
        for t in range(150):
            b = bytearray(blob)
            if t % 10 == 9: b = b[:int(rng.integers(0, len(b)))]                 # truncation
            else:
                for _ in range(int(rng.integers(1, 4))):
                    i = int(rng.integers(0, len(b))); b[i] ^= 1 << int(rng.integers(0, 8))
            try:
                out = R.load_step(bytes(b), prev)
            except (mlcodec_replay.DecodeError, ValueError, OSError):
                rejected += 1; continue
            if same(out, new): harmless += 1
            else: bad += 1
    print("   damaged-input test: %d trials, %d rejected, %d harmless, %d WRONG" % (bad + rejected + harmless, rejected, harmless, bad))
    assert bad == 0, "%d damaged files decoded to WRONG numbers (rejected %d, harmless %d)" % (bad, rejected, harmless)
    assert rejected > 0

def test_wrong_previous_state_is_detected():
    for kind in R.KINDS:
        prev, grads, groups, new = step_data(kind, seed=2, perturb=0.0)
        blob = R.encode_step(kind, groups, prev, grads, new)
        other = {k: {kk: (vv + np.float32(1e-6)).astype(np.float32) for kk, vv in d.items()} for k, d in prev.items()}
        try:
            out = R.load_step(blob, other)
        except (mlcodec_replay.DecodeError, ValueError):
            continue
        assert not same(out, new) and False, "%s: a wrong previous state was not detected" % kind

# Replay bits of fixed inputs; the same on every machine (checked on Linux / macOS / Windows, x86-64 and ARM64).
REFERENCE = "c4537b4b3940f4bd0f2d1aa03684f833"                # laptop, Windows x86-64, zig cc
def replay_digest():
    rng = np.random.default_rng(20261127); n = 100_000; h = hashlib.sha256()
    w = (rng.standard_normal(n) * 0.02).astype(np.float32); m = (rng.standard_normal(n) * 1e-4).astype(np.float32)
    v = (rng.random(n) * 1e-7).astype(np.float32); b = (rng.standard_normal(n) * 1e-3).astype(np.float32); g = (rng.standard_normal(n) * 1e-3).astype(np.float32)
    for kind in R.KINDS:
        hp = HPA if kind.startswith("adamw") else HPN
        out = R.replay(kind, R.scalars(kind, hp, 123), {"w": w, "m": m, "v": v, "buf": b}, g)
        for k in sorted(out): h.update(out[k].tobytes())
    return h.hexdigest()[:32]

def test_replay_bits_match_reference():
    if REFERENCE is None: return
    assert replay_digest() == REFERENCE, "replay bits differ from the reference: this CPU / build is not reproducible"

def test_nan_is_canonical_and_restored():
    """Diverged training: NaN / inf in the state and the gradient. The replay writes one canonical NaN on every CPU (x86
    and ARM produce different NaN bits otherwise), and the GPU's own NaN bits come back through the correction."""
    rng = np.random.default_rng(3)
    for kind in R.KINDS:
        prev, grads, groups, new = step_data(kind, seed=9, perturb=0.01)
        for name in prev:
            for k in prev[name]:
                a = prev[name][k].reshape(-1); a[rng.random(a.size) < 0.05] = np.float32(np.inf) * rng.choice([-1, 1])
            g = grads[name].reshape(-1); g[rng.random(g.size) < 0.05] = np.nan
        for grp in groups:
            for name in grp["names"]:
                rp = R.replay(kind, grp["scalars"], prev[name], grads[name])
                for k, x in rp.items():
                    nan = np.isnan(x)
                    assert nan.any() and np.all(x.view(np.uint32)[nan] == 0x7FC00000), "%s: replay NaN bits are not canonical" % kind
                    y = x.copy(); y.view(np.uint32)[nan] = 0xFFC00001 + rng.integers(0, 1000, int(nan.sum())).astype(np.uint32)   # 'GPU' NaN payloads
                    new[name][k] = y.reshape(new[name][k].shape)
        out = R.load_step(R.encode_step(kind, groups, prev, grads, new), prev)
        assert same(out, new), "%s: NaN payloads not restored bit for bit" % kind

def test_torch_recorder_restores_exactly():
    try: import torch
    except ImportError: return
    torch.manual_seed(0)
    for make in (lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.1, foreach=False),
                 lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.1, foreach=True),
                 lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9, nesterov=True, weight_decay=1e-4, foreach=True),
                 lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9, foreach=False)):
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4)); opt = make(model.parameters())
        rec = R.TorchStepRecorder(opt, model.named_parameters()); x = torch.randn(64, 16); y = torch.randn(64, 4)
        def step(save):
            opt.zero_grad(); torch.nn.functional.mse_loss(model(x), y).backward()
            if save: rec.before_step()
            opt.step()
        step(False); base = rec.state(); blobs = []
        for _ in range(3):
            step(True); import tempfile
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "s.mlrs"); rec.save(p); blobs.append(open(p, "rb").read())
        st = base
        for b in blobs: st = R.load_step(b, st)
        assert same(st, rec.state()), type(opt).__name__
    if torch.cuda.is_available():                                           # the case the recipes were made for
        model = torch.nn.Linear(256, 256).cuda(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1, fused=True)
        rec = R.TorchStepRecorder(opt, model.named_parameters()); x = torch.randn(64, 256, device="cuda")
        def gstep(save):
            opt.zero_grad(); model(x).square().mean().backward()
            if save: rec.before_step()
            opt.step()
        gstep(False); base = rec.state(); gstep(True)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.mlrs"); size = rec.save(p); st = R.load_step(p, base)
        assert same(st, rec.state())
        info_raw = sum(x.nbytes for dd in st.values() for x in dd.values())
        assert size < info_raw / 2, ("fused AdamW on this GPU: corrections larger than expected", size, info_raw)

if __name__ == "__main__":
    if "--digest" in sys.argv: print(replay_digest()); sys.exit(0)
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f): f(); print("[PASS]", k)
