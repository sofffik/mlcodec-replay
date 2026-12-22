"""The frozen bytes of the MLRSTEP1 replay step format: the file in tests/data/format_v1 must decode to its input, and
encoding the same input must give the same bytes. Rewrite it only for a new format: python tests/test_format_frozen.py --write
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import hashlib, json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
import mlcodec_replay as R                                  # noqa: E402
import format_v1_cases as C                                 # noqa: E402

D = os.path.join(HERE, "data", "format_v1")
FORMAT = 1


def container_cases(tmp):
    """[(case name, encode(), decode(blob) -> bytes of the values, the input's bytes)]"""
    f = C.f32_weights(3); f2 = C.steps(f, 0.5, 30, 21)
    out = []
    hp = {"lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1}; sc = R.scalars("adamw_foreach", hp, 7)
    g = (f2.view(np.float32) - f.view(np.float32)).astype(np.float32)
    prev = {"t": {"w": f.view(np.float32), "m": (f.view(np.float32) * np.float32(0.001)), "v": np.abs(f.view(np.float32)) * np.float32(1e-6)}}
    new = R.replay("adamw_foreach", sc, prev["t"], g); new = {k: v.copy() for k, v in new.items()}; new["w"][::997] = f.view(np.float32)[::997]   # a correction to code
    out.append(("MLRSTEP1 replay step", lambda: R.encode_step("adamw_foreach", [{"scalars": sc, "names": ["t"]}], prev, {"t": g}, {"t": new}, level=1, threads=1),
                lambda b: b"".join(np.ascontiguousarray(R.load_step(b, prev)["t"][k]).tobytes() for k in ("w", "m", "v")),
                b"".join(new[k].tobytes() for k in ("w", "m", "v"))))
    return out


def _all(tmp):
    return container_cases(tmp)


def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")[:80] + ".bin"


def write():
    os.makedirs(D, exist_ok=True); man = {"format": FORMAT, "files": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name, enc, dec, src in _all(tmp):
            b = enc(); assert enc() == b, "encoding is not deterministic: " + name
            assert dec(b) == src, "round trip failed: " + name
            fn = _slug(name)
            with open(os.path.join(D, fn), "wb") as fh: fh.write(b)
            man["files"][name] = {"file": fn, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "input_sha256": hashlib.sha256(src).hexdigest()}
    with open(os.path.join(D, "manifest.json"), "w") as fh: json.dump(man, fh, indent=1, sort_keys=True)
    print("wrote %d files to %s" % (len(man["files"]), D))


def test_frozen_files_decode_and_encode_to_the_same_bytes():
    with open(os.path.join(D, "manifest.json")) as fh: man = json.load(fh)
    assert man["format"] == FORMAT
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        cases = {name: (enc, dec, src) for name, enc, dec, src in _all(tmp)}
        assert set(cases) == set(man["files"]), "the list of cases changed: %s" % (set(cases) ^ set(man["files"]))
        for name, e in sorted(man["files"].items()):
            enc, dec, src = cases[name]
            with open(os.path.join(D, e["file"]), "rb") as fh: stored = fh.read()
            assert hashlib.sha256(stored).hexdigest() == e["sha256"], "stored file damaged: " + e["file"]
            assert hashlib.sha256(src).hexdigest() == e["input_sha256"], "the input of %s changed (format_v1_cases.py must not change)" % name
            if dec(stored) != src: bad.append(name + ": the stored file no longer decodes to its input")
            if enc() != stored: bad.append(name + ": encoding the same input gives other bytes than the frozen file")
    assert not bad, "\n".join(bad)
    print("%d frozen files: every one decodes to its input and encodes to the same bytes" % len(man["files"]))


if __name__ == "__main__":
    if "--write" in sys.argv: write()
    test_frozen_files_decode_and_encode_to_the_same_bytes()
    print("frozen-format tests passed")
