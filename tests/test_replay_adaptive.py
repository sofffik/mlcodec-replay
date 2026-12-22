"""Byte-level invariants for Replay 1.3's opt-in MLRSTEP2 streams."""
import hashlib
import json
import struct

import numpy as np
import pytest

import mlcodec_replay as R
from mlcodec_replay import _adaptive, _step


ADAM = dict(lr=3e-4, betas=(.9, .95), eps=1e-8, weight_decay=.1)
SGD = dict(lr=.01, momentum=.9)


def example(g, kind="adamw_cpu"):
    adam = kind.startswith("adamw")
    sc = R.scalars(kind, ADAM if adam else SGD, 123)
    old = {k: np.full_like(g, .25) for k in R.ADAPTIVE_KINDS[kind][2]}
    new = R.replay(kind, sc, old, g)
    return kind, [dict(scalars=sc, names=["x"])], {"x": old}, {"x": g}, {"x": new}


def check(inputs, codec=None):
    blob = R.encode_step(*inputs, level="adaptive", threads=1)
    t = R.step_info(blob)["tensors"][0]
    if codec:
        assert t["codecs"]["g"] == codec
    stats = R.step_stats(blob)
    assert stats["header_bytes"] + sum(stats["codec_bytes"].values()) == len(blob)
    seen = []
    restored = _step._decode_step(blob, inputs[2], 1, inspect=lambda *args: seen.append(args[-1].tobytes()))
    assert seen == [inputs[3]["x"].tobytes()]
    for key, value in inputs[4]["x"].items():
        assert restored["x"][key].tobytes() == value.tobytes()
        assert not np.shares_memory(restored["x"][key], inputs[2]["x"][key])
    return blob


@pytest.mark.parametrize("kind", R.ADAPTIVE_KINDS)
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_gradient_bits_and_recipes(kind, bf16, sparse):
    g = np.full(40000, 0 if sparse else .125, np.float32)
    # Include signed zero, infinities, NaN payloads, an unsampled tail bit
    # and gaps at the one-, two- and three-byte LEB128 boundaries.
    g.view(np.uint32)[[0, 1, 129, 258, 16642, 33027, -1]] = [
        0x80000000, 0x7f800000, 0xff800000, 0xffc30000, 0x7fc60000, 0x00010000,
        0x7fc10000 if bf16 else 0x7fc10001]
    data = example(g, kind)
    data[4]["x"]["w"].view(np.uint32)[-1] = 0xffc00002
    blob = check(data, "sparse" if sparse else "stream")
    t = R.step_info(blob)["tensors"][0]
    assert t["grad_dtype"] == ("bfloat16" if bf16 else "float32")
    assert t["codecs"]["w"] == "correction"


@pytest.mark.parametrize("n", [0, 1, 7, 8, 15, 16, 17, 63, 64, 127, 128, 16383, 16384, 16385])
def test_zeros_and_last_literal(n):
    g = np.zeros(n, np.float32)
    check(example(g), "sparse")
    if n:
        g[-1] = np.float32(1 / 3)
        check(example(g), "sparse")


def test_sample_is_only_a_hint():
    g = np.zeros(65536, np.float32)
    g[:512] = 1
    check(example(g), "sparse")
    g.fill(1)
    g[::1024] = 0  # The sample looks empty. The bounded encoder must fall back.
    data = example(g)
    old, new = data[2]["x"], data[4]["x"]
    new["m"] = old["m"].copy()
    new["w"] = old["w"].copy()
    new["w"].view(np.uint32)[-1] += 1  # invisible to the sample
    blob = check(data, "stream")
    assert R.step_info(blob)["tensors"][0]["codecs"] == dict(
        g="stream", w="delta", m="unchanged", v="predicted")


@pytest.mark.parametrize("payload", [
    b"\x80" * 15, b"\x80\x00abcd", b"\x01abcd", b"\x00abcd\x00abcd",
    b"\x00abc", b"\x00" * 5, b"\x80"])
def test_bad_gaps(payload):
    with pytest.raises(R.DecodeError, match="malformed sparse"):
        _adaptive.read_gradient("sparse", b"0" * 8 + payload, "float32", 1, 1)


def test_integrity_and_compatibility(tmp_path):
    data = example(np.zeros(512, np.float32))
    with pytest.raises(ValueError, match="unknown replay kind"):
        R.encode_step(*data)
    blob = check(data, "sparse")
    path = tmp_path / "step"
    assert R.save_step(path, *data, level="adaptive", threads=1) == len(blob)
    assert path.read_bytes() == blob
    old = data[2]
    R.load_step(path, old)
    h, _, start = R._parse(blob)
    t = h["tensors"][0]
    for off, size in t["parts"].values():
        assert size == 8
        damaged = bytearray(blob)
        damaged[start + off] ^= 1
        with pytest.raises(R.DecodeError, match="checksum"):
            R.load_step(damaged, old)
    old["x"]["w"][0] = 2.
    with pytest.raises(R.DecodeError, match="checksum"):
        R.load_step(blob, old)
    old["x"]["w"] = np.zeros(1)
    with pytest.raises(R.DecodeError, match="size"):
        R.load_step(blob, old)
    for key, value in [("g", "predicted"), ("g", "dense"), ("w", "sparse"), ("v", None)]:
        saved = t["codecs"].copy()
        if value is None:
            del t["codecs"][key]
        else:
            t["codecs"][key] = value
        hb = json.dumps(h).encode()
        bad = blob[:8] + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest() + blob[start:]
        with pytest.raises(R.DecodeError):
            R.load_step(bad, example(np.zeros(512, np.float32))[2])
        t["codecs"] = saved


def test_adamw_cpu_reference():
    rng = np.random.default_rng(20261127)
    n = 100_000
    w = (rng.standard_normal(n) * .02).astype(np.float32)
    m = (rng.standard_normal(n) * 1e-4).astype(np.float32)
    v = (rng.random(n) * 1e-7).astype(np.float32)
    rng.standard_normal(n)  # align with test_replay.replay_digest
    g = (rng.standard_normal(n) * 1e-3).astype(np.float32)
    out = R.replay("adamw_cpu", R.scalars("adamw_cpu", ADAM, 123), dict(w=w, m=m, v=v), g)
    digest = hashlib.sha256(b"".join(out[k].tobytes() for k in sorted(out))).hexdigest()
    assert digest[:32] == "0478985c643efe59a52769e8334cff8f"
