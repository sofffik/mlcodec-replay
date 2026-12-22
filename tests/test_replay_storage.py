"""Disk recovery, malformed files and standalone interoperability. Run directly or with pytest."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R

HP = {"lr": 0.001, "weight_decay": 0.1, "betas": (0.9, 0.95), "eps": 1e-8}
KIND = "adamw_foreach"
NAME = "block/вес.npy"


def _base():
    return {NAME: {"w": np.arange(16, dtype=np.float32), "step": np.zeros(1, np.float32)},
            "unused": {"w": np.array(0.25, np.float32), "step": np.zeros(1, np.float64)}}


def _update(state):
    step = state[NAME]["step"] + 1
    sc = R.scalars(KIND, HP, int(step[0]))
    gradients = {NAME: np.full(16, -0.125, np.float32)}
    predicted = R.replay(KIND, sc, state[NAME], gradients[NAME])
    predicted["w"].view(np.uint32)[0] ^= 1  # a non-zero correction
    new = dict(state)
    new[NAME] = dict(predicted, step=step)
    return KIND, [{"scalars": sc, "names": [NAME]}], state, gradients, new


def _reheader(blob, header):
    """Edit the index but keep a valid checksum to exercise validation after the digest."""
    data = 20 + struct.unpack_from("<I", blob, 8)[0]
    hb = json.dumps(header).encode()
    return R.MAGIC + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest() + blob[data:]


class ReplayStorage(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def assertState(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for name, parts in expected.items():
            self.assertEqual(actual[name].keys(), parts.keys())
            for k, value in parts.items():
                got = actual[name][k]
                self.assertEqual((got.shape, got.dtype, got.tobytes()),
                                 (value.shape, value.dtype, value.tobytes()), (name, k))

    def test_resume_from_initial_or_intermediate_base(self):
        base, mid = self.root / "start.npz", self.root / "mid.npz"
        initial = state = _base()
        self.assertEqual(R.save_base(base, state, fsync=True), base.stat().st_size)
        files = []
        for i in range(4):
            args = _update(state)
            f = self.root / ("%d.mlrs" % i)
            self.assertEqual(R.save_step(f, *args), f.stat().st_size)
            self.assertEqual(f.read_bytes(), R.encode_step(*args))
            self.assertEqual(R.step_info(f), R.step_info(f.read_bytes()))
            files.append(f)
            state = args[-1]
            if i == 1:
                R.save_base(mid, state)
                self.assertState(R.restore(base, iter(files)), state)
        self.assertState(R.restore(base, files), state)
        self.assertState(R.restore(mid, [files[2].read_bytes(), files[3]]), state)
        self.assertState(R.restore(base, []), initial)
        files[2].write_bytes(files[2].read_bytes()[:-1])
        with self.assertRaisesRegex(R.DecodeError, "step 3"):
            R.restore(base, files)

    def test_failure_keeps_previous_file(self):
        path = self.root / "last.mlrs"
        args = _update(_base())
        R.save_step(path, *args)
        previous = path.read_bytes()
        with patch("os.fsync", side_effect=OSError("device error")):
            with self.assertRaises(OSError):
                R.save_step(path, *_update(args[-1]), fsync=True)
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_header_only_and_numpy_bfloat16(self):
        args = _update(_base())
        blob = R.encode_step(*args)
        with patch.dict(sys.modules, {"torch": None}):
            self.assertState(R.load_step(memoryview(blob), args[2]), args[-1])
        path = self.root / "step.mlrs"
        path.write_bytes(blob)
        with path.open("rb") as stream, patch("builtins.open") as opened:
            opened.return_value.__enter__.return_value = stream
            R.step_info(path)
            self.assertEqual(stream.tell(), 20 + struct.unpack_from("<I", blob, 8)[0])
        self.assertEqual(R.step_info(blob)["tensors"][0]["grad_dtype"], "bfloat16")

    def test_step_stats_mixed_gradients_and_header_only(self):
        kind, groups, prev, grads, new = _update(_base())
        groups[0]["names"].append("extra")
        prev["extra"] = {"w": np.zeros(3, np.float32)}
        grads["extra"] = np.full(3, 0.1, np.float32)
        new["extra"] = R.replay(kind, groups[0]["scalars"], prev["extra"], grads["extra"])
        blob = R.encode_step(kind, groups, prev, grads, new)
        streams = [t["parts"] for t in R.step_info(blob)["tensors"]]
        sizes = {key: sum(s[key][1] for s in streams) for key in ("w", "m", "v", "g")}
        gradient_bytes = sizes.pop("g")
        stats = R.step_stats(blob)
        self.assertEqual(stats, {
            "kind": kind, "parameters": 19, "gradient_values": {"float32": 3, "bfloat16": 16},
            "gradient_bytes": gradient_bytes, "corrections": sizes, "correction_bytes": sum(sizes.values()),
            "header_bytes": 20 + struct.unpack_from("<I", blob, 8)[0], "total_bytes": len(blob),
        })
        path = self.root / "step.mlrs"
        path.write_bytes(blob)
        with path.open("rb") as stream, patch("builtins.open") as opened:
            opened.return_value.__enter__.return_value = stream
            self.assertEqual(R.step_stats(path), stats)
            self.assertEqual(stream.tell(), stats["header_bytes"])
        with self.assertRaises(R.DecodeError):
            R.step_stats(blob[:-1])

    def test_step_stats_sgd(self):
        prev = {"p": {"w": np.ones(6, np.float32)}}
        grads = {"p": np.ones(6, np.float32)}
        for momentum in (0.0, 0.9):
            kind = "sgd_foreach"
            sc = R.scalars(kind, {"lr": 0.01, "momentum": momentum}, first=True)
            new = {"p": R.replay(kind, sc, prev["p"], grads["p"])}
            blob = R.encode_step(kind, [{"scalars": sc, "names": ["p"]}], prev, grads, new)
            stats = R.step_stats(memoryview(blob))
            self.assertEqual(stats["gradient_values"], {"float32": 0, "bfloat16": 6})
            self.assertEqual(set(stats["corrections"]), {"w", "buf"} if momentum else {"w"})
            self.assertEqual(stats["total_bytes"], len(blob))

    def test_bad_indexes(self):
        args = _update(_base())
        blob = R.encode_step(*args)
        for change in (lambda t: t.update(shape=[-1, -16]), lambda t: t.update(group=True),
                       lambda t: t["parts"].pop("m"), lambda t: t["parts"].update(w=t["parts"]["v"])):
            header = R.step_info(blob)
            change(header["tensors"][0])
            with self.assertRaises(R.DecodeError):
                R.step_stats(_reheader(blob, header))
            with self.assertRaises(R.DecodeError):
                R.load_step(_reheader(blob, header), args[2])
        header = R.step_info(blob)
        header["tensors"] *= 2
        with self.assertRaises(R.DecodeError):
            R.step_info(_reheader(blob, header))
        with self.assertRaises(ValueError):
            R.encode_step(KIND, args[1] * 2, *args[2:])
        with self.assertRaises(R.DecodeError):
            R.load_step(blob + b"trailing", args[2])

    def test_invalid_counters_cannot_be_silently_lost(self):
        args = _update(_base())
        for bad in (np.array([9], np.float32), np.array([1], np.float64), np.array([np.nan], np.float32)):
            args[-1][NAME]["step"] = bad
            with self.assertRaises(ValueError):
                R.encode_step(*args)
        args = _update(_base())
        del args[2][NAME]["step"]
        with self.assertRaises(ValueError):
            R.encode_step(*args)

    def test_invalid_base(self):
        base = self.root / "bad.npz"
        with self.assertRaises(ValueError):
            R.save_base(base, {"bad": {"w": np.array([None])}})
        self.assertFalse(base.exists())
        np.savez(base, names=np.array(["a"]), w_0=np.array([{}]))
        with self.assertRaises(R.DecodeError):
            R.load_base(base)
        R.save_base(base, _base())
        base.write_bytes(base.read_bytes()[:-20])
        with self.assertRaises(R.DecodeError):
            R.load_base(base)

    def test_standalone_interoperability(self):
        try:
            import mlcodec_replay as standalone
        except ModuleNotFoundError as e:
            if e.name != "mlcodec_replay":
                raise
            self.skipTest("install ./replay to compare packages")
        args = _update(_base())
        base, path = self.root / "start.npz", self.root / "step.mlrs"
        standalone.save_base(base, args[2])
        for level in (1, "adaptive"):
            self.assertEqual(standalone.encode_step(*args, level=level), R.encode_step(*args, level=level))
            R.save_step(path, *args, level=level)
            self.assertState(standalone.restore(base, [path]), args[-1])
            standalone.save_step(path, *args, level=level)
            self.assertState(R.restore(base, [path]), args[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
