"""Lossless profile selection for indexed history and low-level v1 streams."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay import _step

try:
    import torch
except ImportError:
    torch = None


class Balanced(unittest.TestCase):
    def fixture(self, kind, n, bf16):
        rng = np.random.default_rng(729)
        g = rng.standard_normal(n).astype(np.float32)
        g.view(np.uint32)[:] &= np.uint32(0xffff0000)
        if not bf16 and n:
            # A test of the prefix alone would silently drop this last bit.
            g.view(np.uint32)[-1] |= np.uint32(1)
        prev = {"x": {"w": rng.standard_normal(n).astype(np.float32)}}
        hp = dict(lr=0.002, weight_decay=0.05, betas=(0.9, 0.95), eps=1e-8, momentum=0.9)
        sc = R.scalars(kind, hp, step=1, first=True)
        actual = R.replay(kind, sc, prev["x"], g)
        for x in actual.values():
            x.view(np.uint32)[::19] ^= np.uint32(1)
            if n >= 2:
                x.view(np.uint32)[-2:] = [0x80000000, 0x7fc01111]
        return kind, [{"names": ["x"], "scalars": sc}], prev, {"x": g}, {"x": actual}

    def test_bitwise_restore_and_profile_boundaries(self):
        for kind in R.KINDS:
            for n, bf16 in ((0, True), (4095, False), (4096, False), (8201, True)):
                with self.subTest(kind=kind, size=n, bf16=bf16):
                    args = self.fixture(kind, n, bf16)
                    with patch.object(_step, "compress", wraps=_step.compress) as calls:
                        blob = R.encode_step(*args, level="balanced", threads=1)
                    levels = [call.kwargs["level"] for call in calls.call_args_list]
                    expected = 0 if n >= 4096 and not bf16 else 1
                    self.assertEqual(levels, [1] + [expected] * len(args[-1]["x"]))
                    self.assertEqual(R.step_info(blob)["tensors"][0]["grad_dtype"],
                                     "bfloat16" if bf16 else "float32")
                    if expected == 1:
                        self.assertEqual(blob, R.encode_step(*args, level=1, threads=1))
                    restored = R.load_step(blob, args[2], threads=1)
                    for key, a in args[-1]["x"].items():
                        self.assertEqual(a.tobytes(), restored["x"][key].tobytes())

    def test_wrong_reference_and_damage_are_rejected(self):
        args = self.fixture("adamw_foreach", 65537, False)
        blob = R.encode_step(*args, level="balanced", threads=1)
        prev = args[2]
        # The checksum of the decoded correction is still required.
        bad = bytearray(blob)
        header, _, start = R._parse(blob)
        offset, _ = header["tensors"][0]["parts"]["w"]
        bad[start + offset + 36] ^= 1  # first FDL4 block's checksum
        with self.assertRaises(R.DecodeError):
            R.load_step(bad, prev)
        prev["x"]["w"][1:64] += 1
        with self.assertRaises(R.DecodeError):
            R.load_step(blob, prev)

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_default_and_explicit_legacy_level_across_resume(self):
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive), tempfile.TemporaryDirectory() as tmp:
                p = torch.nn.Parameter(torch.linspace(-1, 1, 8192))
                opt = torch.optim.AdamW([p], lr=0.001, foreach=False)
                path = Path(tmp) / "run"
                run = R.Replay.create(path, opt, adaptive=adaptive, threads=1)
                for step, load in enumerate((None, R.Replay.resume, R.Replay.open), 1):
                    if load:
                        options = {"level": 1} if step == 3 else {}
                        run = load(path, opt, threads=1, **options)
                    p.grad = torch.linspace(-0.125, 0.125, p.numel())
                    with patch.object(_step, "compress", wraps=_step.compress) as calls:
                        self.assertEqual(run.record(), step)
                    levels = [call.kwargs["level"] for call in calls.call_args_list]
                    self.assertEqual(levels[0], 0 if adaptive else 1)
                    self.assertEqual(levels[1:], [int(step == 3)] * 3)
                self.assertTrue(all(row["valid"] for row in run.verify()))


if __name__ == "__main__":
    unittest.main()
