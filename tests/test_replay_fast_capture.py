"""Both comparison paths must reject changes to any optimizer bit."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay._torch import _same_state


class StateBits(unittest.TestCase):
    def test_boundaries_and_nan_payloads(self):
        for size in (1, 4095, 4096, 4097, 65536):
            with self.subTest(size=size):
                bits = np.zeros(size, np.uint32)
                bits[-1] = 0x7FC00001
                live = bits.copy()
                a = {"p": {"w": bits.view(np.float32)}}
                b = {"p": {"w": live.view(np.float32)}}
                self.assertTrue(_same_state(a, b))
                live[-1] = 0x7FC00002
                self.assertFalse(_same_state(a, b))
                bits[-1] = 0
                live[-1] = 0x80000000
                self.assertFalse(_same_state(a, b))

    def test_identical_bytes_with_different_shape_or_dtype(self):
        step = np.zeros(1, np.float64)
        for wrong in (step.reshape(1, 1), step.view(np.uint64)):
            self.assertFalse(_same_state({"p": {"step": step}}, {"p": {"step": wrong}}))

    def test_large_strided_views(self):
        a = np.arange(16384, dtype=np.float32)[::-2]
        b = a.copy()
        self.assertTrue(_same_state({"x": {"w": a}}, {"x": {"w": b}}))
        b[-1] = -1
        self.assertFalse(_same_state({"x": {"w": a}}, {"x": {"w": b}}))
