"""Compare model and optimizer state, including changes invisible to float equality."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay._diff import diff_states


class ReplayDiff(unittest.TestCase):
    def test_only_weights_contribute_to_summary(self):
        old = {"x": {"w": np.array([1, 2, 3], np.float32), "step": np.array([2.0])},
               "bias": {"w": np.array(0, np.float32)}}
        new = {"x": {"w": np.array([1, 0, 4], np.float32), "step": np.array([3.0]),
                     "m": np.ones(3, np.float32), "v": np.zeros(3, np.float32)},
               "bias": old["bias"]}
        report = diff_states(old, new)
        self.assertEqual((report["parameters"], report["changed"]), (4, 2))
        self.assertEqual(report["tensors"]["bias"]["w"]["status"], "unchanged")
        parts = report["tensors"]["x"]
        self.assertEqual(parts["w"], {"status": "modified", "total": 3, "changed": 2,
                                      "max_abs": 2.0, "mean_abs": 1.0})
        self.assertEqual(parts["step"]["changed"], 1)
        self.assertEqual(parts["m"]["status"], "added")
        self.assertIsNone(parts["v"]["mean_abs"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_nonfinite_values_signed_zero_and_nan_payloads(self):
        a = np.array([0, 0x7fc00001, 0x7fc00002, 0x7f800000, 0], np.uint32).view(np.float32)
        b = np.array([0x80000000, 0x7fc00001, 0x7fc00003, 0xff800000, 0x40000000], np.uint32).view(np.float32)
        report = diff_states({"x": {"w": a, "buf": a[1:4]}}, {"x": {"w": b, "buf": b[1:4]}})
        self.assertEqual(report["changed"], 4)
        parts = report["tensors"]["x"]
        self.assertEqual(parts["w"]["mean_abs"], 1.0)
        self.assertEqual(parts["w"]["max_abs"], 2.0)
        self.assertEqual(parts["buf"]["changed"], 2)
        self.assertIsNone(parts["buf"]["max_abs"])
        self.assertIsNone(parts["buf"]["mean_abs"])
        json.dumps(report, allow_nan=False)

    def test_missing_incompatible_and_empty(self):
        old = {"x": {"w": np.zeros((2, 2), np.float32)}, "old": {"w": np.zeros(3, np.float32)}}
        new = {"x": {"w": np.zeros(5, np.float32)}, "new": {"w": np.zeros(2, np.float32)}}
        report = diff_states(old, new)
        self.assertEqual((report["parameters"], report["changed"]), (10, 10))
        self.assertEqual(report["tensors"]["x"]["w"]["status"], "incompatible")
        self.assertEqual(report["tensors"]["old"]["w"]["status"], "removed")
        self.assertEqual(report["tensors"]["new"]["w"]["status"], "added")
        empty = {"x": {"w": np.empty(0, np.float32)}}
        self.assertIsNone(diff_states(empty, empty)["tensors"]["x"]["w"]["max_abs"])
        self.assertEqual(diff_states({}, {}), {"parameters": 0, "changed": 0, "tensors": {}})

    def test_strided_arrays_spanning_chunks_and_large_deltas(self):
        a = np.zeros((4, 65537), np.float32)[:, ::2]
        b = a.copy()
        a[0, 0] = np.finfo(np.float32).max
        b[0, 0] = -a[0, 0]
        b[-1, -1] = 1
        report = diff_states({"x": {"w": a}}, {"x": {"w": b}})
        self.assertEqual(report["changed"], 2)
        self.assertEqual(report["tensors"]["x"]["w"]["max_abs"], 2 * float(a[0, 0]))
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
