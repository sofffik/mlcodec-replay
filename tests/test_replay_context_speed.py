"""The fast path for integer tuples must preserve MLTRAIN1 exactly."""
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay import _training

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class IntegerTupleTests(unittest.TestCase):
    def test_rng_encoding_matches_scalar_path(self):
        rng = random.Random(8127)
        rng.gauss(0, 1)  # Include the cached float outside the integer tuple.
        state = {"python": rng.getstate(), "signed": tuple(range(-128, 128))}
        blob = _training._encode(state)
        with patch.object(_training, "_integer_tuple_data", return_value=False):
            self.assertEqual(blob, _training._encode(state))
            self.assertEqual(_training._decode(blob), state)
        self.assertEqual(_training._decode(blob), state)

    def test_non_integer_tail_keeps_typed_encoding_and_validation(self):
        prefix = tuple(range(624))
        values = prefix + (1.25, ("nested", -0.0))
        state = {"mixed": values}
        self.assertEqual(_training._decode(_training._encode(state)), state)
        with self.assertRaisesRegex(TypeError, "unsupported training state"):
            _training._encode({"bad": prefix + (object(),)})
