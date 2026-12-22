"""A retained snapshot must detect unrecorded CPU changes and stay private."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, _backward, _model, _state, torch


def _bits(state):
    return {(name, key): value.tobytes()
            for name, parts in state.items() for key, value in parts.items()}


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayCapture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "history"
        self.model = _model()
        with torch.no_grad():
            self.model.bias[0] = 0.
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.run = R.Replay.create(self.path, self.opt, self.model.named_parameters())

    def reject_before_update(self, record, error=RuntimeError):
        with patch.object(self.opt, "step", wraps=self.opt.step) as update:
            with self.assertRaises(error):
                record()
            update.assert_not_called()
        self.assertEqual((self.run.step, self.run.head), (1, 1))

    def test_signed_zero_change_through_data(self):
        _backward(self.model, self.opt, bias=False)
        self.run.record()
        _backward(self.model, self.opt)
        # .data bypasses the parameter's version counter. Numeric equality
        # alone would miss the sign bit as well.
        self.model.bias.data[0] = -0.
        self.reject_before_update(self.run.record)

    def test_inactive_parameter_moments_and_counter(self):
        _backward(self.model, self.opt)
        self.run.record()
        _backward(self.model, self.opt, bias=False)
        self.assertIsNone(self.model.bias.grad)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            with self.subTest(part=key):
                value = self.opt.state[self.model.bias][key]
                original = value.clone()
                value.data.add_(1)
                self.reject_before_update(self.run.record)
                value.data.copy_(original)

    def test_recovery_after_failed_publish_does_not_alias_the_snapshot(self):
        _backward(self.model, self.opt)
        self.run.record()
        expected = _bits(_state(self.model, self.opt))
        _backward(self.model, self.opt)
        with patch("os.replace", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.run.record()
        self.assertEqual(_bits(_state(self.model, self.opt)), expected)
        self.opt.state[self.model.weight]["exp_avg"].data.zero_()
        _backward(self.model, self.opt)
        self.reject_before_update(self.run.record)
        self.assertEqual(_bits(self.run.restore()), expected)

    def test_restore_result_is_not_a_private_snapshot_or_live_tensor(self):
        _backward(self.model, self.opt)
        self.run.record()
        returned = self.run.restore()
        expected = _bits(returned)
        for parts in returned.values():
            for array in parts.values():
                array.fill(37)
        self.assertEqual(_bits(_state(self.model, self.opt)), expected)
        _backward(self.model, self.opt)
        self.assertEqual(self.run.record(), 2)
        reader = R.Replay.open(self.path)
        self.assertEqual(_bits(reader.restore(1)), expected)
        self.assertEqual(_bits(reader.restore(2)), _bits(_state(self.model, self.opt)))

    def test_parent_digest_and_settings_are_checked_even_with_a_snapshot(self):
        _backward(self.model, self.opt)
        self.run.record()
        _backward(self.model, self.opt)
        where = " WHERE id=(SELECT node FROM history WHERE branch='main' AND step=1)"
        with self.run._store.transaction() as db:
            digest, settings = db.execute("SELECT digest,settings FROM nodes" + where).fetchone()
        for key, changed in (("digest", (bytes(32), settings)), ("settings", (digest, settings + " "))):
            with self.subTest(field=key):
                with self.run._store.transaction(write=True) as db:
                    db.execute("UPDATE nodes SET digest=?, settings=?" + where, changed)
                self.reject_before_update(self.run.record, error=R.DecodeError)

    def test_async_rejects_changed_index_after_flush(self):
        with self.assertRaisesRegex(R.DecodeError, "parent changed"):
            with self.run.async_writer() as writer:
                _backward(self.model, self.opt)
                writer.record()
                writer.flush()
                expected = _bits(_state(self.model, self.opt))
                with self.run._store.transaction(write=True) as db:
                    db.execute("UPDATE nodes SET digest=x'00' WHERE id=2")
                _backward(self.model, self.opt)
                writer.record()
                writer.flush()
        self.assertEqual((self.run.head, self.run.step), (1, 1))
        self.assertEqual(_bits(_state(self.model, self.opt)), expected)

    def test_async_data_change_after_flush(self):
        with self.run.async_writer() as writer:
            _backward(self.model, self.opt)
            writer.record()
            self.assertEqual(writer.flush(), 1)
            expected = _bits(_state(self.model, self.opt))
            self.model.weight.data.add_(1)
            _backward(self.model, self.opt)
            self.reject_before_update(writer.record)
            self.assertEqual((writer.step, writer.pending), (1, 0))
        self.assertEqual(_bits(self.run.restore()), expected)


if __name__ == "__main__":
    unittest.main()
