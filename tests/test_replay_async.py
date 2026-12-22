"""Public async writer behavior with real CPU optimizers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, _backward, _model, _state, torch


def _bits(state):
    return {name: {k: (a.dtype, a.shape, a.tobytes()) for k, a in parts.items()}
            for name, parts in state.items()}


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayAsync(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "async"
        self.model = _model()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.history = R.Replay.create(self.path, self.opt, self.model.named_parameters(), checkpoint_interval=2)

    def test_matches_sync_with_delayed_gradients_settings_and_checkpoints(self):
        model = _model()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        sync_path = self.path.parent / "sync"
        sync = R.Replay.create(sync_path, opt, model.named_parameters(), checkpoint_interval=2)
        rates = (0.01, 0.005, 0.001, 0.002, 0.02)
        with self.history.async_writer(max_pending=2) as writer:
            for i, lr in enumerate(rates, 1):
                for m, o in ((model, opt), (self.model, self.opt)):
                    o.param_groups[0]["lr"] = lr
                    _backward(m, o, scale=i, bias=i not in (1, 4))
                self.assertEqual(writer.record(), sync.record())
                self.assertEqual(writer.step, i)
                self.assertEqual(_bits(_state(self.model, self.opt)), _bits(_state(model, opt)))
                if i == 3:
                    self.assertEqual(writer.flush(), i)
                    self.assertEqual((writer.committed_step, writer.pending, self.history.step), (i, 0, i))
                    self.assertEqual(R.Replay.open(self.path).head, i)
        self.assertEqual((self.history.head, self.history.step), (5, 5))
        self.assertEqual(len(list(self.path.rglob("*.npz"))), 3)
        for i, lr in enumerate(rates, 1):
            self.assertEqual(_bits(self.history.restore(i)), _bits(sync.restore(i)))
            self.assertEqual(self.opt.param_groups[0]["lr"], lr)
        for path in sync_path.rglob("*.mlrs"):
            self.assertEqual((self.path / path.relative_to(sync_path)).read_bytes(), path.read_bytes())

    def test_sgd_fork_resume_and_rollback(self):
        path = self.path.parent / "sgd"
        opt = torch.optim.SGD(self.model.parameters(), lr=0.03, momentum=0.9)
        run = R.Replay.create(path, opt, self.model.named_parameters(), start_step=14999)
        with run.async_writer(max_pending=1) as writer:
            for step in (15000, 15001):
                _backward(self.model, opt)
                self.assertEqual(writer.record(), step)
        original = _bits(_state(self.model, opt))
        run.branch(15000, "trial")
        with run.async_writer() as writer:
            opt.param_groups[0]["lr"] = 0.01
            _backward(self.model, opt)
            self.assertEqual(writer.record(), 15001)
        self.assertGreater(run.diff(15001, 15001, other_branch="main")["changed"], 0)
        resumed = R.Replay.open(path, opt, self.model.named_parameters(), branch="trial")
        self.assertEqual(opt.param_groups[0]["lr"], 0.01)
        backup = resumed.rollback()
        self.assertEqual(opt.param_groups[0]["lr"], 0.03)
        _backward(self.model, opt)
        self.assertEqual(resumed.record(), 15001)
        self.assertEqual(original, _bits(_state(self.model, opt)))
        self.assertEqual(original, _bits(resumed.checkout("main")))
        self.assertNotEqual(original, _bits(resumed.checkout(backup)))

    def test_capacity_handle_and_thread_guards(self):
        run = self.history
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError), run.async_writer(max_pending=limit):
                pass
        with self.assertRaises(RuntimeError), R.Replay.open(self.path).async_writer():
            pass
        _backward(self.model, self.opt)
        run.record()
        _backward(self.model, self.opt)
        with run.async_writer() as writer:
            for call in (run.record, run.restore, run.branch, run.rollback,
                         lambda: run.checkout("main"), lambda: run.diff(0, 1)):
                with self.assertRaises(RuntimeError):
                    call()
            with self.assertRaises(RuntimeError), run.async_writer():
                pass
            with ThreadPoolExecutor(max_workers=1) as pool:
                for call in (writer.record, writer.flush):
                    with self.assertRaises(RuntimeError):
                        pool.submit(call).result(timeout=5)
            self.assertEqual(writer.record(), 2)
        with self.assertRaises(RuntimeError):
            writer.record()
        self.assertEqual(run.branches(), {"main": 2})

    def test_stale_writer_cannot_overwrite_committed_tip(self):
        other = _model()
        opt = torch.optim.AdamW(other.parameters(), lr=0.01)
        stale = R.Replay.open(self.path, opt, other.named_parameters())
        _backward(self.model, self.opt)
        self.history.record()
        expected = _bits(_state(self.model, self.opt))
        _backward(other, opt, scale=3.0)
        with self.assertRaises(RuntimeError), stale.async_writer() as writer:
            writer.record()
        self.assertEqual(self.history.head, 1)
        self.assertEqual(_bits(self.history.restore()), expected)

    def test_unrecorded_change_cannot_become_a_new_parent(self):
        with self.assertRaises(RuntimeError), self.history.async_writer() as writer:
            _backward(self.model, self.opt)
            writer.record()
            expected = _bits(_state(self.model, self.opt))
            with torch.no_grad():
                self.model.bias.add_(1.0)
            _backward(self.model, self.opt, bias=False)
            writer.record()
        self.assertEqual(self.history.head, 1)
        self.assertEqual(_bits(self.history.restore()), expected)

    def test_competing_commit_while_writer_is_active(self):
        other_model = _model()
        other_opt = torch.optim.AdamW(other_model.parameters(), lr=0.01)
        other = R.Replay.open(self.path, other_opt, other_model.named_parameters())
        initial = _bits(_state(self.model, self.opt))
        with self.assertRaisesRegex(RuntimeError, "tip"):
            with self.history.async_writer() as writer:
                _backward(other_model, other_opt)
                other.record()
                _backward(self.model, self.opt, scale=2)
                writer.record()
                writer.flush()
        self.assertEqual(_bits(_state(self.model, self.opt)), initial)
        self.assertEqual((self.history.step, self.history.head), (0, 1))
        self.assertEqual(_bits(self.history.restore()), _bits(_state(other_model, other_opt)))


if __name__ == "__main__":
    unittest.main()
