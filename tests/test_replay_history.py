"""Train, rewind, fork and resume a real CPU optimizer. Run directly or with pytest."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay import _store

try:
    import torch
except ImportError:
    torch = None


def _model():
    model = torch.nn.Linear(3, 2, dtype=torch.float32)
    with torch.no_grad():
        model.weight.fill_(0.25)
        model.bias.fill_(0.5)
    return model


def _backward(model, opt, scale=1.0, bias=True):
    opt.zero_grad(set_to_none=True)
    x = torch.tensor([[1, 2, 3]], dtype=torch.float32) * scale
    prediction = model(x) if bias else torch.nn.functional.linear(x, model.weight)
    prediction.square().mean().backward()


def _state(model, opt):
    return R.TorchStepRecorder(opt, model.named_parameters()).state()


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayHistory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "history"
        self.model = _model()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.h = R.Replay.create(self.path, self.opt, self.model.named_parameters(), checkpoint_interval=2)

    def assertState(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for name, parts in expected.items():
            self.assertEqual(actual[name].keys(), parts.keys())
            for key, x in parts.items():
                y = actual[name][key]
                self.assertEqual((x.shape, x.dtype, x.tobytes()), (y.shape, y.dtype, y.tobytes()), (name, key))

    def record(self, step, **kwargs):
        _backward(self.model, self.opt, **kwargs)
        self.assertEqual(self.h.record(), step)
        self.assertEqual((self.h.head, self.h.step), (step, step))
        return _state(self.model, self.opt)

    def test_profile_covers_serial_parallel_and_checkpoint_records(self):
        phases = {"preflight", "capture", "verify", "update_snapshot", "prepare",
                  "encode", "checksum_outside_encode", "write", "commit"}
        for threads in (1, 2):
            with self.subTest(threads=threads), patch.object(_store, "_PARALLEL_BYTES", 0):
                model = _model()
                opt = torch.optim.AdamW(model.parameters(), lr=0.01)
                path = self.path.parent / ("profile-%d" % threads)
                run = R.Replay.create(path, opt, model.named_parameters(),
                                      threads=threads, checkpoint_interval=2)
                self.assertIsNone(run.last_record_ms)
                for step in (1, 2):
                    _backward(model, opt)
                    self.assertEqual(run.record(profile=True), step)
                    report = run.last_record_ms
                    self.assertEqual(set(report), phases | {"total"})
                    self.assertTrue(all(t >= 0 for t in report.values()))
                    self.assertAlmostEqual(sum(report[k] for k in phases), report["total"])
                    if step == 2:
                        self.assertEqual(report["encode"], 0)
                    reader = R.Replay.open(path)
                    self.assertIsNone(reader.last_record_ms)
                    self.assertState(reader.restore(step), _state(model, opt))
                _backward(model, opt)
                self.assertEqual(run.record(), 3)
                self.assertIsNone(run.last_record_ms)

    def test_failed_profile_clears_report_and_restores_state(self):
        _backward(self.model, self.opt)
        self.h.record(profile=True)
        self.assertIsNotNone(self.h.last_record_ms)
        before = _state(self.model, self.opt)
        _backward(self.model, self.opt)
        with patch("mlcodec_replay._step.os.replace", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.h.record(profile=True)
        self.assertIsNone(self.h.last_record_ms)
        self.assertEqual((self.h.step, self.h.head), (1, 1))
        self.assertState(_state(self.model, self.opt), before)

    def test_restore_from_intermediate_checkpoint_and_continue(self):
        initial = _state(self.model, self.opt)
        one = self.record(1, bias=False)
        self.opt.param_groups[0]["lr"] = 0.002
        two = self.record(2)
        three = self.record(3)
        self.assertEqual((three["weight"]["step"].item(), three["bias"]["step"].item()), (3, 2))

        for step, expected in enumerate((initial, one, two, three)):
            self.assertState(self.h.restore(step=step), expected)
            self.assertState(_state(self.model, self.opt), expected)
            self.assertEqual(self.opt.param_groups[0]["lr"], 0.01 if step < 2 else 0.002)
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            self.assertEqual((self.h.step, self.h.head), (step, 3))

        fresh = _model()
        opt = torch.optim.AdamW(fresh.parameters(), lr=0.99)
        reopened = R.Replay.open(self.path, opt, fresh.named_parameters())
        self.assertState(_state(fresh, opt), three)
        _backward(self.model, self.opt)
        self.opt.step()  # independent next update on the original optimizer
        _backward(fresh, opt)
        self.assertEqual(reopened.record(), 4)
        self.assertState(_state(fresh, opt), _state(self.model, self.opt))

    def test_diff_and_inspection_do_not_change_training(self):
        one = self.record(1, bias=False)
        two = self.record(2)
        self.h.restore(step=1)
        report = self.h.diff(0, 1)
        self.assertEqual((report["parameters"], report["changed"]), (8, 6))
        self.assertEqual(report["tensors"]["bias"]["w"]["changed"], 0)
        self.assertEqual(report["tensors"]["weight"]["m"]["status"], "added")
        self.assertEqual((self.h.name, self.h.step, self.h.head), ("main", 1, 2))
        self.assertState(_state(self.model, self.opt), one)
        _backward(self.model, self.opt)
        with self.assertRaises(RuntimeError):
            self.h.record()
        self.assertState(_state(self.model, self.opt), one)
        self.assertState(self.h.restore(), two)

        reader = R.Replay.open(self.path)
        self.assertState(reader.restore(step=1), one)
        self.assertEqual(reader.diff(0, 1), report)
        with self.assertRaises(RuntimeError):
            reader.record()

    def test_fork_preserves_parent_and_compares_two_versions(self):
        one = self.record(1)
        original = self.record(2)
        self.assertEqual(self.h.branch(step=1, name="low-lr"), "low-lr")
        self.assertEqual((self.h.name, self.h.step, self.h.head), ("low-lr", 1, 1))
        self.assertState(_state(self.model, self.opt), one)
        self.opt.param_groups[0]["lr"] = 0.0001
        alternative = self.record(2)
        self.assertGreater(self.h.diff(2, 2, other_branch="main")["changed"], 0)
        self.assertEqual(self.h.diff(1, 1, other_branch="main")["changed"], 0)
        self.assertState(_state(self.model, self.opt), alternative)
        self.h.checkout("main")
        self.assertState(_state(self.model, self.opt), original)
        self.assertEqual(self.opt.param_groups[0]["lr"], 0.01)
        self.assertEqual(self.h.branches(), {"main": 2, "low-lr": 2})
        self.assertState(R.Replay.open(self.path, branch="low-lr").restore(), alternative)
        with self.assertRaises(ValueError):
            self.h.branch(step=0, name="low-lr")
        self.assertState(_state(self.model, self.opt), original)

    def test_diff_reads_shared_steps_once_and_validates_both_branches(self):
        self.h = R.Replay.create(self.path.parent / "shared", self.opt,
                                 self.model.named_parameters(), checkpoint_interval=0)
        for i in range(1, 5):
            self.record(i)
        self.h.branch(3, "fork")
        self.record(4, scale=4.0)
        for a, b, other, expected in ((4, 4, "main", 5), (3, 3, "main", 3),
                                      (4, 3, "fork", 4), (3, 4, "fork", 4)):
            with patch.object(_store, "load_step", wraps=R.load_step) as steps, \
                    patch.object(_store, "load_base", wraps=R.load_base) as bases:
                report = self.h.diff(a, b, other_branch=other)
                self.assertEqual((bases.call_count, steps.call_count), (1, expected))
                self.assertEqual(report["changed"] == 0, a == b == 3)
        self.assertEqual((self.h.name, self.h.step), ("fork", 4))
        with self.h._store.transaction(write=True) as db:
            db.execute("DELETE FROM history WHERE branch='main' AND step=2")
        with self.assertRaises(R.DecodeError):
            self.h.diff(4, 4, other_branch="main")
        self.assertEqual(self.h.diff(3, 3)["changed"], 0)

    def test_diff_checks_digest_on_shorter_chain(self):
        self.record(1)
        with self.h._store.transaction(write=True) as db:
            db.execute("UPDATE nodes SET digest=x'00' WHERE id=(SELECT node FROM history WHERE step=0)")
        for pair in ((0, 1), (1, 0)):
            with self.assertRaisesRegex(R.DecodeError, "checksum"):
                self.h.diff(*pair)

    def test_parallel_checksum_failure_preserves_live_state_and_history(self):
        self.h = R.Replay.create(self.path.parent / "parallel", self.opt,
                                 self.model.named_parameters(), threads=2)
        before = _state(self.model, self.opt)
        _backward(self.model, self.opt)
        with patch.object(_store, "_PARALLEL_BYTES", 0):
            with patch.object(_store, "fingerprint", side_effect=OSError("checksum failed")):
                with self.assertRaisesRegex(OSError, "checksum failed"):
                    self.h.record()
            self.assertEqual((self.h.head, self.h.step), (0, 0))
            self.assertState(_state(self.model, self.opt), before)
            self.assertFalse(list((self.path.parent / "parallel").rglob("*.mlrs")))
            one = self.record(1)
            self.assertState(self.h.restore(1), one)

    def test_single_thread_never_starts_checksum_worker(self):
        self.h = R.Replay.create(self.path.parent / "serial", self.opt,
                                 self.model.named_parameters(), threads=1)
        with patch.object(_store, "_PARALLEL_BYTES", 0), \
                patch.object(_store, "ThreadPoolExecutor", side_effect=AssertionError):
            one = self.record(1)
            self.assertState(self.h.restore(1), one)

    def test_rollback_keeps_every_tip_after_reusing_step_numbers(self):
        one = self.record(1)
        two = self.record(2)
        three = self.record(3)
        old = self.h.rollback()
        self.assertEqual((self.h.name, self.h.step, self.h.head), ("main", 2, 2))
        self.assertState(_state(self.model, self.opt), two)
        second = self.h.rollback(step=1)
        self.assertNotEqual(old, second)
        self.assertState(_state(self.model, self.opt), one)
        new = self.record(2, scale=3.0)
        self.assertGreater(self.h.diff(2, 2, other_branch=second)["changed"], 0)
        for name, expected in (("main", new), (old, three), (second, two)):
            self.assertState(R.Replay.open(self.path, branch=name).restore(), expected)

    def test_nonzero_start_and_sgd_momentum(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=0.05, momentum=0.9)
        h = R.Replay.create(self.path.parent / "sgd", opt, self.model.named_parameters(), start_step=14999)
        for step in (15000, 15001):
            _backward(self.model, opt)
            self.assertEqual(h.record(), step)
            if step == 15000:
                previous = _state(self.model, opt)
        self.assertGreater(h.diff(15000, 15001)["tensors"]["weight"]["buf"]["changed"], 0)
        for invalid in (14998, 15002):
            with self.assertRaises(ValueError):
                h.restore(step=invalid)
        branch = h.branch(step=15000)
        self.assertNotEqual(branch, "main")
        self.assertState(_state(self.model, opt), previous)

    def test_corrupt_step_does_not_partially_apply(self):
        self.record(1)
        self.h.restore(step=0)
        initial = _state(self.model, self.opt)
        path, = self.path.rglob("*.mlrs")
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(R.DecodeError):
            self.h.restore(step=1)
        self.assertState(_state(self.model, self.opt), initial)
        self.assertEqual((self.h.step, self.h.head), (0, 1))

    def test_failed_write_recovers_live_state_and_allows_retry(self):
        one = self.record(1)
        _backward(self.model, self.opt)
        with patch("mlcodec_replay._step.os.replace", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                self.h.record()
        self.assertState(_state(self.model, self.opt), one)
        self.assertEqual((self.h.step, self.h.head), (1, 1))
        self.assertState(R.Replay.open(self.path).restore(), one)
        two = self.record(2)
        self.assertState(R.Replay.open(self.path).restore(), two)

    def test_create_retry_and_unrecorded_updates(self):
        retry = self.path.parent / "retry"
        with patch("mlcodec_replay._step.os.replace", side_effect=OSError("out of space")):
            with self.assertRaises(OSError):
                R.Replay.create(retry, self.opt)
        retry_history = R.Replay.create(retry, self.opt)
        with self.assertRaises(FileExistsError):
            R.Replay.create(retry, self.opt)
        with self.assertRaises(RuntimeError):
            retry_history.record()
        with torch.no_grad():
            self.model.bias.add_(1.0)
        _backward(self.model, self.opt, bias=False)
        with self.assertRaisesRegex(RuntimeError, "unrecorded"):
            retry_history.record()
        self.assertEqual(retry_history.head, 0)

    def test_failed_restore_cannot_rewrite_history_and_later_base_survives(self):
        self.record(1)
        early, = self.path.rglob("*.mlrs")
        self.record(2)
        three = self.record(3)
        early.unlink()
        with self.assertRaises(R.DecodeError):
            self.h.rollback(step=1)
        self.assertEqual(self.h.branches(), {"main": 3})
        self.assertState(self.h.restore(3), three)
        self.assertState(_state(self.model, self.opt), three)

    def test_reject_changed_adam_weight_decay_before_training(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=0.01)
        h = R.Replay.create(self.path.parent / "adam", opt)
        _backward(self.model, opt)
        before = _state(self.model, opt)
        opt.param_groups[0]["weight_decay"] = 0.1
        with self.assertRaises(ValueError):
            h.record()
        self.assertEqual(h.head, 0)
        h.restore()
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.0)
        self.assertState(_state(self.model, opt), before)

    def test_stale_writer_cannot_overwrite_another_update(self):
        fresh = _model()
        opt = torch.optim.AdamW(fresh.parameters(), lr=0.01)
        stale = R.Replay.open(self.path, opt, fresh.named_parameters())
        before = _state(fresh, opt)
        one = self.record(1)
        _backward(fresh, opt, scale=3.0)
        with self.assertRaises(RuntimeError):
            stale.record()
        self.assertState(_state(fresh, opt), before)
        self.assertState(R.Replay.open(self.path).restore(), one)

    def test_reopen_validates_parameter_names_and_original_shapes_before_copy(self):
        self.record(1)
        for change_shape in (False, True):
            fresh = _model()
            if change_shape:
                fresh.weight = torch.nn.Parameter(fresh.weight.detach().reshape(3, 2))
            opt = torch.optim.AdamW(fresh.parameters(), lr=0.1)
            names = fresh.named_parameters() if change_shape else [("w", fresh.weight), ("bias", fresh.bias)]
            initial = _state(fresh, opt)
            with self.assertRaises(ValueError):
                R.Replay.open(self.path, opt, names)
            self.assertState(_state(fresh, opt), initial)
            self.assertEqual(opt.param_groups[0]["lr"], 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_reading_without_pytorch_with_any_device(tmp_path):
    """Asking for the GPU where PyTorch is missing warns, and the CPU gives the same state."""
    import subprocess
    import sys
    p = torch.nn.Parameter(torch.ones(50))
    opt = torch.optim.AdamW([p])
    run = R.Replay.create(tmp_path / "run", opt, level="adaptive")
    for _ in range(3):
        p.grad = torch.ones(50)
        run.record()
    code = """
import sys, warnings
sys.modules["torch"] = None
import mlcodec_replay as R
run = R.Replay.open(sys.argv[1])
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    a, b = run.restore(3, device="cuda"), run.restore(3, device="cpu")
assert len(seen) == 1 and all((a[n][k] == b[n][k]).all() for n in b for k in b[n])
"""
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "run")], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-1500:]
