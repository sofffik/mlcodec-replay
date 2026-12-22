"""Bounded single-branch copies and explicitly managed rolling generations."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay import RollingWriter
from mlcodec_replay._store import Store

try:
    import torch
except ImportError:
    torch = None


def contents(directory):
    return {file.relative_to(directory): file.read_bytes() for file in directory.rglob("*") if file.is_file()}


class UnboundRetention(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.path = self.root / "source"
        store = Store(self.path)
        state = {"p": {"w": np.array([1., 2.], np.float32)}}
        opts = '[{"lr":0.1}]'
        previous, _ = store.initialize(8, 1, '["SGD",[[[["p",[2]]],{}]]]', state, opts)
        with store.transaction(write=True) as db:
            for step in range(9, 17):
                state["p"]["w"][0] = step
                previous, _ = store.append(db, "main", step, previous, step, state, opts)
        self.run = R.Replay.open(self.path)

    def test_respects_limits_preserves_source_and_independent_payloads(self):
        original = contents(self.path)
        self.run.restore(9)
        short = self.run.compact(self.root / "copy", keep_last=3)
        self.assertEqual([r["step"] for r in short.verify()], [14, 15, 16])
        budget = sum(len(x) for x in contents(self.root / "copy").values())
        bounded = self.run.compact(self.root / "bounded", max_bytes=budget)
        self.assertLessEqual(bounded.storage()["disk_bytes"], budget)
        self.assertEqual(bounded.restore(16)["p"]["w"][0], 16)
        self.assertEqual([r["step"] for r in bounded.verify()], [14, 15, 16])
        self.assertEqual(self.run.step, 9)
        self.assertEqual(contents(self.path), original)
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            self.run.compact(self.root / "tiny", max_bytes=1)
        self.assertFalse((self.root / "tiny").exists())
        bounded._store._path(bounded._cursor[1], True).write_bytes(b"broken")
        self.assertEqual(contents(self.path), original)

    def test_rejects_overwrites_invalid_limits_and_corrupt_suffixes(self):
        original = contents(self.path)
        for limit in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.run.compact(self.root / "copy", keep_last=limit)
        with self.assertRaises(FileExistsError):
            self.run.compact(self.path)
        with self.assertRaises(ValueError):
            self.run.compact(self.path / "nested")
        with self.assertRaises(ValueError):
            self.run.compact(self.root / "copy", branch="bad")
        with patch("mlcodec_replay._retention.shutil.copyfileobj", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                self.run.compact(self.root / "copy")
        self.assertEqual(contents(self.path), original)
        with self.run._store.transaction(write=True) as db:
            db.execute("UPDATE nodes SET digest=x'00' WHERE id=8")
        with self.assertRaises(R.DecodeError):
            self.run.compact(self.root / "copy")
        self.assertFalse((self.root / "copy").exists())
        self.assertEqual(self.run.compact(self.root / "last", keep_last=1).step, 16)


@unittest.skipIf(torch is None, "PyTorch unavailable")
class TrainingRetention(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.model = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.Dropout(0.2))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, 2)
        self.context = R.TrainingState(self.model, scheduler=self.schedule)

    def create(self, adaptive=False):
        self.run = R.Replay.create(self.root / "original", self.opt, training=self.context,
                                   checkpoint_interval=4, adaptive=adaptive, max_chain_bytes=1000000)
        for _ in range(6):
            self.train(self.run)

    def train(self, run):
        self.opt.zero_grad(set_to_none=True)
        loss = self.model(torch.randn(4, 5)).square().mean()
        loss.backward()
        return run.record(metrics={"loss": loss.item()}, after_step=self.schedule.step)

    def check_state(self, a, b):
        bits = lambda s: {k: {item: val.tobytes() for item, val in v.items()} for k, v in s.items()}
        self.assertEqual(bits(a), bits(b))

    def test_promoted_delta_and_training_context_survive_branch_copy(self):
        self.create(adaptive=True)
        self.run.branch(2, name="other")
        for _ in range(5):
            self.train(self.run)
        self.run.checkout("main")
        original = contents(self.root / "original")
        report = self.run.compact(self.root / "copy", branch="other", keep_last=5)
        self.assertEqual(contents(self.root / "original"), original)
        self.assertEqual(report.branches(), {"main": 7})
        self.assertEqual([r["step"] for r in report.verify()], [3, 4, 5, 6, 7])
        self.assertFalse(report.storage()["estimated"])
        self.assertTrue(report._store.adaptive)
        self.assertEqual(report._store.max_chain_bytes, 1000000)
        self.run.checkout("other")
        for i in range(3, 8):
            self.check_state(report.restore(i), self.run.restore(i))
            self.assertEqual(report.metrics(i), self.run.metrics(i))
        self.check_state(report.what_if(5, lr=0.0125), self.run.what_if(5, lr=0.0125))
        self.train(self.run)
        expected = self.run.restore()
        restarted = R.Replay.resume(self.root / "copy", self.opt, training=self.context)
        self.assertEqual(self.train(restarted), 8)
        self.check_state(restarted.restore(), expected)

    def test_rolling_rotates_only_its_own_copy_and_preserves_trajectory(self):
        self.create()
        self.run.branch(5, name="preserve")
        for _ in range(6):
            self.train(self.run)
        expected = self.run.restore()
        self.run.restore(5)
        self.run.branch(name="fork")
        before = contents(self.root / "original")
        dest = self.root / "rolling"
        with self.run.rolling_writer(dest, keep_last=3) as writer:
            for i in range(6, 12):
                self.assertEqual(self.train(writer), i)
                snapshot = RollingWriter.open(dest)
                self.assertEqual(snapshot.step, i)
                self.assertEqual(len(snapshot.verify()), 3)
                self.assertEqual(len(list(dest.glob("run-*"))), 1)
            self.assertEqual(writer.rotations, 6)
        self.check_state(RollingWriter.open(dest).restore(), expected)
        self.assertEqual(before, contents(self.root / "original"))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            writer.record()

    def test_rolling_byte_limit_and_safe_retries(self):
        self.create()
        dest = self.root / "rolling"
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            self.run.rolling_writer(dest, max_bytes=1)
        self.assertFalse(dest.exists())
        budget = self.run.compact(self.root / "one", keep_last=1).storage()["disk_bytes"] + 4096
        with self.run.rolling_writer(dest, max_bytes=budget) as writer:
            for _ in range(4):
                self.train(writer)
                reader = RollingWriter.open(dest)
                self.assertLessEqual(reader.storage()["disk_bytes"], budget)
                self.assertEqual(reader.step, writer.step)
            self.assertGreater(writer.rotations, 0)
        (dest / "CURRENT").write_text("../source")
        with self.assertRaises(R.DecodeError):
            RollingWriter.open(dest)

    def test_failed_rotation_keeps_committed_update_and_foreign_branches(self):
        self.create()
        dest = self.root / "rolling"
        writer = self.run.rolling_writer(dest, keep_last=1)
        with patch("mlcodec_replay._retention.compact", side_effect=OSError("disk")):
            with self.assertRaisesRegex(RuntimeError, "step 7 committed"):
                self.train(writer)
        self.assertEqual(RollingWriter.open(dest).step, 7)
        writer = RollingWriter.open(dest, self.opt, training=self.context).rolling_writer(
            self.root / "another", max_bytes=10**6)
        reader = R.Replay.open(writer.path)
        reader.branch(name="extra")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.train(writer)
        self.assertIn("extra", reader.branches())


if __name__ == "__main__":
    unittest.main()
