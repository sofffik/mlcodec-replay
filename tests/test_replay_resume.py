"""One-pass verification and non-destructive automatic resume on CPU."""
import sqlite3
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


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayResume(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "history"
        self.p, self.opt = self.optimizer()
        self.run = R.Replay.create(self.path, self.opt, start_step=10, checkpoint_interval=3)

    @staticmethod
    def optimizer():
        p = torch.nn.Parameter(torch.tensor([0.5, 0.25], dtype=torch.float32))
        return p, torch.optim.AdamW([p], lr=0.01)

    def train(self, n):
        for _ in range(n):
            self.p.grad = torch.ones_like(self.p)
            self.run.record()

    def test_healthy_resume_named_branch_and_continue_exactly(self):
        self.train(2)
        self.run.branch(name="trial")
        self.opt.param_groups[0]["lr"] = 0.2
        self.train(3)
        self.run.restore(11)
        before = self.p.detach().clone()
        self.assertEqual(self.run.verify(branch="main"),
                         [dict(step=i, valid=True, reason=None) for i in range(10, 13)])
        self.assertTrue(torch.equal(before, self.p))
        self.assertEqual((self.run.name, self.run.step), ("trial", 11))
        with self.assertRaisesRegex(ValueError, "unknown branch"):
            self.run.verify(branch="missing")

        p, opt = self.optimizer()
        resumed = R.Replay.resume(self.path, opt, branch="trial")
        self.assertEqual(resumed.recovery, ("trial", "trial", 15, 15, None))
        self.assertEqual(opt.param_groups[0]["lr"], 0.2)
        self.run.restore()
        self.p.grad = torch.ones_like(self.p)
        self.opt.step()
        p.grad = torch.ones_like(p)
        self.assertEqual(resumed.record(), 16)
        self.assertTrue(torch.equal(self.p, p))
        for key, x in self.opt.state[self.p].items():
            self.assertTrue(torch.equal(x, opt.state[p][key]))

    def test_each_digest_checked_once_and_new_base_can_restart_chain(self):
        self.train(4)
        before = self.p.detach().clone()
        self.train(1)
        with self.run._store.transaction(write=True) as db:
            db.execute("UPDATE nodes SET digest=x'00' WHERE id=2")
        self.run._store._path(6, False).unlink()
        reader = R.Replay.open(self.path)
        report = reader.verify()
        self.assertEqual([r["valid"] for r in report], [True, False, False, True, True, False])
        self.assertIn("checksum", report[1]["reason"])
        self.assertIn("15", report[5]["reason"])
        self.assertEqual(reader.step, 15)
        p, opt = self.optimizer()
        decode = _store.Store._decode
        with patch.object(_store.Store, "_decode", autospec=True, side_effect=decode) as calls:
            resumed = R.Replay.resume(self.path, opt)
        self.assertEqual([call.args[2][0] for call in calls.call_args_list], [10, 11, 13, 14, 15])
        self.assertTrue(torch.equal(p, before))
        self.assertTrue(resumed.name.startswith("recovery-"))
        self.assertEqual(resumed.recovery, ("main", resumed.name, 15, 14, report[5]["reason"]))
        self.assertEqual(resumed.branches(), {"main": 15, resumed.name: 14})
        p.grad = torch.ones_like(p)
        self.assertEqual(resumed.record(), 15)
        self.assertTrue(torch.equal(p, self.p))
        self.assertEqual(reader.verify(), report)

    def test_broken_parent_or_anchor_rejects_otherwise_decodable_tip(self):
        self.train(2)
        with self.run._store.transaction(write=True) as db:
            db.execute("UPDATE nodes SET parent=1 WHERE id=3")
        self.assertIn("parent", self.run.verify()[-1]["reason"])
        with self.run._store.transaction(write=True) as db:
            db.execute("UPDATE nodes SET parent=2,base=11 WHERE id=3")
        self.assertFalse(self.run.verify()[-1]["valid"])
        with patch.object(R.Replay, "_select", side_effect=ValueError("incompatible training state")):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                R.Replay.resume(self.path, self.opt)
        self.assertEqual(self.run.branches(), {"main": 12})
        self.assertEqual(R.Replay.resume(self.path, self.opt).step, 11)

    def test_large_gap_is_reported_once(self):
        self.train(2)
        with self.run._store.transaction(write=True) as db:
            db.execute("UPDATE history SET step=? WHERE step=12", (2**62,))
        report = self.run.verify()
        self.assertEqual([r["step"] for r in report], [10, 11, 12, 2**62])
        self.assertIn("missing", report[2]["reason"])
        self.assertEqual(R.Replay.resume(self.path, self.opt).step, 11)

    def test_dangling_references_on_both_sides_of_healthy_base(self):
        self.train(4)
        # Simulate a broken index outside the normal foreign-key checks.
        db = sqlite3.connect(self.run._store.index)
        self.addCleanup(db.close)
        with db:
            db.execute("DELETE FROM nodes WHERE id IN (2,5)")
        report = self.run.verify()
        self.assertEqual([r["valid"] for r in report], [True, False, False, True, False])
        self.assertIn("missing node", report[-1]["reason"])
        resumed = R.Replay.resume(self.path, self.opt)
        self.assertEqual(resumed.step, 13)
        self.p.grad = torch.ones_like(self.p)
        self.assertEqual(resumed.record(), 14)
        self.assertEqual(self.run.verify(), report)

    def test_nonfinite_adam_moment_rejected_even_with_finite_weights(self):
        self.train(1)
        self.p.grad = torch.full_like(self.p, 1e30)
        self.run.record()
        self.assertTrue(torch.isfinite(self.p).all())
        self.assertFalse(torch.isfinite(self.opt.state[self.p]["exp_avg_sq"]).all())
        resumed = R.Replay.resume(self.path, self.opt)
        self.assertEqual(resumed.step, 11)
        self.assertIn("non-finite", resumed.recovery.reason)
        self.assertTrue(torch.isfinite(self.opt.state[self.p]["exp_avg_sq"]).all())

    def test_bad_training_blob_does_not_poison_next_independent_blob(self):
        path = self.path.parent / "training"
        with torch.random.fork_rng(devices=[]):
            model = torch.nn.Linear(2, 1, bias=False).float()
            model.register_buffer("seen", torch.tensor(0))
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            context = R.TrainingState(model)
            run = R.Replay.create(path, opt, training=context)
            for _ in range(3):
                model.seen.add_(1)
                model.weight.grad = torch.ones_like(model.weight)
                run.record()
            with run._store.transaction(write=True) as db:
                db.execute("UPDATE annotations SET training=x'00' WHERE node=2")
                db.execute("DELETE FROM annotations WHERE node=4")
            self.assertEqual([r["valid"] for r in run.verify()], [True, False, True, False])
            self.assertEqual(model.seen.item(), 3)
            resumed = R.Replay.resume(path, opt, training=context)
            self.assertEqual((resumed.step, model.seen.item()), (2, 2))

    def test_all_invalid_or_layout_mismatch_leaves_optimizer_untouched(self):
        self.train(1)
        self.run._store._path(1, True).write_bytes(b"broken base")
        before = self.p.detach().clone()
        with self.assertRaisesRegex(R.DecodeError, "no recoverable step"):
            R.Replay.resume(self.path, self.opt)
        with self.assertRaisesRegex(ValueError, "optimizer"):
            R.Replay.resume(self.path, torch.optim.SGD([self.p], lr=0.1))
        self.assertTrue(torch.equal(self.p, before))
        self.assertEqual(self.run.branches(), {"main": 11})


if __name__ == "__main__":
    unittest.main()
