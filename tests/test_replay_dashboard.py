"""Dashboard, scalar metrics and consistency across the optional SQLite tables."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay._dashboard import render, snapshot

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayDashboard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "session"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.model = torch.nn.Linear(2, 1, bias=False)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, 1, gamma=0.5)
        self.training = R.TrainingState(self.model, scheduler=self.schedule)
        self.run = R.Replay.create(self.path, self.opt, training=self.training)
        self.p = self.model.weight

    def train(self):
        self.p.grad = torch.ones_like(self.p)

    def test_scheduler_preview_and_metrics_survive_restore(self):
        self.train()
        self.run.record(metrics={"loss": np.float32(0.5)}, after_step=self.schedule.step)
        after = self.p.detach().numpy().copy()
        self.assertEqual(self.opt.param_groups[0]["lr"], 0.05)
        np.testing.assert_array_equal(self.run.what_if(1, lr=0.1)["p0.0"]["w"], after.ravel())
        self.train()
        with self.run.async_writer() as writer:
            writer.record(metrics={"loss": 0.25}, after_step=self.schedule.step)
        self.assertEqual(self.run.metrics(), {"loss": 0.25})
        self.run.restore(1)
        self.assertEqual(self.schedule.last_epoch, 1)
        self.assertEqual(self.opt.param_groups[0]["lr"], 0.05)
        self.assertEqual(self.run.metrics(), {"loss": 0.5})
        self.assertEqual(self.run.metrics(0), {})
        self.assertEqual(snapshot(self.run)["nodes"][2]["lr"], 0.1)
        self.assertEqual(self.run.step, 1)

    def test_validate_before_update_and_protect_committed_context(self):
        before = self.p.detach().clone()
        self.train()
        for bad in ({"": 1.0}, {"loss": float("nan")}, {"acc": True}, {"name": "test"}, []):
            with self.assertRaises((TypeError, ValueError)):
                self.run.record(metrics=bad)
        with self.assertRaises(TypeError):
            self.run.record(after_step=17)
        self.assertTrue(torch.equal(before, self.p))
        with patch("mlcodec_replay._history.save_annotation", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                self.run.record(metrics={"loss": 1}, after_step=self.schedule.step)
        self.assertTrue(torch.equal(before, self.p))
        self.assertEqual(self.schedule.last_epoch, 0)
        self.assertEqual(self.run.head, 0)
        self.train()
        self.run.record(metrics={"loss": 2})
        untracked = R.Replay.open(self.path, self.opt)
        with self.assertRaisesRegex(RuntimeError, "TrainingState"):
            untracked.record()
        with self.run._store.transaction(write=True) as db:
            db.execute("DELETE FROM annotations WHERE node=2")
        reader = R.Replay.open(self.path)
        self.assertFalse(reader.verify()[-1]["valid"])
        self.assertEqual(R.Replay.resume(self.path).step, 0)

    def test_untrusted_labels_and_shared_nodes(self):
        name = '</script><script>alert("unsafe")</script>'
        self.train()
        self.run.record(metrics={name: 3.0})
        self.run.branch(name=name)
        reader = R.Replay.open(self.path)
        summary = snapshot(reader, verify=True)
        self.assertEqual(len(summary["nodes"]), 2)
        self.assertEqual(summary["parameters"], 2)
        self.assertEqual(len(summary["branches"]), 2)
        self.assertTrue(all(n["context"] for n in summary["nodes"].values()))
        self.assertEqual(summary["nodes"][2]["metrics"][name], 3.0)
        self.assertNotIn("training", summary["nodes"][2])
        dest = self.root / "report.html"
        self.assertEqual(reader.dashboard(dest, verify=True), dest)
        page = dest.read_text(encoding="utf-8")
        self.assertEqual(page.count("</script>"), 1)
        self.assertNotIn(name, page)
        self.assertIn("const live=false", page)
        self.assertIn("const live=true", render(reader, live=True))
        self.assertNotIn("MLTRAIN1", page)
        with self.assertRaises(FileExistsError):
            reader.dashboard(dest)

    def test_trials_survive_reopen_and_rollback(self):
        result = self.run.optimize(
            0, search_space={"lr": [0.01, 0.02]}, horizon=1,
            train_step=lambda n: self.train(), evaluate=lambda: self.p.square().mean().item())
        self.run.checkout(result.best_branch)
        backup = self.run.rollback()
        summary = snapshot(R.Replay.open(self.path), verify=True)
        self.assertEqual(len(summary["trials"]), 2)
        best = min(summary["trials"], key=lambda t: t["score"])
        self.assertEqual(best["branch"], backup)
        self.assertEqual(best["score"], result.best_score)
        self.assertEqual(best["params"], result.best_params)


if __name__ == "__main__":
    unittest.main()
