"""Exercise bounded training recovery with real PyTorch updates and SQLite branches."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay._guard import TrainingGuard, events

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayGuard(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "history"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.p = torch.nn.Parameter(torch.tensor([1., 2.]))
        self.opt = torch.optim.AdamW([self.p], lr=0.1, weight_decay=0.01)
        self.run = R.Replay.create(self.path, self.opt)
        self.group = self.opt.param_groups[0]

    def attempt(self, guard, value=1., **metrics):
        self.p.grad = torch.full_like(self.p, value)
        return guard.record(metrics=metrics)

    def test_loss_spike_rewinds_to_pre_update_best_and_survives_reopen(self):
        guard = self.run.guard(spike_factor=2.)
        self.assertEqual(self.run.events(), [])
        self.assertEqual(self.attempt(guard, loss=3., val_loss=3.), (True, 1, "main", None))
        saved = self.p.detach().clone()
        self.attempt(guard, loss=2., val_loss=1.)
        self.attempt(guard, loss=2., val_loss=2.)
        main = self.p.detach().clone()
        result = self.attempt(guard, loss=5., val_loss=1.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "loss_spike")
        self.assertEqual(result.step, 1)
        self.assertEqual(self.run.branches(), {"main": 3, result.branch: 1})
        self.assertEqual(self.run.name, result.branch)
        self.assertTrue(torch.equal(self.p, saved))
        self.assertIsNone(self.p.grad)
        self.assertEqual(self.group["lr"], 0.05)
        np.testing.assert_array_equal(R.Replay.open(self.path).restore()["p0.0"]["w"], main.numpy())
        reader = R.Replay.open(self.path)
        event, = reader.events()
        self.assertEqual((event["attempted_step"], event["source"], event["step"]), (4, "main", 1))
        self.assertEqual((event["branch"], event["action"]), (result.branch, "fork"))
        self.assertEqual(event["learning_rates"], [0.05])
        self.assertTrue(all(r["valid"] for r in reader.verify()))
        resumed = R.Replay.resume(self.path, self.opt, branch=result.branch)
        again = TrainingGuard(resumed)
        self.assertEqual(self.group["lr"], 0.05)
        self.assertTrue(self.attempt(again, loss=2.).accepted)
        self.assertEqual(resumed.metrics(), {"loss": 2.})
        self.assertEqual(resumed.branches(), {"main": 3, result.branch: 2})

    def test_bounded_rejections_before_optimizer(self):
        guard = TrainingGuard(self.run, max_grad_norm=2., max_recoveries=3)
        original = self.p.detach().clone()
        with patch.object(self.opt, "step", side_effect=AssertionError("optimizer called")):
            self.assertEqual(self.attempt(guard, loss=float("nan")).reason, "nonfinite_metric")
            self.assertEqual(self.attempt(guard, value=float("inf")).reason, "nonfinite_gradient")
            self.assertEqual(self.attempt(guard, value=1.5).reason, "gradient_norm")
            self.assertEqual(self.group["lr"], 0.0125)
            with self.assertRaisesRegex(RuntimeError, "budget"):
                self.attempt(guard, loss=float("-inf"))
            with self.assertRaisesRegex(RuntimeError, "guard stopped"):
                self.attempt(guard)
        self.assertEqual(self.run.step, 0)
        self.assertEqual(len(self.run.branches()), 4)
        self.assertTrue(torch.equal(original, self.p))
        self.assertEqual([e["action"] for e in events(self.run)], ["fork"] * 3 + ["stop"])

    def test_rejection_at_floor_cannot_raise_a_low_lr(self):
        guard = TrainingGuard(self.run, min_lr=0.08)
        self.attempt(guard, loss=float("inf"))
        self.assertEqual(self.group["lr"], 0.08)
        with self.assertRaisesRegex(RuntimeError, "floor"):
            self.attempt(guard, loss=float("inf"))
        self.assertEqual(len(self.run.branches()), 2)
        self.assertEqual(self.group["lr"], 0.08)

    def test_adapted_settings_and_guard_budget_survive_resume(self):
        config = dict(patience=1, weight_decay_factor=2.0, max_recoveries=1)
        guard = self.run.guard(**config)
        self.attempt(guard, loss=1., val_loss=0.5)
        failed = self.attempt(guard, loss=0.9, val_loss=0.6)
        self.assertEqual((failed.step, failed.reason), (0, "overfit"))
        self.assertEqual(self.group["weight_decay"], 0.02)
        run = R.Replay.resume(self.path, self.opt, branch=failed.branch)
        guard = run.guard(**config)
        self.assertEqual((self.group["lr"], self.group["weight_decay"]), (0.05, 0.02))
        self.attempt(guard, loss=1., val_loss=0.5)
        run = R.Replay.resume(self.path, self.opt, branch=failed.branch)
        guard = run.guard(**config)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            self.attempt(guard, loss=1., val_loss=float("inf"))
        self.assertEqual(len(run.branches()), 2)
        self.assertEqual((self.group["lr"], self.group["weight_decay"]), (0.05, 0.02))
        self.assertEqual([e["recoveries"] for e in run.events()], [1, 1])

    def test_nonfinite_moment_is_not_committed_even_with_finite_parameters(self):
        guard = TrainingGuard(self.run)
        self.attempt(guard)
        p = self.p.detach().clone()
        moment = self.opt.state[self.p]["exp_avg_sq"].clone()
        bad = self.attempt(guard, 1e30, loss=1.)
        self.assertEqual(bad.reason, "nonfinite_state")
        self.assertEqual(bad.step, 1)
        self.assertTrue(torch.equal(self.p, p))
        self.assertTrue(torch.equal(self.opt.state[self.p]["exp_avg_sq"], moment))
        self.assertEqual(self.run.branches()["main"], 1)
        self.assertEqual(self.attempt(guard).step, 2)

    def test_patience_uses_only_observed_validation_and_distinguishes_overfit(self):
        guard = TrainingGuard(self.run, validation="mse", patience=2,
                              weight_decay_factor=2., max_weight_decay=0.015)
        self.attempt(guard, loss=3., mse=0.5)
        self.attempt(guard, loss=2.)
        self.assertTrue(self.attempt(guard, loss=2., mse=0.6).accepted)
        msg = self.attempt(guard, loss=1., mse=0.7)
        self.assertEqual((msg.reason, msg.step), ("overfit", 0))
        self.assertEqual(self.group["weight_decay"], 0.015)
        self.assertTrue(self.attempt(guard, loss=3., mse=0.5).accepted)
        self.assertTrue(self.attempt(guard, loss=3., mse=0.5).accepted)
        self.assertEqual(self.attempt(guard, loss=3., mse=0.5).reason, "plateau")

    def test_transactional_retry_of_buffers_rng_and_scheduler(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(0.2),
                                    torch.nn.Linear(2, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.1)
        history = R.Replay.create(self.path.parent / "tracked", opt,
                                  training=R.TrainingState(model, scheduler=scheduler))
        guard = TrainingGuard(history)
        x = torch.rand(5, 2)
        y = model(x)
        y.sum().backward()
        for p in model.parameters():
            p.grad.fill_(1e30)
        msg = guard.record(metrics={"loss": 1.}, after_step=scheduler.step)
        self.assertEqual(msg.reason, "nonfinite_state")
        self.assertEqual((scheduler.last_epoch, model[0].num_batches_tracked.item()), (0, 0))
        self.assertEqual(opt.param_groups[0]["lr"], 0.05)
        self.assertTrue(torch.equal(x, torch.rand(5, 2)))
        new = model(x)
        self.assertTrue(torch.equal(y, new))
        new.sum().backward()
        self.assertTrue(guard.record(metrics={"loss": 1.}, after_step=scheduler.step).accepted)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.005)
        self.assertEqual(scheduler.last_epoch, 1)

    def test_storage_or_user_errors_do_not_consume_guard_budget(self):
        guard = TrainingGuard(self.run, validation=None, patience=1)
        with patch.object(self.run._store, "append", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                self.attempt(guard, loss=0.1)
        self.p.grad = torch.ones_like(self.p)
        with self.assertRaisesRegex(TypeError, "after_step"):
            guard.record(after_step=123)
        with self.assertRaisesRegex(ZeroDivisionError, "division"):
            guard.record(metrics={"loss": 0.1}, after_step=lambda: 1 / 0)
        self.assertTrue(self.attempt(guard, loss=2.).accepted)
        self.assertEqual(events(self.run), [])
        self.assertEqual(self.attempt(guard, loss=2.).reason, "plateau")
        self.assertTrue(self.attempt(guard, loss=2.).accepted)

    def test_training_loop_replays_after_fault_and_rejects_double_step(self):
        calls = []

        def step(number):
            calls.append(number)
            self.p.grad = torch.full_like(self.p, float("inf") if len(calls) == 2 else 1.)
            return {"loss": 1.}

        guard = self.run.guard()
        self.assertEqual(guard.train_until(4, step), 4)
        self.assertEqual(calls, [1, 2, 2, 3, 4])
        self.assertEqual(self.run.events()[0]["reason"], "nonfinite_gradient")
        self.assertEqual(self.run.branches()["main"], 1)
        self.assertEqual(self.group["lr"], 0.05)
        with self.assertRaisesRegex(RuntimeError, "Replay owns"):
            guard.train_until(5, lambda number: self.opt.step())
        self.assertEqual(self.run.head, 4)

    def test_nonfinite_buffer_rewinds_with_model(self):
        model = torch.nn.Linear(2, 1)
        model.register_buffer("counter", torch.tensor(1.))
        opt = torch.optim.AdamW(model.parameters())
        run = R.Replay.create(self.path.parent / "buffers", opt, training=R.TrainingState(model))
        guard = run.guard()
        model.counter.fill_(float("nan"))
        model.weight.grad = torch.ones_like(model.weight)
        result = guard.record()
        self.assertEqual(result.reason, "nonfinite_state")
        self.assertEqual(model.counter.item(), 1.)
        self.assertEqual(run.head, 0)

    def test_unknown_writer_and_invalid_policy(self):
        for options in ({"lr_factor": 1}, {"spike_factor": 0}, {"max_grad_norm": float("nan")},
                        {"max_recoveries": False}, {"max_weight_decay": -1}, {"patience": 0},
                        {"validation": "loss"}, {"loss": None}, {"min_delta": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TrainingGuard(self.run, **options)
        with self.assertRaisesRegex(RuntimeError, "optimizer"):
            TrainingGuard(R.Replay.open(self.path))
        guard = TrainingGuard(self.run)
        with self.run.async_writer():
            with self.assertRaisesRegex(RuntimeError, "async_writer"):
                self.attempt(guard)
        with self.assertRaises(ValueError):
            guard.record(metrics={"a": True})
        self.run.branch()
        with self.assertRaisesRegex(RuntimeError, "moved"):
            self.attempt(guard, loss=float("nan"))
        self.assertEqual(events(self.run), [])


if __name__ == "__main__":
    unittest.main()
