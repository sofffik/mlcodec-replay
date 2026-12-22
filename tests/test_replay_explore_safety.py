"""Explore must isolate experiments and release the training handle on every exit."""
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, _backward, _model, _state, torch
from mlcodec_replay._store import fingerprint


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ExploreSafety(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history"
        self.model = _model()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.run = R.Replay.create(self.path, self.opt, self.model.named_parameters())
        _backward(self.model, self.opt)
        self.run.record()

    def compare(self, **options):
        args = dict(step=1, horizon=2, learning_rates=[0.02, 0.03],
                    train_step=lambda i: _backward(self.model, self.opt, scale=i),
                    evaluate=lambda: self.model.weight.sum())
        args.update(options)
        return self.run.explore(**args)

    def live(self):
        return fingerprint(_state(self.model, self.opt))

    def test_reject_bad_arguments_before_creating_any_children(self):
        before = self.live()
        options = [dict(learning_rates=x) for x in
                   ([], [True], [0.2, 0.2], [-1], ["1"], [float("inf")], [float("nan")])]
        options += [dict(horizon=x) for x in (True, -1, 0, 1.5, 2**63 - 1)]
        options += [dict(step=True), dict(step=3), dict(mode="auto"), dict(batches=iter([1])),
                    dict(train_step=None), dict(evaluate=0)]
        for args in options:
            with self.subTest(options=args), self.assertRaises((ValueError, TypeError)):
                self.compare(**args)
        self.assertEqual(self.run.branches(), {"main": 1})
        self.assertEqual(self.live(), before)

    def test_reader_async_and_recursive_mutations_are_rejected(self):
        with self.assertRaises(RuntimeError):
            R.Replay.open(self.path).explore(1, learning_rates=[0.1], horizon=1,
                                            train_step=lambda i: None, evaluate=lambda: 0.)
        with self.run.async_writer(), self.assertRaises(RuntimeError):
            self.compare()

        def train(i):
            for call in (self.compare, self.run.record, self.run.restore, self.run.branch):
                with self.assertRaises(RuntimeError):
                    call()
            with self.assertRaises(RuntimeError), self.run.async_writer():
                pass
            _backward(self.model, self.opt)

        self.compare(train_step=train)
        self.assertEqual((self.run.name, self.run.head), ("main", 1))

    def test_training_error_restores_uncommitted_live_state_and_rng(self):
        self.opt.param_groups[0]["lr"] = 0.004
        self.model.bias.data.add_(3)
        expected, grad = self.live(), self.model.bias.grad
        groups, state = self.opt.param_groups, self.opt.state
        py, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()

        def fail(i):
            random.random()
            torch.rand(3)
            np.random.random()
            _backward(self.model, self.opt)
            if i == 3:
                self.opt.param_groups[0]["params"].reverse()
                raise LookupError("injected error")

        with self.assertRaisesRegex(LookupError, "injected"):
            self.compare(train_step=fail)
        self.assertEqual((self.run.name, self.run.step, self.run.head), ("main", 1, 1))
        self.assertEqual(self.live(), expected)
        self.assertIs(self.opt.param_groups, groups)
        self.assertIs(self.opt.state, state)
        self.assertIs(self.model.bias.grad, grad)
        self.assertEqual(random.getstate(), py)
        np.testing.assert_equal(np.random.get_state(), numpy)
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu))
        self.assertEqual(sorted(self.run.branches().values()), [1, 1, 2])
        self.run.restore()
        _backward(self.model, self.opt)
        self.assertEqual(self.run.record(), 2)

    def test_publication_and_scoring_errors_leave_source_usable(self):
        expected = self.live()
        with patch("mlcodec_replay._step.os.replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.compare()
        self.assertEqual(self.live(), expected)
        with self.assertRaises(ZeroDivisionError):
            self.compare(evaluate=lambda: 1 / 0)
        self.assertEqual(self.live(), expected)
        self.assertEqual(self.run.record(), 2)

    def test_extra_optimizer_updates_rate_changes_and_mutating_evaluation(self):
        expected = self.live()
        with self.assertRaisesRegex(RuntimeError, "optimizer.step"):
            self.compare(train_step=lambda i: self.opt.step())
        with self.assertRaisesRegex(RuntimeError, "learning rate"):
            self.compare(train_step=lambda i: self.opt.param_groups[0].update(lr=9.0))

        def mutate():
            self.model.weight.add_(1)
            return 0.

        with self.assertRaisesRegex(RuntimeError, "changed weights"):
            self.compare(evaluate=mutate)
        self.assertEqual(self.live(), expected)
        self.assertEqual(self.run.record(), 2)

    def test_nonfinite_scores_cannot_win_and_nonscalar_scores_fail(self):
        scores = iter([-float("inf"), np.array(1.), float("nan")])
        result = self.compare(learning_rates=[0., 0.1, 0.2], evaluate=lambda: next(scores))
        self.assertEqual(result.best, R.Trial(0.1, result.trials[1].branch, 1.))
        with self.assertRaisesRegex(ValueError, "no finite"):
            self.compare(evaluate=lambda: float("inf"))
        for bad in (torch.ones(2), True, "score"):
            with self.assertRaisesRegex(ValueError, "scalar"):
                self.compare(evaluate=lambda: bad)

    def test_reused_input_buffer_is_snapshotted_and_evaluation_rng_is_shared(self):
        incoming = torch.zeros(1)
        seen, evaluations = [], []

        def stream():
            for i in (2, 3):
                yield incoming.fill_(i)
            raise AssertionError("read beyond the horizon")

        def train(i, batch):
            seen.append((i, batch.item()))
            batch.zero_()
            if self.opt.param_groups[0]["lr"] == 0.02:
                torch.rand(13)
            _backward(self.model, self.opt)

        def evaluate():
            evaluations.append(torch.rand(1).item())
            return 1.

        self.compare(batches=stream(), train_step=train, evaluate=evaluate)
        self.assertEqual(seen, [(2, 2), (3, 3)] * 2)
        self.assertEqual(incoming.item(), 3)
        self.assertEqual(evaluations[0], evaluations[1])


if __name__ == "__main__":
    unittest.main()
