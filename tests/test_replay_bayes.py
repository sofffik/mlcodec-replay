"""Bayesian search and equal-budget pruning on real Replay branches."""
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay._bayes import BayesianOrder

try:
    import torch
except ImportError:
    torch = None


class Acquisition(unittest.TestCase):
    def test_feedback_changes_next_point_and_max_reverses_preference(self):
        grid = [{"lr": i / 10} for i in range(11)]

        def sample(mode, scores):
            order = BayesianOrder(grid, mode, seed=0)
            trials = []
            for score in scores:
                trials.append(R.Candidate(order.pick(trials), "test", score))
            return [t.params for t in trials] + [order.pick(trials)]

        low = sample("min", [0.0, 1.0])
        high = sample("max", [0.0, 1.0])
        self.assertEqual(low[:2], high[:2])
        self.assertNotEqual(low[2], high[2])
        self.assertEqual(high, sample("min", [1.0, 0.0]))
        # Real validation scores can be invalid or span extreme magnitudes.
        with np.errstate(over="raise", invalid="raise"):
            sequence = sample("min", [math.inf, math.nan, 1.7e308, -1.7e308])
        self.assertEqual(len({v["lr"] for v in sequence}), len(sequence))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayBayesianSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.path = Path(tmp.name)
        self.p = torch.nn.Parameter(torch.ones(1))
        self.opt = torch.optim.AdamW([self.p], lr=0.01)
        self.run = R.Replay.create(self.path, self.opt, start_step=7)

    def search(self, **kwargs):
        args = dict(strategy="bayes", search_space={"lr": [0.01, 0.1, 0.2],
                                                   "betas": [(0.9, 0.999), (0.92, 0.99)],
                                                   "weight_decay": [0.0, 0.1]},
                    horizon=3, max_trials=4, seed=234,
                    train_step=lambda step: self.p.square().sum().backward(),
                    evaluate=lambda: self.p.square().item())
        args.update(kwargs)
        return self.run.optimize(7, **args)

    def details(self):
        with R.Replay.open(self.path)._store.transaction() as db:
            return db.execute("""SELECT strategy, horizon, target_horizon, pruned, score, interim
                                  FROM trials JOIN trial_details USING(node) ORDER BY node""").fetchall()

    def test_budget_betas_rng_determinism_and_adoption(self):
        self.p.grad = torch.full_like(self.p, 10.)
        initial = (torch.get_rng_state(), random.getstate(), np.random.get_state())
        first = self.search()
        self.assertEqual((self.run.step, self.run.name, self.p.grad.item()), (7, "main", 10.))
        self.assertTrue(torch.equal(initial[0], torch.get_rng_state()))
        self.assertEqual(initial[1], random.getstate())
        np.testing.assert_equal(initial[2], np.random.get_state())
        self.assertEqual(len(self.run.branches()), 5)
        self.assertEqual(len({tuple(t.params.values()) for t in first.trials}), 4)
        for t in first.trials:
            self.assertFalse(t.pruned)
            self.assertEqual(len(tuple(t)), 3)
            self.assertEqual(R.Replay.open(self.path, branch=t.branch).step, 10)
        second = self.search(adopt=True)
        self.assertEqual([(t.params, t.score) for t in first.trials],
                         [(t.params, t.score) for t in second.trials])
        self.assertEqual(second.best_branch, self.run.name)
        self.assertEqual(self.run.step, 10)
        self.assertEqual(self.p.square().item(), min(t.score for t in first.trials))
        self.assertTrue(all(row["strategy"] == "bayes" for row in self.details()))

    def test_prune_by_median_at_equal_steps_only(self):
        # The second branch trails the first by exactly the margin after two
        # updates. The third's second checkpoint is worse than the median.
        scores = iter([9., 15., 19., 8., 18., 21., 9., 14.])
        result = self.search(strategy="grid", search_space={"lr": [0.01, 0.02, 0.03]},
                             mode="max", horizon=6, prune_every=2, prune_margin=1.,
                             adopt=True, evaluate=lambda: next(scores))
        self.assertIs(result.best, result.trials[1])
        self.assertEqual((self.run.name, self.run.step), (result.best_branch, 13))
        self.assertEqual([t.pruned for t in result.trials], [False, False, True])
        rejected = result.trials[-1]
        self.assertIsInstance(rejected, R.Candidate)
        self.assertTrue(math.isnan(rejected.score))
        self.assertEqual(self.run.branches()[rejected.branch], 11)
        rows = self.details()
        self.assertEqual([(r["horizon"], r["target_horizon"], r["pruned"], r["score"]) for r in rows],
                         [(6, 6, 0, 19.), (6, 6, 0, 21.), (4, 6, 1, None)])
        self.assertEqual(json.loads(rows[-1]["interim"]), [[2, 9.], [4, 14.]])

    def test_nonfinite_interim_and_shorter_than_budget(self):
        scores = iter([float("nan"), 10., 9., 8., 11.])
        result = self.search(search_space={"lr": [0.01, 0.02, 0.03]}, max_trials=12,
                             prune_every=1, evaluate=lambda: next(scores))
        self.assertEqual(len(result.trials), 3)
        self.assertEqual(result.best_score, 8.)
        self.assertEqual([t.pruned for t in result.trials], [True, False, True])
        self.assertEqual(json.loads(self.details()[0]["interim"]), [[1, None]])
        with self.assertRaisesRegex(ValueError, "no finite"):
            self.search(prune_every=1, evaluate=lambda: float("inf"), adopt=True)
        self.assertEqual((self.run.name, self.run.step), ("main", 7))

    def test_interim_evaluation_cannot_change_training_sequence(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Dropout(0.3))
        model.register_buffer("counter", torch.tensor(0))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        g = torch.Generator().manual_seed(45)
        ctx = R.TrainingState(model, generators={"data": g})
        run = R.Replay.create(self.path / "ctx", opt, training=ctx)
        state = ctx.capture()

        def train(n):
            self.assertTrue(model.training)
            self.assertEqual(model.counter.item(), n - 1)
            model.counter.add_(1)
            x = torch.rand((4, 3), generator=g) + random.random() + np.random.random()
            model(x).sum().backward()

        def evaluate():
            model.eval()
            model.counter.add_(10)
            torch.rand(2, generator=g)
            torch.rand(3)
            random.random()
            np.random.random()
            return 1.

        args = dict(search_space={"lr": [0.1]}, horizon=4, train_step=train, evaluate=evaluate)
        plain = run.optimize(0, **args)
        pruning = run.optimize(0, strategy="bayes", prune_every=1, **args)
        self.assertEqual(state, ctx.capture())
        run.checkout(pruning.best_branch)
        self.assertEqual(run.diff(4, 4, other_branch=plain.best_branch)["changed"], 0)
        self.assertEqual(model.counter.item(), 4)
        self.assertTrue(model.training)

    def test_invalid_options_and_oversized_spaces_fail_before_any_fork(self):
        options = [dict(strategy="random"), dict(seed=True), dict(seed=-1), dict(prune_every=0),
                   dict(prune_every=True), dict(prune_every=3), dict(prune_margin=0.5),
                   dict(prune_every=1, prune_margin=-1), dict(prune_every=1, prune_margin=math.nan),
                   dict(max_trials=129, search_space={"lr": range(129)}),
                   dict(search_space={"lr": range(4097)})]
        for kwargs in options:
            with self.subTest(options=kwargs), self.assertRaises(ValueError):
                self.search(**kwargs)
        self.assertEqual(self.run.branches(), {"main": 7})

    def test_interim_failure_leaves_no_partial_scores_and_releases_lock(self):
        def mutate():
            self.p.add_(12.)
            return 1.

        with self.assertRaisesRegex(RuntimeError, "changed weights"):
            self.search(prune_every=1, evaluate=mutate)
        self.assertEqual((self.run.name, self.run.step, self.p.item()), ("main", 7, 1.))
        with self.run._store.transaction() as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='trials'").fetchone())
        self.p.grad = torch.ones_like(self.p)
        self.assertEqual(self.run.record(), 8)


if __name__ == "__main__":
    unittest.main()
