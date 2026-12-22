"""Check Cartesian searches against real PyTorch steps and recorded branch tips."""
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, torch


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayOptimize(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history"
        self.p = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))

    def train(self, step):
        loss = self.p.square().sum()
        loss.backward()
        return loss.detach()  # Other return types are ignored.

    def score(self):
        return self.p.square().sum()

    def rows(self):
        with R.Replay.open(self.path)._store.transaction() as db:
            return db.execute("""SELECT branch,step,study,params,score,mode,horizon
                                 FROM trials JOIN history USING(node) ORDER BY node""").fetchall()

    def test_sgd_grid_order_and_adoption_preserve_source(self):
        opt = torch.optim.SGD([self.p], lr=0.01)
        run = R.Replay.create(self.path, opt, start_step=7)
        space = {"lr": [0.25, 0.5], "momentum": [0.75, 0.]}
        result = run.optimize(7, search_space=space, horizon=2, max_trials=4,
                              train_step=self.train, evaluate=self.score, adopt=True)
        self.assertIsInstance(result, R.Optimization)
        self.assertIsInstance(result.best, R.Candidate)
        self.assertEqual([t.params for t in result.trials],
                         [dict(zip(space, p)) for p in product(*space.values())])
        self.assertEqual(result.best, result.trials[-1])
        self.assertEqual(result.best_params, {"lr": 0.5, "momentum": 0.})
        self.assertEqual(result.best_score, 0.)
        self.assertEqual((run.name, run.step, self.p.item()), (result.best_branch, 9, 0.))
        self.assertEqual(len(set(t.branch for t in result.trials)), 4)
        for t in result.trials:
            run.checkout(t.branch)
            self.assertEqual(self.score().item(), t.score)
            self.assertEqual({k: opt.param_groups[0][k] for k in space}, t.params)
        run.checkout("main")
        self.assertEqual((run.step, self.p.item(), opt.param_groups[0]["lr"]), (7, 1., 0.01))

    def test_adamw_betas_eps_and_decay_match_independent_training(self):
        opt = torch.optim.AdamW([self.p], lr=0.1)
        run = R.Replay.create(self.path, opt)
        space = {"betas": [(0.3, 0.6), (0.9, 0.999)], "eps": [0.01], "weight_decay": [0., 0.2]}

        def train(number, target):
            loss = (self.p - target).square().sum()
            loss.backward()
            return {"loss": loss.item()}

        batches = (2, 0, 3)
        result = run.optimize(0, search_space=space, horizon=3, batches=iter(batches),
                              train_step=train, evaluate=self.score, mode="max")
        self.assertEqual((run.name, run.step, self.p.item()), ("main", 0, 1.))
        self.assertEqual(len(result.trials), 4)
        for trial in result.trials:
            run.checkout(trial.branch)
            q = torch.nn.Parameter(torch.ones_like(self.p))
            reference = torch.optim.AdamW([q], lr=0.1, **trial.params)
            for step, target in enumerate(batches, 1):
                reference.zero_grad()
                loss = (q - target).square().sum()
                self.assertEqual(run.metrics(step), {"loss": loss.item()})
                loss.backward()
                reference.step()
            self.assertEqual(trial.score, q.square().item())
            self.assertTrue(torch.equal(self.p, q))
            for key in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(opt.state[self.p][key], reference.state[q][key]))
            self.assertEqual({k: opt.param_groups[0][k] for k in space}, trial.params)
        self.assertEqual(result.best_score, max(t.score for t in result.trials))

    def test_training_state_resets_sampler_and_rng_between_trials(self):
        class Sampler:
            index = 0

            def state_dict(self):
                return {"index": self.index}

            def load_state_dict(self, state):
                self.index = state["index"]

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        sampler = Sampler()
        gen = torch.Generator().manual_seed(131)
        model = torch.nn.Module()
        model.register_parameter("weight", self.p)
        context = R.TrainingState(model, sampler=sampler, generators={"data": gen})
        run = R.Replay.create(self.path, torch.optim.SGD([self.p], lr=0.1), training=context)
        sampler.index = 30
        torch.rand(5, generator=gen)
        live = context.capture()
        seen = []

        def stream():
            for i in range(2):
                sampler.index += 1
                yield i

        def train(step, batch):
            seen.append((batch, sampler.index, model.training, torch.rand(1).item(),
                         torch.rand(1, generator=gen).item()))
            sampler.index += 1
            self.train(step)

        def evaluate():
            model.eval()
            sampler.index = 99
            torch.rand(20, generator=gen)
            return self.score()

        result = run.optimize(0, search_space={"lr": [0.1, 0.2]}, horizon=2,
                              batches=stream(), train_step=train, evaluate=evaluate)
        self.assertEqual(seen[:2], seen[2:])
        self.assertEqual([s[:3] for s in seen[:2]], [(0, 0, True), (1, 1, True)])
        self.assertEqual(context.capture(), live)
        run.checkout(result.best_branch)
        self.assertEqual((sampler.index, model.training), (2, True))
        expected = torch.Generator().manual_seed(131)
        torch.rand(2, generator=expected)
        self.assertTrue(torch.equal(gen.get_state(), expected.get_state()))

    def test_invalid_and_oversized_spaces_leave_no_forks(self):
        run = R.Replay.create(self.path, torch.optim.AdamW([self.p]))

        def compare(space, limit=2):
            run.optimize(0, search_space=space, horizon=1, max_trials=limit,
                         train_step=self.train, evaluate=self.score)

        for space in ({}, {"lr": []}, {"lr": [0., 0]}, {"lr": [True]}, {"lr": [float("nan")]},
                      {"lr": [float("inf")]}, {"lr": [-1]}, {"weight_decay": [-1]}, {"eps": [0]},
                      {"betas": [(0.9, 1.)]}, {"betas": [(0.2,)]}, {"betas": [(0.9, -0.1)]},
                      {"betas": [(0.2, 0.7), [0.2, 0.7]]}, {"momentum": [0.]}, {"params": [1.]}):
            with self.subTest(space=space), self.assertRaises(ValueError):
                compare(space)
        for limit in (True, 0, -1, 1.5, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                compare({"lr": [0.1]}, limit)

        def axis():
            yield 0.
            yield 0.1
            raise AssertionError("consumed more values than needed to reject this grid")

        with self.assertRaisesRegex(ValueError, "max_trials"):
            compare({"lr": [1., 0.5], "weight_decay": axis()})
        self.assertEqual(run.branches(), {"main": 0})

    def test_validate_nesterov_at_anchor_and_guard_overrides(self):
        opt = torch.optim.SGD([self.p], lr=0.1, momentum=0.9, nesterov=True)
        run = R.Replay.create(self.path, opt)
        opt.param_groups[0]["nesterov"] = False
        for space in ({"momentum": [0.]}, {"momentum": [-1]}, {"eps": [0.1]}):
            with self.assertRaises(ValueError):
                run.optimize(0, search_space=space, horizon=1, train_step=self.train, evaluate=self.score)
        self.assertEqual(run.branches(), {"main": 0})

        def override(step):
            opt.param_groups[0]["weight_decay"] = 0.1
            self.train(step)

        with self.assertRaisesRegex(RuntimeError, "weight_decay"):
            run.optimize(0, search_space={"weight_decay": [0.5]}, horizon=1,
                         train_step=override, evaluate=self.score)
        self.assertFalse(opt.param_groups[0]["nesterov"])
        self.assertEqual((run.name, run.step, self.p.item()), ("main", 0, 1.))

    def test_invalid_optimizer_state_cannot_win_with_finite_accuracy(self):
        opt = torch.optim.AdamW([self.p], lr=0.1)
        run = R.Replay.create(self.path, opt)

        def train(number):
            self.p.grad = torch.full_like(self.p, 1e30 if opt.param_groups[0]["lr"] == 0.1 else 1.)

        scores = iter([1., 0.75])
        result = run.optimize(0, search_space={"lr": [0.1, 0.2]}, horizon=1, train_step=train,
                              evaluate=lambda: next(scores), mode="max", adopt=True)
        self.assertEqual(result.best_params, {"lr": 0.2})
        self.assertIsNone(self.rows()[0]["score"])
        self.assertTrue(run.verify()[-1]["valid"])

    def test_scores_follow_immutable_nodes_through_rollback(self):
        run = R.Replay.create(self.path, torch.optim.SGD([self.p], lr=0.1))
        scores = iter([float("inf"), 1., float("nan")])
        result = run.optimize(0, search_space={"lr": [0.1, 0.2, 0.3]}, horizon=2,
                              train_step=self.train, evaluate=lambda: next(scores), mode="max")
        self.assertEqual(result.best, result.trials[1])
        run.explore(0, learning_rates=[0.25], horizon=1, train_step=self.train, evaluate=self.score)
        run.checkout(result.best_branch)
        backup = run.rollback()
        rows = self.rows()
        self.assertEqual([r["score"] for r in rows], [None, 1., None, 0.25])
        self.assertEqual([json.loads(r["params"])["lr"] for r in rows], [0.1, 0.2, 0.3, 0.25])
        self.assertEqual(len({r["study"] for r in rows[:3]}), 1)
        self.assertNotEqual(rows[-1]["study"], rows[0]["study"])
        self.assertEqual((rows[1]["branch"], rows[1]["step"], rows[1]["mode"], rows[1]["horizon"]),
                         (backup, 2, "max", 2))

    def test_changed_tip_aborts_entire_study(self):
        run = R.Replay.create(self.path, torch.optim.SGD([self.p], lr=0.1))
        run.explore(0, learning_rates=[0.25], horizon=1, train_step=self.train, evaluate=self.score)
        seen = set(run.branches())

        def score():
            finished = [b for b, tip in run.branches().items() if b not in seen and tip == 1]
            if len(finished) == 3:
                # Replace the second endpoint with a different node at the same step.
                p = torch.nn.Parameter(torch.zeros_like(self.p))
                other = R.Replay.open(self.path, torch.optim.SGD([p], lr=0.1), branch=finished[1])
                other.rollback()
                p.grad = torch.ones_like(p)
                other.record()
            return self.score()

        with self.assertRaisesRegex(RuntimeError, "branch changed"):
            run.optimize(0, search_space={"lr": [0.1, 0.2, 0.3]}, horizon=1,
                         train_step=self.train, evaluate=score)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual((run.name, run.step, self.p.item()), ("main", 0, 1.))


if __name__ == "__main__":
    unittest.main()
