"""Compare learning-rate explorations with ordinary CPU training."""
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, _model, _state, torch


def _bits(state):
    return {n: {k: (v.dtype, v.shape, v.tobytes()) for k, v in parts.items()}
            for n, parts in state.items()}


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayExplore(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "history"

    def test_sgd_optimum_from_another_step_preserves_source_and_pending_gradient(self):
        p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
        opt = torch.optim.SGD([p], lr=0.125)
        run = R.Replay.create(self.path, opt, start_step=14999)
        p.square().sum().backward()
        run.record()  # main has a different value at 15000 than the source branch.
        run.branch(14999, "source")
        opt.param_groups[0]["lr"] = 0.25
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            p.square().sum().backward()
            run.record()
        old_tip = _bits(run.restore())
        run.restore(14999)
        opt.param_groups[0]["lr"] = 0.75
        p.grad = torch.full_like(p, 9)
        steps, evaluations = [], []

        def train(step):
            steps.append(step)
            p.square().sum().backward()

        def score():
            self.assertFalse(torch.is_grad_enabled())
            evaluations.append(p.item())
            return p.square().item()

        rates = (0.25, 0.5, 0.125)
        result = run.explore(step=15000, learning_rates=rates, horizon=2,
                             train_step=train, evaluate=score)
        self.assertEqual(steps, [15001, 15002] * 3)
        self.assertEqual(len(evaluations), 3)
        self.assertIsInstance(result.trials, tuple)
        self.assertEqual(tuple(t.lr for t in result.trials), rates)
        self.assertEqual(len({t.branch for t in result.trials}), 3)
        self.assertEqual((result.best_lr, result.best_score, result.best_branch),
                         (0.5, 0.0, result.trials[1].branch))
        self.assertEqual((run.name, run.step, run.head), ("source", 14999, 15001))
        self.assertEqual((p.item(), p.grad.item(), opt.param_groups[0]["lr"]), (2., 9., 0.75))
        self.assertEqual(_bits(R.Replay.open(self.path, branch="source").restore()), old_tip)
        for t in result.trials:
            # Step 15000 has p=1 on source. SGD multiplies by (1 - 2 lr) per update.
            expected = (1 - 2 * t.lr) ** 2
            self.assertEqual(t.score, expected ** 2)
            run.checkout(t.branch)
            self.assertEqual((p.item(), run.step, opt.param_groups[0]["lr"]), (expected, 15002, t.lr))
        run.checkout(result.best_branch)
        self.assertEqual(p.item(), 0.)

    def test_one_shot_batches_and_adamw_groups_match_independent_training(self):
        def optimizer(net):
            return torch.optim.AdamW([dict(params=[net.weight], lr=0.01, weight_decay=0.25),
                                      dict(params=[net.bias], lr=0.02, weight_decay=0.)])

        def backward(net, step, scale):
            loss = (net.weight * scale).square().sum()
            if step % 2:
                loss = loss + net.bias.square().sum()
            loss.backward()

        model = _model()
        opt = optimizer(model)
        run = R.Replay.create(self.path, opt, model.named_parameters(), checkpoint_interval=2)
        backward(model, 1, 1)
        run.record()
        source = _bits(_state(model, opt))
        source_grad = model.bias.grad.clone()
        batches = (2, 3, 4)
        result = run.explore(step=1, learning_rates=[0.125, 0.025], horizon=3,
                             batches=iter(batches), mode="max",
                             train_step=lambda step, batch: backward(model, step, batch),
                             evaluate=lambda: model.weight.sum().item())
        self.assertEqual(_bits(_state(model, opt)), source)
        self.assertEqual([g["lr"] for g in opt.param_groups], [0.01, 0.02])
        self.assertTrue(torch.equal(model.bias.grad, source_grad))
        scores = {}
        for t in result.trials:
            net = _model()
            plain = optimizer(net)
            backward(net, 1, 1)
            plain.step()
            for group in plain.param_groups:
                group["lr"] = t.lr
            for step, batch in enumerate(batches, 2):
                plain.zero_grad(set_to_none=True)
                backward(net, step, batch)
                plain.step()
            scores[t.lr] = net.weight.sum().item()
            self.assertEqual(t.score, scores[t.lr])
            fresh = _model()
            restored = optimizer(fresh)
            branch = R.Replay.open(self.path, restored, fresh.named_parameters(), branch=t.branch)
            self.assertEqual(branch.step, 4)
            self.assertEqual(_bits(_state(fresh, restored)), _bits(_state(net, plain)))
            self.assertEqual([g["lr"] for g in restored.param_groups], [t.lr, t.lr])
            self.assertEqual((restored.state[fresh.weight]["step"].item(),
                              restored.state[fresh.bias]["step"].item()), (4, 2))
            self.assertEqual(_bits(branch.restore(1)), source)
        self.assertEqual(result.best_lr, max(scores, key=scores.get))
        self.assertEqual(result.best_score, max(scores.values()))

    def test_ties_keep_first_rate_and_random_sequences_do_not_leak(self):
        p = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        opt = torch.optim.SGD([p], lr=0.1)
        run = R.Replay.create(self.path, opt)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

        def sample():
            return random.random(), np.random.random(), torch.rand(1).item()

        seen = []

        def train(step):
            seen.append(sample())
            (p * sum(seen[-1])).sum().backward()

        initial = random.getstate(), np.random.get_state(), torch.get_rng_state()
        result = run.explore(step=0, learning_rates=[0.2, 0.1], horizon=2,
                             train_step=train, evaluate=lambda: 3.)
        self.assertEqual(seen[:2], seen[2:])
        self.assertNotEqual(seen[0], seen[1])
        self.assertEqual(random.getstate(), initial[0])
        np.testing.assert_equal(np.random.get_state(), initial[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), initial[2]))
        self.assertEqual(result.best_lr, 0.2)
        self.assertEqual(result.best_branch, result.trials[0].branch)


if __name__ == "__main__":
    unittest.main()
