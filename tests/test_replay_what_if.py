"""One-step learning-rate previews from archived gradients, without moving the cursor."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_replay_history import R, _backward, _model, _state, torch


def _bits(state):
    return {n: {k: (v.dtype, v.shape, v.tobytes()) for k, v in parts.items()}
            for n, parts in state.items()}


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayWhatIf(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "run"
        self.model = _model()

    def test_sgd_matches_real_fork_without_moving_training_or_using_live_grads(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=0.125, momentum=0.5)
        run = R.Replay.create(self.path, opt, self.model.named_parameters(), start_step=14999)
        for scale in (1, 2):
            _backward(self.model, opt, scale=scale)
            run.record()
        saved = _bits(_state(self.model, opt))
        run.branch(step=15000, name="trial")
        opt.param_groups[0]["lr"] = 0.0625
        _backward(self.model, opt, scale=2)
        run.record()
        trial = _bits(_state(self.model, opt))
        self.assertNotEqual(saved, trial)

        run.checkout("main")
        run.restore(14999)
        opt.param_groups[0]["lr"] = 0.75
        _backward(self.model, opt, scale=3)
        live = _bits(_state(self.model, opt))
        grads = [p.grad.clone() for p in self.model.parameters()]
        preview = run.what_if(step=15001, lr=0.0625)
        self.assertEqual(_bits(preview), trial)
        preview["weight"]["w"].fill(100)
        self.assertEqual(_bits(run.what_if(step=15001, lr=0.125)), saved)
        self.assertEqual((run.name, run.step, run.head), ("main", 14999, 15001))
        self.assertEqual(run.branches(), {"main": 15001, "trial": 15001})
        self.assertEqual(_bits(_state(self.model, opt)), live)
        self.assertEqual(opt.param_groups[0]["lr"], 0.75)
        for p, grad in zip(self.model.parameters(), grads):
            self.assertTrue(torch.equal(p.grad, grad))

    def test_adamw_uses_target_settings_and_individual_counters_without_torch(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        run = R.Replay.create(self.path, opt, self.model.named_parameters(), start_step=20)
        _backward(self.model, opt, bias=False)
        run.record()
        previous = _state(self.model, opt)
        opt.param_groups[0].update(lr=0.0, weight_decay=0.25)
        self.model.weight.grad = torch.full_like(self.model.weight, 0.1)
        self.model.bias.grad = torch.full_like(self.model.bias, -0.5)
        run.record()
        recorded = _bits(_state(self.model, opt))
        expected = {}
        for name, p in self.model.named_parameters():
            # The same optimizer group was split into two codec groups. The
            # weights have already been updated once and the bias is new.
            counter = previous[name]["step"] + 1
            hp = dict(opt.param_groups[0], lr=0.033)
            sc = R.scalars("adamw_foreach", hp, step=int(counter[0]))
            expected[name] = R.replay("adamw_foreach", sc, previous[name], p.grad.numpy())
            expected[name]["step"] = counter
        with patch.dict(sys.modules, {"torch": None}):
            reader = R.Replay.open(self.path)
            self.assertEqual(_bits(reader.what_if(step=22, lr=0)), recorded)
            self.assertEqual(_bits(reader.what_if(step=22, lr=0.033)), _bits(expected))
            early = reader.what_if(step=21, lr=0)
            self.assertEqual(set(early["bias"]), {"w", "step"})
            self.assertEqual(early["bias"]["step"].item(), 0)
            self.assertEqual(early["weight"]["step"].item(), 1)
            np.testing.assert_array_equal(early["weight"]["w"], 0.25)
            self.assertEqual(reader.step, 22)

    def test_only_unchanged_groups_keep_recorded_corrections(self):
        inactive = torch.nn.Parameter(torch.ones_like(self.model.bias))
        opt = torch.optim.SGD([{"params": [inactive], "lr": 0.75},
                               {"params": [self.model.weight], "lr": 0.25},
                               {"params": [self.model.bias], "lr": 0.5}])
        names = [("inactive", inactive), *self.model.named_parameters()]
        run = R.Replay.create(self.path, opt, names)

        def force_corrections(*args):
            with torch.no_grad():
                for p in self.model.parameters():
                    p.add_(10)

        opt.register_step_post_hook(force_corrections)
        for p in self.model.parameters():
            p.grad = torch.ones_like(p)
        run.record()
        for rate, weight, bias in ((0.25, 10, 0.25), (0.5, -0.25, 10), (0, 0.25, 0.5)):
            with self.subTest(rate=rate):
                state = run.what_if(step=1, lr=rate)
                np.testing.assert_array_equal(state["inactive"]["w"], 1)
                np.testing.assert_array_equal(state["weight"]["w"], weight)
                np.testing.assert_array_equal(state["bias"]["w"], bias)

    def test_branch_specific_gradients_and_temporarily_disabled_momentum(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=0.25, momentum=0.5)
        run = R.Replay.create(self.path, opt, self.model.named_parameters())
        self.model.weight.grad = torch.ones_like(self.model.weight)
        run.record()
        for branch, grad in (("main", 2), ("other", -2)):
            if branch != "main":
                run.branch(step=1, name=branch)
            opt.param_groups[0]["momentum"] = 0
            self.model.weight.grad = torch.full_like(self.model.weight, grad)
            run.record()
        for branch, expected in (("main", -1), ("other", 1)):
            reader = R.Replay.open(self.path, branch=branch)
            weight = reader.what_if(step=2, lr=0.5)["weight"]
            np.testing.assert_array_equal(weight["w"], expected)
            np.testing.assert_array_equal(weight["buf"], 1)

    def test_rejects_settings_changed_by_optimizer_hook_after_the_update(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        run = R.Replay.create(self.path, opt, self.model.named_parameters())

        def schedule_next_step(optimizer, args, kwargs):
            optimizer.param_groups[0]["lr"] = 0.005

        opt.register_step_post_hook(schedule_next_step)
        _backward(self.model, opt)
        run.record()
        reader = R.Replay.open(self.path)
        self.assertEqual(_bits(reader.restore(1)), _bits(_state(self.model, opt)))
        # The stored settings describe the next update. They must never be
        # mistaken for the rate that produced this step, even at the same lr.
        for rate in (0.005, 0.02):
            with self.subTest(rate=rate), self.assertRaises(R.DecodeError):
                reader.what_if(step=1, lr=rate)

    def test_requires_valid_rate_and_committed_gradient_step(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        run = R.Replay.create(self.path, opt, checkpoint_interval=2)
        for _ in range(2):
            _backward(self.model, opt)
            run.record()
        for rate in (-0.1, float("nan"), float("inf"), True, "0.25", None):
            with self.subTest(rate=rate), self.assertRaises((ValueError, TypeError)):
                run.what_if(step=1, lr=rate)
        for step in (0, 2, 3, -1, True):
            with self.subTest(step=step), self.assertRaises(ValueError):
                run.what_if(step=step, lr=0.01)
        with run.async_writer(), self.assertRaises(RuntimeError):
            run.what_if(step=1, lr=0.05)

    def test_verifies_original_payload_and_both_state_checksums(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        run = R.Replay.create(self.path, opt, self.model.named_parameters())
        _backward(self.model, opt)
        run.record()
        live = _bits(_state(self.model, opt))
        for step in (0, 1):
            with run._store.transaction(write=True) as db:
                node, digest = db.execute("SELECT node,digest FROM history JOIN nodes ON node=id "
                                          "WHERE step=?", (step,)).fetchone()
                db.execute("UPDATE nodes SET digest=x'00' WHERE id=?", (node,))
            with self.subTest(step=step), self.assertRaises(R.DecodeError):
                run.what_if(step=1, lr=0.02)
            with run._store.transaction(write=True) as db:
                db.execute("UPDATE nodes SET digest=? WHERE id=?", (digest, node))
        path, = self.path.rglob("*.mlrs")
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(R.DecodeError):
            run.what_if(step=1, lr=0.02)
        self.assertEqual(_bits(_state(self.model, opt)), live)
        self.assertEqual((run.step, run.head), (1, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
