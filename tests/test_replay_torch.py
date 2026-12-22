"""Run with pytest or python tests/test_replay_torch.py. PyTorch is optional."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R

try:
    import torch
except ImportError:
    torch = None


def _setup(cls, **kwargs):
    params = [torch.nn.Parameter(torch.full(shape, 0.5, dtype=torch.float32)) for shape in ((2, 3), (3,), ())]
    named = list(zip(("weight", "bias", "scale"), params))
    optimizer = cls([{"params": params[:2]}, {"params": params[2:], "lr": 0.01}], lr=0.02, **kwargs)
    return named, optimizer, R.TorchStepRecorder(optimizer, named, threads=1)


def _grads(named, update):
    for i, (_, p) in enumerate(named):
        p.grad = torch.full_like(p, (update + i + 1) * 0.1) if i <= update else None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestTorchReplay(unittest.TestCase):
    def assertSame(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            self.assertEqual(a[name].keys(), b[name].keys())
            for key, x in a[name].items():
                y = b[name][key]
                self.assertEqual((x.dtype, x.shape, x.tobytes()), (y.dtype, y.shape, y.tobytes()), (name, key))

    def check_resume(self, cls, **kwargs):
        named, opt, rec = _setup(cls, **kwargs)
        initial = state = rec.state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step.mlrs"
            for update in range(3):
                _grads(named, update)
                rec.before_step()
                opt.step()
                rec.save(path)
                state = R.load_step(path, state)
                self.assertSame(state, rec.state())

        if cls is not torch.optim.SGD:
            self.assertEqual([state[name]["step"].item() for name, _ in named], [3, 2, 1])
        other_named, other_opt, other_rec = _setup(cls, **kwargs)
        R.apply_state(other_opt, state, other_named)
        self.assertSame(other_rec.state(), state)
        for pairs, optimizer in [(named, opt), (other_named, other_opt)]:
            _grads(pairs, 3)
            optimizer.step()
        self.assertSame(other_rec.state(), rec.state())
        R.apply_state(other_opt, initial, other_named)
        self.assertFalse(other_opt.state)
        self.assertSame(other_rec.state(), initial)

    def test_first_step_late_gradients_and_resume(self):
        self.check_resume(torch.optim.AdamW, foreach=False)
        self.check_resume(torch.optim.Adam, foreach=True)
        self.check_resume(torch.optim.SGD, momentum=0.9, nesterov=True)
        self.check_resume(torch.optim.SGD, momentum=0)

    def test_sgd_temporarily_disables_momentum(self):
        named, opt, rec = _setup(torch.optim.SGD, momentum=0.9)
        state = rec.state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step.mlrs"
            for update, momentum in enumerate((0.9, 0.0, 0.9)):
                opt.param_groups[0]["momentum"] = momentum
                _grads(named, update)
                rec.before_step()
                opt.step()
                rec.save(path)
                state = R.load_step(path, state)
                self.assertSame(state, rec.state())

    def test_float64_counters(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            self.check_resume(torch.optim.AdamW)
        finally:
            torch.set_default_dtype(previous)

    def test_invalid_counter_or_shape_leaves_optimizer_untouched(self):
        named, opt, rec = _setup(torch.optim.AdamW)
        _grads(named, 2)
        opt.step()
        before = rec.state()
        with self.assertRaisesRegex(ValueError, "unexpected replay parameters"):
            R.apply_state(opt, dict(before, extra=before["scale"]), named)
        self.assertSame(rec.state(), before)
        for key, value in (("step", None), ("step", np.array([-1.0])), ("v", None),
                           ("m", np.zeros(2, dtype=np.float32))):
            state = rec.state()
            state["weight"]["w"].fill(-99)
            if value is None:
                del state["scale"][key]
            else:
                state["scale"][key] = value
            with self.assertRaises(ValueError):
                R.apply_state(opt, state, named)
            self.assertSame(rec.state(), before)

    def test_duplicate_names_changed_layout_and_skipped_update(self):
        named, opt, rec = _setup(torch.optim.AdamW)
        with self.assertRaises(ValueError):
            R.TorchStepRecorder(opt, [("same", p) for _, p in named])
        _grads(named, 2)
        rec.before_step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skipped.mlrs"
            with self.assertRaisesRegex(ValueError, "exactly one"):
                rec.save(path)
            self.assertFalse(path.exists())
        opt.param_groups[0]["params"].reverse()
        with self.assertRaises(ValueError):
            rec.before_step()


if __name__ == "__main__":
    unittest.main(verbosity=2)
