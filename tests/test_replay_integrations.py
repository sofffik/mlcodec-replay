"""Real optimizer steps with offline framework events and explicit tracker clients."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlcodec_replay import Replay, TrainingState
from mlcodec_replay import integrations as api
from mlcodec_replay._metadata import save_annotation
from mlcodec_replay._store import Store

try:
    import torch
except ImportError:
    torch = None


class Exports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(tmp.name)
        layout = '["SGD",[[[["w",[2]]],{}]]]'
        state = {"w": {"w": np.array([1., 2.], dtype=np.float32)}}
        settings = '[{"lr":0.1}]'
        node, _ = store.initialize(10, 1, layout, state, settings)
        with store.transaction(write=True) as db:
            for step in (11, 12, 13):
                node, _ = store.append(db, "main", step, node, step, state, settings)
                save_annotation(db, node, metrics='{"loss":%d}' % step)
        self.run = Replay.open(tmp.name)
        self.run.branch(11, name='"><script>evil()</script>')

    def test_exports_are_explicit_ordered_bounded_and_read_only(self):
        tb, ml, wb = Mock(), Mock(), Mock(step=0)
        count = api.export_metrics(self.run, tensorboard=tb, mlflow=ml, wandb=wb,
                                   branch="main", start=11, stop=12, prefix="train/")
        self.assertEqual(count, 2)
        self.assertEqual(tb.add_scalar.call_count, 2)
        tb.add_scalar.assert_any_call("train/loss", 11, global_step=11)
        ml.log_metrics.assert_called_with({"train/loss": 12}, step=12)
        wb.log.assert_called_with({"train/loss": 12}, step=12, commit=True)
        self.assertEqual(api.export_metrics(self.run, tensorboard=tb), 1)
        self.assertEqual(self.run.step, 11)
        self.assertNotEqual(self.run.name, "main")
        self.assertEqual(self.run.metrics(), {"loss": 11})
        self.assertEqual(api.export_metrics(self.run, tensorboard=tb, start=20), 0)
        with self.assertRaises(ValueError):
            api.export_metrics(self.run)
        with self.assertRaises(ValueError):
            api.export_metrics(self.run, tensorboard=tb, start=15, stop=10)
        with self.assertRaises(ValueError):
            api.export_metrics(self.run, wandb=Mock(step=100))
        ml.active_run.return_value = None
        with self.assertRaises(RuntimeError):
            api.export_metrics(self.run, mlflow=ml)

    def test_notebook_uses_a_sandboxed_srcdoc(self):
        with patch.dict(sys.modules, {"IPython.display": SimpleNamespace(HTML=lambda content: content)}):
            frame = api.notebook(self.run, height=540, verify=True)
        self.assertIn('<iframe title="MLCodec Replay" sandbox="allow-scripts"', frame)
        self.assertIn('height="540"', frame)
        self.assertNotIn("<script>", frame)
        self.assertNotIn("allow-same-origin", frame)
        self.assertIn("&quot;verified&quot;:true", frame)
        with self.assertRaises(ValueError):
            api.notebook(self.run, height="bad")

    def test_lazy_import(self):
        script = """import sys
from mlcodec_replay import integrations
assert all(n not in sys.modules for n in ('transformers', 'lightning', 'mlflow', 'wandb',
                                          'IPython', 'tensorboard', 'torch'))
"""
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=30)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainerCallbacks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "replay"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.model = torch.nn.Linear(2, 1, bias=False)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.02)
        self.model.automatic_optimization = True
        self.trainer = SimpleNamespace(world_size=1, optimizers=[self.opt], global_step=0)
        self.hf = SimpleNamespace(TrainerCallback=type("TrainerCallback", (), {}))
        self.pl = SimpleNamespace(Callback=type("Callback", (), {}))

    def transformer(self, target, **kwargs):
        with patch.dict(sys.modules, {"transformers": self.hf}):
            cb = api.transformers_callback(target, **kwargs)
        self.addCleanup(cb.close)
        self.assertIsInstance(cb, self.hf.TrainerCallback)
        cb.on_train_begin(self.trainer, self.trainer, None, model=self.model,
                          optimizer=SimpleNamespace(optimizer=self.opt))
        return cb

    def lightning(self, target):
        with patch.dict(sys.modules, {"lightning.pytorch.callbacks": self.pl}):
            cb = api.lightning_callback(target)
        self.addCleanup(cb.close)
        self.assertIsInstance(cb, self.pl.Callback)
        cb.on_train_start(self.trainer, self.model)
        return cb

    def grad(self):
        self.opt.zero_grad(set_to_none=True)
        loss = self.model(torch.ones(2, 2)).square().mean()
        loss.backward()
        return loss

    def test_transformers_step_scheduler_metrics_and_exact_restore(self):
        schedule = torch.optim.lr_scheduler.StepLR(self.opt, 1, gamma=0.5)
        self.trainer.global_step = 5
        cb = self.transformer(self.path, training=TrainingState(self.model, scheduler=schedule))
        cb.on_log(self.trainer, self.trainer, None, logs={"preflight": 1})
        self.assertEqual(cb.run.metrics(), {})
        before = self.model.weight.detach().clone()
        self.grad()
        self.opt.step()
        schedule.step()
        self.opt.zero_grad(set_to_none=True)
        actual = self.model.weight.detach().clone()
        self.trainer.global_step = 6
        cb.on_step_end(self.trainer, self.trainer, None)
        cb.on_log(self.trainer, self.trainer, None, logs={"loss": 0.25, "skip": float("nan")})
        cb.on_log(self.trainer, self.trainer, None, logs={"eval_loss": 0.2, "info": "done"})
        cb.on_train_end(self.trainer, self.trainer, None)
        self.assertEqual(Replay.open(self.path).metrics(), {"loss": 0.25, "eval_loss": 0.2})
        self.assertEqual(self.opt.state[self.model.weight]["step"].item(), 1)
        self.assertEqual(cb.run.step, 6)
        self.assertTrue(all(x["valid"] for x in cb.run.verify()))
        cb.run.restore(5)
        self.assertTrue(torch.equal(before, self.model.weight))
        cb.run.restore(6)
        self.assertTrue(torch.equal(actual, self.model.weight))
        self.assertEqual(self.opt.param_groups[0]["lr"], 0.01)
        self.assertEqual(schedule.last_epoch, 1)
        np.testing.assert_array_equal(cb.run.what_if(6, lr=0.02)["weight"]["w"], actual.numpy().ravel())
        self.grad()
        self.opt.step()
        self.assertEqual(cb.run.step, 6)
        self.assertFalse(cb.run._writer_lock.locked())

    def test_lightning_accumulation_and_gradient_clipping_in_closure(self):
        run = Replay.create(self.path, self.opt)
        cb = self.lightning(run)
        cb.on_train_batch_end(self.trainer, self.model, {}, None, 0)
        self.assertEqual(run.step, 0)

        def closure():
            loss = self.grad()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
            return loss

        for step in (1, 2):
            loss = self.opt.step(closure=closure) if step == 1 else self.opt.step(closure)
            result = self.model.weight.detach().clone()
            self.trainer.global_step = step
            cb.on_train_batch_end(self.trainer, self.model,
                                  {"loss": loss, "batch": torch.ones(3)}, None, step)
            self.assertEqual(run.metrics(), {"loss": loss.item()})
            saved = Replay.open(self.path).restore()
            np.testing.assert_array_equal(saved["p0.0"]["w"], result.numpy().ravel())
            self.assertEqual(self.opt.state[self.model.weight]["step"].item(), step)
        cb.on_train_end(self.trainer, self.model)
        self.assertTrue(all(row["valid"] for row in run.verify()))

    def test_publication_failure_restores_optimizer_and_unhooks(self):
        cb = self.transformer(self.path)
        before = self.model.weight.detach().clone()
        self.grad()
        self.opt.step()
        self.trainer.global_step = 1
        with patch.object(cb.run._store, "append", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                cb.on_step_end(self.trainer, self.trainer, None)
        self.assertEqual(cb.run.head, 0)
        self.assertTrue(torch.equal(before, self.model.weight))
        self.grad()
        self.assertEqual(cb.run.record(), 1)

    def test_invalid_trainer_setup_and_unfinished_update(self):
        self.trainer.world_size = 2
        with self.assertRaisesRegex(ValueError, "single process"):
            self.transformer(self.path)
        self.trainer.world_size = 1
        self.trainer.optimizers = [self.opt, self.opt]
        with self.assertRaisesRegex(ValueError, "single optimizer"):
            self.lightning(self.path)
        self.trainer.optimizers = [self.opt]
        cb = self.lightning(self.path)
        before = self.model.weight.detach().clone()
        self.grad()
        self.opt.step()
        cb.on_exception(self.trainer, self.model, RuntimeError())
        self.assertTrue(torch.equal(before, self.model.weight))
        self.assertEqual(cb.run.head, 0)
        self.assertFalse(cb.run._writer_lock.locked())
        self.trainer.global_step = 5
        with self.assertRaisesRegex(ValueError, "global_step"):
            self.transformer(cb.run)


if __name__ == "__main__":
    unittest.main()
