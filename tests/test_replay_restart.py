"""A fresh process must continue the same batches, random draws and AdamW trajectory."""
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlcodec_replay as R

try:
    import torch
except ImportError:
    torch = None


SPLIT, END = 17, 40


class _Cursor:
    # Keep the same qualified sampler type under pytest and the child __main__.
    __module__ = Path(__file__).stem

    def __init__(self):
        self.position = 0

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


class _Session:
    def __init__(self, seed=831):
        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8),
            torch.nn.Dropout(0.25), torch.nn.Linear(8, 1),
        ).float()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.02, foreach=False)
        # The first resumed update lands on a learning-rate change.
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=3, gamma=0.75)
        self.sampler = _Cursor()
        self.data_rng = torch.Generator().manual_seed(seed + 1)

    def history(self, path, resume=False):
        context = R.TrainingState(self.model, scheduler=self.scheduler, sampler=self.sampler,
                                  generators={"data": self.data_rng})
        args = path, self.opt, self.model.named_parameters()
        if resume:
            return R.Replay.resume(*args, training=context)
        return R.Replay.create(*args, training=context, checkpoint_interval=8)

    def advance(self, writer=None):
        self.opt.zero_grad(set_to_none=True)
        x = torch.randn(8, 4, dtype=torch.float32, generator=self.data_rng)
        target = x[:, :1] * random.random() + np.random.random() + self.sampler.position / 20
        self.sampler.position += 1
        loss = (self.model(x) - target).square().mean()
        loss.backward()
        if writer is None:
            self.opt.step()
            self.scheduler.step()
        else:
            writer.record(after_step=self.scheduler.step, metrics={"loss": loss.item()})
        return loss.detach().numpy().tobytes()

    def bits(self):
        # Independent of Replay serialization, including BatchNorm running statistics.
        tensors = dict(self.model.state_dict())
        for name, param in self.model.named_parameters():
            for key, tensor in self.opt.state[param].items():
                tensors[name + "/" + key] = tensor
        return ({k: (v.dtype, tuple(v.shape), v.detach().numpy().tobytes())
                 for k, v in tensors.items()},
                tuple(m.training for m in self.model.modules()), self.sampler.position,
                self.scheduler.state_dict(), self.opt.param_groups[0]["lr"])


def _write_prefix(root):
    torch.set_num_threads(1)
    sync = _Session()
    run = sync.history(root / "sync")
    for _ in range(SPLIT):
        sync.advance(run)
    background = _Session()
    with background.history(root / "async").async_writer(max_pending=2) as writer:
        for _ in range(SPLIT):
            background.advance(writer)
        if writer.flush() != SPLIT:
            raise AssertionError("incomplete background commit")
        os._exit(73)  # No context exit or interpreter cleanup can help the recovery.


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ReplayRestart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_restart_matches_every_update_of_uninterrupted_training(self):
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--write-prefix", str(self.root)], cwd=ROOT, timeout=90)
        self.assertEqual(child.returncode, 73)
        plain = _Session()
        expected = [(plain.advance(), plain.bits()) for _ in range(END)]
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                session = _Session(seed=99)
                session.model.eval()
                run = session.history(self.root / mode, resume=True)
                self.assertEqual((run.name, run.step, run.head), ("main", SPLIT, SPLIT))
                self.assertEqual(session.bits(), expected[SPLIT - 1][1])
                for number in range(SPLIT + 1, END + 1):
                    self.assertEqual(session.advance(run), expected[number - 1][0], number)
                    self.assertEqual(session.bits(), expected[number - 1][1], number)
                self.assertEqual(run.head, END)

    def test_failed_publication_rewinds_the_whole_batch_for_retry(self):
        plain = _Session()
        for _ in range(2):
            plain.advance()
        committed = plain.bits()
        # Publication fails just as StepLR applies a new learning rate.
        next_loss, next_state = plain.advance(), plain.bits()
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                session = _Session()
                run = session.history(self.root / mode)
                for _ in range(2):
                    session.advance(run)
                with patch("mlcodec_replay._step.os.replace", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        if mode == "sync":
                            session.advance(run)
                        else:
                            with run.async_writer() as writer:
                                session.advance(writer)
                                writer.flush()
                self.assertEqual((run.step, run.head), (2, 2))
                self.assertEqual(session.bits(), committed)
                self.assertEqual(session.advance(run), next_loss)
                self.assertEqual(session.bits(), next_state)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--write-prefix"]:
        _write_prefix(Path(sys.argv[2]))
    else:
        unittest.main()
