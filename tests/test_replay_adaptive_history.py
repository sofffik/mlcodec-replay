"""End-to-end coverage of format selection across the indexed history API."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay import _stream, distributed
from mlcodec_replay._dashboard import snapshot
from mlcodec_replay._store import fingerprint

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class AdaptiveHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "run"
        self.p = torch.nn.Parameter(torch.linspace(-1, 1, 8192))
        self.opt = torch.optim.AdamW([self.p], lr=0.001, fused=True)

    def gradient(self, step):
        self.p.grad = torch.zeros_like(self.p)
        self.p.grad[step::103] = 1.0 / (step + 2)

    def record(self, writer):
        self.gradient(writer.step + 1)
        writer.record()

    def check_version(self, run, version=3):
        with run._store.transaction() as db:
            self.assertEqual(db.execute("SELECT version FROM config").fetchone()[0], version)
        for file in run._store.objects.glob("*.mlrs"):
            self.assertEqual(R.step_info(file)["format"], min(version, 2))
        self.assertTrue(all(x["valid"] for x in run.verify()))

    def test_version_selected_before_first_delta_and_inherited(self):
        # A v1 reader must reject an incompatible writer even before its first delta.
        for version, storage in ((1, True), (3, False), (3, True)):
            path = self.root / ("%s-%s" % (version, storage))
            level = "adaptive" if version == 3 else "balanced"
            run = R.Replay.create(path, self.opt, level=level, adaptive=storage)
            self.check_version(run, version)
            self.assertEqual(R.Replay.open(path).compression_level, level)
            self.record(run)
            for load in (R.Replay.open, R.Replay.resume):
                run = load(path, self.opt)
                self.assertEqual(run.compression_level, level)
                self.assertEqual(run._store.adaptive, storage)
                self.record(run)
            self.check_version(run, version)

    def test_recorder_passes_the_matrix_shape(self):
        p = torch.nn.Parameter(torch.zeros(256, 256))
        opt = torch.optim.AdamW([p], lr=0.001, fused=True)
        run = R.Replay.create(self.path, opt, level="adaptive")
        grad = p.grad = torch.randn(256, 1) @ torch.randn(1, 256)
        run.record()
        file, = run._store.objects.glob("*.mlrs")
        tensor, = R.step_info(file)["tensors"]
        self.assertEqual((tensor["rows"], tensor["codecs"]["g"]), (256, "stream"))
        flat = _stream.encode(grad.numpy().reshape(-1).view(np.uint32), 0, 1)[0]
        self.assertLess(tensor["parts"]["g"][1], 0.8 * len(flat))
        self.check_version(run)

    def test_history_of_replay_1_3_is_continued_in_its_own_form(self):
        self.p = torch.nn.Parameter(torch.linspace(-1, 1, 8192).reshape(64, 128))
        self.opt = torch.optim.AdamW([self.p], lr=0.001, fused=True)
        run = R.Replay.create(self.path, self.opt, level="adaptive2")
        for load in (R.Replay.open, R.Replay.resume, R.Replay.open):
            self.p.grad = torch.randn(64, 1) @ torch.randn(1, 128)  # the present form would use a common vector
            run.record()
            self.assertEqual(run.compression_level, "adaptive")
            run = load(self.path, self.opt, level="adaptive")
        self.check_version(run, 2)
        for file in run._store.objects.glob("*.mlrs"):
            self.assertEqual({t["codecs"]["g"] for t in R.step_info(file)["tensors"]}, {"dense"})

    def test_mismatched_writers_fail_before_changing_the_optimizer(self):
        for version, level, wrong in ((1, 1, "adaptive"), (3, "adaptive", "balanced"), (3, "adaptive", 0)):
            path = self.root / str(wrong)
            run = R.Replay.create(path, self.opt, level=level)
            self.record(run)
            before = self.p.detach().clone()
            with torch.no_grad():
                self.p.add_(1)
            for load in (R.Replay.open, R.Replay.resume):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    load(path, self.opt, level=wrong)
                self.assertTrue(torch.equal(before + 1, self.p))
            self.check_version(run, version)
        with run._store.transaction(write=True) as db:
            db.execute("UPDATE config SET version=99")
        with self.assertRaisesRegex(R.DecodeError, "unsupported"):
            R.Replay.resume(path)

    def test_writers_preview_and_branch_survive_restart(self):
        run = R.Replay.create(self.path, self.opt, level="adaptive", adaptive=True,
                              checkpoint_interval=3, threads=1)
        with run.async_writer(max_pending=4, commit_every=2) as writer:
            for _ in range(4):
                self.record(writer)
        expected = fingerprint(R.TorchStepRecorder(self.opt).state())
        run = R.Replay.resume(self.path, self.opt)
        self.assertEqual(fingerprint(run.restore(4)), expected)
        self.assertEqual(fingerprint(run.what_if(4, lr=0.001)), expected)
        self.assertNotEqual(fingerprint(run.what_if(4, lr=0.01)), expected)
        run.branch(3, name="trial")
        with run.grouped_writer() as writer:
            self.record(writer)
        self.assertEqual(run.diff(4, 4, other_branch="main")["changed"], 0)
        run.optimize(step=3, search_space={"lr": [0.001, 0.01]}, horizon=1,
                     train_step=self.gradient, evaluate=lambda: self.p.square().mean(), adopt=True)
        self.check_version(run)

    def test_reopen_with_training_state_and_byte_limit(self):
        model = torch.nn.ParameterList([self.p])
        model.register_buffer("epoch", torch.tensor(0))
        training = R.TrainingState(model)
        run = R.Replay.create(self.path, self.opt, model.named_parameters(), level="adaptive",
                              training=training, adaptive=True, max_chain_bytes=1)
        model.epoch.add_(1)
        self.record(run)
        self.assertFalse(list(run._store.objects.glob("*.mlrs")))
        model.epoch.add_(1)
        resumed = R.Replay.resume(self.path, self.opt, model.named_parameters(), training=training)
        self.assertEqual((resumed.compression_level, model.epoch.item()), ("adaptive", 1))
        self.record(resumed)
        self.assertEqual(resumed.step, 2)
        self.check_version(resumed)

    def test_studio_shows_verified_codec_sizes(self):
        run = R.Replay.create(self.path, self.opt, level="adaptive")
        self.record(run)
        fast = snapshot(run)
        self.assertEqual(fast["history_version"], 3)
        self.assertFalse(any("codecs" in node for node in fast["nodes"].values()))
        report = snapshot(run, verify=True)
        delta, = [node for node in report["nodes"].values() if not node["base"]]
        self.assertGreater(delta["codecs"]["sparse"], 8)
        self.assertLess(sum(delta["codecs"].values()), delta["size"])

    def test_retention_and_corrupt_tail_recovery(self):
        run = R.Replay.create(self.path, self.opt, level="adaptive", checkpoint_interval=0)
        for _ in range(3):
            self.record(run)
        copy = run.compact(self.root / "copy", keep_last=2)
        self.check_version(copy)
        dest = self.root / "rolling"
        with run.rolling_writer(dest, keep_last=2) as writer:
            self.record(writer)
        saved = R.RollingWriter.open(dest)
        self.check_version(saved)
        saved._store._path(saved._cursor[1], False).unlink()
        recovered = R.Replay.resume(saved._store.root, self.opt)
        self.assertEqual((recovered.step, recovered.compression_level), (3, "adaptive"))
        self.record(recovered)
        self.check_version(recovered)

    def test_distributed_resume_inherits_format(self):
        # Exercise the actual distributed coordinator on a one-rank transport.
        with patch.object(distributed, "_group", return_value=(0, 1)), \
                patch.object(distributed, "_exchange", side_effect=lambda msg: [msg]):
            cls = distributed.DistributedReplay
            run = cls.create(self.path, self.opt, level="adaptive")
            self.record(run)
            with self.assertRaisesRegex(distributed.DistributedReplayError, "incompatible"):
                cls.resume(self.path, self.opt, level=1)
            run = cls.resume(self.path, self.opt)
            self.record(run)
            self.check_version(run.local)
