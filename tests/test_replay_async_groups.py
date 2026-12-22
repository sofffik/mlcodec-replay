"""Atomic publication, flush barriers and recovery for groups of background writes."""
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay._store import fingerprint

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AsyncGroups(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(781)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.2))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01, foreach=False)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=2, gamma=0.5)
        self.training = R.TrainingState(self.model, scheduler=self.scheduler)
        self.run = R.Replay.create(self.path, self.opt, self.model.named_parameters(),
                                   checkpoint_interval=4, training=self.training,
                                   adaptive=True, threads=1)
        self.rec = R.TorchStepRecorder(self.opt, self.model.named_parameters())
        self.expected = {0: fingerprint(self.rec.state())}

    def update(self, writer, n):
        self.opt.zero_grad(set_to_none=True)
        self.model(torch.randn(7, 3)).square().mean().backward()
        self.assertEqual(writer.record(metrics={"batch": n}, after_step=self.scheduler.step), n)
        self.expected[n] = fingerprint(self.rec.state())

    def check_history(self, end):
        reader = R.Replay.open(self.path, threads=1)
        self.assertEqual((reader.step, reader.head), (end, end))
        for n in range(end + 1):
            self.assertEqual(fingerprint(reader.restore(n)), self.expected[n])
            if n:
                self.assertEqual(reader.metrics(n), {"batch": n})
        self.assertTrue(all(row["valid"] for row in reader.verify()))

    def test_limits_and_partial_groups_on_flush_and_exit(self):
        for batch in (False, True, 0, -1, 1.5, 5):
            with self.subTest(batch=batch):
                with self.assertRaises(ValueError), self.run.async_writer(max_pending=4, commit_every=batch):
                    pass
        with self.run.async_writer(max_pending=3, commit_every=3) as writer:
            self.assertEqual(writer.flush(), 0)
            for n in (1, 2):
                self.update(writer, n)
            self.assertEqual((writer.pending, writer.committed_step, self.run.step), (2, 0, 0))
            self.check_history(0)
            self.assertEqual(writer.flush(), 2)
            self.assertEqual((writer.pending, writer.committed_step, self.run.step), (0, 2, 2))
            self.check_history(2)
            self.update(writer, 3)
            self.update(writer, 4)
            self.assertEqual((writer.pending, writer.committed_step, self.run.step), (2, 2, 2))
            self.check_history(2)
        self.assertEqual((writer.pending, writer.committed_step, self.run.step), (0, 4, 4))
        self.check_history(4)

    def test_large_group_limit_drains_only_the_available_jobs(self):
        # A queue limit can be a Python integer larger than an islice stop.
        limit = sys.maxsize + 1
        with self.run.async_writer(max_pending=limit, commit_every=limit) as writer:
            self.update(writer, 1)
        self.assertEqual((writer.pending, writer.committed_step), (0, 1))
        self.check_history(1)

    def test_full_group_hidden_until_transaction_commits(self):
        entered, release = threading.Event(), threading.Event()
        append = self.run._store.append
        connections = []

        def pause(db, branch, step, *args, **kwargs):
            result = append(db, branch, step, *args, **kwargs)
            connections.append(db)
            if step == 2:
                entered.set()
                if not release.wait(10):
                    raise AssertionError("reader did not release the second write")
            return result

        store = self.run._store
        with patch.object(store, "append", pause), patch.object(store, "sync_objects", wraps=store.sync_objects) as sync:
            with self.run.async_writer(max_pending=4, commit_every=3) as writer:
                try:
                    for n in (1, 2, 3):
                        self.update(writer, n)
                    self.assertTrue(entered.wait(10))
                    self.assertEqual((writer.step, writer.committed_step, self.run.step), (3, 0, 0))
                    self.assertIs(connections[0], connections[1])
                    self.check_history(0)
                    self.update(writer, 4)
                    self.assertEqual(writer.pending, 4)
                finally:
                    release.set()
                # Trigger backpressure. A full group must commit without an explicit flush.
                self.update(writer, 5)
                self.assertEqual((writer.committed_step, writer.pending, self.run.step), (3, 2, 3))
                self.check_history(3)
                self.assertEqual(writer.flush(), 5)
            self.assertEqual(sync.call_count, 2)  # one directory sync per group, including the tail
        self.check_history(5)

    def test_sync_group_defers_one_directory_sync_and_undoes_failure(self):
        store = self.run._store
        with patch.object(store, "sync_objects", wraps=store.sync_objects) as sync:
            with self.run.grouped_writer() as writer:
                self.update(writer, 1)
                self.update(writer, 2)
                sync.assert_not_called()
            sync.assert_called_once_with()
        state = self.training.capture()
        with patch.object(store, "sync_objects", side_effect=OSError("sync failed")):
            with self.assertRaisesRegex(OSError, "sync failed"):
                with self.run.grouped_writer() as writer:
                    self.update(writer, 3)
                    self.update(writer, 4)
        self.assertEqual(self.training.capture(), state)
        self.assertEqual(fingerprint(self.rec.state()), self.expected[2])
        self.check_history(2)

    def test_group_allocation_failure_wakes_flush_and_restores_parent(self):
        with self.run.async_writer(max_pending=4, commit_every=3) as writer:
            self.update(writer, 1)
            with patch("mlcodec_replay._async.islice", side_effect=MemoryError("group")):
                with self.assertRaisesRegex(MemoryError, "group"):
                    writer.flush()
        self.assertEqual((writer.pending, self.run.step), (0, 0))
        self.assertEqual(fingerprint(self.rec.state()), self.expected[0])
        self.check_history(0)

    def test_abrupt_exit_after_second_insert_leaves_no_partial_group(self):
        # The second insert also crosses the periodic checkpoint at step 4.
        for n in (1, 2):
            self.update(self.run, n)
        child = """
import os, sys, torch
import mlcodec_replay as replay
net = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.2))
opt = torch.optim.AdamW(net.parameters(), lr=0.01, foreach=False)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
run = replay.Replay.open(sys.argv[1], opt, net.named_parameters(),
                         training=replay.TrainingState(net, scheduler=scheduler))
append = run._store.append
def stop(db, branch, step, *args, **kwargs):
    result = append(db, branch, step, *args, **kwargs)
    if step == 4:
        os._exit(73)
    return result
run._store.append = stop
with run.async_writer(max_pending=3, commit_every=3) as writer:
    for i in range(3):
        opt.zero_grad(set_to_none=True)
        net(torch.randn(7, 3)).square().mean().backward()
        writer.record(after_step=scheduler.step)
"""
        process = subprocess.run([sys.executable, "-c", child, str(self.path)], timeout=60,
                                 cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(process.returncode, 73)
        self.check_history(2)
        resumed = R.Replay.resume(self.path, self.opt, self.model.named_parameters(), training=self.training)
        self.assertEqual((resumed.step, resumed.name), (2, "main"))
        with resumed.async_writer(max_pending=3, commit_every=3) as writer:
            for n in (3, 4, 5):
                self.update(writer, n)
        self.check_history(5)

    def test_partial_group_sync_failure_on_exit_restores_initial_state(self):
        context = self.training.capture()
        with patch.object(self.run._store, "sync_objects", side_effect=OSError("directory sync failed")):
            with self.assertRaisesRegex(OSError, "directory sync failed"):
                with self.run.async_writer(max_pending=4, commit_every=3) as writer:
                    self.update(writer, 1)
                    self.update(writer, 2)
        self.assertEqual((self.run.step, writer.step, writer.pending), (0, 0, 0))
        self.assertEqual(self.training.capture(), context)
        self.assertFalse(self.opt.state)
        self.assertEqual(fingerprint(self.rec.state()), self.expected[0])
        self.check_history(0)

    def test_failed_second_member_restores_last_group_on_owner_thread(self):
        owner = threading.get_ident()
        recovered_by = []
        restore = self.training.restore
        append = self.run._store.append

        def observed(blob):
            recovered_by.append(threading.get_ident())
            return restore(blob)

        def fail(db, branch, step, *args, **kwargs):
            result = append(db, branch, step, *args, **kwargs)
            if step == 5:
                raise OSError("second member failed")
            return result

        with patch.object(self.training, "restore", observed), patch.object(self.run._store, "append", fail):
            with self.run.async_writer(max_pending=3, commit_every=3) as writer:
                for n in (1, 2, 3):
                    self.update(writer, n)
                self.assertEqual(writer.flush(), 3)
                context = self.training.capture()
                lr = self.opt.param_groups[0]["lr"]
                for n in (4, 5, 6):
                    self.update(writer, n)
                with self.assertRaisesRegex(OSError, "second member failed"):
                    writer.flush()
                self.assertEqual((writer.pending, writer.step, writer.committed_step), (0, 3, 3))
        self.assertEqual(recovered_by, [owner])
        self.assertEqual(self.training.capture(), context)
        self.assertEqual(self.opt.param_groups[0]["lr"], lr)
        self.assertEqual(fingerprint(self.rec.state()), self.expected[3])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.check_history(3)
        # An orphaned checkpoint at step 4 must not prevent an exact retry.
        retry_targets = self.expected.copy()
        with self.run.async_writer(max_pending=3, commit_every=3) as writer:
            for n in (4, 5, 6):
                self.update(writer, n)
                self.assertEqual(self.expected[n], retry_targets[n])
        self.check_history(6)


if __name__ == "__main__":
    unittest.main()
