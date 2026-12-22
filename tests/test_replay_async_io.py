"""Exercise the background writer with deterministic I/O stalls and failures."""
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay import _history, _store

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AsyncWriterIO(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "history"
        self.p = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.opt = torch.optim.AdamW([self.p], lr=0.01)
        self.run = R.Replay.create(self.path, self.opt)
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.error = None
        self.write = _store._write_parts

    def stalled_write(self, *args, **kwargs):
        self.calls.append(threading.get_ident())
        self.started.set()
        if not self.release.wait(10):
            raise AssertionError("trainer did not release the background writer")
        if self.error is not None:
            raise self.error
        return self.write(*args, **kwargs)

    def update(self, writer, n):
        self.p.grad = torch.full_like(self.p, n)
        self.assertEqual(writer.record(), n)

    def live_digest(self):
        return _store.fingerprint(R.TorchStepRecorder(self.opt).state())

    def test_overlap_and_capacity_before_optimizer_step(self):
        owner = threading.get_ident()
        observed = []

        def release_on_wait(*args, **kwargs):
            # Release I/O only once the trainer actually waits for space. No sleeps.
            if threading.get_ident() == owner and not observed:
                observed.append(self.opt.state[self.p]["step"].item())
                self.release.set()
            return wait(*args, **kwargs)

        with patch.object(_store, "_write_parts", self.stalled_write):
            with self.run.async_writer(max_pending=2) as writer:
                try:
                    self.update(writer, 1)
                    self.assertTrue(self.started.wait(10))
                    self.assertNotEqual(self.calls[0], owner)
                    self.update(writer, 2)
                    self.assertEqual((writer.step, writer.pending), (2, 2))
                    self.assertEqual((writer.committed_step, self.run.step), (0, 0))
                    self.assertEqual(R.Replay.open(self.path).step, 0)
                    wait = writer._condition.wait
                    with patch.object(writer._condition, "wait", release_on_wait):
                        self.update(writer, 3)
                    self.assertEqual(observed, [2])
                finally:
                    self.release.set()
                self.assertEqual(writer.flush(), 3)
                self.assertEqual((writer.pending, writer.committed_step, self.run.step), (0, 3, 3))
        self.assertEqual(self.calls, [self.calls[0]] * 3)
        self.assertEqual(_store.fingerprint(R.Replay.open(self.path).restore()), self.live_digest())

    def test_second_delta_can_finish_encoding_before_first_write(self):
        encoded = threading.Event()
        calls = []
        encode = _history._encode_parts

        def observed(*args, **kwargs):
            result = encode(*args, **kwargs)
            calls.append(threading.get_ident())
            if len(calls) == 2:
                encoded.set()
            return result

        with patch("mlcodec_replay._async._can_overlap", return_value=True), \
                patch.object(_history, "_encode_parts", observed), \
                patch.object(_store, "_write_parts", self.stalled_write):
            with self.run.async_writer(max_pending=2) as writer:
                try:
                    self.update(writer, 1)
                    self.assertTrue(self.started.wait(10))
                    self.update(writer, 2)
                    self.assertTrue(encoded.wait(10))
                    self.assertEqual((writer.committed_step, writer.pending), (0, 2))
                    self.assertEqual(self.calls, [self.calls[0]])
                    self.assertNotEqual(self.calls[0], calls[1])
                finally:
                    self.release.set()
                self.assertEqual(writer.flush(), 2)
        self.assertEqual(calls, [calls[0]] * 2)
        self.assertEqual(_store.fingerprint(R.Replay.open(self.path).restore()), self.live_digest())

    def test_failed_early_encoding_commits_only_its_predecessor(self):
        failed = threading.Event()
        encode = _history._encode_parts

        def fail_second(kind, groups, prev, grads, *args):
            if next(iter(grads.values()))[0] == 2:
                failed.set()
                raise OSError("encoding failed")
            return encode(kind, groups, prev, grads, *args)

        with patch("mlcodec_replay._async._can_overlap", return_value=True), \
                patch.object(_history, "_encode_parts", fail_second), \
                patch.object(_store, "_write_parts", self.stalled_write):
            with self.run.async_writer(max_pending=3) as writer:
                try:
                    self.update(writer, 1)
                    self.assertTrue(self.started.wait(10))
                    committed = self.live_digest()
                    self.update(writer, 2)
                    self.assertTrue(failed.wait(10))
                    self.update(writer, 3)
                finally:
                    self.release.set()
                with self.assertRaisesRegex(OSError, "encoding failed"):
                    writer.flush()
                self.assertEqual((writer.pending, writer.step, writer.committed_step), (0, 1, 1))
                self.assertEqual(self.live_digest(), committed)
        self.assertEqual(self.run.head, 1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(_store.fingerprint(self.run.restore()), committed)

    def test_checkpoint_and_single_thread_bypass_early_encoding(self):
        for threads in (1, 2):
            with self.subTest(threads=threads), patch.object(_store, "_PARALLEL_BYTES", 0):
                p = torch.nn.Parameter(torch.ones(3))
                opt = torch.optim.SGD([p], lr=0.125)
                run = R.Replay.create(self.path.parent / str(threads), opt,
                                      checkpoint_interval=2, threads=threads)
                with patch.object(_history, "_encode_parts", wraps=_history._encode_parts) as encode:
                    with run.async_writer(max_pending=2) as writer:
                        for _ in range(2):
                            p.grad = torch.ones_like(p)
                            writer.record()
                        writer.flush()
                        self.assertEqual(writer._encoder is None, threads == 1)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(run.head, 2)
                self.assertTrue((run.restore()["p0.0"]["w"] == 0.75).all())

    def test_encoder_shutdown_error_preserves_commit(self):
        def fail_after_shutdown(*args, **kwargs):
            close(*args, **kwargs)
            raise OSError("shutdown failed")

        with patch("mlcodec_replay._async._can_overlap", return_value=True):
            with self.assertRaisesRegex(OSError, "shutdown failed"):
                with self.run.async_writer() as writer:
                    self.update(writer, 1)
                    writer.flush()
                    close = writer._encoder.shutdown
                    writer._encoder.shutdown = fail_after_shutdown
        self.assertTrue(writer._finished.is_set())
        self.assertEqual((self.run.head, self.run.step), (1, 1))
        self.assertEqual(_store.fingerprint(R.Replay.open(self.path).restore()), self.live_digest())

    def test_failed_write_discards_successors_and_restores_last_commit(self):
        self.update(self.run, 1)
        committed = self.live_digest()
        self.error = OSError("injected storage error")
        with patch.object(_store, "_write_parts", self.stalled_write):
            with self.run.async_writer(max_pending=2) as writer:
                try:
                    self.opt.param_groups[0]["lr"] = 0.25
                    self.update(writer, 2)
                    self.assertTrue(self.started.wait(10))
                    self.update(writer, 3)
                    self.assertEqual(writer.pending, 2)
                finally:
                    self.release.set()
                with self.assertRaises(OSError) as caught:
                    writer.flush()
                self.assertIs(caught.exception, self.error)
                self.assertEqual(self.live_digest(), committed)
                self.assertEqual(self.opt.param_groups[0]["lr"], 0.01)
                self.assertIsNone(self.p.grad)
        self.assertEqual(len(self.calls), 1)
        reader = R.Replay.open(self.path)
        self.assertEqual((self.run.step, self.run.head, reader.step), (1, 1, 1))
        self.assertEqual(_store.fingerprint(reader.restore()), committed)
        self.update(self.run, 2)
        self.assertEqual(_store.fingerprint(reader.restore()), self.live_digest())

    def test_context_exit_surfaces_failure_on_first_update(self):
        initial = self.live_digest()
        self.error = OSError("injected storage error")
        with patch.object(_store, "_write_parts", self.stalled_write):
            with self.assertRaises(OSError) as caught:
                with self.run.async_writer(max_pending=1) as writer:
                    try:
                        self.update(writer, 1)
                        self.assertTrue(self.started.wait(10))
                    finally:
                        self.release.set()
            self.assertIs(caught.exception, self.error)
        self.assertEqual(self.live_digest(), initial)
        self.assertEqual(R.Replay.open(self.path).step, 0)
        self.assertFalse(self.opt.state)
        self.update(self.run, 1)

    def test_interrupted_submission_is_not_published(self):
        initial = self.live_digest()
        with self.run.async_writer() as writer:
            with patch.object(writer._condition, "notify_all", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.update(writer, 1)
            self.assertEqual((writer.pending, writer.step), (0, 0))
            self.assertEqual(initial, self.live_digest())
        self.assertEqual(R.Replay.open(self.path).head, 0)
        self.update(self.run, 1)

    def test_process_exit_before_index_commit_then_resume(self):
        self.update(self.run, 1)
        expected = self.live_digest()
        # Exit a child after writing the file and inserting the index entry
        # but before committing SQLite. The parent process must ignore the file.
        child = """
import os, sys, torch
import mlcodec_replay as replay
p = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
opt = torch.optim.AdamW([p], lr=0.01)
run = replay.Replay.open(sys.argv[1], opt)
append = run._store.append
def stop_before_commit(*args, **kwargs):
    append(*args, **kwargs)
    os._exit(73)
run._store.append = stop_before_commit
with run.async_writer() as writer:
    p.grad = torch.full_like(p, 42)
    writer.record()
"""
        proc = subprocess.run([sys.executable, "-c", child, str(self.path)], timeout=60,
                              cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(proc.returncode, 73)
        reader = R.Replay.open(self.path)
        self.assertEqual(reader.head, 1)
        self.assertEqual(_store.fingerprint(reader.restore()), expected)
        with self.assertRaises(ValueError):
            reader.restore(2)
        with self.run.async_writer() as writer:
            self.update(writer, 2)
        self.assertEqual(_store.fingerprint(reader.restore(2)), self.live_digest())

    def test_next_record_observes_failure_before_running_another_update(self):
        self.error = OSError("injected storage error")
        with patch.object(_store, "_write_parts", self.stalled_write):
            with self.run.async_writer(max_pending=1) as writer:
                try:
                    self.update(writer, 1)
                    self.assertTrue(self.started.wait(10))
                    self.p.grad = torch.full_like(self.p, 2)
                finally:
                    self.release.set()
                with patch.object(self.opt, "step", wraps=self.opt.step) as update:
                    with self.assertRaises(OSError) as caught:
                        writer.record()
                    self.assertIs(caught.exception, self.error)
                    update.assert_not_called()
        self.assertEqual((self.run.head, self.run.step), (0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
