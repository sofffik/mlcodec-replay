"""Integrity and failure tests for optional policies, commit groups and snapshot reads."""
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlcodec_replay as R
from mlcodec_replay.__main__ import main
from mlcodec_replay._store import fingerprint, Store
from mlcodec_replay._metadata import annotation

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class Policy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(45)
        self.net = torch.nn.Linear(16, 8)
        self.net.register_buffer("extra", torch.zeros(16384))
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=0.005)
        self.context = R.TrainingState(self.net)
        self.path = self.root / "run"

    def create(self, **options):
        return R.Replay.create(self.path, self.opt, training=self.context, adaptive=True,
                               threads=1, **options)

    def update(self, writer, value):
        self.opt.zero_grad(set_to_none=True)
        self.net(torch.ones(1, 16)).sum().backward()
        self.net.extra[0] += 1
        return writer.record(metrics={"loss": value})

    def test_reopen_adaptive_training_metadata_and_corruption(self):
        run = self.create()
        for i in range(3):
            self.update(run, i)
        run.log_metrics({"val_loss": 0.125})
        self.assertEqual(run.metrics(), {"loss": 2., "val_loss": .125})
        original = self.context.capture()
        reader = R.Replay.open(self.path)
        with reader._store.transaction(write=True) as db:
            self.assertEqual(annotation(db, 4).training, original)
            self.assertLess(db.execute("SELECT sum(length(body)) FROM training_chunks").fetchone()[0],
                            len(original))
            block = db.execute("SELECT training FROM annotations WHERE node=4").fetchone()[0][-32:]
            db.execute("UPDATE training_chunks SET body=x'00' WHERE digest=?", (block,))
        self.assertFalse(reader.verify()[-1]["valid"])
        restored = R.Replay.resume(self.path, self.opt, training=self.context)
        self.assertTrue(restored._store.adaptive)
        self.assertEqual((restored.step, self.net.extra[0].item()), (2, 2))
        self.assertNotEqual(restored.name, "main")

    def test_shared_deltas_and_storage_totals(self):
        run = self.create()
        self.update(run, 1)
        self.update(run, 2)
        run.branch(0, name="twin")
        self.update(run, 3)
        self.update(run, 4)
        sizes = run.storage()
        self.assertEqual((sizes["unique_nodes"], sizes["shared_nodes"]), (5, 1))
        self.assertFalse(sizes["estimated"])
        self.assertEqual(sizes["disk_bytes"], sizes["index_bytes"] + sizes["object_bytes"])
        if os.name == "posix":
            self.assertGreater(sizes["hardlink_bytes"], 0)
        self.assertEqual(run.diff(2, 2, other_branch="main")["changed"], 0)
        self.assertEqual(R.Replay.open(self.path).metrics(2), {"loss": 2.})
        run.branch(0, name="unlinked")
        with patch("mlcodec_replay._store.os.link", side_effect=OSError("unsupported")):
            self.update(run, 7)
        self.assertTrue(run.verify()[-1]["valid"])

    def test_byte_budget_resets_delta_chain_even_in_async_mode(self):
        run = self.create(max_chain_bytes=1, checkpoint_interval=0)
        with run.async_writer() as writer:
            self.update(writer, 0)
            self.update(writer, 1)
        self.assertEqual(len(list(self.path.rglob("*.npz"))), 3)
        reopened = R.Replay.open(self.path, self.opt, training=self.context)
        self.assertEqual(reopened._store.max_chain_bytes, 1)
        self.assertEqual(reopened.metrics(2), {"loss": 1.})
        self.assertTrue(all(entry["valid"] for entry in reopened.verify()))

    def test_restore_many_multiple_bases_and_mutable_results(self):
        run = self.create(checkpoint_interval=3)
        for i in range(7):
            self.update(run, i)
        expected = {step: fingerprint(run.restore(step)) for step in (0, 1, 2, 4, 6, 7)}
        run.restore(5)
        decode = Store._decode
        with patch.object(Store, "_decode", autospec=True, side_effect=decode) as calls:
            snapshots = run.restore_many([4, 1, 6, 7, 2, 0, 4], workers=3)
        self.assertEqual(calls.call_count, 7)
        self.assertEqual(list(snapshots), [4, 1, 6, 7, 2, 0])
        self.assertEqual({n: fingerprint(s) for n, s in snapshots.items()}, expected)
        self.assertEqual(run.step, 5)
        self.assertEqual(run.restore_many([]), {})
        with self.assertRaises(ValueError):
            run.restore_many([4, 2], workers=0)
        with self.assertRaises(ValueError):
            run.restore_many([4, 9])
        snapshots[4]["p0.0"]["w"][:] = 42
        self.assertEqual(fingerprint(run.restore(4)), expected[4])

    def test_group_publication_and_abort(self):
        run = self.create()
        with run.grouped_writer() as writer:
            for n in range(3):
                self.assertEqual(self.update(writer, n), n + 1)
                self.assertEqual(R.Replay.open(self.path).head, 0)
        self.assertEqual(run.head, 3)
        with self.assertRaises(RuntimeError):
            writer.record()
        saved = self.context.capture()
        before = fingerprint(run.restore(3))
        with self.assertRaisesRegex(OSError, "interrupt"):
            with run.grouped_writer() as writer:
                self.update(writer, 7)
                self.update(writer, 8)
                raise OSError("interrupt")
        self.assertEqual((run.step, run.head), (3, 3))
        self.assertEqual(fingerprint(run._rec.state()), before)
        self.assertEqual(self.context.capture(), saved)
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            with run.grouped_writer() as writer:
                self.update(writer, 7)
                with self.assertRaises(ValueError):
                    writer.record(metrics={"loss": float("nan")})
        self.assertEqual((run.step, run.head), (3, 3))
        self.assertEqual(self.update(run, 9), 4)
        self.assertTrue(all(r["valid"] for r in run.verify()))

    def test_cli_storage_events_compact(self):
        run = self.create()
        self.update(run, 7)
        for command, options in (("storage", []), ("events", []),
                                 ("compact", ["-o", self.root / "tail", "--keep-last", 1])):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([command, str(self.path), *map(str, options)]), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result, run.storage() if command == "storage" else
                             [] if command == "events" else dict(start=1, step=1, storage=result["storage"]))
        self.assertEqual(R.Replay.open(self.root / "tail").metrics(), {"loss": 7.})


if __name__ == "__main__":
    unittest.main()
