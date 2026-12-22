"""Studio projections use immutable node identities, exact tensor statistics and durable incidents."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay import Replay
from mlcodec_replay._dashboard import render, snapshot
from mlcodec_replay._store import Store


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.store = Store(self.path)
        self.settings = '[{"lr":0.1}]'
        self.label = '</script><script>alert("unsafe")</script>'
        layout = '["SGD",[[[["layer.weight",[2]]],{}]]]'
        self.store.initialize(10, 1, layout, self.state(0), self.settings)
        self.run = Replay.open(self.path)

    @staticmethod
    def state(value):
        return {"layer.weight": {"w": np.array([value, 2], dtype=np.float32)}}

    def advance(self, value):
        step, parent = self.run._cursor
        with self.store.transaction(write=True) as db:
            node, _ = self.store.append(db, self.run.name, step + 1, parent, step + 1,
                                        self.state(value), self.settings)
        self.run.restore()
        return node

    def test_prefix_tree_and_storage_use_shared_nodes_not_equal_values(self):
        self.advance(1)
        self.advance(2)
        self.run.branch(11, "zzz")
        self.advance(2)  # Identical parameters at step 12, different immutable node.
        self.run.branch(12, "aaa")
        self.advance(3)
        report = snapshot(self.run, verify=True)
        rows = report["branches"]
        by_name = {b["name"]: b for b in rows}
        self.assertIsNone(by_name["main"]["shared_with"])
        self.assertEqual(by_name["zzz"]["shared_step"], 11)
        self.assertEqual(rows[by_name["zzz"]["shared_with"]]["name"], "main")
        self.assertEqual(by_name["aaa"]["shared_step"], 12)
        self.assertEqual(rows[by_name["aaa"]["shared_with"]]["name"], "zzz")
        self.assertEqual(sorted(b["lane"] for b in rows), [0, 1, 2])
        self.assertEqual(report["storage"], self.run.storage())
        self.assertEqual(report["storage"]["unique_nodes"], 5)
        self.assertEqual(report["storage"]["shared_nodes"], 3)
        self.assertEqual(report["layers"], self.run.diff(12, 13))

    def test_fast_metadata_view_keeps_tensors_off_wire(self):
        self.assertIsNone(snapshot(self.run, layers=True)["layers"])
        self.advance(8)
        self.advance(2)
        self.run.restore(11)
        with patch.object(self.run._store, "_decode", side_effect=AssertionError("unexpected read")):
            self.assertIsNone(snapshot(self.run)["layers"])
            self.assertIn("const live=true", render(self.run, live=True))
        with patch.object(self.run._store, "read_pair", side_effect=AssertionError("duplicate decode")):
            report = snapshot(self.run, verify=True)
        self.assertEqual(report["layers"]["tensors"]["layer.weight"]["w"],
                         dict(status="modified", changed=1, total=2, max_abs=8.0, mean_abs=4.0))
        self.assertEqual(snapshot(self.run, layers=True)["layers"], self.run.diff(10, 11))
        self.assertEqual(self.run.step, 11)
        self.store._path(2, True).unlink()
        broken = snapshot(self.run, verify=True)
        self.assertIn(11, broken["branches"][0]["errors"])
        self.assertIsNone(broken["layers"])
        self.assertIsNone(snapshot(self.run, layers=True)["layers"])

    def test_legacy_and_pruned_trials_and_escaped_incidents(self):
        first = self.advance(1)
        second = self.advance(2)
        with self.store.transaction(write=True) as db:
            db.execute("CREATE TABLE trials(node,study,params,score,mode,horizon)")
            db.execute("INSERT INTO trials VALUES(?, 'legacy', '{}', 1, 'max', 1)", (first,))
        legacy, = snapshot(self.run)["trials"]
        self.assertEqual((legacy["strategy"], legacy["target_horizon"], legacy["pruned"]), ("grid", 1, False))
        with self.store.transaction(write=True) as db:
            db.execute("CREATE TABLE trial_details(node,strategy,pruned,target_horizon,interim)")
            db.execute("INSERT INTO trials VALUES(?, 'new', '{}', 100, 'max', 2)", (second,))
            db.execute("INSERT INTO trial_details VALUES(?, 'bayes', 1, 9, '[]')", (second,))
        pruned, legacy = snapshot(self.run)["trials"]
        self.assertEqual((pruned["strategy"], pruned["target_horizon"], pruned["pruned"]), ("bayes", 9, True))
        self.assertIsNone(pruned["score"])
        self.assertEqual(legacy["score"], 1)
        incident = dict(id=1, branch="main", source=self.label, step=10, attempted_step=12,
                        action="fork", reason="loss_spike", learning_rates=[0.1], weight_decays=[0.01])
        with patch.object(self.run, "events", return_value=[incident]):
            self.assertEqual(snapshot(self.run)["events"], [incident])
            page = render(self.run, verify=True)
            self.assertNotIn(self.label, page)
            self.assertEqual(page.count("</script>"), 1)
            self.assertIn("loss_spike", page)


if __name__ == "__main__":
    unittest.main()
