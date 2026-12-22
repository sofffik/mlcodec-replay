"""Exercise the command line against real, unbound Replay histories without torch."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlcodec_replay import Replay, load_base
from mlcodec_replay.__main__ import main
from mlcodec_replay._store import Store


class ReplayCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "tiny run"
        store = Store(self.path)
        layout = '["SGD",[[[["w",[2]]],{}]]]'
        settings = '[{"lr":0.1}]'
        initial = {"w": {"w": np.array([1., 2.], np.float32)}}
        updated = {"w": {"w": np.array([3., 4.], np.float32)}}
        parent, _ = store.initialize(4, 1, layout, initial, settings)
        with store.transaction(write=True) as db:
            child, _ = store.append(db, "main", 5, parent, 5, updated, settings)
        self.tip = store._path(child, True)
        Replay.open(self.path).branch(step=4, name="other")

    def cli(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(map(str, args)))
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue().strip(), err.getvalue().strip()

    def test_module_restore_and_non_overwrite(self):
        target = self.root / "out" / "state.npz"
        args = ("restore", self.path, "--branch", "other", "--step", "4", "-o", target)
        result = subprocess.run([sys.executable, "-m", "mlcodec_replay", *map(str, args)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        np.testing.assert_array_equal(load_base(target)["w"]["w"], [1., 2.])
        before = target.read_bytes()
        _, err = self.cli("restore", self.path, "--step", 5, "--output", target, status=1)
        self.assertIn("already exists", err)
        self.assertEqual(target.read_bytes(), before)
        missing = self.root / "missing.npz"
        _, err = self.cli("restore", self.path, "--step", 8, "--output", missing, status=1)
        self.assertIn("unavailable", err)
        self.assertFalse(missing.exists())

    def test_export_on_a_mount_without_hard_links(self):
        target = self.root / "archive.npz"
        with patch("os.link", side_effect=OSError("hard links unavailable")):
            self.cli("restore", self.path, "--step", 5, "-o", target)
        np.testing.assert_array_equal(load_base(target)["w"]["w"], [3., 4.])

    def test_verify_fails_then_recover_forks_without_truncation(self):
        missing, _ = self.cli("verify", self.path, "--branch", "absent", status=1)
        self.assertIn("unknown branch", json.loads(missing)["error"])
        self.tip.unlink()
        result, _ = self.cli("verify", self.path, status=1)
        report = json.loads(result)
        self.assertFalse(report["valid"])
        self.assertEqual(report["checked"], 2)
        self.assertEqual(report["invalid"][0]["step"], 5)
        self.assertTrue(report["invalid"][0]["reason"])
        result, _ = self.cli("recover", self.path, "--branch", "other")
        self.assertEqual(json.loads(result)["branch"], "other")
        result, _ = self.cli("recover", self.path)
        recovered = json.loads(result)
        self.assertEqual((recovered["source"], recovered["requested_step"], recovered["step"]),
                         ("main", 5, 4))
        branch = recovered["branch"]
        self.assertTrue(branch.startswith("recovery-"))
        self.assertEqual(Replay.open(self.path).branches(), {"main": 5, "other": 4, branch: 4})
        result, _ = self.cli("verify", self.path, "--branch", branch)
        self.assertEqual(json.loads(result), dict(branch=branch, checked=1, valid=True, invalid=[]))

    def test_ui_routes_options_without_opening_browser(self):
        with patch("mlcodec_replay._server.serve") as serve:
            self.cli("ui", self.path, "--branch", "other", "--port", "0", "--open")
            self.assertEqual(serve.call_args.args[0].name, "other")
            self.assertEqual(serve.call_args.kwargs, dict(port=0, open_browser=True))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(["ui", str(self.path), "--port", "65536"])
        self.assertEqual(caught.exception.code, 2)

    def test_dashboard_and_demo_protect_existing_reports(self):
        target = self.root / "training.html"
        self.cli("dashboard", self.path, "--branch", "other", "--verify", "--output", target)
        self.assertIn("<html", target.read_text(encoding="utf-8").lower())
        history = self.root / "demo"
        with patch("mlcodec_replay.studio_demo.run", return_value=Replay.open(self.path)) as train:
            self.cli("demo", history, "-o", target, status=1)
            train.assert_not_called()
            target.unlink()
            self.cli("demo", history, "-o", target)
            train.assert_called_once_with(history, advanced=False, level="balanced")
            self.assertIn("<html", target.read_text(encoding="utf-8").lower())
            target.unlink()
            self.cli("demo", history, "--advanced", "--level", "adaptive", "-o", target)
            train.assert_called_with(history, advanced=True, level="adaptive")


if __name__ == "__main__":
    unittest.main()
