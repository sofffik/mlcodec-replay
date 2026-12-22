"""Exercise the browser API over loopback, without PyTorch or an external service."""
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay import Replay, load_base
from mlcodec_replay._server import make_server, serve
from mlcodec_replay._store import Store


class ReplayServer(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        store = Store(directory.name)
        initial = {"layer/w": {"w": np.array([1., 2.], np.float32)}}
        current = {"layer/w": {"w": np.array([1., 5.], np.float32)}}
        layout = '["SGD",[[[["layer/w",[2]]],{}]]]'
        settings = '[{"lr":0.1}]'
        parent, _ = store.initialize(9, 1, layout, initial, settings)
        with store.transaction(write=True) as db:
            store.append(db, "main", 10, parent, 10, current, settings)
        self.run = Replay.open(directory.name)
        self.server = make_server(self.run)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        url = urlsplit(self.server.url)
        self.route = url.path
        self.headers = {"Origin": "http://" + url.netloc, "Content-Type": "application/json"}

    def request(self, method="POST", data=None, *, path=None, headers=None, status=200):
        if path is None:
            path = self.route + ("action" if method == "POST" else "")
        if headers is None:
            headers = self.headers if method == "POST" else {}
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data).encode()
        client = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            client.request(method, path, data, headers)
            response = client.getresponse()
            body = response.read()
            self.assertEqual(response.status, status, body[:200])
            self.assertEqual(int(response.headers["Content-Length"]), len(body))
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertEqual(response.headers["Referrer-Policy"], "no-referrer")
            self.assertNotIn("Access-Control-Allow-Origin", response.headers)
            if response.headers.get_content_type() == "application/json":
                body = json.loads(body)
            if status >= 400:
                self.assertTrue(body["error"])
            return body, response.headers
        finally:
            client.close()

    def test_private_url_and_browser_checks(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertGreater(len(self.route), 32)
        with make_server(self.run) as other:
            self.assertNotEqual(urlsplit(other.url).path, self.route)
        action = dict(op="fork", branch="main", step=9, name="forbidden")
        with patch("sys.stderr", new_callable=StringIO) as log:
            for path in ("/", "/index.html", self.route + "../", self.route + "history.sqlite3"):
                self.request("GET", path=path, status=404)
            self.request("GET", headers={"Host": "example.org"}, status=403)
            self.request("OPTIONS", status=501)
            self.request(data=action, path="/action", status=404)
            self.request(data=action, headers=dict(self.headers, Host="example.org"), status=403)
            self.request(data=action, headers=dict(self.headers, Origin="https://example.org"), status=403)
            self.request(data=action, headers={"Content-Type": "application/json"}, status=403)
            self.request(data=action, headers={**self.headers, "Content-Type": "text/plain"}, status=415)
            self.assertNotIn(self.route, log.getvalue())
        self.assertEqual(self.run.branches(), {"main": 10})

    def test_dashboard_and_verification(self):
        dashboard = Mock()
        dashboard.render.return_value = "<html>Шаг 10</html>"
        dashboard.snapshot.return_value = {"metrics": [float("nan"), float("inf"), 5]}
        with patch.dict(sys.modules, {"mlcodec_replay._dashboard": dashboard}):
            body, headers = self.request("GET")
            self.assertEqual(headers.get_content_type(), "text/html")
            self.assertEqual(body.decode(), dashboard.render.return_value)
            dashboard.render.assert_called_once_with(self.run, verify=False, live=True)
            result, _ = self.request(data={"op": "data", "verify": True})
            self.assertEqual(result, {"metrics": [None, None, 5]})
            dashboard.snapshot.assert_called_once_with(self.run, verify=True)

    def test_actual_page_and_non_destructive_recovery(self):
        page, _ = self.request("GET")
        self.assertIn(b"const live=true", page)
        self.run._store._path(2, True).unlink()
        result, _ = self.request(data=dict(op="recover", branch="main"))
        self.assertTrue(result["branch"].startswith("recovery-"))
        self.assertEqual((result["requested_step"], result["step"]), (10, 9))
        self.assertEqual((self.run.name, self.run.step), ("main", 10))
        summary, _ = self.request(data=dict(op="data", verify=True))
        self.assertIn("10", summary["branches"][0]["errors"])
        self.assertEqual(summary["branches"][1]["errors"], {})
        self.assertEqual(self.run.branches(), {"main": 10, result["branch"]: 9})

    def test_fork_diff_and_export_leave_training_cursor_untouched(self):
        fork = dict(op="fork", branch="main", step=9, name="новая")
        self.assertEqual(self.request(data=fork)[0], {"branch": "новая"})
        self.request(data=fork, status=400)
        self.assertEqual(self.run.branches(), {"main": 10, "новая": 9})
        diff = dict(op="diff", branch="main", step=10, other_branch="новая", other_step=9)
        report, _ = self.request(data=diff)
        self.assertEqual(report, self.run.diff(10, 9, other_branch="новая"))
        self.assertEqual(report["changed"], 1)
        body, headers = self.request(data=dict(op="export", branch="новая", step=9))
        self.assertEqual(headers["Content-Disposition"], 'attachment; filename="replay.npz"')
        self.assertEqual(load_base(BytesIO(body))["layer/w"]["w"].tolist(), [1., 2.])
        self.assertEqual((self.run.name, self.run.step), ("main", 10))

    def test_malformed_or_unavailable_actions_do_not_change_history(self):
        fork = dict(op="fork", branch="main", step=9, name="bad")
        for action in (b"invalid", [], {"op": "rollback"}, {"op": "data", "verify": "yes"},
                       dict(fork, path="../file"), dict(fork, name=None), dict(fork, step=True),
                       dict(fork, step=-1), dict(fork, step=11), dict(fork, branch="missing")):
            with self.subTest(action=action):
                self.request(data=action, status=400)
        self.request(data=b" " * 65537, status=413)
        self.assertEqual(self.run.branches(), {"main": 10})

    def test_serve_prints_browser_url_and_closes_on_interrupt(self):
        with patch("mlcodec_replay._server.make_server") as factory, patch("webbrowser.open") as browser, \
                patch("sys.stdout", new_callable=StringIO) as output:
            server = factory.return_value.__enter__.return_value
            server.url = self.server.url
            server.serve_forever.side_effect = KeyboardInterrupt
            serve(self.run, port=1234, open_browser=True)
            factory.assert_called_once_with(self.run, 1234)
            self.assertIn(server.url, output.getvalue())
            browser.assert_called_once_with(server.url)
            factory.return_value.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
