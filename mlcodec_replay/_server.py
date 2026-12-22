"""Local, capability-scoped HTTP interface for Replay histories.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
import math
import secrets
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from ._base import save_base
from ._history import Replay
from ._store import check_number

_MAX_BODY = 64 * 1024
_FIELDS = {
    "data": {"op", "verify"},
    "diff": {"op", "branch", "step", "other_branch", "other_step"},
    "fork": {"op", "branch", "step", "name"},
    "recover": {"op", "branch"},
    "export": {"op", "branch", "step"},
}


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _validate(data):
    if not isinstance(data, dict) or not isinstance(data.get("op"), str):
        raise ValueError("expected an action object")
    op = data["op"]
    if op == "data":
        data.setdefault("verify", False)
    if data.keys() != _FIELDS.get(op):
        raise ValueError("unknown action or unexpected fields")
    if op == "data" and not isinstance(data["verify"], bool):
        raise ValueError("verify must be a boolean")
    for key in ("branch", "other_branch", "name"):
        if key in data and not isinstance(data[key], str):
            raise ValueError("%s must be a string" % key)
    for key in ("step", "other_step"):
        if key in data:
            check_number(data[key])
    return op


class _Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        # The URL grants access to the history. Never log requests or Referer.
        pass

    def _headers(self, status, kind, size, attachment=False):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src data: blob:; font-src data:; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if attachment:
            self.send_header("Content-Disposition", 'attachment; filename="replay.npz"')
        self.end_headers()

    def _json(self, result, status=200):
        body = json.dumps(_finite(result), allow_nan=False, separators=(",", ":")).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        # Omit raw input even for malformed requests handled by the HTTP parser.
        self.close_connection = True
        self._json({"error": self.responses.get(code, ("Invalid request",))[0]}, code)

    def _dispatch(self):
        server = self.server
        post = self.command == "POST"
        if self.headers.get_all("Host") != [server.host]:
            return self.send_error(403)
        if (post or "Origin" in self.headers) and self.headers.get_all("Origin") != [server.origin]:
            return self.send_error(403)
        if self.path != server.route + ("action" if post else ""):
            return self.send_error(404)
        if not post:
            from ._dashboard import render
            with server.lock:
                html = render(server.run, verify=False, live=True).encode("utf-8")
            self._headers(200, "text/html; charset=utf-8", len(html))
            return self.wfile.write(html)

        if (len(self.headers.get_all("Content-Type", [])) != 1 or
                self.headers.get_content_type() != "application/json"):
            return self.send_error(415)
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdecimal():
            return self.send_error(400)
        length = int(lengths[0])
        if length > _MAX_BODY:
            return self.send_error(413)
        body = self.rfile.read(length)
        if len(body) != length:
            return self.send_error(400)
        data = json.loads(body.decode("utf-8"))
        op = _validate(data)
        if op == "export":
            return self._export(data)
        with server.lock:
            if op == "data":
                from ._dashboard import snapshot
                result = snapshot(server.run, verify=data["verify"])
            elif op == "recover":
                run = server.run
                resumed = Replay.resume(run._store.root, branch=data["branch"], threads=run._threads)
                result = resumed.recovery._asdict()
            else:
                view = self._view(data)
                if op == "fork":
                    result = {"branch": view.branch(data["step"], name=data["name"])}
                else:
                    result = view.diff(data["step"], data["other_step"], other_branch=data["other_branch"])
        self._json(result)

    def _view(self, data):
        # Never apply a browser request to the training process's live optimizer.
        run = self.server.run
        return Replay.open(run._store.root, branch=data["branch"], threads=run._threads)

    def _export(self, data):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "replay.npz"
            with self.server.lock:
                size = save_base(path, self._view(data).restore(data["step"]))
            with path.open("rb") as archive:
                self._headers(200, "application/octet-stream", size, attachment=True)
                shutil.copyfileobj(archive, self.wfile)

    def do_GET(self):
        try:
            self._dispatch()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (ValueError, RecursionError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:
            self._json({"error": str(exc) or "Replay operation failed"}, 500)

    do_POST = do_GET


def make_server(run, port=0):
    """Bind only to IPv4 loopback. Keep the returned server.url private."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.host = "127.0.0.1:%d" % server.server_port
    server.origin = "http://" + server.host
    server.route = "/" + secrets.token_urlsafe(32) + "/"
    server.url = server.origin + server.route
    server.run = run
    # Serialize decoding to avoid multiple simultaneous model copies in RAM.
    server.lock = Lock()
    return server


def serve(run, port=0, open_browser=False):
    """Serve one history until interrupted. The URL expires when the server stops."""
    with make_server(run, port) as server:
        print("MLCodec Replay (private local URL) " + server.url, flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
