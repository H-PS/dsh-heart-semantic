"""Loopback-only local evidence viewer. Fixed assets, no directory serving."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from .state import Conflict, Workspace, unique_fields

ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/app.css": ("app.css", "text/css")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Never log browser paths, query strings or submitted data.
        pass

    def _reply(self, status, payload, kind="application/json"):
        if kind == "application/json":
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def _local(self, *, post=False):
        host = "127.0.0.1:" + str(self.server.server_port)
        origins = self.headers.get_all("Origin", [])
        return (self.headers.get_all("Host") == [host] and
                (origins == ["http://" + host] or (not post and not origins)) and
                self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin"))

    def do_GET(self):
        if not self._local():
            return self._reply(403, {"error": "local_only"})
        if self.path in ASSETS:
            asset, kind = ASSETS[self.path]
            return self._reply(200, Path(__file__).with_name(asset).read_bytes(), kind)
        if self.path == "/api/state":
            try:
                data = self.server.workspace.read()
            except (ValueError, OSError):
                return self._reply(503, {"error": "matrix_unavailable"})
            return self._reply(200, data)
        return self._reply(404, {"error": "not_found"})

    def do_POST(self):
        if not self._local(post=True):
            return self._reply(403, {"error": "local_only"})
        if self.path not in ("/api/query", "/api/change"):
            return self._reply(404, {"error": "not_found"})
        if self.headers.get_all("Content-Type") != ["application/json"] or "Transfer-Encoding" in self.headers:
            return self._reply(415, {"error": "expected_json"})
        try:
            length, = self.headers.get_all("Content-Length", [])
            if not length.isdecimal() or not 1 <= int(length) <= 8192:
                raise ValueError("size")
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise ValueError("truncated")
            row = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
            operation = self.server.workspace.change if self.path == "/api/change" else self.server.workspace.query
            return self._reply(200, operation(row))
        except PermissionError:
            return self._reply(403, {"error": "read_only"})
        except Conflict:
            return self._reply(409, {"error": "reload_revision"})
        except (TypeError, ValueError, RecursionError):
            return self._reply(400, {"error": "invalid_input"})


def serve(port=9070, **options):
    workspace = Workspace(**options)
    workspace.read()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.workspace = workspace
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9070)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", type=Path, help="trusted, redacted s90.ui.v1 metadata, always read-only")
    mode.add_argument("--allow-local-edits", action="store_true", help="ephemeral workspace on a trusted local machine")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("invalid port")
    with serve(args.port, edits=args.allow_local_edits, snapshot=args.snapshot) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
