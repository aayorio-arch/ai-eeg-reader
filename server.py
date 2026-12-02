#!/usr/bin/env python3
"""AI EEG Reader - local web server. Standard library only.

Usage:
    python3 server.py              # http://127.0.0.1:8000
    python3 server.py --port 9000
    python3 server.py --host 0.0.0.0   # expose on your LAN
"""

import argparse
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BODY = 8 * 1024 * 1024  # 8 MB of pasted samples is plenty


class Handler(BaseHTTPRequestHandler):
    server_version = "AIEEGReader/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("  %s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers ---------------------------------------------------------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj))

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                with open(os.path.join(HERE, "index.html"), "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, "index.html is missing", "text/plain; charset=utf-8")
        elif path == "/health":
            self._json(200, {"ok": True})
        else:
            self._send(404, "Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/analyze":
            self._json(404, {"error": "Unknown endpoint."})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(400, {"error": "Bad Content-Length."})
            return
        if length <= 0:
            self._json(400, {"error": "Empty request body."})
            return
        if length > MAX_BODY:
            self._json(413, {"error": "Sample data too large (limit 8 MB)."})
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "Request body was not valid JSON."})
            return

        data = payload.get("data", "")
        dual = bool(payload.get("dual", False))
        try:
            fs = float(payload.get("fs", 256))
        except (TypeError, ValueError):
            self._json(400, {"error": "Sampling rate must be a number."})
            return

        try:
            result = eeg.analyze(data, fs=fs, dual=dual)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - defensive
            self.log_message("analysis failed: %r", exc)
            self._json(500, {"error": "Analysis failed unexpectedly."})
            return

        self._json(200, result)


def main():
    ap = argparse.ArgumentParser(description="AI EEG Reader - local server")
    ap.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (localhost only)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the site in your browser")
    args = ap.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    url = f"http://{shown}:{args.port}"
    print("\n  AI EEG Reader")
    print(f"  running at {url}")
    print("  press Ctrl+C to stop\n")
    if args.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
