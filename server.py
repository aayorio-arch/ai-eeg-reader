#!/usr/bin/env python3
"""AI EEG Reader - local web server. Standard library only.

Usage:
    python3 server.py              # http://127.0.0.1:8000
    python3 server.py --port 9000
    python3 server.py --host 0.0.0.0   # expose on your LAN
"""

import argparse
import base64
import binascii
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg  # noqa: E402
import edf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES_PATH = os.path.join(HERE, "profiles.json")
_profiles_lock = threading.Lock()
_NAME_OK = re.compile(r"^[\w][\w .'-]{0,39}$", re.UNICODE)


# ---------------------------------------------------------------------------
# Baseline profiles: saved to profiles.json next to this file (kept out of git)
# ---------------------------------------------------------------------------

def load_profiles():
    try:
        with open(PROFILES_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_profiles(profiles):
    tmp = PROFILES_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(profiles, fh)
    os.replace(tmp, PROFILES_PATH)


def profile_summary(name, p):
    return {
        "name": name,
        "created": p.get("created"),
        "source": p.get("source", ""),
        "duration_s": p.get("duration_s"),
        "kind": p.get("kind"),
        "channels": sorted(p.get("channels", {})),
        "variation_measured": bool(p.get("epochs")),
        "warnings": p.get("warnings", []),
    }


def get_profile(name):
    if not name:
        return None
    p = load_profiles().get(name)
    if p is None:
        raise ValueError(f"No saved baseline called {name!r}. Save one first, or pick another.")
    return p
MAX_BODY = 8 * 1024 * 1024        # pasted samples
MAX_EDF_BODY = 72 * 1024 * 1024   # base64 EDF upload (~54 MB file)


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
        elif path == "/api/profiles":
            profiles = load_profiles()
            self._json(200, {"profiles": [profile_summary(n, p) for n, p in sorted(profiles.items())]})
        else:
            self._send(404, "Not found", "text/plain; charset=utf-8")

    def _read_json(self, limit):
        """Read and decode a JSON body. Returns the object, or None after
        having already sent an error response."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(400, {"error": "Bad Content-Length."})
            return None
        if length <= 0:
            self._json(400, {"error": "Empty request body."})
            return None
        if length > limit:
            self._json(413, {"error": f"Upload too large (limit {limit * 3 // 4 // 2**20} MB)."})
            return None
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "Request body was not valid JSON."})
            return None

    def _edf_bytes(self, payload):
        b64 = payload.get("file", "")
        if not isinstance(b64, str) or not b64:
            self._json(400, {"error": "No EDF file was uploaded."})
            return None
        if "," in b64[:100]:  # strip a data: URL prefix if present
            b64 = b64.split(",", 1)[1]
        try:
            return base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            self._json(400, {"error": "Uploaded file was not valid base64."})
            return None

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        routes = {
            "/api/analyze": (self._post_analyze, MAX_BODY),
            "/api/edf/inspect": (self._post_edf_inspect, MAX_EDF_BODY),
            "/api/edf/analyze": (self._post_edf_analyze, MAX_EDF_BODY),
            "/api/profiles/create": (self._post_profile_create, MAX_EDF_BODY),
            "/api/profiles/delete": (self._post_profile_delete, MAX_BODY),
        }
        if path not in routes:
            self._json(404, {"error": "Unknown endpoint."})
            return
        handler, limit = routes[path]
        payload = self._read_json(limit)
        if payload is None:
            return
        if not isinstance(payload, dict):
            self._json(400, {"error": "Request body must be a JSON object."})
            return
        try:
            handler(payload)
        except ValueError as exc:  # includes edf.EDFError
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self.log_message("analysis failed: %r", exc)
            self._json(500, {"error": "Analysis failed unexpectedly."})

    def _post_analyze(self, payload):
        try:
            fs = float(payload.get("fs", 256))
        except (TypeError, ValueError):
            raise ValueError("Sampling rate must be a number.")
        data = payload.get("data", "")
        if not isinstance(data, str):
            raise ValueError("Sample data must be text.")
        name = payload.get("profile") or None
        self._json(200, eeg.analyze(data, fs=fs, dual=bool(payload.get("dual", False)),
                                    baseline=get_profile(name), baseline_name=name))

    def _post_edf_inspect(self, payload):
        data = self._edf_bytes(payload)
        if data is not None:
            self._json(200, edf.inspect(data))

    def _post_edf_analyze(self, payload):
        data = self._edf_bytes(payload)
        if data is None:
            return
        channels = payload.get("channels")
        if channels is not None:
            if not isinstance(channels, list) or not all(isinstance(c, int) for c in channels):
                raise ValueError("'channels' must be a list of channel numbers.")
        try:
            start = float(payload.get("start") or 0)
            length = payload.get("length")
            length = float(length) if length not in (None, "") else None
        except (TypeError, ValueError):
            raise ValueError("Start and length must be numbers of seconds.")
        name = payload.get("profile") or None
        result = edf.analyze_edf(
            data, dual=bool(payload.get("dual", False)), channels=channels,
            start_s=start, length_s=length,
            baseline=get_profile(name), baseline_name=name,
        )
        self._json(200, result)

    def _post_profile_create(self, payload):
        name = str(payload.get("name", "")).strip()
        if not _NAME_OK.match(name):
            raise ValueError("Baseline name: 1-40 letters, numbers, spaces, . ' - or _.")
        kind = payload.get("kind")
        if kind == "paste":
            try:
                fs = float(payload.get("fs", 256))
            except (TypeError, ValueError):
                raise ValueError("Sampling rate must be a number.")
            dual = bool(payload.get("dual", False))
            signals, warns = eeg.parse_samples(payload.get("data", ""), dual=dual)
            profile = eeg.make_profile(
                signals, fs, eeg.paste_names(dual),
                source=f"pasted numbers · {'2 channels' if dual else '1 channel'} · {fs:g} Hz",
                warnings=warns)
        elif kind == "edf":
            data = self._edf_bytes(payload)
            if data is None:
                return
            try:
                start = float(payload.get("start") or 0)
                length = payload.get("length")
                length = float(length) if length not in (None, "") else None
            except (TypeError, ValueError):
                raise ValueError("Start and length must be numbers of seconds.")
            profile = edf.make_edf_profile(data, start, length,
                                           filename=str(payload.get("filename", ""))[:120])
        else:
            raise ValueError("kind must be 'paste' or 'edf'.")
        profile["kind"] = kind
        profile["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with _profiles_lock:
            profiles = load_profiles()
            profiles[name] = profile
            save_profiles(profiles)
        self._json(200, {"profile": profile_summary(name, profile)})

    def _post_profile_delete(self, payload):
        name = str(payload.get("name", ""))
        with _profiles_lock:
            profiles = load_profiles()
            if name not in profiles:
                raise ValueError(f"No saved baseline called {name!r}.")
            del profiles[name]
            save_profiles(profiles)
        self._json(200, {"deleted": name})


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
