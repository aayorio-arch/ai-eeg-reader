#!/usr/bin/env python3
"""AI EEG Reader self-test. One command, prints PASS/FAIL, no downloads.

    python3 selftest.py

1. Runs the mood engine directly on every recording in samples/ and checks
   each one gets the expected mood.
2. If the website is running on localhost:8000 (or --port), sends the same
   recordings through the real HTTP API and checks those too.

Exit code 0 = everything passed, 1 = something failed.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eeg  # noqa: E402

# file name -> (dual channel?, expected mood)
CASES = {
    "calm_eyes_closed.csv": (False, "Calm / Relaxed"),
    "stressed_arithmetic.csv": (False, "Stressed / Anxious"),
    "drowsy_presleep.csv": (False, "Drowsy"),
    "happy_dual_channel.csv": (True, "Excited / Happy"),
}
FS = 256.0


def check(label, got, expected, conf):
    ok = got == expected
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label:26s} -> {got:20s} (expected {expected}, confidence {conf:.0%})")
    return ok


def run_engine():
    print("Engine test (no server needed):")
    passed = True
    for name, (dual, expected) in CASES.items():
        path = os.path.join(HERE, "samples", name)
        with open(path) as fh:
            result = eeg.analyze(fh.read(), fs=FS, dual=dual)
        passed &= check(name, result["mood"], expected, result["confidence"])
    return passed


def run_server(port):
    base = f"http://127.0.0.1:{port}"
    try:
        urllib.request.urlopen(base + "/health", timeout=3).read()
    except (urllib.error.URLError, OSError):
        print(f"\nServer test: SKIPPED - nothing running at {base}")
        print("  (start it with: python3 server.py   then re-run this test)")
        return None

    print(f"\nServer test ({base}):")
    passed = True
    for name, (dual, expected) in CASES.items():
        with open(os.path.join(HERE, "samples", name)) as fh:
            body = json.dumps({"data": fh.read(), "fs": FS, "dual": dual}).encode()
        req = urllib.request.Request(
            base + "/api/analyze", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            result = json.load(urllib.request.urlopen(req, timeout=30))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"  [FAIL] {name:26s} -> request failed: {exc}")
            passed = False
            continue
        passed &= check(name, result["mood"], expected, result["confidence"])

    # The homepage itself should load.
    try:
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8", "replace")
        page_ok = "<title>AI EEG Reader</title>" in html
    except (urllib.error.URLError, OSError):
        page_ok = False
    print(f"  [{'PASS' if page_ok else 'FAIL'}] {'homepage loads':26s}")
    return passed and page_ok


def main():
    ap = argparse.ArgumentParser(description="AI EEG Reader self-test")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    print("AI EEG Reader self-test\n")
    engine_ok = run_engine()
    server_ok = run_server(args.port)

    overall = engine_ok and server_ok is not False
    print("\nRESULT:", "PASS" if overall else "FAIL")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
