#!/usr/bin/env python3
"""AI EEG Reader self-test. One command, prints PASS/FAIL, no downloads.

    python3 selftest.py

1. Runs the mood engine directly on every recording in samples/ (pasted-number
   CSVs and the demo EDF file) and checks each gets the expected mood, and that
   non-numeric input is rejected rather than scored.
2. If the website is running on localhost:8000 (or --port), sends the same
   recordings through the real HTTP API and checks those too.

Exit code 0 = everything passed, 1 = something failed.
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eeg  # noqa: E402
import edf  # noqa: E402

# file name -> (dual channel?, expected mood)
CASES = {
    "calm_eyes_closed.csv": (False, "Calm / Relaxed"),
    "stressed_arithmetic.csv": (False, "Stressed / Anxious"),
    "drowsy_presleep.csv": (False, "Drowsy"),
    "happy_dual_channel.csv": (True, "Excited / Happy"),
}
FS = 256.0

EDF_FILE = "demo_stress_then_calm.edf"
# (description, request options, expected mood)
EDF_CASES = [
    ("EDF 0-30s, all channels", {"start": 0, "length": 30}, "Stressed / Anxious"),
    ("EDF 30-60s, all channels", {"start": 30, "length": 30}, "Calm / Relaxed"),
    ("EDF 30-60s, F3/F4 pair", {"start": 30, "length": 30, "dual": True}, "Calm / Relaxed"),
]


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

    with open(os.path.join(HERE, "samples", EDF_FILE), "rb") as fh:
        edf_bytes = fh.read()
    for label, opt, expected in EDF_CASES:
        result = edf.analyze_edf(edf_bytes, dual=opt.get("dual", False),
                                 start_s=opt["start"], length_s=opt["length"])
        passed &= check(label, result["mood"], expected, result["confidence"])

    # Baseline mode: calm half as the baseline.
    prof = edf.make_edf_profile(edf_bytes, 30, 30)
    same = edf.analyze_edf(edf_bytes, start_s=30, length_s=30, baseline=prof)
    passed &= check("baseline: same as baseline", same["mood"], "Neutral / Baseline", same["confidence"])
    moved = edf.analyze_edf(edf_bytes, start_s=0, length_s=30, baseline=prof)
    passed &= check("baseline: stress vs calm", moved["mood"], "Stressed / Anxious", moved["confidence"])

    # Garbage must be rejected, not scored (raw EDF bytes pasted as text).
    try:
        eeg.analyze(edf_bytes.decode("latin-1"), fs=FS)
        print(f"  [FAIL] {'rejects non-numeric input':26s} -> it produced a mood from garbage")
        passed = False
    except ValueError:
        print(f"  [PASS] {'rejects non-numeric input':26s}")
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

    with open(os.path.join(HERE, "samples", EDF_FILE), "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    for label, opt, expected in EDF_CASES:
        body = json.dumps(dict(opt, file=b64)).encode()
        req = urllib.request.Request(
            base + "/api/edf/analyze", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            result = json.load(urllib.request.urlopen(req, timeout=60))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"  [FAIL] {label:26s} -> request failed: {exc}")
            passed = False
            continue
        passed &= check(label, result["mood"], expected, result["confidence"])

    # Baseline profiles over HTTP: create a temporary one, use it, delete it.
    tmp_name = f"selftest-{os.getpid()}"

    def call(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=60))

    try:
        call("/api/profiles/create", {"kind": "edf", "name": tmp_name, "file": b64,
                                      "start": 30, "length": 30})
        r = call("/api/edf/analyze", {"file": b64, "start": 0, "length": 30, "profile": tmp_name})
        passed &= check("baseline profile via API", r["mood"], "Stressed / Anxious", r["confidence"])
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"  [FAIL] {'baseline profile via API':26s} -> {exc}")
        passed = False
    finally:
        try:
            call("/api/profiles/delete", {"name": tmp_name})
        except (urllib.error.URLError, OSError, ValueError):
            pass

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
