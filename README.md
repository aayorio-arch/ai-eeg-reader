# AI EEG Reader

A locally-hosted website that reads a raw EEG sample recording and infers the
**mood of the person at the time the sample was taken**.

No internet connection, no API key, no `pip install` — it runs on Python's
standard library alone.


## Run it

```bash
python3 server.py
```

Then open <http://localhost:8000>.

Useful flags:

```bash
python3 server.py --port 9000     # different port
python3 server.py --open          # launch your browser automatically
python3 server.py --host 0.0.0.0  # also reachable from other devices on your LAN
```

By default it binds to `127.0.0.1`, so the site is only reachable from your own
machine and the EEG data you paste never leaves it.

## Test it

```bash
python3 selftest.py
```

Runs every recording in `samples/` through the mood engine and checks each
gets the expected mood. If the site is running on port 8000 it also tests the
real HTTP API and the homepage. Prints PASS/FAIL per check and exits `0` on
success, `1` on failure. No downloads, no setup.

## Using it

1. Set the **sampling rate** of your recording (256 Hz is typical for consumer headsets).
2. Choose **single** or **dual** channel.
3. Paste your samples into the box — numbers separated by commas, spaces or newlines.
   Lines beginning with `#` or `//` are ignored, so CSV headers are fine.
   In dual-channel mode put one `left, right` pair per line.
4. Press **Read mood**.

Four demo recordings are built into the page, and the same data is in `samples/`
if you'd rather paste from a file.

**Dual-channel is meaningfully better.** Valence (pleasant vs. unpleasant) is
measured from *frontal alpha asymmetry*, which needs a left and a right frontal
electrode. With one channel the app falls back to a weak alpha-dominance proxy
and says so in the output.

## How the reading works

```
raw samples → detrend → Welch segmentation → Hann window → FFT
            → band powers → features → arousal / valence → mood
```

**Band powers** are integrated from the power spectral density:

| Band  | Range      | Broadly indicates           |
|-------|------------|-----------------------------|
| delta | 0.5–4 Hz   | deep sleep, slow-wave drift |
| theta | 4–8 Hz     | drowsiness, inward focus    |
| alpha | 8–13 Hz    | relaxed, idling cortex      |
| beta  | 13–30 Hz   | active thinking, alertness  |
| gamma | 30–45 Hz   | intense processing          |

**Arousal** — how activated the person is — from the ratio of fast to slow
rhythms, `(beta + gamma) / (alpha + theta)`, squashed to 0–1.

**Valence** — how pleasant the state is — from frontal alpha asymmetry,
`ln(alpha_right) − ln(alpha_left)`. Less alpha on the left means a more active
left hemisphere, which the affective-computing literature associates with
approach/positive affect.

**Mood** is the quadrant those two axes land in, with a drowsiness override when
slow-wave activity dominates:

|                | Low arousal      | High arousal         |
|----------------|------------------|----------------------|
| **Positive**   | Calm / Relaxed 😌 | Excited / Happy 😄    |
| **Negative**   | Bored / Flat 😐   | Stressed / Anxious 😣 |

Plus **Drowsy 😴** when `(delta + theta)` overwhelms everything else.

**Confidence** combines how far the point sits from the undecided center of that
grid, a signal-quality score (length, clipping, outliers, sample rate), and a
penalty for single-channel input.

The app also flags likely problems in the recording: flat signals, amplifier
clipping, blink and movement artifacts, records too short to resolve the slow
bands, and sample rates too low to see gamma.

## Files

| File | What it is |
|------|------------|
| `server.py` | HTTP server, routes, request validation |
| `eeg.py` | parsing, FFT, band powers, mood model — the whole engine |
| `index.html` | the UI (one file, no build step, no dependencies) |
| `selftest.py` | one-command PASS/FAIL test |
| `samples/` | four example recordings |

`eeg.py` is importable on its own if you want to script it:

```python
import eeg
result = eeg.analyze(open("samples/calm_eyes_closed.csv").read(), fs=256)
print(result["mood"], result["confidence"])
```

There's also a JSON endpoint:

```bash
curl -s localhost:8000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"data": "12.4, -3.1, 8.7, ...", "fs": 256, "dual": false}'
```

## Honest limits

This is **not a medical device** and should not be used to diagnose anything.

The band-power → affect mappings it uses are real and well documented, but they
are *group-level statistical tendencies*. Individuals differ a lot in baseline
alpha, electrode placement changes the numbers, and a short single recording with
no personal baseline to compare against can only be indicative. Read the output
as "this recording looks like a high-arousal, positive-valence state", not as a
verdict on what someone was feeling.
