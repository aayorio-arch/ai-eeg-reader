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

### Uploading an EDF file

Switch to **Upload EDF file** and drop in any `.edf` (EDF or EDF+) or `.bdf`
file — the standard formats exported by clinical systems, OpenBCI, BioSemi,
Emotiv, PhysioNet and most research tools.

- The app reads the header, lists every channel, and skips annotation and
  non-EEG channels (ECG, EOG, EMG...) automatically.
- **Channels to read:** average of all EEG channels (robust default), one
  channel, or a **frontal left/right pair**. If the file has F3/F4 (or AF3/AF4,
  F7/F8, Fp1/Fp2...) the pair is picked for you — that's the best option,
  because it enables real valence measurement.
- **Start / Length** pick which moment to read. Mood is a moment, not a night:
  at most 5 minutes are analyzed per reading.
- The file is read by the server running on your own machine. It is not sent
  anywhere else.

`samples/demo_stress_then_calm.edf` is a 60-second, 8-channel demo: stressed for
the first 30 seconds, calm for the last 30. Read it with Start `0` / Length `30`,
then Start `30`.

Pasting an EDF file's contents into the number box is refused with a message
pointing you to the upload tab — so is any other input that isn't numbers.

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

**Delta is shown but not used for mood.** In awake scalp EEG, power below
4 Hz is dominated by eye movements, blinks and electrode drift — on real
eyes-open recordings it is often 70%+ of total power, strongest at the frontal
electrodes just above the eyes. The mood features renormalize over theta–gamma
so that artifact can't masquerade as drowsiness, and the app warns when delta
is suspiciously large.

**Arousal** — how activated the person is — from the ratio of fast to slow
rhythms, `(beta + gamma) / (alpha + theta)`, squashed to 0–1.

**Valence** — how pleasant the state is. With a left/right frontal pair it is
mainly frontal alpha asymmetry, `ln(alpha_right) − ln(alpha_left)`: less alpha
on the left means a more active left hemisphere, which the affective-computing
literature associates with approach/positive affect. That is blended 60/40 with
alpha dominance, so a symmetric, relaxed brain doesn't land on a coin flip.
Without a pair, valence is alpha dominance alone — a weak proxy, and labelled as
such.

**Drowsiness** — theta rising while alpha and beta fade, the classic
sleep-onset marker.

**Mood** is the quadrant those two axes land in, with a drowsiness override when
slow-wave activity dominates:

|                | Low arousal      | High arousal         |
|----------------|------------------|----------------------|
| **Positive**   | Calm / Relaxed 😌 | Excited / Happy 😄    |
| **Negative**   | Bored / Flat 😐   | Stressed / Anxious 😣 |

Plus **Drowsy 😴** when theta takes over from alpha and beta, and
**Neutral / Resting 😶** when the reading sits near the middle of the grid with
no real lean — common for an awake person at rest with eyes open.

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
| `edf.py` | EDF / EDF+ / BDF reader (and a small writer used for the demo) |
| `index.html` | the UI (one file, no build step, no dependencies) |
| `selftest.py` | one-command PASS/FAIL test |
| `samples/` | four pasted-number recordings and a demo EDF file |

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

## Tested on real EEG

Checked against PhysioNet's [EEG Motor Movement/Imagery
dataset](https://physionet.org/content/eegmmidb/1.0.0/) (64 channels, 160 Hz),
using each subject's 1-minute resting baselines with eyes open (R01) and eyes
closed (R02), all channels averaged, for subjects S001–S006:

| | Result |
|---|---|
| Eyes-closed recording shows more alpha than eyes-open | **6 / 6** |
| Eyes-closed recording reads as more relaxed than eyes-open | **6 / 6** |
| Eyes-closed recording labelled **Calm / Relaxed** | 4 / 6 |
| Eyes-open recording misread as **Drowsy** | 1 / 6 |

So the model reliably tracks the *direction* of a state change within a
person, but its *absolute* label varies between people: two of the six barely
produce alpha even with eyes closed, which some people simply don't. A
per-person baseline (a calibration recording to compare against) is the
standard fix and isn't implemented yet.

These recordings are not included in the repo; download any `S0xxR01.edf` /
`S0xxR02.edf` from PhysioNet and upload it to try the same thing.

## Honest limits

This is **not a medical device** and should not be used to diagnose anything.

The band-power → affect mappings it uses are real and well documented, but they
are *group-level statistical tendencies*. Individuals differ a lot in baseline
alpha, electrode placement changes the numbers, and a short single recording with
no personal baseline to compare against can only be indicative. Read the output
as "this recording looks like a high-arousal, positive-valence state", not as a
verdict on what someone was feeling.
