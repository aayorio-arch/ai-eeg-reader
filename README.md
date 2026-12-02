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

## Calibrating to a person (baseline)

General thresholds work poorly across people: resting alpha varies several-fold
between individuals, so the same reading can mean "relaxed" for one person and
"normal" for another. A **baseline** fixes that by judging every reading
against that person's own resting EEG.

1. Record **60 seconds or more** of the person sitting quietly, **eyes open**,
   with the same headset you'll use later.
2. Load it (paste or EDF), open **Save the current input as a baseline**, give
   it a name and save.
3. Load any later recording of that person, choose the baseline under
   **Compare against a baseline**, and press **Read mood**.

Baselines are saved in `profiles.json` next to `server.py` (kept out of git),
so they survive restarts. An EDF baseline stores every EEG channel, so later
readings can use all channels, one channel, or a frontal pair. Use the same
channels as the baseline — the app tells you if you don't.

**How it judges change.** The baseline is cut into overlapping 10-second
chunks to measure how much this person's EEG naturally wanders at rest. Each
new reading is scored as a z-score against that wandering: changes within
±2 SD count as **no change** (→ *Neutral / Baseline*); beyond that, the score
grows with the size of the change. The explanation then states the actual
changes, e.g. *"More settled than their own resting baseline: alpha +36%,
beta/alpha −39%."*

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

**Arousal** — how activated the person is — from the Ramírez arousal index,
`beta / alpha`. Theta is deliberately left out: eye movements leak into 4–8 Hz
too, and on real eyes-open data that contamination made closing the eyes look
*more* aroused.

**Blink-resistant spectrum.** Power spectra are combined across ~2-second
segments with the **median** rather than the mean, so brief blink and movement
bursts barely register.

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

High-arousal labels require arousal to be clearly raised (above 0.55), not
merely tied at the midpoint.

Plus **Drowsy 😴** when theta takes over from alpha and beta,
**Alert / Focused 🧐** when arousal is clearly up with no positive or negative
lean, and **Neutral 😶** when there's no real lean at all (*Neutral / Resting*
without a baseline, *Neutral / Baseline* when the reading matches the person's
baseline).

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
| `profiles.json` | your saved baselines (created on first save, not in git) |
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

Checked against two public PhysioNet datasets:

- [EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/)
  (64 channels, 160 Hz): each person's 1-minute rest with **eyes open** (R01)
  and **eyes closed** (R02).
- [EEG During Mental Arithmetic](https://physionet.org/content/eegmat/1.0.0/)
  (19 channels, 500 Hz): **rest** vs. **serial subtraction**, eyes closed in
  both.

The model was tuned on a development set (S001–S006, Subject00–05) and then
run **once**, unchanged, on held-out people it had never seen (S007–S012,
Subject06–11). All channels averaged unless noted; baselines are each person's
own rest recording.

| Check | Dev | Held-out |
|---|---|---|
| Eyes closed → *Calm / Relaxed*, **no baseline** | 4/6 | 4/6 |
| Eyes closed → *Calm / Relaxed*, **with baseline** | 6/6 | **5/6** |
| Eyes closed → *Calm / Relaxed*, with baseline, F3/F4 only | 4/6 | 4/6 |
| False alarm check: two halves of the same eyes-open minute → *Neutral* | 6/6 | **6/6** |
| Same, F3/F4 only | 6/6 | 5/6 |
| Eyes open misread as *Drowsy*, no baseline | 0/6 | 0/6 |
| Mental arithmetic → arousal above own baseline | 2/6 | 2/6 |

What that means:

- **The baseline clearly helps** for the big, well-established effect (eyes
  closing raises alpha): 11/12 with a baseline vs 8/12 without.
- **It rarely cries wolf**: 23/24 same-state comparisons were read as no change.
- **It is weak at mild mental effort.** Silent arithmetic with eyes closed was
  picked up as raised arousal in only 4/12 people; the rest read as *Neutral*.
  The 2-SD dead zone is deliberately conservative — it would rather say "no
  change" than invent one.
- Using only two electrodes (F3/F4) is noisier than averaging all channels.

The PhysioNet files aren't included in the repo; download any of them (see
links above) and upload to try the same thing.

## Honest limits

This is **not a medical device** and should not be used to diagnose anything.

The band-power → affect mappings it uses are real and well documented, but they
are *group-level statistical tendencies*. Individuals differ a lot in baseline
alpha, electrode placement changes the numbers, and without a baseline a single
short recording can only be indicative. A baseline makes readings much more
reliable for that person, but it measures *change from their resting state* —
it can tell you someone became more relaxed or more activated, not what they
were thinking or exactly what they felt. Read the output as "this recording
looks more settled than their baseline", not as a verdict on someone's feelings.
