"""
AI EEG Reader - signal analysis + mood inference engine.

Pure standard library. No numpy, no pip installs.

Pipeline:
  raw samples -> detrend -> segment (Welch) -> Hann window -> FFT
             -> band powers -> features -> arousal/valence -> mood label
"""

import cmath
import math
import re

# Classic EEG frequency bands, in Hz.
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]

EPS = 1e-12


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _reject_non_numeric(text):
    """Refuse input that isn't really a list of numbers.

    Without this, pasting a binary file (e.g. an EDF opened as text) still
    contains enough stray digits to "analyze", producing a confident result
    from noise. Allowed besides numbers: whitespace and , ; | separators.
    """
    head = text.lstrip()[:256]
    if head.startswith("0       ") and ("EDF" in head or "Startdate" in head):
        raise ValueError(
            "This is an EDF file opened as text. Use 'Upload EDF file' instead of pasting it."
        )
    if "\x00" in text or "\ufffd" in text:
        raise ValueError(
            "This looks like binary file data, not numbers. EDF/BDF files go through "
            "'Upload EDF file'; the paste box takes plain numbers."
        )
    body = re.sub(r"\s+", "", text)
    if not body:
        return
    leftover = re.sub(r"[,;|]", "", _NUM.sub("", body))
    if len(leftover) > 0.05 * len(body):
        sample = re.sub(r"\s+", " ", leftover[:24])
        raise ValueError(
            f"{len(leftover) / len(body):.0%} of the input isn't numbers or separators "
            f"(e.g. {sample!r}). Paste plain numbers only; start header lines with #."
        )


def parse_samples(text, dual=False):
    """Parse pasted sample data.

    Single channel: any numbers separated by commas / spaces / newlines.
    Dual channel:   two numbers per line (left, right).

    Returns (channels, warnings) where channels is a list of 1 or 2 lists.
    """
    warnings = []
    if not text or not text.strip():
        raise ValueError("No sample data provided.")

    # Drop comment lines (# or //) so CSV headers don't leak into the samples.
    kept = [
        line for line in text.splitlines()
        if not (line.lstrip().startswith("#") or line.lstrip().startswith("//"))
    ]
    text = "\n".join(kept)
    if not text.strip():
        raise ValueError("No sample data provided.")
    _reject_non_numeric(text)

    if dual:
        left, right = [], []
        bad_lines = 0
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            nums = _NUM.findall(line)
            if len(nums) < 2:
                bad_lines += 1
                continue
            left.append(float(nums[0]))
            right.append(float(nums[1]))
        if bad_lines:
            warnings.append(
                f"Skipped {bad_lines} line(s) that did not contain two numbers."
            )
        if len(left) < 16:
            raise ValueError(
                "Dual-channel mode needs at least 16 lines of 'left, right' values."
            )
        return [left, right], warnings

    nums = _NUM.findall(text)
    if len(nums) < 16:
        raise ValueError(
            f"Need at least 16 numeric samples to analyze (found {len(nums)})."
        )
    return [[float(n) for n in nums]], warnings


# --------------------------------------------------------------------------
# DSP
# --------------------------------------------------------------------------

def _detrend(x):
    """Remove DC offset and linear drift (electrode drift is very common)."""
    n = len(x)
    if n < 2:
        return list(x)
    mean_i = (n - 1) / 2.0
    mean_x = sum(x) / n
    num = sum((i - mean_i) * (xi - mean_x) for i, xi in enumerate(x))
    den = sum((i - mean_i) ** 2 for i in range(n)) or 1.0
    slope = num / den
    intercept = mean_x - slope * mean_i
    return [xi - (slope * i + intercept) for i, xi in enumerate(x)]


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _fft(a):
    """Iterative radix-2 Cooley-Tukey FFT. len(a) must be a power of two."""
    n = len(a)
    if n == 1:
        return list(a)
    # bit-reversal permutation
    out = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            out[i], out[j] = out[j], out[i]
    # butterflies
    length = 2
    while length <= n:
        ang = -2 * math.pi / length
        wl = cmath.exp(1j * ang)
        for i in range(0, n, length):
            w = 1 + 0j
            half = length >> 1
            for k in range(half):
                u = out[i + k]
                v = out[i + k + half] * w
                out[i + k] = u + v
                out[i + k + half] = u - v
                w *= wl
        length <<= 1
    return out


def power_spectrum(x, fs):
    """Robust Welch PSD: ~2 s Hann-windowed segments, 50% overlap, combined
    with the per-frequency MEDIAN instead of the mean. Blinks and movement
    are brief bursts, so the median largely ignores them. (The median's
    constant bias cancels out in every band ratio the model uses.)

    Returns (freqs, psd) with psd in units^2 / Hz.
    """
    x = _detrend(x)
    n = len(x)
    seg = max(64, _next_pow2(int(2 * fs)))
    if seg > n:
        seg = max(64, _next_pow2(n) // 2) if n >= 64 else 64
    if seg > n:
        x = x + [0.0] * (seg - n)  # zero-pad a very short record
        n = seg

    step = max(seg // 2, 1)
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / (seg - 1)) for i in range(seg)]
    win_power = sum(w * w for w in window) or 1.0
    nbins = seg // 2 + 1
    scale = 1.0 / (fs * win_power)

    spectra = []
    start = 0
    while start + seg <= n:
        chunk = x[start:start + seg]
        m = sum(chunk) / seg
        spec = _fft([complex((chunk[i] - m) * window[i], 0.0) for i in range(seg)])
        row = []
        for k in range(nbins):
            p = abs(spec[k]) ** 2 * scale
            if 0 < k < nbins - 1:
                p *= 2.0
            row.append(p)
        spectra.append(row)
        start += step

    if len(spectra) <= 2:
        psd = [sum(r[k] for r in spectra) / len(spectra) for k in range(nbins)]
    else:
        psd = []
        mid = len(spectra) // 2
        for k in range(nbins):
            col = sorted(r[k] for r in spectra)
            psd.append(col[mid] if len(col) % 2 else 0.5 * (col[mid - 1] + col[mid]))
    freqs = [k * fs / seg for k in range(nbins)]
    return freqs, psd


def band_powers(freqs, psd):
    """Integrate the PSD over each EEG band (trapezoid rule)."""
    if len(freqs) < 2:
        return {b: 0.0 for b in BAND_ORDER}
    df = freqs[1] - freqs[0]
    out = {}
    for name, (lo, hi) in BANDS.items():
        total = 0.0
        for k in range(len(freqs) - 1):
            f0, f1 = freqs[k], freqs[k + 1]
            if f1 <= lo or f0 >= hi:
                continue
            total += 0.5 * (psd[k] + psd[k + 1]) * df
        out[name] = max(total, 0.0)
    return out


def _logistic(z):
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


# --------------------------------------------------------------------------
# Quality checks
# --------------------------------------------------------------------------

def signal_quality(x, fs):
    """Return (0..1 quality score, list of notes)."""
    notes = []
    q = 1.0
    n = len(x)
    duration = n / fs

    if duration < 2.0:
        q -= 0.35
        notes.append(
            f"Only {duration:.2f}s of data — under 2s the low-frequency bands are unreliable."
        )
    elif duration < 4.0:
        q -= 0.12
        notes.append(f"Short record ({duration:.2f}s); 8s or more gives a steadier estimate.")

    d = _detrend(x)
    mean = sum(d) / n
    var = sum((v - mean) ** 2 for v in d) / n
    sd = math.sqrt(var)
    if sd < EPS:
        q = 0.0
        notes.append("Signal is flat (zero variance) — nothing to analyze.")
        return max(q, 0.0), notes

    # Clipping / saturation
    peak = max(abs(v) for v in d)
    at_rail = sum(1 for v in d if abs(v) > 0.985 * peak)
    if at_rail > 0.02 * n:
        q -= 0.25
        notes.append("Possible amplifier clipping: many samples sit at the signal's peak value.")

    # Gross artifacts (blinks, movement)
    outliers = sum(1 for v in d if abs(v - mean) > 6 * sd)
    if outliers > 0.01 * n:
        q -= 0.2
        notes.append(
            f"{outliers} large-amplitude outlier(s) detected (blink or movement artifact)."
        )

    if fs < 90:
        notes.append(
            f"At {fs:g} Hz the usable spectrum tops out near {fs / 2:g} Hz, so gamma is truncated."
        )
        q -= 0.1

    return max(min(q, 1.0), 0.0), notes


# --------------------------------------------------------------------------
# Mood inference
# --------------------------------------------------------------------------

def _mood_label(arousal, valence, drowsiness, relative=False):
    if relative and math.hypot(arousal - 0.5, valence - 0.5) < 0.10 and drowsiness < 0.70:
        return (
            "Neutral / Baseline",
            "😶",
            "Essentially the same as this person's resting baseline — no meaningful "
            "shift in arousal, alpha or frontal balance.",
        )
    if drowsiness > 0.70 and arousal < 0.45:
        return (
            "Drowsy",
            "😴",
            "Theta has risen while alpha and beta have faded — the pattern of someone "
            "sleepy, zoning out, or drifting toward sleep.",
        )
    if math.hypot(arousal - 0.5, valence - 0.5) < 0.10:
        return (
            "Neutral / Resting",
            "😶",
            "No strong lean in any direction — fast and slow rhythms are balanced and "
            "alpha is unremarkable. Typical of an awake person at rest, eyes open.",
        )
    # High-arousal labels need arousal clearly up, not just a tie at 0.5.
    if arousal > 0.55 and abs(valence - 0.5) < 0.06:
        return (
            "Alert / Focused",
            "🧐",
            "Beta has risen relative to alpha without a clear pleasant or unpleasant "
            "lean — concentrating, mentally busy, working something out.",
        )
    if arousal > 0.55 and valence >= 0.5:
        return (
            "Excited / Happy",
            "😄",
            "Fast beta activity with a positive lean (more alpha balance on the right "
            "frontal side) — high energy pointed at something the person wants.",
        )
    if arousal > 0.55:
        return (
            "Stressed / Anxious",
            "😣",
            "Fast activity is elevated but the balance tilts toward withdrawal — "
            "aroused and on edge rather than aroused and eager.",
        )
    if valence >= 0.5:
        return (
            "Calm / Relaxed",
            "😌",
            "Strong alpha with little fast activity — the classic eyes-closed, "
            "settled, unbothered state.",
        )
    return (
        "Bored / Flat",
        "😐",
        "Low arousal without the clean alpha of true relaxation — disengaged, "
        "low-mood, or mentally fatigued.",
    )


def _pct(v):
    """+36% / −39%, or a multiplier once something has doubled."""
    m = v + 1
    if m >= 100:
        return "over ×100"
    if m >= 2:
        return f"×{m:.1f}"
    return f"{'+' if v >= 0 else '−'}{abs(v) * 100:.0f}%"


def _relative_blurb(label, b, default):
    """Explanation for a baseline reading, built from the actual changes."""
    alpha, ba, theta = _pct(b["alpha_change"]), _pct(b["beta_alpha_change"]), _pct(b["theta_change"])
    lean = ""
    if b.get("faa_change") is not None and abs(b["faa_change"]) >= 0.05:
        lean = (" Frontal balance shifted toward approach (positive)." if b["faa_change"] > 0
                else " Frontal balance shifted toward withdrawal (negative).")
    text = {
        "Calm / Relaxed": f"More settled than their own resting baseline: alpha {alpha}, beta/alpha {ba}.",
        "Excited / Happy": f"More activated than their baseline with a positive lean: beta/alpha {ba}, alpha {alpha}.",
        "Stressed / Anxious": f"More activated than their baseline and tilted negative: beta/alpha {ba}, alpha {alpha}.",
        "Alert / Focused": f"Beta has risen against alpha compared with their baseline (beta/alpha {ba}) "
                           "with no clear positive or negative lean — mentally busy.",
        "Bored / Flat": f"Less activated than their baseline but without the alpha rise of real relaxation: "
                        f"beta/alpha {ba}, alpha {alpha}.",
        "Drowsy": f"Theta has risen against alpha and beta compared with their baseline (theta ratio {theta}) "
                  "— the pattern of getting sleepy.",
    }.get(label)
    return (text + lean) if text else default


def _check_fs(fs):
    if fs <= 0:
        raise ValueError("Sampling rate must be greater than zero.")
    if fs < 32:
        raise ValueError("Sampling rate must be at least 32 Hz for EEG band analysis.")


def analyze(text, fs=256.0, dual=False, baseline=None, baseline_name=None):
    """Pasted-text pipeline. Returns a JSON-serializable result dict."""
    _check_fs(fs)
    channels, warnings = parse_samples(text, dual=dual)
    return analyze_channels(channels, fs, dual=dual, warnings=warnings,
                            names=paste_names(dual), baseline=baseline,
                            baseline_name=baseline_name)


def paste_names(dual):
    """Channel names used for pasted data (EDF uses real electrode names)."""
    return ["LEFT", "RIGHT"] if dual else ["CH"]


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def channel_band_powers(signals, fs):
    """Absolute band powers for each signal."""
    out = []
    for sig in signals:
        freqs, psd = power_spectrum(sig, fs)
        out.append(band_powers(freqs, psd))
    return out


def features(per_channel, dual):
    """Mood-relevant features from per-channel band powers.

    Everything is a ratio, so absolute amplitude (electrode impedance, amplifier
    gain, units) cancels out - which is what makes baseline comparison work.
    """
    bp = {b: sum(c[b] for c in per_channel) / len(per_channel) for b in BAND_ORDER}
    total = sum(bp.values()) or EPS
    rel = {b: bp[b] / total for b in BAND_ORDER}
    # Delta (<4 Hz) in awake scalp EEG is dominated by eye movements, blinks and
    # electrode drift, not brain state. Mood features therefore use powers
    # renormalized over theta..gamma; delta is still shown, just not trusted.
    fast_total = rel["theta"] + rel["alpha"] + rel["beta"] + rel["gamma"] or EPS
    r4 = {b: rel[b] / fast_total for b in ("theta", "alpha", "beta", "gamma")}
    f = {
        "bp": bp,
        "rel": rel,
        "r4": r4,
        # Ramirez & Vamvakousis arousal index: beta / alpha. Theta is kept out
        # because eye movements leak into 4-8 Hz in eyes-open recordings.
        "arousal_ratio": (r4["beta"] + EPS) / (r4["alpha"] + EPS),
        # Pope's engagement index
        "engagement": r4["beta"] / (r4["alpha"] + r4["theta"] + EPS),
        # theta rising while alpha and beta fall away: the sleep-onset marker
        "drowsy_ratio": r4["theta"] / (r4["alpha"] + r4["beta"] + EPS),
        # alpha dominance over fast activity
        "relax_ratio": (r4["alpha"] + EPS) / (r4["beta"] + r4["gamma"] + EPS),
        "alpha": r4["alpha"],
        "faa": None,
    }
    if dual:
        # Frontal alpha asymmetry: ln(alpha_right) - ln(alpha_left). Less left
        # alpha = more left-hemisphere activity = approach/positive affect.
        f["faa"] = math.log(per_channel[1]["alpha"] + EPS) - math.log(per_channel[0]["alpha"] + EPS)
    return f


def _ln_ratio(a, b):
    return math.log((a + EPS) / (b + EPS))


BASELINE_EPOCH_S = 10.0
BASELINE_STEP_S = 5.0


def make_profile(signals, fs, names, source="", warnings=None):
    """Baseline profile for one person.

    Stores per-channel band powers for the whole baseline AND for overlapping
    10 s epochs. The epochs measure how much this person's EEG naturally
    fluctuates at rest, so later changes can be judged against that spread
    instead of against fixed thresholds.
    """
    _check_fs(fs)
    if not signals or any(len(s) < 16 for s in signals):
        raise ValueError("Each baseline channel needs at least 16 samples.")
    n = len(signals[0])
    duration = n / fs
    notes = list(warnings or [])
    quality, qnotes = signal_quality(signals[0], fs)
    notes.extend(qnotes)

    win, step = int(BASELINE_EPOCH_S * fs), int(BASELINE_STEP_S * fs)
    epochs = []
    start = 0
    while start + win <= n:
        bps = channel_band_powers([sig[start:start + win] for sig in signals], fs)
        epochs.append({nm: bp for nm, bp in zip(names, bps)})
        start += step
    if len(epochs) < 3:
        notes.append(
            f"Baseline is only {duration:.0f}s, too short to measure natural variation "
            "(needs 20s+, ideally 60s). Using generic variation estimates instead."
        )
        epochs = []
    elif duration < 45:
        notes.append(f"Baseline is {duration:.0f}s; 60s or more gives a steadier reference.")

    bps = channel_band_powers(signals, fs)
    return {
        "version": 2,
        "channels": {nm: bp for nm, bp in zip(names, bps)},
        "epochs": epochs,
        "fs": fs,
        "duration_s": round(duration, 3),
        "quality": round(quality, 3),
        "source": source,
        "warnings": notes,
    }


def baseline_for(profile, names, chans=None):
    """Per-channel baseline band powers matching the target's channel names."""
    chans = profile["channels"] if chans is None else chans
    out, missing = [], []
    for n in names:
        if n in chans:
            out.append(chans[n])
        elif n == "CH" and "LEFT" in chans and "RIGHT" in chans:
            # single-channel paste against a two-channel paste baseline
            out.append({b: (chans["LEFT"][b] + chans["RIGHT"][b]) / 2 for b in BAND_ORDER})
        else:
            missing.append(n)
    if missing:
        have = ", ".join(sorted(chans)[:12]) + ("…" if len(chans) > 12 else "")
        shown = ", ".join(missing[:6]) + ("…" if len(missing) > 6 else "")
        raise ValueError(
            f"The baseline has no data for {shown}. It was recorded with: {have}. "
            "Use the same headset/channels as the baseline, or record a new baseline."
        )
    return out


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def analyze_channels(channels, fs, dual=False, warnings=None, names=None,
                     baseline=None, baseline_name=None):
    """Core pipeline on already-parsed channels.

    dual=True:  channels is [left, right]; valence from frontal alpha asymmetry.
    dual=False: channels is one or more signals whose band powers are averaged.
    baseline:   optional profile (see make_profile). When given, every score is
                judged relative to that person's own resting baseline instead of
                population thresholds.
    """
    _check_fs(fs)
    warnings = list(warnings or [])
    if dual and len(channels) != 2:
        raise ValueError("Dual mode needs exactly two channels (left, right).")
    if not channels or any(len(c) < 16 for c in channels):
        raise ValueError("Each channel needs at least 16 samples.")
    if baseline is not None and (not names or len(names) != len(channels)):
        raise ValueError("Channel names are required to compare against a baseline.")

    per_channel = channel_band_powers(channels, fs)
    f = features(per_channel, dual)
    rel = f["rel"]
    if rel["delta"] > 0.5:
        warnings.append(
            f"Delta is {rel['delta']:.0%} of total power. In awake recordings that is "
            "usually eye movement or electrode drift, so delta is left out of the mood features."
        )

    base_info = None
    if baseline is None:
        # --- Population thresholds -------------------------------------
        arousal = _logistic(1.3 * math.log((f["arousal_ratio"] + EPS) / 1.0))
        drowsiness = _logistic(2.0 * math.log((f["drowsy_ratio"] + EPS) / 1.0))
        relaxation = _logistic(1.5 * math.log(f["relax_ratio"] / 0.9))
        alpha_score = _logistic(5.0 * (f["alpha"] - 0.35))
        if dual:
            valence = 0.6 * _logistic(2.2 * f["faa"]) + 0.4 * alpha_score
            valence_basis = "frontal alpha asymmetry + alpha dominance (two channels)"
            valence_conf = 0.85
        else:
            valence = alpha_score
            valence_basis = "alpha dominance proxy (no left/right pair — weak)"
            valence_conf = 0.45
    else:
        # --- Relative to this person's baseline -------------------------
        # Each feature is compared with the baseline as a z-score: the change
        # divided by how much that feature naturally wandered between the
        # baseline's own 10 s epochs. Changes within +/-2 SD of normal
        # wandering count as "no change" (dead zone); beyond that, the score
        # grows. 0.5 on any axis means "same as their resting baseline".
        b = features(baseline_for(baseline, names), dual)
        epoch_feats = [features(baseline_for(baseline, names, ep), dual)
                       for ep in baseline.get("epochs") or []]

        def spread(key, log, floor, default):
            if len(epoch_feats) < 3:
                return default
            vals = [math.log(ef[key] + EPS) if log else ef[key] for ef in epoch_feats]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
            return max(sd, floor)

        def zscore(key, floor=0.12, default=0.35):
            return _ln_ratio(f[key], b[key]) / spread(key, True, floor, default)

        def shrink(z):
            # Dead zone of 2 SD: 30-60 s windows drift more than the 10 s
            # epochs capture, and 2 SD is the conventional "real change" line.
            return math.copysign(max(0.0, abs(z) - 2.0), z)

        z_arousal = zscore("arousal_ratio")
        z_drowsy = zscore("drowsy_ratio")
        z_relax = zscore("relax_ratio")
        z_alpha = zscore("alpha")
        arousal = _logistic(1.2 * shrink(z_arousal))
        drowsiness = _logistic(1.2 * shrink(z_drowsy))
        relaxation = _logistic(1.2 * shrink(z_relax))
        alpha_score = _logistic(1.2 * shrink(z_alpha))
        if dual:
            d_faa = f["faa"] - b["faa"]
            z_faa = d_faa / spread("faa", False, 0.08, 0.2)
            valence = 0.6 * _logistic(1.2 * shrink(z_faa)) + 0.4 * alpha_score
            valence_basis = "change in frontal alpha asymmetry + alpha vs. your baseline"
            valence_conf = 0.92
        else:
            d_faa = None
            valence = alpha_score
            valence_basis = "change in alpha vs. your baseline"
            valence_conf = 0.75
        base_info = {
            "name": baseline_name,
            "duration_s": baseline.get("duration_s"),
            "source": baseline.get("source", ""),
            "variation_measured": len(epoch_feats) >= 3,
            # changes vs. baseline, for display
            "alpha_change": round(math.exp(_ln_ratio(f["alpha"], b["alpha"])) - 1, 3),
            "beta_alpha_change": round(math.exp(_ln_ratio(f["arousal_ratio"], b["arousal_ratio"])) - 1, 3),
            "theta_change": round(math.exp(_ln_ratio(f["drowsy_ratio"], b["drowsy_ratio"])) - 1, 3),
            "faa_change": None if d_faa is None else round(d_faa, 4),
            "z": {"arousal": round(z_arousal, 2), "alpha": round(z_alpha, 2),
                  "drowsy": round(z_drowsy, 2)},
        }
        if not base_info["variation_measured"]:
            warnings.append("Baseline was too short to measure this person's natural variation; generic estimates used.")
        if baseline.get("quality", 1.0) < 0.6:
            warnings.append("The baseline recording itself had quality problems; readings against it are less reliable.")

    label, emoji, blurb = _mood_label(arousal, valence, drowsiness, relative=baseline is not None)
    if base_info is not None:
        blurb = _relative_blurb(label, base_info, blurb)

    # --- Confidence ------------------------------------------------------
    quality, notes = signal_quality(channels[0], fs)
    warnings.extend(notes)
    # How far the point sits from the undecided center of the mood grid.
    margin = min(1.0, 2.0 * math.hypot(arousal - 0.5, valence - 0.5) / math.sqrt(0.5))
    if label.startswith("Neutral"):
        margin = 1.0 - margin  # for "neutral", being near the center is the evidence
    confidence = max(0.05, min(0.97, 0.30 + 0.40 * margin + 0.30 * quality) * (0.6 + 0.4 * valence_conf))

    duration = len(channels[0]) / fs
    peak_band = max(BAND_ORDER, key=lambda k: rel[k])

    return {
        "mood": label,
        "emoji": emoji,
        "explanation": blurb,
        "confidence": round(confidence, 3),
        "axes": {
            "arousal": round(arousal, 3),
            "valence": round(valence, 3),
        },
        "metrics": {
            "engagement": round(f["engagement"], 3),
            "relaxation": round(relaxation, 3),
            "drowsiness": round(drowsiness, 3),
            "arousal_ratio": round(f["arousal_ratio"], 3),
            "frontal_alpha_asymmetry": None if f["faa"] is None else round(f["faa"], 4),
        },
        "bands": {k: round(rel[k], 4) for k in BAND_ORDER},
        "band_power_abs": {k: f["bp"][k] for k in BAND_ORDER},
        "dominant_band": peak_band,
        "valence_basis": valence_basis,
        "baseline": base_info,
        "signal": {
            "channels": len(channels),
            "samples": len(channels[0]),
            "sampling_rate": fs,
            "duration_s": round(duration, 3),
            "quality": round(quality, 3),
        },
        "warnings": warnings,
    }
