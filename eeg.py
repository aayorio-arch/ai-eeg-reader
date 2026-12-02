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
    """Welch-style averaged periodogram.

    Returns (freqs, psd) with psd in units^2 / Hz.
    """
    x = _detrend(x)
    n = len(x)

    # Target ~4 s segments for ~0.25 Hz resolution, clamped to the data we have.
    seg = _next_pow2(min(max(int(4 * fs), 64), n))
    if seg > n:
        seg = _next_pow2(n) // 2 or 64
    seg = max(min(seg, _next_pow2(n)), 64)
    if seg > n:
        # zero-pad a short record up to one segment
        x = x + [0.0] * (seg - n)
        n = seg

    step = max(seg // 2, 1)
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / (seg - 1)) for i in range(seg)]
    win_power = sum(w * w for w in window) or 1.0

    nbins = seg // 2 + 1
    acc = [0.0] * nbins
    count = 0
    start = 0
    while start + seg <= n:
        chunk = x[start:start + seg]
        m = sum(chunk) / seg
        buf = [complex((chunk[i] - m) * window[i], 0.0) for i in range(seg)]
        spec = _fft(buf)
        for k in range(nbins):
            mag2 = abs(spec[k]) ** 2
            if 0 < k < nbins - 1:
                mag2 *= 2.0
            acc[k] += mag2
        count += 1
        start += step

    if count == 0:
        count = 1
    scale = 1.0 / (fs * win_power)
    psd = [(v / count) * scale for v in acc]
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

MOOD_GRID = [
    # (label, emoji, blurb) indexed [valence_low/high][arousal_low/high]
]


def _mood_label(arousal, valence, drowsiness):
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
    if arousal >= 0.5 and valence >= 0.5:
        return (
            "Excited / Happy",
            "😄",
            "Fast beta-gamma activity with a left-leaning frontal bias — high energy "
            "pointed at something the person wants to engage with.",
        )
    if arousal >= 0.5 and valence < 0.5:
        return (
            "Stressed / Anxious",
            "😣",
            "Fast activity is elevated but the frontal balance tilts toward withdrawal — "
            "aroused and on edge rather than aroused and eager.",
        )
    if arousal < 0.5 and valence >= 0.5:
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


def _check_fs(fs):
    if fs <= 0:
        raise ValueError("Sampling rate must be greater than zero.")
    if fs < 32:
        raise ValueError("Sampling rate must be at least 32 Hz for EEG band analysis.")


def analyze(text, fs=256.0, dual=False):
    """Pasted-text pipeline. Returns a JSON-serializable result dict."""
    _check_fs(fs)
    channels, warnings = parse_samples(text, dual=dual)
    return analyze_channels(channels, fs, dual=dual, warnings=warnings)


def analyze_channels(channels, fs, dual=False, warnings=None):
    """Core pipeline on already-parsed channels.

    dual=True:  channels is [left, right]; valence from frontal alpha asymmetry.
    dual=False: channels is one or more signals whose band powers are averaged.
    """
    _check_fs(fs)
    warnings = list(warnings or [])
    if dual and len(channels) != 2:
        raise ValueError("Dual mode needs exactly two channels (left, right).")
    if not channels or any(len(c) < 16 for c in channels):
        raise ValueError("Each channel needs at least 16 samples.")

    per_channel = []
    for ch in channels:
        freqs, psd = power_spectrum(ch, fs)
        bp = band_powers(freqs, psd)
        per_channel.append(bp)

    # Average band powers across channels for the global picture.
    bp = {b: sum(c[b] for c in per_channel) / len(per_channel) for b in BAND_ORDER}
    total = sum(bp.values()) or EPS
    rel = {b: bp[b] / total for b in BAND_ORDER}

    # --- Features -------------------------------------------------------
    # Delta (<4 Hz) in awake scalp EEG is dominated by eye movements, blinks and
    # electrode drift, not brain state. Mood features therefore use powers
    # renormalized over theta..gamma; delta is still shown, just not trusted.
    fast_total = rel["theta"] + rel["alpha"] + rel["beta"] + rel["gamma"] or EPS
    r4 = {b: rel[b] / fast_total for b in ("theta", "alpha", "beta", "gamma")}
    if rel["delta"] > 0.5:
        warnings.append(
            f"Delta is {rel['delta']:.0%} of total power. In awake recordings that is "
            "usually eye movement or electrode drift, so delta is left out of the mood features."
        )

    # Arousal: fast rhythms vs. slow/idling rhythms (beta+gamma over alpha+theta).
    arousal_ratio = (r4["beta"] + r4["gamma"]) / (r4["alpha"] + r4["theta"] + EPS)
    arousal = _logistic(1.6 * math.log((arousal_ratio + EPS) / 0.55))

    # Engagement (Pope's index): beta / (alpha + theta).
    engagement = r4["beta"] / (r4["alpha"] + r4["theta"] + EPS)

    # Drowsiness: theta rising while alpha and beta fall away - the classic
    # sleep-onset marker, and far less artifact-prone than raw delta.
    drowsy_ratio = r4["theta"] / (r4["alpha"] + r4["beta"] + EPS)
    drowsiness = _logistic(2.0 * math.log((drowsy_ratio + EPS) / 1.0))

    # Relaxation: alpha dominance over fast activity.
    relaxation = _logistic(1.5 * math.log((r4["alpha"] + EPS) / (r4["beta"] + r4["gamma"] + EPS) / 0.9))

    # Alpha dominance: strong, clean alpha reads as a settled, pleasant state.
    alpha_proxy = _logistic(5.0 * (r4["alpha"] - 0.35))

    # Valence.
    faa = None
    if dual:
        # Frontal alpha asymmetry: ln(alpha_right) - ln(alpha_left).
        # Less left alpha = more left-hemisphere activity = approach/positive affect.
        # Blended with alpha dominance so a symmetric, relaxed brain doesn't sit
        # on a coin flip between "calm" and "bored".
        a_left = per_channel[0]["alpha"] + EPS
        a_right = per_channel[1]["alpha"] + EPS
        faa = math.log(a_right) - math.log(a_left)
        valence = 0.6 * _logistic(2.2 * faa) + 0.4 * alpha_proxy
        valence_basis = "frontal alpha asymmetry + alpha dominance (two channels)"
        valence_conf = 0.85
    else:
        # No asymmetry available with one channel (or an average of many).
        valence = alpha_proxy
        valence_basis = "alpha dominance proxy (no left/right pair — weak)"
        valence_conf = 0.45

    label, emoji, blurb = _mood_label(arousal, valence, drowsiness)

    # --- Confidence ------------------------------------------------------
    quality, notes = signal_quality(channels[0], fs)
    warnings.extend(notes)
    # How far the point sits from the undecided center of the mood grid.
    margin = min(1.0, 2.0 * math.hypot(arousal - 0.5, valence - 0.5) / math.sqrt(0.5))
    confidence = max(0.05, min(0.97, 0.30 + 0.40 * margin + 0.30 * quality) * (0.6 + 0.4 * valence_conf))

    duration = len(channels[0]) / fs
    peak_band = max(BAND_ORDER, key=lambda b: rel[b])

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
            "engagement": round(engagement, 3),
            "relaxation": round(relaxation, 3),
            "drowsiness": round(drowsiness, 3),
            "arousal_ratio": round(arousal_ratio, 3),
            "frontal_alpha_asymmetry": None if faa is None else round(faa, 4),
        },
        "bands": {b: round(rel[b], 4) for b in BAND_ORDER},
        "band_power_abs": {b: bp[b] for b in BAND_ORDER},
        "dominant_band": peak_band,
        "valence_basis": valence_basis,
        "signal": {
            "channels": len(channels),
            "samples": len(channels[0]),
            "sampling_rate": fs,
            "duration_s": round(duration, 3),
            "quality": round(quality, 3),
        },
        "warnings": warnings,
    }
