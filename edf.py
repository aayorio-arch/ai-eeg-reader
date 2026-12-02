"""
EDF / EDF+ / BDF reader. Pure standard library.

EDF  = European Data Format, 16-bit samples (the standard clinical/research format).
EDF+ = EDF with an annotations channel; also handled here.
BDF  = BioSemi's 24-bit variant.

Spec: https://www.edfplus.info/specs/edf.html
"""

import re
from array import array
import sys

# Channel labels that are definitely not EEG.
_NON_EEG = re.compile(
    r"(ANNOTATION|ECG|EKG|EOG|EMG|RESP|STATUS|EVENT|TRIGGER|MARKER|SPO2|PULSE|"
    r"PLETH|TEMP|ACCEL|ACC_|GYRO|BATTERY|LIGHT|SOUND|PHOTIC)",
    re.I,
)

# Frontal left/right pairs for frontal alpha asymmetry, best first.
FRONTAL_PAIRS = [
    ("F3", "F4"), ("AF3", "AF4"), ("F7", "F8"), ("FP1", "FP2"),
    ("FC3", "FC4"), ("AF7", "AF8"), ("F1", "F2"), ("F5", "F6"), ("FC5", "FC6"),
]


class EDFError(ValueError):
    pass


def normalize_label(label):
    """'EEG Fp1-REF' / 'Fp1.' / 'FP1-A1' -> 'FP1'."""
    s = label.strip().upper()
    s = re.sub(r"^EEG[\s_:-]*", "", s)
    s = s.replace(".", "").replace(" ", "")
    s = re.split(r"[-:/]", s)[0] if s else s
    return s


def _field(raw, start, size):
    return raw[start:start + size].decode("ascii", "replace").strip()


def _num(text, what):
    try:
        return float(text)
    except ValueError:
        raise EDFError(f"Not a valid EDF file (bad {what}: {text!r}).")


def read_edf(data):
    """Parse EDF/EDF+/BDF bytes. Returns a dict with header info and a
    `channel(i)` function giving channel i as a list of physical values."""
    if len(data) < 256:
        raise EDFError("File is too small to be an EDF file.")

    version = data[0:8]
    is_bdf = version[:1] == b"\xff" and b"BIOSEMI" in version
    if not is_bdf and version.strip() != b"0":
        raise EDFError(
            "This doesn't look like an EDF or BDF file (the header signature is wrong)."
        )
    sample_bytes = 3 if is_bdf else 2

    header_bytes = int(_num(_field(data, 184, 8), "header size"))
    reserved = _field(data, 192, 44)
    n_records = int(_num(_field(data, 236, 8), "record count"))
    record_dur = _num(_field(data, 244, 8), "record duration")
    ns = int(_num(_field(data, 252, 4), "signal count"))

    if ns <= 0 or ns > 4096:
        raise EDFError(f"Not a valid EDF file (signal count {ns}).")
    if header_bytes != 256 * (ns + 1):
        raise EDFError("Not a valid EDF file (header size doesn't match signal count).")
    if len(data) < header_bytes:
        raise EDFError("EDF file is truncated inside its header.")

    # Per-signal header fields are stored field-by-field across all signals.
    pos = 256

    def take(size):
        nonlocal pos
        vals = [_field(data, pos + i * size, size) for i in range(ns)]
        pos += size * ns
        return vals

    labels = take(16)
    take(80)  # transducer
    units = take(8)
    pmin = [_num(v, "physical minimum") for v in take(8)]
    pmax = [_num(v, "physical maximum") for v in take(8)]
    dmin = [_num(v, "digital minimum") for v in take(8)]
    dmax = [_num(v, "digital maximum") for v in take(8)]
    prefilter = take(80)
    spr = [int(_num(v, "samples per record")) for v in take(8)]
    take(32)  # reserved

    record_samples = sum(spr)
    record_size = record_samples * sample_bytes
    if record_size <= 0:
        raise EDFError("EDF file has no samples.")

    available = (len(data) - header_bytes) // record_size
    warnings = []
    if n_records < 0 or n_records > available:
        if n_records > available:
            warnings.append(
                f"File is truncated: header says {n_records} records, only {available} present."
            )
        n_records = available
    if n_records <= 0:
        raise EDFError("EDF file contains no data records.")
    if record_dur <= 0:
        raise EDFError("EDF record duration is zero, so sampling rates can't be worked out.")
    if reserved.upper().startswith("EDF+D"):
        warnings.append(
            "EDF+D (discontinuous) recording: gaps between segments are joined end to end."
        )

    body = memoryview(data)[header_bytes:header_bytes + n_records * record_size]

    if not is_bdf:
        ints = array("h")
        ints.frombytes(bytes(body))
        if sys.byteorder == "big":
            ints.byteswap()
    else:
        raw = bytes(body)
        ints = array("i", [0]) * (len(raw) // 3)
        for k in range(len(ints)):
            b0, b1, b2 = raw[3 * k], raw[3 * k + 1], raw[3 * k + 2]
            v = b0 | (b1 << 8) | (b2 << 16)
            ints[k] = v - (1 << 24) if v & 0x800000 else v

    offsets = []
    acc = 0
    for n in spr:
        offsets.append(acc)
        acc += n

    channels = []
    for i in range(ns):
        fs = spr[i] / record_dur
        is_annot = labels[i].upper().startswith("EDF ANNOTATIONS")
        channels.append({
            "index": i,
            "label": labels[i],
            "name": normalize_label(labels[i]),
            "unit": units[i],
            "fs": round(fs, 6),
            "samples": spr[i] * n_records,
            "eeg": (not is_annot) and not _NON_EEG.search(labels[i]) and spr[i] > 0,
            "annotation": is_annot,
            "prefilter": prefilter[i],
        })

    def channel(i, start_s=0.0, length_s=None):
        """Physical values for channel i, optionally a time window."""
        if channels[i]["annotation"]:
            raise EDFError(f"Channel {labels[i]!r} is an annotation channel, not a signal.")
        n = spr[i]
        span = dmax[i] - dmin[i]
        gain = (pmax[i] - pmin[i]) / span if span else 1.0
        off = pmin[i] - gain * dmin[i]
        fs = n / record_dur
        first = max(0, int(round(start_s * fs)))
        last = n * n_records if length_s is None else min(n * n_records, first + int(round(length_s * fs)))
        out = []
        base = offsets[i]
        r0, r1 = first // n, (last - 1) // n if last > 0 else -1
        for r in range(r0, r1 + 1):
            s = r * record_samples + base
            seg = ints[s:s + n]
            lo = first - r * n if r == r0 else 0
            hi = last - r * n if r == r1 else n
            out.extend(v * gain + off for v in seg[lo:hi])
        return out

    return {
        "format": "BDF" if is_bdf else ("EDF+" if reserved.upper().startswith("EDF+") else "EDF"),
        "start": f"{_field(data, 168, 8)} {_field(data, 176, 8)}",
        "duration_s": round(n_records * record_dur, 3),
        "channels": channels,
        "channel": channel,
        "warnings": warnings,
    }


def default_selection(channels):
    """Pick sensible defaults: the main EEG sampling rate, all EEG channels at
    that rate for single mode, and the best frontal pair for dual mode."""
    eeg = [c for c in channels if c["eeg"]]
    if not eeg:
        eeg = [c for c in channels if not c["annotation"]]
    if not eeg:
        return {"fs": None, "eeg": [], "pair": None}
    rates = {}
    for c in eeg:
        rates[c["fs"]] = rates.get(c["fs"], 0) + 1
    fs = max(rates, key=rates.get)
    same = [c for c in eeg if c["fs"] == fs]
    by_name = {c["name"]: c["index"] for c in same}
    pair = None
    for left, right in FRONTAL_PAIRS:
        if left in by_name and right in by_name:
            pair = [by_name[left], by_name[right]]
            break
    return {"fs": fs, "eeg": [c["index"] for c in same], "pair": pair}


MAX_WINDOW_S = 300.0  # analyze at most 5 minutes; mood is a moment, not a night


def inspect(data):
    """Header summary for the UI: channels, defaults, duration."""
    rec = read_edf(data)
    sel = default_selection(rec["channels"])
    return {
        "format": rec["format"],
        "start": rec["start"],
        "duration_s": rec["duration_s"],
        "channels": [
            {k: c[k] for k in ("index", "label", "name", "fs", "eeg", "annotation", "unit")}
            for c in rec["channels"]
        ],
        "defaults": sel,
        "max_window_s": MAX_WINDOW_S,
        "warnings": rec["warnings"],
    }


def _names(chans):
    """Stable per-channel names (normalized electrode label, de-duplicated)."""
    seen, out = {}, []
    for c in chans:
        n = c["name"] or f"CH{c['index']}"
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return out


def _window(rec, start_s, length_s, warnings):
    total = rec["duration_s"]
    start_s = max(0.0, float(start_s or 0.0))
    if start_s >= total:
        raise EDFError(f"Start time {start_s:g}s is past the end of the recording ({total:g}s).")
    if length_s is None or length_s <= 0:
        length_s = total - start_s
    length_s = min(float(length_s), total - start_s)
    if length_s > MAX_WINDOW_S:
        warnings.append(
            f"Recording is {length_s:.0f}s from the start point; analyzed the first "
            f"{MAX_WINDOW_S:.0f}s. Set a start time to read a different moment."
        )
        length_s = MAX_WINDOW_S
    return start_s, length_s


def make_edf_profile(data, start_s=0.0, length_s=None, filename=""):
    """Baseline profile from an EDF: band powers for every EEG channel at the
    file's main sampling rate, so any later channel choice can be compared."""
    import eeg

    rec = read_edf(data)
    sel = default_selection(rec["channels"])
    if not sel["eeg"]:
        raise EDFError("This file has no EEG channels to build a baseline from.")
    warnings = list(rec["warnings"])
    start_s, length_s = _window(rec, start_s, length_s, warnings)
    names = _names(rec["channels"])
    idxs = sel["eeg"]
    signals = [rec["channel"](i, start_s, length_s) for i in idxs]
    src = f"{filename or rec['format'] + ' file'} · {start_s:g}–{start_s + length_s:g}s · {len(idxs)} channels"
    return eeg.make_profile(signals, sel["fs"], [names[i] for i in idxs], source=src, warnings=warnings)


def analyze_edf(data, dual=False, channels=None, start_s=0.0, length_s=None,
                baseline=None, baseline_name=None):
    """Read an EDF/BDF file and run the mood engine on it.

    dual=False: `channels` is a list of indices to average (None = all EEG).
    dual=True:  `channels` is [left, right] (None = best frontal pair).
    """
    import eeg  # local import keeps edf.py usable on its own

    rec = read_edf(data)
    chans = rec["channels"]
    sel = default_selection(chans)
    warnings = list(rec["warnings"])

    if dual:
        idxs = channels if channels is not None else sel["pair"]
        if not idxs:
            raise EDFError(
                "No frontal left/right pair (F3/F4, AF3/AF4, F7/F8, Fp1/Fp2...) found. "
                "Pick the two channels yourself, or use single-channel mode."
            )
        if len(idxs) != 2:
            raise EDFError("Dual mode needs exactly two channels: left, then right.")
    else:
        idxs = channels if channels else sel["eeg"]
        if not idxs:
            raise EDFError("This file has no signal channels to analyze.")

    for i in idxs:
        if not isinstance(i, int) or not 0 <= i < len(chans):
            raise EDFError(f"Channel {i!r} doesn't exist in this file.")
        if chans[i]["annotation"]:
            raise EDFError(f"{chans[i]['label']!r} is an annotation channel, not a signal.")
    rates = {chans[i]["fs"] for i in idxs}
    if len(rates) > 1:
        raise EDFError(
            "Selected channels have different sampling rates "
            f"({', '.join(f'{r:g} Hz' for r in sorted(rates))}); pick channels with the same rate."
        )
    fs = rates.pop()

    total = rec["duration_s"]
    start_s, length_s = _window(rec, start_s, length_s, warnings)

    signals = [rec["channel"](i, start_s, length_s) for i in idxs]
    names = _names(chans)
    result = eeg.analyze_channels(signals, fs, dual=dual, warnings=warnings,
                                  names=[names[i] for i in idxs],
                                  baseline=baseline, baseline_name=baseline_name)
    result["source"] = {
        "format": rec["format"],
        "recording_start": rec["start"],
        "recording_duration_s": total,
        "window": [round(start_s, 3), round(start_s + length_s, 3)],
        "channels_used": [chans[i]["label"].strip().rstrip(".") for i in idxs],
        "mode": "dual" if dual else ("average" if len(idxs) > 1 else "single"),
    }
    return result


def write_edf(signals, fs, labels, phys_range=(-500.0, 500.0), record_s=1.0,
              patient="X X X X", recording="Startdate X X X X", start="01.01.00 00.00.00"):
    """Write a basic 16-bit EDF file (bytes). Used for demos and tests.

    signals: list of equal-length lists of physical values (e.g. microvolts).
    """
    ns = len(signals)
    spr = int(round(fs * record_s))
    n_rec = len(signals[0]) // spr
    pmin, pmax = phys_range
    dmin, dmax = -32768, 32767
    gain = (pmax - pmin) / (dmax - dmin)

    def f(text, size):
        return str(text)[:size].ljust(size).encode("ascii")

    d, t = start.split()
    hdr = (f("0", 8) + f(patient, 80) + f(recording, 80) + f(d, 8) + f(t, 8)
           + f(256 * (ns + 1), 8) + f("", 44) + f(n_rec, 8) + f(f"{record_s:g}", 8) + f(ns, 4))
    for size, vals in [
        (16, labels), (80, [""] * ns), (8, ["uV"] * ns),
        (8, [f"{pmin:g}"] * ns), (8, [f"{pmax:g}"] * ns),
        (8, [dmin] * ns), (8, [dmax] * ns), (80, [""] * ns),
        (8, [spr] * ns), (32, [""] * ns),
    ]:
        hdr += b"".join(f(v, size) for v in vals)

    body = array("h")
    for r in range(n_rec):
        for sig in signals:
            for v in sig[r * spr:(r + 1) * spr]:
                q = int(round((min(max(v, pmin), pmax) - pmin) / gain + dmin))
                body.append(max(dmin, min(dmax, q)))
    if sys.byteorder == "big":
        body.byteswap()
    return hdr + body.tobytes()
