"""Check every recording for data problems and write a short report.

Errors would break training and make the command fail. Warnings are recordings
worth listening to; they stay in the dataset.
"""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragarec.config import EXPECTED_RECORDINGS, RAW_DIR
from ragarec.recordings import (
    artist_id, list_recordings, load_pitch, load_tonic, octave_position,
)

RECORDINGS_PER_RAGA = 12
MIN_MINUTES = 1.0
MIN_VOICED = 0.5
MAX_SILENCE_SECONDS = 120.0
TONIC_RANGE_HZ = (80.0, 300.0)
BINS = 120  # 10 cents each
MIN_SHIFT_CENTS = 50
MIN_FIT_GAIN = 0.05


@dataclass(frozen=True)
class Measurement:
    minutes: float
    voiced: float
    longest_silence: float
    tonic: float
    steady_clock: bool
    fingerprint: str
    histogram: np.ndarray


def longest_run(mask):
    """Length of the longest unbroken run of True values."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return int((edges[1::2] - edges[::2]).max()) if edges.size else 0


def measure(times, pitch, tonic):
    steps = np.diff(times)
    step = float(np.median(steps))
    position = octave_position(pitch, tonic)
    histogram = np.histogram(position[np.isfinite(position)], BINS, (0, 1))[0]
    return Measurement(
        minutes=(times[-1] - times[0]) / 60,
        voiced=float(np.mean(pitch > 0)),
        longest_silence=longest_run(~(pitch > 0)) * step,
        tonic=tonic,
        steady_clock=bool(step > 0 and np.allclose(steps, step, rtol=0.01)),
        fingerprint=hashlib.sha256(pitch.tobytes()).hexdigest(),
        histogram=histogram / max(histogram.sum(), 1),
    )


def _measure_recording(recording):
    base = str(recording.path)
    times, pitch = load_pitch(base + ".pitch")
    return measure(times, pitch, load_tonic(base + ".tonicFine"))


def tonic_fit(histograms, ragas):
    """Compare each recording with the average of the others in its raga.

    Returns the shift in cents that lines it up best and how much that improves
    the match (0 to 1). A big gain far from 0 suggests the listed tonic is not
    the note the singer treats as Sa, or that the raga label is wrong.
    """
    roots = np.sqrt(np.asarray(histograms))
    ragas = np.asarray(ragas)
    shifts, gains = np.zeros(len(roots)), np.zeros(len(roots))
    for i, root in enumerate(roots):
        others = ragas == ragas[i]
        others[i] = False
        if not others.any():
            continue
        average = roots[others].mean(axis=0)
        average /= np.linalg.norm(average)
        scores = np.array([np.roll(root, k) @ average for k in range(BINS)])
        best = int(scores.argmax())
        signed = best - BINS if best > BINS // 2 else best
        shifts[i] = signed * 1200 / BINS
        gains[i] = scores[best] - scores[0]
    return shifts, gains


def find_problems(recordings, measurements):
    """Return (errors, warnings) as lists of readable sentences."""
    errors, warnings = [], []
    if len(recordings) != EXPECTED_RECORDINGS:
        errors.append(f"Expected {EXPECTED_RECORDINGS} recordings, found {len(recordings)}.")
    for raga, count in sorted(Counter(r.raga for r in recordings).items()):
        if count != RECORDINGS_PER_RAGA:
            errors.append(f"{raga} has {count} recordings instead of {RECORDINGS_PER_RAGA}.")

    seen = {}
    for r, m in zip(recordings, measurements):
        name = describe(r)
        if not m.steady_clock:
            errors.append(f"{name}: readings are not evenly spaced.")
        if m.fingerprint in seen:
            errors.append(f"{name}: same pitch data as {seen[m.fingerprint]}.")
        seen.setdefault(m.fingerprint, name)
        if m.minutes < MIN_MINUTES:
            warnings.append(f"{name}: only {m.minutes:.1f} minutes long.")
        if m.voiced < MIN_VOICED:
            warnings.append(f"{name}: melody found in only {m.voiced:.0%} of the recording.")
        if m.longest_silence > MAX_SILENCE_SECONDS:
            warnings.append(f"{name}: {m.longest_silence:.0f} seconds without melody.")
        if not TONIC_RANGE_HZ[0] <= m.tonic <= TONIC_RANGE_HZ[1]:
            warnings.append(f"{name}: unusual tonic of {m.tonic:.0f} Hz.")

    shifts, gains = tonic_fit([m.histogram for m in measurements], [r.raga for r in recordings])
    for r, shift, gain in zip(recordings, shifts, gains):
        if abs(shift) >= MIN_SHIFT_CENTS and gain >= MIN_FIT_GAIN:
            warnings.append(
                f"{describe(r)}: fits its raga much better when moved {shift:+.0f} cents "
                f"(match improves by {gain:.2f}). Check the tonic and the raga label."
            )
    return errors, warnings


def describe(recording):
    title = recording.title.replace("_", " ")
    artist = " ".join(recording.artist.replace("_", " ").split())
    return f"{title}, {artist} ({recording.raga})"


def summarize(errors, warnings):
    return ", ".join(
        f"{len(items)} {word}{'' if len(items) == 1 else 's'}"
        for items, word in ((errors, "error"), (warnings, "warning")))


def write_report(recordings, measurements, errors, warnings):
    def row(label, values, unit, digits=1):
        low, middle, high = np.percentile(values, [0, 50, 100])
        return f"| {label} | {low:.{digits}f} | {middle:.{digits}f} | {high:.{digits}f} | {unit} |"

    def section(title, items):
        return [f"## {title}", "", *([f"- {item}" for item in items] or ["None."]), ""]

    minutes = np.array([m.minutes for m in measurements])
    return "\n".join([
        "# Data quality report", "",
        f"{len(recordings)} recordings, {len({r.raga for r in recordings})} ragas, "
        f"{len({artist_id(r.artist) for r in recordings})} artists, {minutes.sum() / 60:.1f} hours. "
        f"{summarize(errors, warnings)}.", "",
        "| Measure | Lowest | Median | Highest | Unit |",
        "| --- | --- | --- | --- | --- |",
        row("Length", minutes, "minutes"),
        row("Time with melody", [100 * m.voiced for m in measurements], "%", 0),
        row("Longest gap in melody", [m.longest_silence for m in measurements], "seconds"),
        row("Tonic", [m.tonic for m in measurements], "Hz", 0), "",
        *section("Errors", errors),
        *section("Worth a listen", warnings),
        "## What is checked", "",
        f"- Errors: {EXPECTED_RECORDINGS} recordings, {RECORDINGS_PER_RAGA} per raga, evenly "
        "spaced readings, no two recordings with identical pitch data.",
        f"- Warnings: under {MIN_MINUTES:.0f} minute long, melody in under {MIN_VOICED:.0%} of "
        f"the time, over {MAX_SILENCE_SECONDS:.0f} seconds without melody, tonic outside "
        f"{TONIC_RANGE_HZ[0]:.0f} to {TONIC_RANGE_HZ[1]:.0f} Hz, or a much better match to the "
        "raga after moving the tonic.",
        "", "Generated by `ragarec-quality`.", "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--report", type=Path, default=Path("reports/data_quality.md"))
    args = parser.parse_args()
    recordings = list_recordings(args.raw)
    with ProcessPoolExecutor() as pool:
        measurements = list(pool.map(_measure_recording, recordings, chunksize=8))
    errors, warnings = find_problems(recordings, measurements)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        write_report(recordings, measurements, errors, warnings), encoding="utf-8")
    print(f"{summarize(errors, warnings)}. Report: {args.report}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
