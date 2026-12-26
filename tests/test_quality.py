from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ragarec import quality
from ragarec.quality import find_problems, longest_run, measure
from ragarec.recordings import Recording

SCALE = np.array([0, 200, 350, 500, 700, 900, 1050])  # uneven, so shifts are visible


def melody(seed, tonic=150.0, seconds=90, offset=0):
    rng = np.random.default_rng(seed)
    times = np.arange(0, seconds, 0.05)
    cents = rng.choice(SCALE, times.size, p=[.3, .05, .1, .1, .3, .05, .1]) + offset + 5
    return times, tonic * 2 ** (cents / 1200), tonic


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(quality, "EXPECTED_RECORDINGS", 12)
    recordings = [Recording("r1", "Raga", f"Artist {i}", "Live", f"Song {i}", Path())
                  for i in range(12)]
    return recordings, [measure(*melody(i, 120 + 8 * i)) for i in range(12)]


def test_longest_run():
    assert longest_run(np.array([1, 1, 0, 1, 1, 1], bool)) == 3
    assert longest_run(np.zeros(4, bool)) == 0


def test_clean_data_raises_nothing(clean):
    assert find_problems(*clean) == ([], [])


def test_wrong_tonic_is_flagged(clean):
    recordings, measurements = clean
    measurements[3] = measure(*melody(3, offset=500))
    errors, warnings = find_problems(recordings, measurements)
    assert not errors
    assert len(warnings) == 1
    assert "Song 3" in warnings[0] and "-500 cents" in warnings[0]


def test_duplicates_and_uneven_readings_are_errors(clean):
    recordings, measurements = clean
    measurements[1] = measurements[0]
    times, pitch, tonic = melody(2)
    times[500:] += 3
    measurements[2] = measure(times, pitch, tonic)
    errors, _ = find_problems(recordings, measurements)
    assert len(errors) == 2


def test_missing_recording_is_an_error(clean):
    recordings, measurements = clean
    errors, _ = find_problems(recordings[1:], measurements[1:])
    assert len(errors) == 2  # total count and raga count


@pytest.mark.parametrize("change", [
    {"minutes": 0.5}, {"voiced": 0.2}, {"longest_silence": 300.0}, {"tonic": 500.0}])
def test_unusual_recordings_are_warnings(clean, change):
    recordings, measurements = clean
    measurements[0] = replace(measurements[0], **change)
    errors, warnings = find_problems(recordings, measurements)
    assert not errors and len(warnings) == 1
