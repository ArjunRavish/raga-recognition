from pathlib import Path

import numpy as np
import pytest

from ragarec.features import (
    MapSettings, build_table, load_features, melody_map, save_table, table_path,
)
from ragarec.recordings import Recording, octave_position

SHARP = MapSettings(bins=12, delay_seconds=0.1, smoothing_bins=0, power=1)


def test_map_counts_moves_from_one_note_to_the_next():
    position = np.array([0.0, 0.5, 0.0, 0.5, 0.0])
    result = melody_map(position, 0.1, SHARP)
    assert result.sum() == pytest.approx(1)
    assert result[6, 0] == 0.5  # now halfway up, earlier on the tonic
    assert result[0, 6] == 0.5


def test_moves_across_silence_are_not_counted():
    position = np.array([0.0, np.nan, 0.5, 0.5])
    result = melody_map(position, 0.1, SHARP)
    assert result[6, 6] == 1


def test_direction_matters():
    up = melody_map(np.array([0.0, 0.25, 0.5]), 0.1, SHARP)
    down = melody_map(np.array([0.5, 0.25, 0.0]), 0.1, SHARP)
    assert not np.allclose(up, down)
    np.testing.assert_allclose(up, down.T)


def test_smoothing_wraps_around_the_octave():
    result = melody_map(np.zeros(100), 0.1, MapSettings(bins=60, delay_seconds=0.1))
    assert result[59, 0] == pytest.approx(result[1, 0])
    assert result[59, 0] > 0


def test_map_is_the_same_for_a_singer_with_another_tonic():
    ratios = np.random.default_rng(0).choice([1.02, 1.14, 1.27, 1.53], 500)
    low, high = (melody_map(octave_position(ratios * t, t), 0.05) for t in (130.0, 210.0))
    np.testing.assert_allclose(low, high)


def test_silence_only_is_refused():
    with pytest.raises(ValueError):
        melody_map(np.full(50, np.nan), 0.1)


def test_version_changes_with_settings():
    assert MapSettings().version == MapSettings().version
    assert MapSettings().version != MapSettings(delay_seconds=0.5).version


def test_table_round_trip(tmp_path):
    recordings = []
    for i in range(3):
        base = tmp_path / f"song{i}"
        rng = np.random.default_rng(i)
        lines = [f"{t * 0.05:.2f}\t{p}" for t, p in enumerate(rng.uniform(150, 400, 200))]
        Path(f"{base}.pitch").write_text("\n".join(lines))
        Path(f"{base}.tonicFine").write_text("150")
        recordings.append(Recording("r1", "Tōḍi", f"Artist {i}", "Live", f"Song {i}", base))
    settings = MapSettings(bins=20)
    save_table(build_table(recordings, settings, workers=1), table_path(settings, tmp_path))
    labels, maps = load_features(settings, tmp_path)
    assert labels["artist"].to_pylist() == ["Artist 0", "Artist 1", "Artist 2"]
    assert maps.shape == (3, 400)
    np.testing.assert_allclose(maps.sum(axis=1), 1, rtol=1e-5)
    with pytest.raises(FileNotFoundError):
        load_features(MapSettings(bins=30), tmp_path)
