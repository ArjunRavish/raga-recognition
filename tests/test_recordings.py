import numpy as np
import pytest

from ragarec.recordings import (
    list_recordings, load_pitch, load_recording, load_tonic, octave_position,
)


def test_octaves_fold_together_and_silence_is_nan():
    position = octave_position([110, 220, 440, 330, 0], tonic_hz=220)
    np.testing.assert_allclose(position[:4], [0, 0, 0, np.log2(1.5)])
    assert np.isnan(position[4])


def test_same_melody_matches_across_singers():
    melody = np.array([1.0, 9 / 8, 5 / 4, 3 / 2])
    np.testing.assert_allclose(
        octave_position(melody * 146.8, 146.8), octave_position(melody * 207.7, 207.7),
        atol=1e-12,
    )


def test_position_never_reaches_one():
    assert octave_position([np.nextafter(220, 0)], 220)[0] < 1


@pytest.fixture
def dataset(tmp_path):
    info = tmp_path / "Carnatic" / "_info_"
    info.mkdir(parents=True)
    (info / "ragaId_to_ragaName_mapping.txt").write_text("r1\tTōḍi\n", encoding="utf-8")
    rows = [("B", "St. Song"), ("A", "Song")]
    (info / "path_mbid_ragaid.txt").write_text("\n".join(
        f"RagaDataset/Carnatic/audio/r1/{a}/Live/{t}/{t}\tmbid\tr1" for a, t in rows))
    for artist, title in rows:
        folder = tmp_path / "Carnatic" / "features" / "r1" / artist / "Live" / title
        folder.mkdir(parents=True)
        (folder / f"{title}.pitch").write_text("0.0\t220.0\n0.1\t0.0\n0.2\t330.0")
        (folder / f"{title}.tonicFine").write_text("220.0")
    return tmp_path


def test_recordings_are_labeled_sorted_and_loadable(dataset):
    recordings = list_recordings(dataset)
    assert [(r.artist, r.title, r.raga) for r in recordings] == [
        ("A", "Song", "Tōḍi"), ("B", "St. Song", "Tōḍi")]
    for recording in recordings:
        times, position = load_recording(recording)
        np.testing.assert_allclose(times, [0, 0.1, 0.2])
        np.testing.assert_allclose(position, [0, np.nan, np.log2(1.5)])


@pytest.mark.parametrize("text", ["", "0.0\t220.0\n0.1"])
def test_broken_pitch_files_are_refused(tmp_path, text):
    path = tmp_path / "x.pitch"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_pitch(path)


@pytest.mark.parametrize("text", ["0", "-5", "nan"])
def test_invalid_tonic_is_refused(tmp_path, text):
    path = tmp_path / "x.tonicFine"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_tonic(path)
