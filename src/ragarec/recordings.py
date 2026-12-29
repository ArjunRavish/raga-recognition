"""List the recordings and load each one as positions within the octave."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragarec.config import RAW_DIR


def artist_id(name):
    """One id per singer. The dataset spells Tanjore_S_Kalyanaraman two ways."""
    return re.sub("_+", "_", name).lower()


@dataclass(frozen=True)
class Recording:
    raga_id: str
    raga: str
    artist: str
    album: str
    title: str
    path: Path  # feature path without its suffix

    @property
    def key(self):
        return "/".join((self.raga_id, self.artist, self.album, self.title))


def list_recordings(raw_dir=RAW_DIR):
    """Read the dataset's label files. The order is stable between runs."""
    root = Path(raw_dir) / "Carnatic"
    names = {}
    for line in _lines(root / "_info_" / "ragaId_to_ragaName_mapping.txt"):
        raga_id, name = line.split("\t")
        names[raga_id] = name
    recordings = []
    for line in _lines(root / "_info_" / "path_mbid_ragaid.txt"):
        path, _, raga_id = line.split("\t")
        # RagaDataset/Carnatic/audio/<raga>/<artist>/<album>/<title>/<file>
        parts = path.split("/")[3:]
        _, artist, album, title, _ = parts
        feature_path = root.joinpath("features", *parts)
        recordings.append(
            Recording(raga_id, names[raga_id], artist, album, title, feature_path)
        )
    return sorted(recordings, key=lambda r: r.key)


def _lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_pitch(path):
    """Return times in seconds and pitch in Hz. Silence is stored as 0 Hz."""
    values = np.array(Path(path).read_text().split(), dtype=float)
    if values.size == 0 or values.size % 2:
        raise ValueError(f"Expected pairs of time and pitch in {path}")
    return values[::2], values[1::2]


def load_tonic(path):
    """Return the singer's tonic (Sa) in Hz."""
    tonic = float(Path(path).read_text().split()[0])
    if not (np.isfinite(tonic) and tonic > 0):
        raise ValueError(f"Invalid tonic in {path}")
    return tonic


def octave_position(pitch_hz, tonic_hz):
    """Place each pitch within one octave above the tonic.

    0 is the tonic, 0.5 is halfway up the octave, and values stay below 1.
    Octaves are folded together, so low and high Sa are both 0. Silence is NaN.
    """
    pitch_hz = np.asarray(pitch_hz, dtype=float)
    position = np.full(pitch_hz.shape, np.nan)
    voiced = pitch_hz > 0
    position[voiced] = np.log2(pitch_hz[voiced] / tonic_hz) % 1.0
    position[position == 1.0] = 0.0  # rounding just below the tonic
    return position


def load_recording(recording):
    """Return times and octave positions for one recording."""
    base = str(recording.path)  # titles can contain dots, so append the suffix
    times, pitch = load_pitch(base + ".pitch")
    return times, octave_position(pitch, load_tonic(base + ".tonicFine"))
