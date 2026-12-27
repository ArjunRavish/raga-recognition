"""Turn each recording into a melody map and save the maps as versioned tables.

A melody map counts how often the melody is at one position in the octave now
and at another a moment earlier. It captures how a raga moves between notes,
not only which notes it uses. The idea follows Gulati et al. (ISMIR 2016),
"Time-delayed melody surfaces for raga recognition."
"""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter

from ragarec.config import DATA_DIR, RAW_DIR
from ragarec.recordings import list_recordings, load_recording

FEATURES_DIR = DATA_DIR / "features"
CODE_VERSION = 1  # raise this when melody_map changes its output


@dataclass(frozen=True)
class MapSettings:
    bins: int = 60  # 20 cents each
    delay_seconds: float = 0.3
    smoothing_bins: float = 1.0
    power: float = 0.75  # below 1 softens long held notes

    @property
    def version(self):
        """Short id that changes whenever the settings or the method change."""
        text = json.dumps([CODE_VERSION, asdict(self)], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:10]


def melody_map(position, step_seconds, settings=MapSettings()):
    """Return a bins x bins map that sums to 1. Rows are now, columns are earlier.

    Raises ValueError if there is no pair of voiced readings to count.
    """
    delay = round(settings.delay_seconds / step_seconds)
    if delay < 1:
        raise ValueError("The delay is shorter than one reading.")
    now, before = position[delay:], position[:-delay]
    both = np.isfinite(now) & np.isfinite(before)
    if not both.any():
        raise ValueError("No melody to map.")
    counts = np.histogram2d(
        now[both], before[both], bins=settings.bins, range=((0, 1), (0, 1)))[0]
    smooth = gaussian_filter(counts / counts.sum(), settings.smoothing_bins, mode="wrap")
    shaped = smooth**settings.power
    return shaped / shaped.sum()


def _build_one(recording, settings):
    times, position = load_recording(recording)
    step = float(np.median(np.diff(times)))
    return times[-1], melody_map(position, step, settings).astype(np.float32).ravel()


def build_table(recordings, settings=MapSettings(), workers=None):
    """One row per recording: labels, length and flattened melody map."""
    # pyarrow starts threads, which makes forking unsafe.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        rows = list(pool.map(partial(_build_one, settings=settings), recordings, chunksize=8))
    maps = np.stack([row[1] for row in rows])
    columns = {
        name: [getattr(r, name) for r in recordings]
        for name in ("key", "raga_id", "raga", "artist", "album", "title")
    }
    columns["seconds"] = np.array([row[0] for row in rows])
    columns["melody_map"] = pa.FixedSizeListArray.from_arrays(maps.ravel(), maps.shape[1])
    details = {b"settings": json.dumps(asdict(settings)).encode(),
               b"version": settings.version.encode()}
    return pa.table(columns).replace_schema_metadata(details)


def table_path(settings=MapSettings(), features_dir=FEATURES_DIR):
    return Path(features_dir) / f"melody_maps_{settings.version}.parquet"


def save_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_suffix(".part")
    pq.write_table(table, partial_path, compression="zstd")
    partial_path.replace(path)


def load_features(settings=MapSettings(), features_dir=FEATURES_DIR):
    """Return (labels, maps): a table of labels and a recordings x bins² array."""
    path = table_path(settings, features_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run ragarec-features first.")
    table = pq.read_table(path)
    if table.schema.metadata[b"version"].decode() != settings.version:
        raise ValueError(f"{path} was built with different settings.")
    flat = table["melody_map"].combine_chunks().flatten().to_numpy()
    return table.drop_columns("melody_map"), flat.reshape(table.num_rows, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=FEATURES_DIR)
    args = parser.parse_args()
    settings = MapSettings()
    path = table_path(settings, args.out)
    if path.exists():
        print(f"Already built: {path}")
        return
    table = build_table(list_recordings(args.raw), settings)
    save_table(table, path)
    print(f"{table.num_rows} melody maps saved in {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
