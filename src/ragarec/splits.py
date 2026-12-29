"""Decide which recordings a model may learn from when it is tested on others.

Two kinds of test are used:

- Leave one out, for models that train in seconds. Each recording is tested on
  its own, and a rule hides its artist, its song, or both from training.
- Artist folds, for models that are slow to train. Artists are divided into
  eight groups. Each group is tested once, and training also leaves out every
  song that appears in the test group.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ragarec.config import RAW_DIR
from ragarec.recordings import artist_id, list_recordings
from ragarec.songs import GROUPS_PATH

FOLDS_PATH = Path("labels/folds.csv")
FOLDS = 8
MIN_TRAINING = 5  # recordings of each raga left to learn from in every fold
# What each leave-one-out rule hides from training besides the recording itself.
RULES = {
    "recording": (),
    "unseen artist": ("artist",),
    "unseen song": ("song",),
    "unseen artist and song": ("artist", "song"),
}


class LeakageError(ValueError):
    """Training data shares something with test data that it must not."""


def read_column(path, name):
    with open(path, newline="", encoding="utf-8") as file:
        return {row["key"]: row[name] for row in csv.DictReader(file)}


def load_songs(recordings, path=GROUPS_PATH):
    songs = read_column(path, "song")
    return [songs[r.key] for r in recordings]


def codes(values):
    return np.unique(np.asarray(values), return_inverse=True)[1]


def leave_one_out(artists, songs, rule):
    """Return a square mask: row i marks the recordings that may train for test i."""
    columns = {"artist": codes(artists), "song": codes(songs)}
    allowed = ~np.eye(len(artists), dtype=bool)
    for name in RULES[rule]:
        allowed &= columns[name][:, None] != columns[name]
    return allowed


def fold_masks(folds, artists, songs):
    """Yield (train, test) masks for each artist fold, checked for leakage."""
    folds, songs = np.asarray(folds), np.asarray(songs)
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test & ~np.isin(songs, songs[test])
        check_no_leakage(train, test, artists, songs)
        yield train, test


def check_no_leakage(train, test, artists, songs):
    """Raise LeakageError if a recording, artist or song is on both sides."""
    if np.any(np.asarray(train) & np.asarray(test)):
        raise LeakageError("A recording is in both training and test.")
    for name, values in (("artist", artists), ("song", songs)):
        values = np.asarray(values)
        shared = np.intersect1d(values[train], values[test])
        if shared.size:
            raise LeakageError(f"{shared.size} {name}(s) on both sides, such as {shared[0]}.")


def assign_folds(artists, songs, ragas, count=FOLDS, tries=300):
    """Give each artist a fold, keeping folds even in size and in ragas.

    Tries several random orders and keeps the one that leaves the most training
    recordings for the worst-off raga. The result is the same on every run.
    """
    artist, raga = codes(artists), codes(ragas)
    per_artist = np.array([np.bincount(raga[artist == a], minlength=raga.max() + 1)
                           for a in range(artist.max() + 1)])
    best_score, best = None, None
    for seed in range(tries):
        jitter = np.random.default_rng(seed).random(len(per_artist))
        order = np.lexsort((jitter, -per_artist.sum(axis=1)))  # busiest artists first
        filled = np.zeros((count, per_artist.shape[1]))
        fold_of = np.zeros(len(per_artist), dtype=int)
        for a in order:
            new = filled + per_artist[a]
            cost = ((new**2 - filled**2).sum(axis=1)
                    + (new.sum(axis=1) ** 2 - filled.sum(axis=1) ** 2) / filled.shape[1])
            fold_of[a] = cost.argmin()
            filled[fold_of[a]] += per_artist[a]
        folds = fold_of[artist]
        left = training_counts(folds, songs, ragas)
        score = (left.min(), left.sum())
        if best_score is None or score > best_score:
            best_score, best = score, folds
    return best


def training_counts(folds, songs, ragas):
    """Training recordings per fold (rows) and raga (columns)."""
    folds, songs, raga = np.asarray(folds), np.asarray(songs), codes(ragas)
    rows = []
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test & ~np.isin(songs, songs[test])
        rows.append(np.bincount(raga[train], minlength=raga.max() + 1))
    return np.array(rows)


def load_folds(recordings, path=FOLDS_PATH):
    folds = read_column(path, "fold")
    return np.array([int(folds[r.key]) for r in recordings])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    recordings = list_recordings(args.raw)
    artists, ragas = [artist_id(r.artist) for r in recordings], [r.raga for r in recordings]
    songs = load_songs(recordings)

    print("Leave one out: training recordings left for the test raga (lowest, median)")
    same_raga = codes(ragas)[:, None] == codes(ragas)
    for rule in RULES:
        left = (leave_one_out(artists, songs, rule) & same_raga).sum(axis=1)
        print(f"  {rule}: {left.min()}, {np.median(left):.0f}")

    folds = assign_folds(artists, songs, ragas)
    for _ in fold_masks(folds, artists, songs):  # raises if anything leaks
        pass
    left = training_counts(folds, songs, ragas)
    if left.min() < MIN_TRAINING:
        raise SystemExit(f"A raga has only {left.min()} training recordings in one fold.")
    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FOLDS_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["key", "fold"])
        writer.writerows((r.key, fold) for r, fold in zip(recordings, folds))
    sizes = sorted(Counter(folds.tolist()).values())
    totals = left.sum(axis=1)
    print(f"{len(sizes)} artist folds: {sizes[0]} to {sizes[-1]} test recordings, "
          f"{totals.min()} to {totals.max()} for training, "
          f"at least {left.min()} per raga. Saved in {FOLDS_PATH}")


if __name__ == "__main__":
    main()
