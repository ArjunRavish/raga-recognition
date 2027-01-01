"""Test the baseline on short clips cut from recordings it never saw.

Each clip is scored by a model trained on full recordings by other artists and
of other songs, as it would be for a new listener's clip.
"""

import argparse
import multiprocessing
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from ragarec.baseline import NearestAverage, rank_of_truth
from ragarec.config import RAW_DIR
from ragarec.features import FEATURES_DIR, MapSettings, load_features, melody_map
from ragarec.recordings import artist_id, list_recordings, load_recording
from ragarec.songs import GROUPS_PATH
from ragarec.splits import leave_one_out, read_column
from ragarec.uncertainty import artist_interval, as_range

LENGTHS = (15, 30, 60, 120, 300)  # seconds
CLIPS_PER_RECORDING = 20  # five let the scores move by about 3 points
MIN_VOICED = 0.5  # clips with less melody than this are redrawn
MAX_DRAWS = 200
REPORT_PATH = Path("reports/short_clips.md")


@dataclass(frozen=True)
class ClipScore:
    recording: int
    seconds: int
    rank: int  # 1 means the right raga came first


def clip_starts(position, size, rng, count=CLIPS_PER_RECORDING):
    """Random starting points of clips that contain enough melody."""
    if len(position) < size:
        return []
    voiced = np.concatenate([[0], np.cumsum(np.isfinite(position))])
    draws = rng.integers(0, len(position) - size + 1, MAX_DRAWS)
    share = (voiced[draws + size] - voiced[draws]) / size
    return draws[share >= MIN_VOICED][:count].tolist()


def recording_rng(key, seconds):
    """Same clips every run, whatever order the recordings are processed in."""
    return np.random.default_rng([zlib.crc32(key.encode()), seconds])


def clip_maps(recording, settings=MapSettings(), lengths=LENGTHS):
    """Cut clips from one recording and map each: a list of (seconds, map)."""
    times, position = load_recording(recording)
    step = float(np.median(np.diff(times)))
    found = []
    for seconds in lengths:
        size = round(seconds / step)
        for start in clip_starts(position, size, recording_rng(recording.key, seconds)):
            clip = position[start : start + size]
            found.append((seconds, melody_map(clip, step, settings).astype(np.float32).ravel()))
    return found


def score_clips(clips, maps, ragas, allowed):
    """Rank the right raga for every clip.

    clips[i] holds the clips of recording i; allowed[i] marks its training recordings.
    """
    ragas = np.asarray(ragas)
    scores = []
    for i, found in enumerate(clips):
        if not found:
            continue
        if allowed[i][i]:
            raise ValueError("A recording may not train the model that is tested on it.")
        model = NearestAverage().fit(maps[allowed[i]], ragas[allowed[i]])
        truth = np.flatnonzero(model.ragas == ragas[i])
        if len(truth) != 1:
            raise ValueError(f"No training recordings left for {ragas[i]}.")
        ranks = rank_of_truth(model.scores(np.stack([m for _, m in found])),
                              np.repeat(truth, len(found)))
        scores += [ClipScore(i, s, int(rank)) for (s, _), rank in zip(found, ranks)]
    return scores


def summarize(scores, artists, lengths=LENGTHS):
    """One row per length: seconds, clips, recordings, top-1 share, its range, top-3 share.

    artists lists the artist of each recording.
    """
    rows = []
    for seconds in lengths:
        chosen = [s for s in scores if s.seconds == seconds]
        if chosen:
            ranks = np.array([s.rank for s in chosen])
            interval = artist_interval(ranks <= 1, [artists[s.recording] for s in chosen])
            rows.append((seconds, len(ranks), len({s.recording for s in chosen}),
                         float(np.mean(ranks <= 1)), interval, float(np.mean(ranks <= 3))))
    return rows


def write_report(rows, recordings, ragas):
    return "\n".join([
        "# Short-clip results", "",
        f"The baseline model on clips from {recordings} recordings in {ragas} ragas. Guessing "
        f"would be right {1 / ragas:.1%} of the time.", "",
        "| Clip length | Correct raga | 95% range | Correct raga in top three "
        "| Clips | Recordings |",
        "| --- | --- | --- | --- | --- | --- |",
        *(f"| {s} seconds | {one:.1%} | {as_range(span)} | {three:.1%} | {n:,} | {used} |"
          for s, n, used, one, span, three in rows), "",
        f"Up to {CLIPS_PER_RECORDING} clips per length start at random points in each recording. "
        f"Clips with melody in less than {MIN_VOICED:.0%} of the time are redrawn, and "
        "recordings shorter than the clip are left out. Everything by the same artist and every "
        "version of the same song is hidden from training. The model learns from full "
        "recordings, not from clips.", "",
        "The ranges come from resampling whole artists, because clips by one artist tend to "
        "succeed or fail together.", "",
        "The clips use pitch extracted by the dataset's authors and the tonic measured from the "
        "whole recording, so live audio is likely to be harder.", "",
        "Generated by `ragarec-clips`.", "",
    ])


def load_clip_test(raw_dir=RAW_DIR, features_dir=FEATURES_DIR):
    """Everything a clip test needs: (clips, maps, ragas, allowed, artists), one per recording."""
    settings = MapSettings()
    labels, maps = load_features(settings, features_dir)
    keys, ragas = labels["key"].to_pylist(), labels["raga"].to_pylist()
    recordings = list_recordings(raw_dir)
    if [r.key for r in recordings] != keys:
        raise SystemExit("The recordings and the melody maps differ. Run ragarec-features again.")
    artists = [artist_id(r.artist) for r in recordings]
    song_of = read_column(GROUPS_PATH, "song")
    allowed = leave_one_out(artists, [song_of[key] for key in keys], "unseen artist and song")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=context) as pool:
        clips = list(pool.map(partial(clip_maps, settings=settings), recordings, chunksize=8))
    return clips, maps, ragas, allowed, artists


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--features", type=Path, default=FEATURES_DIR)
    args = parser.parse_args()
    clips, maps, ragas, allowed, artists = load_clip_test(args.raw, args.features)
    rows = summarize(score_clips(clips, maps, ragas, allowed), artists)
    for seconds, count, used, one, span, three in rows:
        print(f"{seconds:>3} s: {one:.1%} correct ({as_range(span)}), {three:.1%} in the top three "
              f"({count} clips, {used} recordings)")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(write_report(rows, len(ragas), len(set(ragas))), encoding="utf-8")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
