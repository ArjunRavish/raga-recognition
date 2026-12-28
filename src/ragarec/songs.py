"""Group recordings that are versions of the same song.

Titles are spelled many ways ("Eppadi Manam", "Eppadimanam") and often cut
short, so titles are reduced to their consonants before comparing. Two titles
match if they are nearly equal or one begins with the other. The rule leans
towards matching: a wrong match only removes some training data, while a missed
one would let a test song leak into training.

Songs are compared within a raga. Corrections go in labels/song_corrections.csv.
"""

import argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

from ragarec.config import RAW_DIR
from ragarec.recordings import list_recordings

GROUPS_PATH = Path("labels/song_groups.csv")
CORRECTIONS_PATH = Path("labels/song_corrections.csv")
REPORT_PATH = Path("reports/song_matches.md")

MIN_SIMILARITY = 0.8
NEAR_MISS = 0.6
MIN_PREFIX = 3  # consonants
# Words for a kind of piece, not a song. Titles made only of these never match.
FORMS = {"ragam", "raagam", "tanam", "pallavi", "rtp", "varnam", "varnnam",
         "viruttam", "shlokam", "tillana", "vocal", "violin"}


@dataclass(frozen=True)
class Match:
    raga: str
    first: str
    second: str
    score: float
    same: bool
    reason: str


def consonants(text):
    """Reduce a title to a spelling-tolerant key: 'Thyagaraja' -> 'dygrj'."""
    text = re.sub("[^a-z]", "", text.lower())
    text = re.sub(r"(.)\1+", r"\1", text)
    text = text.replace("h", "").replace("w", "v").replace("t", "d")
    skeleton = re.sub("[aeiou]", "", text)
    if len(skeleton) > MIN_PREFIX:
        skeleton = skeleton.removesuffix("m")  # Angaraka / Angarakam
    return skeleton


def title_keys(title):
    """Keys for a title and for each part of 'Viruttam - Song' style titles."""
    keys = []
    for part in re.split(r"_?-_?", title):
        words = [w for w in part.split("_") if w and w.lower() not in FORMS]
        key = consonants("".join(words))
        if key:
            keys.append(key)
    return keys


def compare(first, second):
    """Return (score, reason) for the best-matching parts of two titles."""
    best = (0.0, "different")
    for a in title_keys(first):
        for b in title_keys(second):
            ratio = SequenceMatcher(None, a, b).ratio()
            short, long = sorted((a, b), key=len)
            if a == b:
                found = (1.0, "same spelling key")
            elif ratio >= MIN_SIMILARITY:
                found = (ratio, "similar spelling")
            elif len(short) >= MIN_PREFIX and long.startswith(short):
                found = (MIN_SIMILARITY, "one title is cut short")
            else:
                found = (ratio, "different")
            best = max(best, found, key=lambda item: item[0])
    return best


def read_corrections(path=CORRECTIONS_PATH):
    """Read decisions made by ear: raga, first title, second title, yes or no."""
    decisions = {}
    if Path(path).exists():
        with open(path, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                answer = row["same_song"].strip().lower()
                if answer not in {"yes", "no"}:
                    raise ValueError(f"same_song must be yes or no, got {answer!r}")
                titles = frozenset((row["first"], row["second"]))
                decisions[row["raga"], titles] = answer == "yes"
    return decisions


def find_matches(recordings, corrections=None):
    """Compare every pair of different titles within each raga."""
    corrections = corrections or {}
    titles = defaultdict(set)
    for r in recordings:
        titles[r.raga].add(r.title)
    unknown = [key for key in corrections if not key[1] <= titles.get(key[0], set())]
    if unknown:
        raise ValueError(f"Corrections for titles that do not exist: {unknown}")
    matches = []
    for raga in sorted(titles):
        for first, second in combinations(sorted(titles[raga]), 2):
            score, reason = compare(first, second)
            same = reason != "different"
            decision = corrections.get((raga, frozenset((first, second))))
            if decision is not None:
                same, reason = decision, "checked by ear"
            matches.append(Match(raga, first, second, score, same, reason))
    return matches


def group_songs(recordings, matches):
    """Return one song id per recording. Chains of matches share an id."""
    parent = {(r.raga, r.title): (r.raga, r.title) for r in recordings}

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    for match in matches:
        if match.same:
            a, b = root((match.raga, match.first)), root((match.raga, match.second))
            parent[max(a, b)] = min(a, b)
    return ["/".join(root((r.raga, r.title))) for r in recordings]


def write_groups(recordings, songs, path=GROUPS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["key", "song"])
        writer.writerows(zip((r.key for r in recordings), songs))


def write_report(recordings, songs, matches):
    sizes = defaultdict(int)
    for song in songs:
        sizes[song] += 1
    repeated = sum(sizes[song] > 1 for song in songs)
    exact = defaultdict(int)
    for r in recordings:
        exact[r.raga, r.title] += 1
    identical = sum(count for count in exact.values() if count > 1)

    def table(rows):
        lines = ["| Raga | Title | Other title | Similarity | Why |",
                 "| --- | --- | --- | --- | --- |"]
        for m in rows:
            names = " | ".join(t.replace("_", " ") for t in (m.first, m.second))
            lines.append(f"| {m.raga} | {names} | {m.score:.2f} | {m.reason} |")
        return lines

    def order(m):
        return (m.score, m.raga, m.first, m.second)

    matched = sorted((m for m in matches if m.same), key=order)
    near = sorted((m for m in matches if not m.same and m.score >= NEAR_MISS),
                  key=order, reverse=True)
    return "\n".join([
        "# Song matches", "",
        f"{len(recordings)} recordings cover {len(sizes)} songs. {repeated} recordings have "
        f"another version of the same song in the dataset; only {identical} of them can be "
        "found by looking for identical titles.", "",
        "Matching uses titles only, so these lists can be checked by ear. To correct a pair, "
        "add it to `labels/song_corrections.csv` and run `ragarec-songs` again.", "",
        "## Matched, least certain first", "", *table(matched), "",
        "## Close, but kept apart", "", *table(near), "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    recordings = list_recordings(args.raw)
    matches = find_matches(recordings, read_corrections())
    songs = group_songs(recordings, matches)
    write_groups(recordings, songs)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(write_report(recordings, songs, matches), encoding="utf-8")
    print(f"{len(set(songs))} songs. Tables: {GROUPS_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
