from types import SimpleNamespace

import numpy as np
import pytest

from ragarec.recordings import artist_id
from ragarec.songs import GROUPS_PATH
from ragarec.splits import (
    FOLDS_PATH, RULES, LeakageError, assign_folds, check_no_leakage, fold_masks,
    leave_one_out, load_folds, load_songs, read_column,
)

ARTISTS = ["A", "A", "B", "C"]
SONGS = ["s1", "s2", "s1", "s3"]


@pytest.mark.parametrize("rule, expected", [
    ("recording", [1, 2, 3]),
    ("unseen artist", [2, 3]),
    ("unseen song", [1, 3]),
    ("unseen artist and song", [3]),
])
def test_leave_one_out_hides_what_the_rule_says(rule, expected):
    allowed = leave_one_out(ARTISTS, SONGS, rule)
    assert np.flatnonzero(allowed[0]).tolist() == expected
    assert not allowed.diagonal().any()


@pytest.mark.parametrize("train, test", [
    ([1, 1, 1, 0], [0, 0, 1, 0]),  # same recording
    ([1, 0, 0, 0], [0, 1, 0, 0]),  # same artist
    ([1, 0, 0, 0], [0, 0, 1, 0]),  # same song
])
def test_leakage_is_caught(train, test):
    with pytest.raises(LeakageError):
        check_no_leakage(np.array(train, bool), np.array(test, bool), ARTISTS, SONGS)


def test_folds_remove_test_songs_from_training():
    (train, test), *_ = fold_masks([0, 0, 1, 2], ARTISTS, SONGS)
    assert test.tolist() == [True, True, False, False]
    assert train.tolist() == [False, False, False, True]  # B sings a test song


def test_a_split_artist_is_refused():
    with pytest.raises(LeakageError):
        list(fold_masks([0, 1, 2, 2], ARTISTS, SONGS))


def test_assignment_is_repeatable_and_keeps_artists_together():
    rng = np.random.default_rng(0)
    artists = rng.integers(0, 20, 120)
    songs = np.arange(120)
    ragas = np.repeat(np.arange(10), 12)
    folds = assign_folds(artists, songs, ragas, count=4, tries=5)
    np.testing.assert_array_equal(
        folds, assign_folds(artists, songs, ragas, count=4, tries=5))
    assert all(len(set(folds[artists == a])) == 1 for a in set(artists))
    assert np.bincount(folds).min() >= 20


def saved_recordings():
    keys = read_column(GROUPS_PATH, "song")
    return [SimpleNamespace(key=k, raga=k.split("/")[0], artist=k.split("/")[1]) for k in keys]


def test_saved_folds_do_not_leak():
    """Guards the committed files: runs on the real labels, without the dataset."""
    recordings = saved_recordings()
    artists, songs = [artist_id(r.artist) for r in recordings], load_songs(recordings)
    folds = load_folds(recordings, FOLDS_PATH)
    tested = sum(test.astype(int) for _, test in fold_masks(folds, artists, songs))
    assert tested.tolist() == [1] * 480


@pytest.mark.parametrize("rule", RULES)
def test_every_saved_recording_keeps_training_data_for_its_raga(rule):
    recordings = saved_recordings()
    ragas = np.array([r.raga for r in recordings])
    allowed = leave_one_out([artist_id(r.artist) for r in recordings], load_songs(recordings), rule)
    assert (allowed & (ragas[:, None] == ragas)).sum(axis=1).min() >= 5


def test_both_spellings_of_a_singer_share_an_id_and_a_fold():
    recordings = saved_recordings()
    names = {r.artist for r in recordings if "Kalyanaraman" in r.artist}
    assert len(names) == 2 and len({artist_id(n) for n in names}) == 1
    folds = load_folds(recordings)
    assert len({f for r, f in zip(recordings, folds) if r.artist in names}) == 1
