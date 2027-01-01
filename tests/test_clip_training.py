import numpy as np
import pytest

from ragarec.clip_training import clip_averages, compare


def small_case():
    maps = np.array([[8, 1, 1], [7, 2, 1], [1, 1, 8], [1, 2, 7]]) / 10
    clips = [[(15, m), (30, m)] for m in maps]
    return clips, maps, ["x", "x", "y", "y"], ~np.eye(4, dtype=bool), ["a", "b", "c", "d"]


def test_average_uses_only_clips_of_that_length():
    clips = [[(15, np.array([1.0, 0.0])), (15, np.array([0.0, 1.0])), (30, np.array([1.0, 0.0]))]]
    averages = clip_averages(clips, np.array([[0.5, 0.5]]), 15)
    assert np.sqrt(averages[0]) == pytest.approx([0.5, 0.5])


def test_recordings_without_clips_keep_their_full_map():
    maps = np.array([[0.3, 0.7]])
    assert clip_averages([[]], maps, 300) == pytest.approx(maps)


def test_the_original_maps_are_not_changed():
    clips, maps, *_ = small_case()
    before = maps.copy()
    clip_averages([[(15, np.array([0.0, 0.0, 1.0]))]] * 4, maps, 15)
    assert (maps == before).all()


def test_clips_equal_to_the_full_maps_change_nothing():
    rows = compare(*small_case(), lengths=(15, 30, 60))
    assert [row[0] for row in rows] == [15, 30]
    for _, before, after, change, interval in rows:
        assert before == after
        assert change == 0
        assert interval == (0, 0)


def test_misleading_training_clips_lower_the_score():
    clips, maps, ragas, allowed, artists = small_case()
    broken = maps[[2, 3, 0, 1]]
    full = compare(clips, maps, ragas, allowed, artists, lengths=(15,))[0]
    swapped = compare(clips, broken, ragas, allowed, artists, lengths=(15,))[0]
    assert full[1] == 1
    assert swapped[1] == 0 and swapped[3] == 1
