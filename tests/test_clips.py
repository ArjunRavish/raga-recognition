import numpy as np
import pytest

from ragarec.clips import ClipScore, clip_starts, recording_rng, score_clips, summarize


def test_clips_fit_inside_the_recording():
    starts = clip_starts(np.zeros(1000), 990, np.random.default_rng(0))
    assert len(starts) == 20
    assert min(starts) >= 0 and max(starts) <= 10


def test_a_clip_as_long_as_the_recording_is_allowed():
    assert clip_starts(np.zeros(50), 50, np.random.default_rng(0)) == [0] * 20


def test_short_recordings_give_no_clips():
    assert clip_starts(np.zeros(49), 50, np.random.default_rng(0)) == []


def test_mostly_silent_clips_are_redrawn():
    position = np.full(2000, np.nan)
    position[1000:] = 0.5
    starts = clip_starts(position, 100, np.random.default_rng(0))
    assert len(starts) == 20
    assert min(starts) >= 950


def test_silence_gives_no_clips():
    assert clip_starts(np.full(500, np.nan), 100, np.random.default_rng(0)) == []


def test_clips_are_repeatable_and_differ_between_recordings():
    def draw(key, seconds):
        return clip_starts(np.zeros(10**6), 100, recording_rng(key, seconds))

    assert draw("a", 15) == draw("a", 15)
    assert draw("a", 15) != draw("b", 15)
    assert draw("a", 15) != draw("a", 30)


def two_ragas():
    maps = np.array([[8, 1, 1], [7, 2, 1], [1, 1, 8], [1, 2, 7]]) / 10
    return maps, ["x", "x", "y", "y"], ~np.eye(4, dtype=bool)


def test_clips_are_ranked_against_their_own_recordings_raga():
    maps, ragas, allowed = two_ragas()
    clips = [[(15, maps[0]), (30, maps[2])], [], [(15, maps[3])], []]
    assert score_clips(clips, maps, ragas, allowed) == [
        ClipScore(0, 15, 1), ClipScore(0, 30, 2), ClipScore(2, 15, 1)]


def test_the_source_recording_may_not_be_in_training():
    maps, ragas, allowed = two_ragas()
    with pytest.raises(ValueError, match="may not train"):
        score_clips([[(15, maps[0])], [], [], []], maps, ragas, allowed | True)


def test_summary_counts_clips_and_recordings():
    scores = [ClipScore(0, 15, 1), ClipScore(0, 15, 3), ClipScore(1, 15, 4), ClipScore(1, 30, 1)]
    scores.append(ClipScore(0, 30, 1))
    rows = summarize(scores, ["a", "b"], (15, 30, 60))
    assert [row[:3] for row in rows] == [(15, 3, 2), (30, 2, 2)]
    assert rows[0][3] == pytest.approx(1 / 3)
    assert rows[0][5] == pytest.approx(2 / 3)
    assert rows[1][4] == (1, 1)
