import numpy as np
import pytest

from ragarec.uncertainty import artist_interval, as_range


def test_range_contains_the_mean_and_is_repeatable():
    rng = np.random.default_rng(0)
    values, artists = rng.integers(0, 2, 300), rng.integers(0, 30, 300)
    low, high = artist_interval(values, artists)
    assert low < values.mean() < high
    assert (low, high) == artist_interval(values, artists)


def test_copies_of_a_clip_add_no_certainty():
    rng = np.random.default_rng(0)
    values, artists = rng.integers(0, 2, 40), np.arange(40)
    once = artist_interval(values, artists)
    assert artist_interval(np.repeat(values, 20), np.repeat(artists, 20)) == pytest.approx(once)


def test_range_covers_the_truth_about_as_often_as_it_claims():
    """Each artist has their own difficulty; the true average is 50%."""
    rng = np.random.default_rng(0)
    artists = np.repeat(np.arange(60), 10)
    hits = 0
    for _ in range(300):
        difficulty = np.repeat(rng.uniform(0.1, 0.9, 60), 10)
        low, high = artist_interval(rng.random(600) < difficulty, artists, draws=500)
        hits += low <= 0.5 <= high
    assert 0.90 <= hits / 300 <= 0.98


def test_identical_models_differ_by_exactly_zero():
    assert artist_interval(np.zeros(10), np.arange(10)) == (0, 0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="needs an artist"):
        artist_interval([1, 0], ["a"])
    with pytest.raises(ValueError, match="two artists"):
        artist_interval([1, 0], ["a", "a"])


def test_range_text():
    assert as_range((0.45, 0.5412)) == "45.0 to 54.1"
