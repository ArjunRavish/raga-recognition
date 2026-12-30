import numpy as np
import pytest

from ragarec.baseline import NearestAverage, evaluate_leave_one_out, rank_of_truth
from ragarec.splits import leave_one_out


def make_maps(per_raga=6, seed=0):
    """Three easy ragas: each puts most of its weight on its own cells."""
    rng = np.random.default_rng(seed)
    maps, ragas = [], []
    for raga in range(3):
        for _ in range(per_raga):
            weights = rng.random(30)
            weights[raga * 10 : raga * 10 + 10] += 5
            maps.append(weights / weights.sum())
            ragas.append(f"raga {raga}")
    return np.array(maps), ragas


def test_scores_are_similarities():
    maps, ragas = make_maps()
    model = NearestAverage().fit(maps, ragas)
    scores = model.scores(maps)
    assert scores.shape == (18, 3)
    assert 0 <= scores.min() and scores.max() <= 1 + 1e-9
    assert model.ragas[scores.argmax(axis=1)].tolist() == ragas


def test_rank_counts_ties_against_the_model():
    scores = np.array([[0.9, 0.5, 0.1], [0.9, 0.5, 0.1], [0.4, 0.4, 0.4]])
    assert rank_of_truth(scores, np.array([0, 1, 2])).tolist() == [1, 2, 3]


def test_easy_ragas_are_recognized():
    maps, ragas = make_maps()
    names = [f"item {i}" for i in range(len(maps))]
    result = evaluate_leave_one_out(maps, ragas, leave_one_out(names, names, "recording"))
    assert result.top(1) == 1


def test_shuffled_labels_score_near_chance():
    """A leak from test to training would push this well above one in three."""
    maps, ragas = make_maps(per_raga=60)
    shuffled = np.random.default_rng(1).permutation(ragas)
    names = np.arange(len(maps))
    result = evaluate_leave_one_out(maps, shuffled, leave_one_out(names, names, "recording"))
    assert result.top(1) < 0.45


def test_training_on_the_test_recording_is_refused():
    maps, ragas = make_maps()
    with pytest.raises(ValueError, match="may not train"):
        evaluate_leave_one_out(maps, ragas, np.ones((18, 18), bool))


def test_a_raga_without_training_data_is_refused():
    maps, ragas = make_maps()
    allowed = np.zeros((18, 18), bool)
    allowed[:, 6:] = True
    np.fill_diagonal(allowed, False)
    with pytest.raises(ValueError, match="no training recordings"):
        evaluate_leave_one_out(maps, ragas, allowed)
