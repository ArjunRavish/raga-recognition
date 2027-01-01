"""How far a score could move if other artists had been recorded.

Results for one artist tend to rise and fall together, so 20 clips of one singer
say less than 20 clips of 20 singers. Resampling whole artists accounts for that.
"""

import numpy as np

DRAWS = 10_000


def artist_interval(values, artists, draws=DRAWS, level=0.95, seed=0):
    """Range for the mean of values, as (low, high).

    values holds one number per recording or clip: 1 or 0 for right or wrong, or
    the difference between two models on the same item to compare them.
    """
    values = np.asarray(values, dtype=float)
    _, group = np.unique(np.asarray(artists), return_inverse=True)
    if len(values) != len(group):
        raise ValueError("Every value needs an artist.")
    counts = np.bincount(group)
    if len(counts) < 2:
        raise ValueError("At least two artists are needed.")
    totals = np.bincount(group, weights=values)
    rng = np.random.default_rng(seed)
    picks = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=draws)
    means = (picks @ totals) / (picks @ counts)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def as_range(interval, scale=100, digits=1):
    """(0.45, 0.54) becomes "45.0 to 54.0"."""
    return " to ".join(f"{scale * end:.{digits}f}" for end in interval)
