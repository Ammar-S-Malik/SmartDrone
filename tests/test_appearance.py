import numpy as np
from smartdrone.vision.appearance import combine_rankings


def test_combining_rewards_agreement_between_two_rankings():
    # Tiles 100 m apart in a line; places are the same if under 150 m apart.
    positions = np.c_[np.arange(40) * 100.0, np.zeros(40)]
    first = np.array([[0, 20, 10, -1]])
    second = np.array([[30, 21, 5, -1]])  # 21 is the neighbour of 20
    best = combine_rankings(first, second, positions, count=6, min_separation_m=150)[0]
    # Second in both beats first in only one; the rest follow by rank, and -1 is no place.
    assert best[0] in (20, 21)
    assert set(best[1:3]) == {0, 30} and set(best[3:5]) == {5, 10}
    assert best[5] == -1
