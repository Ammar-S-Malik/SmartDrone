import numpy as np
import pytest
from smartdrone.eval.wrong import wrong_position

AREA = (-3000.0, -3000.0, 3000.0, 3000.0)


def test_positions_respect_distance_and_area():
    rng = np.random.default_rng(0)
    for _ in range(200):
        east, north = wrong_position(rng, (100.0, -50.0), AREA, 750, 1500)
        assert 750 <= np.hypot(east - 100, north + 50) <= 1500
        assert abs(east) <= 3000 and abs(north) <= 3000


def test_refuses_distances_that_could_overlap_the_frame():
    with pytest.raises(ValueError):
        wrong_position(np.random.default_rng(0), (0.0, 0.0), AREA, 100, 1500)
