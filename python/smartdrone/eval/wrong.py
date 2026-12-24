"""Choosing map positions where a frame certainly is not."""

import numpy as np

# Centres further apart than this cannot share ground: half the diagonal of a 600 m crop
# (424 m) plus half the diagonal of a frame footprint (273 m).
MIN_WRONG_M = 750.0


def wrong_position(
    rng: np.random.Generator,
    truth_en: tuple[float, float],
    area: tuple[float, float, float, float],
    min_m: float,
    max_m: float,
) -> tuple[float, float]:
    """A random (east, north) inside area whose distance from truth_en is in [min_m, max_m].

    area is (west, south, east, north) in metres: where a crop centre may go.
    """
    if min_m < MIN_WRONG_M:
        raise ValueError(f"closer than {MIN_WRONG_M} m the crop could contain the frame")
    west, south, east, north = area
    for _ in range(10_000):
        point = (rng.uniform(west, east), rng.uniform(south, north))
        if min_m <= np.hypot(point[0] - truth_en[0], point[1] - truth_en[1]) <= max_m:
            return float(point[0]), float(point[1])
    raise ValueError("no position satisfies the distance limits inside this area")
