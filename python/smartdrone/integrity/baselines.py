"""Simple protection levels that the monitor has to beat at the same availability.

Each returns one level per frame, inf where the navigator gave no position.
"""

import numpy as np

# A 2D Gaussian holds 99% of its probability within this many standard deviations.
SIGMAS_99 = np.sqrt(-2 * np.log(0.01))


def constant(positions: np.ndarray, level_m: float) -> np.ndarray:
    """The same radius always, like a data sheet that says "accurate to 50 m"."""
    return np.where(np.isfinite(positions).all(axis=1), level_m, np.inf)


def three_sigma(radii_99_m: np.ndarray) -> np.ndarray:
    """Three standard deviations of a Gaussian filter, from the radius it says holds 99%.

    The usual rule of thumb. It suits the Kalman filter, whose belief is one Gaussian.
    """
    return 3 / SIGMAS_99 * np.asarray(radii_99_m, float)


def particle_bound(radii_99_m: np.ndarray) -> np.ndarray:
    """The particle filter's own radius holding 99% of the weight, taken at its word."""
    return np.asarray(radii_99_m, float).copy()
