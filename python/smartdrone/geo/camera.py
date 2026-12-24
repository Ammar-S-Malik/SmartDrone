"""Geometry of a camera looking straight down, or nearly so."""

import numpy as np


def ground_sample_distance(
    height_agl_m: float, pixel_pitch_m: float, focal_length_m: float
) -> float:
    """Metres of ground covered by one pixel.

    Similar triangles: a pixel is to the focal length what its ground footprint is to the
    height. Height must be above the ground, not above sea level.
    """
    if height_agl_m <= 0 or pixel_pitch_m <= 0 or focal_length_m <= 0:
        raise ValueError("height, pixel pitch and focal length must all be positive")
    return height_agl_m * pixel_pitch_m / focal_length_m


def tilt_offset(height_m, omega_deg, kappa_deg):
    """(ahead, right) in metres from the point below the aircraft to the image centre.

    A camera tilted by an angle looks at ground height * tan(angle) away. The dataset's README
    calls omega pitch and kappa roll, but on UAV-VisLoc flight 03 the image centre moves ahead
    with kappa and left with omega, so that is what is used here. Accepts scalars or arrays.
    """
    ahead = height_m * np.tan(np.radians(kappa_deg))
    right = -height_m * np.tan(np.radians(omega_deg))
    return ahead, right
