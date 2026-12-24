"""Geometry of a camera looking straight down."""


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
