"""Making camera frames worse on purpose, to see what the matcher does with them.

Strength runs from 0 (unchanged) to 1 (severe). Images are uint8, grayscale or colour, and the
input is never changed. A good system should then find fewer fixes, not more false ones.
"""

import cv2
import numpy as np

GAMMA = 2.2  # stored pixel values are roughly light ** (1 / 2.2)
FULL_WELL = 10_000.0  # electrons a pixel holds at full brightness, typical of a small sensor
READ_NOISE = 5.0  # electrons of noise added by reading any pixel out
STRIP_ROWS = 128


def _check(image: np.ndarray, strength: float) -> None:
    if image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {image.dtype}")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")


def blur(image: np.ndarray, strength: float) -> np.ndarray:
    """Out of focus. At strength 1 the blur's standard deviation is 1% of the image width.

    Tied to the width so that a strength means the same at any resolution.
    """
    _check(image, strength)
    if strength == 0:
        return image.copy()
    return cv2.GaussianBlur(image, (0, 0), strength * 0.01 * image.shape[1])


def darkness(image: np.ndarray, strength: float, seed: int = 0) -> np.ndarray:
    """Less light, down to 0.1% at strength 1, which is ten stops.

    Multiplying the pixels alone would be too kind, because matchers ignore overall brightness.
    What dusk really costs is signal: light arrives in whole photons, whose random variation is
    the square root of their number, and the camera adds a fixed noise of its own.
    """
    _check(image, strength)
    if strength == 0:
        return image.copy()
    light = (np.arange(256, dtype=np.float32) / 255) ** GAMMA * FULL_WELL * 0.001**strength
    rng, dark = np.random.default_rng(seed), np.empty_like(image)
    # In strips, because the working numbers need far more memory than the image itself.
    for row in range(0, len(image), STRIP_ROWS):
        electrons = light[image[row : row + STRIP_ROWS]]
        noise = rng.standard_normal(electrons.shape, dtype=np.float32)
        electrons += noise * np.sqrt(electrons + READ_NOISE**2)
        np.clip(electrons / FULL_WELL, 0, 1, out=electrons)
        dark[row : row + STRIP_ROWS] = np.rint(255 * electrons ** (1 / GAMMA))
    return dark


def haze(image: np.ndarray, strength: float, airlight: int = 220) -> np.ndarray:
    """Haze between camera and ground, hiding 90% of the ground's light at strength 1.

    The standard model: seen = ground * t + airlight * (1 - t), where t is the share of light
    that gets through. A camera looking straight down has the same distance to all of the
    ground, so one t serves the whole image. Rounding to 8 bits then loses detail for good.
    Applied to stored pixel values, as is usual, and without the slight blur of real haze.
    """
    _check(image, strength)
    through = 1 - 0.9 * strength
    levels = np.arange(256) * through + airlight * (1 - through)
    return np.rint(levels).astype(np.uint8)[image]


DEGRADATIONS = {"blur": blur, "darkness": darkness, "haze": haze}
