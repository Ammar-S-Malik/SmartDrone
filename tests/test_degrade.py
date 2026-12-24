import numpy as np
import pytest
from smartdrone.vision.degrade import DEGRADATIONS

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def scene() -> np.ndarray:
    """Coarse blocks with fine detail on top, in the colour range of a daylight photo."""
    rng = np.random.default_rng(0)
    blocks = np.kron(rng.integers(40, 180, (15, 20, 3)), np.ones((20, 20, 1), int))
    return (blocks + rng.integers(0, 40, blocks.shape)).astype(np.uint8)


@pytest.mark.parametrize("kind", DEGRADATIONS)
def test_same_result_every_time_and_worse_with_strength(kind):
    image = scene()
    versions = [DEGRADATIONS[kind](image, strength) for strength in STRENGTHS]
    assert np.array_equal(image, scene())  # the input is left alone
    assert np.array_equal(versions[0], image)
    assert np.array_equal(versions[-1], DEGRADATIONS[kind](image, STRENGTHS[-1]))
    change = [np.sqrt(np.mean((worse - image.astype(float)) ** 2)) for worse in versions]
    assert np.all(np.diff(change) > 1)


def test_darkness_loses_signal_and_not_only_brightness():
    # Dimming alone would leave the correlation at 1, and a matcher would hardly notice.
    image = scene()
    likeness = [
        np.corrcoef(image.ravel(), DEGRADATIONS["darkness"](image, strength).ravel())[0, 1]
        for strength in STRENGTHS
    ]
    assert np.all(np.diff(likeness) < 0)
    assert likeness[-1] < 0.5
