import numpy as np
from smartdrone.vision.verify import Limits, check_shape, fit_matches

SIZE = (960, 960)


def _transform(points, homography):
    mapped = np.c_[points, np.ones(len(points))] @ homography.T
    return mapped[:, :2] / mapped[:, 2:]


def _homography(rotation_deg=0.0, scale=1.0, shift=(0.0, 0.0)):
    a = np.radians(rotation_deg)
    matrix = np.eye(3)
    matrix[:2, :2] = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    matrix[:2, 2] = shift
    return matrix


def test_recovers_a_known_transform_despite_wrong_matches():
    rng = np.random.default_rng(0)
    truth = _homography(rotation_deg=5, scale=1.05, shift=(30, -20))
    points0 = rng.uniform(0, 960, (300, 2))
    points1 = _transform(points0, truth) + rng.normal(0, 0.3, (300, 2))
    points1[:120] = rng.uniform(0, 960, (120, 2))  # 40% nonsense
    fit = fit_matches(points0, points1, SIZE)
    assert fit.accepted and fit.inliers >= 170
    centre = _transform(np.array([[479.5, 479.5]]), truth)[0]
    np.testing.assert_allclose(fit.centre, centre, atol=0.5)
    assert abs(fit.scale - 1.05) < 0.005 and abs(fit.rotation_deg - 5) < 0.2


def test_rejects_implausible_shapes():
    mirrored = np.array([[-1.0, 0, 960], [0, 1, 0], [0, 0, 1]])
    sheared = np.array([[1.3, 0, 0], [0, 0.8, 0], [0, 0, 1]])
    cases = {
        "mirrored": mirrored,
        "scale": _homography(scale=2.0),
        "rotation": _homography(rotation_deg=45),
        "shear": sheared,
    }
    for reason, homography in cases.items():
        fit = check_shape(homography, SIZE, Limits())
        assert (fit.accepted, fit.reason) == (False, reason)


def test_rejects_too_few_matches():
    points = np.zeros((5, 2))
    assert fit_matches(points, points, SIZE).reason == "few matches"
