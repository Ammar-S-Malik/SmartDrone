"""Numbers that describe how trustworthy one match looks.

They are the input to the false-fix model in false_fix.py. Each is computed from the match
itself, before anything is known about where the aircraft was thought to be.

Agreement with the navigation filter is deliberately not a feature. The filter multiplies its
own belief by the probability this model gives. If that probability already contained "close to
where the filter expected", the same evidence would count twice: a filter that is wrong would
call the fixes that disagree with it false, and so grow surer of its mistake. That comparison
belongs in the integrity monitor, as a separate check.

A feature that could not be measured is nan, never a made-up value. See false_fix.py.
"""

import cv2
import numpy as np

from smartdrone.vision.verify import Limits, check_shape

CELLS = 6  # per side, for coverage

NAMES = (
    "log_inliers",
    "inlier_ratio",
    "log_scale_error",
    "rotation_error_deg",
    "margin",
    "log_matcher_gap",
    "reprojection_px",
    "coverage",
    "log_sharpness",
    "log_contrast",
)


def summary_features(
    inliers,
    matches,
    scale,
    rotation_deg,
    runner_up_inliers=np.nan,
    matcher_gap_m=np.nan,
    expected_scale: float = 1.0,
    expected_rotation_deg: float = 0.0,
) -> dict[str, np.ndarray]:
    """The features that need only a fit's summary. Accepts scalars or arrays.

    Counts and distances go in as logarithms, because going from 15 to 30 inliers says far
    more than going from 415 to 430. The frame is already north-up and to scale, so a right
    fit has scale 1 and rotation 0, and only the size of the departure matters.

    runner_up_inliers is the best count at any geographically separate place: a margin near 0
    means two places fit equally well, near 1 that nothing else came close. matcher_gap_m is
    the distance between this position and another matcher's for the same frame.
    """
    inliers = np.asarray(inliers, float)
    turn = (np.asarray(rotation_deg, float) - expected_rotation_deg + 180) % 360 - 180
    some = np.maximum(inliers, 1)
    return {
        "log_inliers": np.log1p(inliers),
        "inlier_ratio": inliers / np.maximum(np.asarray(matches, float), 1),
        "log_scale_error": np.abs(np.log(np.asarray(scale, float) / expected_scale)),
        "rotation_error_deg": np.abs(turn),
        "margin": np.clip(1 - np.asarray(runner_up_inliers, float) / some, -1, 1),
        "log_matcher_gap": np.log1p(np.asarray(matcher_gap_m, float)),
    }


def coverage(points: np.ndarray, inside: np.ndarray) -> float:
    """Share of the frame's area, in coarse cells, holding at least one inlier.

    Inliers bunched in one corner pin down a homography badly, and are what a chance match
    on one repeated object looks like. inside marks the pixels that belong to the frame.
    """
    height, width = inside.shape
    share = cv2.resize(inside.astype(np.float32), (CELLS, CELLS), interpolation=cv2.INTER_AREA)
    usable = share >= 0.5
    column = np.clip(points[:, 0] * CELLS / width, 0, CELLS - 1).astype(int)
    row = np.clip(points[:, 1] * CELLS / height, 0, CELLS - 1).astype(int)
    hit = np.zeros((CELLS, CELLS), bool)
    hit[row, column] = True
    return float((hit & usable).sum() / usable.sum()) if usable.any() else float("nan")


def match_features(
    points0: np.ndarray,
    points1: np.ndarray,
    homography: np.ndarray | None,
    inlier_mask: np.ndarray | None,
    frame: np.ndarray,
    inside: np.ndarray,
    **context,
) -> dict[str, float]:
    """Every feature of one match, by name.

    points0 (frame) and points1 (map crop) are all the matches, before outliers were removed.
    frame is the prepared grayscale frame and inside its mask. context passes the optional
    arguments of summary_features: the runner-up, the other matcher, the expected values.
    """
    features = dict.fromkeys(NAMES, float("nan"))
    pixels = frame[inside]
    if len(pixels):
        # Blur removes fine detail and haze removes contrast. Both leave less to match on.
        features["log_sharpness"] = np.log1p(cv2.Laplacian(frame, cv2.CV_64F)[inside].var())
        features["log_contrast"] = np.log1p(pixels.std())
    if homography is not None and inlier_mask is not None:
        keep = np.asarray(inlier_mask).ravel().astype(bool)
        shape = check_shape(homography, frame.shape[::-1], Limits())
        features |= summary_features(
            keep.sum(), len(points0), shape.scale, shape.rotation_deg, **context
        )
        if keep.any():
            good = np.asarray(points0, float)[keep]
            mapped = np.c_[good, np.ones(len(good))] @ homography.T
            residual = mapped[:, :2] / mapped[:, 2:] - np.asarray(points1, float)[keep]
            features["reprojection_px"] = np.sqrt((residual**2).sum(axis=1).mean())
            features["coverage"] = coverage(good, inside)
    return {name: float(value) for name, value in features.items()}
