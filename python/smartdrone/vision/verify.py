"""Turning raw matches into a fix, and refusing fits that are physically implausible.

A homography maps flat ground seen from one viewpoint onto another. Matches that agree with
one homography are "inliers". The frame has already been turned north-up and resized using
the aircraft's heading and height, so a correct fit must be close to a plain shift: little
extra scale, rotation or shear, and never a mirror image.
"""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class Limits:
    min_inliers: int = 15
    reprojection_px: float = 3.0
    scale: tuple[float, float] = (0.8, 1.25)
    max_rotation_deg: float = 20.0
    max_stretch: float = 1.2  # longest over shortest axis, 1 means no shear


@dataclass(frozen=True)
class Fit:
    accepted: bool
    reason: str  # "ok", or the first check that failed
    inliers: int = 0
    centre: tuple[float, float] | None = None  # where the frame's centre lands on the map crop
    scale: float = float("nan")
    rotation_deg: float = float("nan")
    # What the fit was made of, for judging how far to trust it. None if nothing was found.
    homography: np.ndarray | None = field(default=None, repr=False, compare=False)
    inlier_mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    # Filled in by fix.fit_frame when asked; see integrity/features.py.
    features: dict[str, float] | None = field(default=None, repr=False, compare=False)


def check_shape(homography: np.ndarray, size: tuple[int, int], limits: Limits) -> Fit:
    """Judge a homography by what it does to a frame of size (width, height)."""
    width, height = size
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    points = np.vstack([corners, [(width - 1) / 2, (height - 1) / 2]])
    mapped = np.c_[points, np.ones(len(points))] @ homography.T
    depth = mapped[:, 2]
    if not (np.all(depth > 0) or np.all(depth < 0)):
        return Fit(False, "folds over")

    centre = mapped[-1, :2] / depth[-1]
    # The Jacobian: how a small step in the frame moves on the map, at the frame's centre.
    jacobian = (homography[:2, :2] - np.outer(centre, homography[2, :2])) / depth[-1]
    if np.linalg.det(jacobian) <= 0:
        return Fit(False, "mirrored")
    longest, shortest = np.linalg.svd(jacobian, compute_uv=False)
    scale = float(np.sqrt(longest * shortest))
    rotation = float(
        np.degrees(np.arctan2(jacobian[1, 0] - jacobian[0, 1], jacobian[0, 0] + jacobian[1, 1]))
    )
    found = {"centre": (float(centre[0]), float(centre[1])), "scale": scale}
    found["rotation_deg"] = rotation
    if not limits.scale[0] <= scale <= limits.scale[1]:
        return Fit(False, "scale", **found)
    if abs(rotation) > limits.max_rotation_deg:
        return Fit(False, "rotation", **found)
    if longest / shortest > limits.max_stretch:
        return Fit(False, "shear", **found)
    return Fit(True, "ok", **found)


def fit_matches(
    points0: np.ndarray, points1: np.ndarray, size: tuple[int, int], limits: Limits = Limits()
) -> Fit:
    """Robustly fit points0 (frame) to points1 (map crop) and check the result."""
    if len(points0) < limits.min_inliers:
        return Fit(False, "few matches")
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(
        points0, points1, cv2.USAC_MAGSAC, limits.reprojection_px, maxIters=10000, confidence=0.999
    )
    if homography is None:
        return Fit(False, "no fit")
    inliers = int(mask.sum())
    fit = check_shape(homography, size, limits)
    if inliers < limits.min_inliers:
        fit = replace(fit, accepted=False, reason="few inliers")
    inlier_mask = mask.ravel().astype(bool)
    return replace(fit, inliers=inliers, homography=homography, inlier_mask=inlier_mask)
