"""One frame against one map crop: prepare the frame, match, and check the fit.

Every Phase 1 experiment goes through here, so that they differ only in which crop they use.
"""

from dataclasses import replace

import cv2
import numpy as np

from smartdrone.data.uav_visloc import Frame
from smartdrone.integrity.features import match_features
from smartdrone.vision.matchers import Matcher
from smartdrone.vision.northup import north_up
from smartdrone.vision.verify import Fit, fit_matches

# Metres per frame pixel. Measured on flight 03 with ground truth (scripts/check_alignment.py).
# Right for that flight only: take the scale of any other from data/flight_config.py.
DRONE_GSD = 0.1143
SIZE_PX = 960  # both images given to the matchers are this wide and tall
# Ground covered by both, and metres per pixel. These too suit flight 03. A flight whose frames
# cover less ground has a smaller crop_m in configs/flights.toml, and so finer pictures.
GSD = 0.625
CROP_M = SIZE_PX * GSD  # 600 m


def prepare_frame(
    frame: Frame, drone_gsd: float = DRONE_GSD, crop_m: float = CROP_M
) -> tuple[np.ndarray, np.ndarray]:
    """(north-up grayscale frame, mask of pixels safely inside it).

    drone_gsd is metres per full-size frame pixel. crop_m is the width of the map crop that the
    frame will be matched with: both pictures must have the same metres per pixel.
    """
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    warped, mask = north_up(image, frame.top_deg, drone_gsd, crop_m / SIZE_PX, SIZE_PX)
    return warped, cv2.erode(mask, np.ones((9, 9))) > 0


def fit_frame(
    match: Matcher,
    warped: np.ndarray,
    inside: np.ndarray,
    crop: np.ndarray,
    with_features: bool = False,
) -> tuple[Fit, int]:
    """(checked fit, number of matches) for a prepared frame and a grayscale map crop.

    with_features also measures what the false-fix model needs, which takes a little longer.
    """
    points0, points1 = match(warped, crop)
    # Drop matches on the black border around the rotated frame.
    column, row = np.clip(np.rint(points0), 0, SIZE_PX - 1).astype(int).T
    keep = inside[row, column]
    points0, points1 = points0[keep], points1[keep]
    fit = fit_matches(points0, points1, (SIZE_PX, SIZE_PX))
    if with_features:
        features = match_features(points0, points1, fit.homography, fit.inlier_mask, warped, inside)
        fit = replace(fit, features=features)
    return fit, len(points0)
