"""Measuring a camera's scale: metres of ground per pixel, for each metre of height.

For a camera looking down, metres per pixel = height above ground * pixel size / focal length
(geo/camera.py). Pixel size and focal length do not change in flight, so their ratio, called
gsd_per_m here, is measured once and the scale follows from the height afterwards. The drone
has GPS until it is lost, so it is measured then: at a known position the right piece of map is
known, and only the scale at which the frame fits it is not.

What is assumed about the ground: ONE flat level for the whole flight, already taken off the
heights passed in. The scale is wrong by the same share as the height is: over ground 47 m
higher than assumed, a drone at 466 m sees everything 10% bigger. A calibration at one height
cannot reveal a wrong ground level either, because gsd_per_m absorbs it. The scale then stays
right at that height and drifts as the height changes, and the tilt correction, which uses the
height directly, is wrong throughout.

Two ways to that level need no outside data. ground_level turns the question round: with a
camera whose gsd_per_m is already known, the measured scale gives the height, and the recorded
height minus that is the ground. height_from_tilt checks it without knowing the camera: when the
aircraft tilts, the middle of the image moves over the ground by height * tan(tilt), so the
slope of that is the height. It is much less exact, but shares no assumption with the first.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from smartdrone.data.flight_config import crop_width
from smartdrone.data.uav_visloc import Frame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.northup import north_up

CROP_M = 600.0
MIN_INLIERS = 15
# Scales to try, in metres per pixel. Neighbours differ by 25%, which SIFT bridges easily.
TRIALS = tuple(0.04 * 1.25**i for i in range(11))  # 0.04 to 0.37
MIN_FRAMES = 3
AGREE = 0.03  # frames whose scales are this close to the median support it

# gsd_per_m of the dataset's camera, from the first 90 frames of flight 03, where the recorded
# height is above the ground (calibrate_scale.py --ground-m 0). Frames of the other flights have
# the same size in pixels, so they are taken to come from the same camera and lens.
CAMERA_GSD_PER_M = 0.000247081


@dataclass(frozen=True)
class Detail:
    map_gsd: float  # metres per pixel of the comparison
    keypoints: int


SEARCH = Detail(0.5, 4000)  # coarse, for trying every scale
MEASURE = Detail(0.35, 8000)  # fine, once the scale is roughly known


@dataclass(frozen=True)
class FrameScale:
    frame: int
    gsd_m: float  # nan if the frame could not be matched
    gsd_per_m: float
    inliers: int
    # Where the middle of the image landed, seen from the aircraft, if the matcher tells.
    ahead_m: float = float("nan")
    right_m: float = float("nan")
    rotation_deg: float = float("nan")  # what it still took to turn the frame north-up


def _register(keys0, desc0, keys1, desc1) -> tuple[float, int]:
    """(size on the map over size in the frame, inliers) of the best shift, turn and scale."""
    nothing = float("nan"), 0
    if desc0 is None or len(keys0) < MIN_INLIERS:
        return nothing
    pairs = cv2.BFMatcher().knnMatch(desc0, desc1, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return nothing
    cv2.setRNGSeed(0)
    matrix, mask = cv2.estimateAffinePartial2D(
        np.float32([keys0[m.queryIdx].pt for m in good]),
        np.float32([keys1[m.trainIdx].pt for m in good]),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.999,
    )
    if matrix is None or mask.sum() < MIN_INLIERS:
        return nothing
    return float(np.hypot(matrix[0, 0], matrix[1, 0])), int(mask.sum())


def frame_scale(
    frame: Frame,
    lat: float,
    lon: float,
    sat: SatelliteMap,
    trials: tuple[float, ...] = TRIALS,
    detail: Detail = SEARCH,
) -> FrameScale:
    """The scale at which one frame fits the map around its known position."""
    # Half size is faster to read, and still finer than the map crop up to about 0.17 m.
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    sift = cv2.SIFT_create(detail.keypoints)
    crop = cv2.cvtColor(sat.crop(lat, lon, CROP_M, detail.map_gsd), cv2.COLOR_RGB2GRAY)
    map_keys, map_desc = sift.detectAndCompute(crop, None)
    best = FrameScale(frame.index, float("nan"), float("nan"), 0)
    if map_desc is None or len(map_keys) < 2:
        return best
    for trial in trials:
        warped, mask = north_up(image, frame.top_deg, 2 * trial, detail.map_gsd, crop.shape[0])
        keys, desc = sift.detectAndCompute(warped, cv2.erode(mask, np.ones((9, 9))))
        ratio, inliers = _register(keys, desc, map_keys, map_desc)
        # A fit far from its trial scale belongs to another trial, or is nonsense.
        if inliers > best.inliers and 0.8 <= ratio <= 1.25:
            gsd = trial * ratio
            best = FrameScale(frame.index, gsd, gsd / frame.height_m, inliers)
    return best


def with_matcher(match) -> Callable[..., FrameScale]:
    """frame_scale with a learned matcher instead of SIFT, for ground with little texture."""
    from smartdrone.vision.fix import CROP_M as WIDE_M
    from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame

    def measure(frame, lat, lon, sat, trials=TRIALS, detail=SEARCH) -> FrameScale:
        crop_m = WIDE_M
        if len(trials) == 1:  # the scale is roughly known, so fit the crop as navigation does
            height_px, width_px = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE).shape
            crop_m = crop_width(width_px, height_px, trials[0])
        gsd_map = crop_m / SIZE_PX
        crop = cv2.cvtColor(sat.crop(lat, lon, crop_m, gsd_map), cv2.COLOR_RGB2GRAY)
        best = FrameScale(frame.index, float("nan"), float("nan"), 0)
        for trial in trials:
            fit, _ = fit_frame(match, *prepare_frame(frame, trial, crop_m), crop)
            if fit.accepted and fit.inliers > best.inliers:
                gsd, middle = trial * fit.scale, (SIZE_PX - 1) / 2
                east = (fit.centre[0] - middle) * gsd_map
                north = (middle - fit.centre[1]) * gsd_map
                heading = np.radians(frame.phi1_deg + fit.rotation_deg)
                ahead = east * np.sin(heading) + north * np.cos(heading)
                right = east * np.cos(heading) - north * np.sin(heading)
                shift = float(ahead), float(right), fit.rotation_deg
                best = FrameScale(frame.index, gsd, gsd / frame.height_m, fit.inliers, *shift)
        return best

    return measure


def height_from_tilt(frames: list[Frame], found: list[FrameScale]) -> tuple[float, float]:
    """(height above the ground, its standard error) in metres, from geo.camera.tilt_offset.

    The camera's mounting shifts every frame alike, so it ends up in the two constants.
    """
    rows, shifts = [], []
    for frame, scale in zip(frames, found, strict=True):
        if np.isfinite(scale.ahead_m):
            pitch, roll = np.tan(np.radians(frame.kappa_deg)), np.tan(np.radians(frame.omega_deg))
            rows += [(pitch, 1, 0), (-roll, 0, 1)]
            shifts += [scale.ahead_m, scale.right_m]
    rows, shifts = np.array(rows, float).reshape(-1, 3), np.array(shifts)
    keep = np.ones(len(shifts), bool)
    for _ in range(3):  # leave out the few that do not follow the rest
        solved, *_ = np.linalg.lstsq(rows[keep], shifts[keep], rcond=None)
        left = np.abs(shifts - rows @ solved)
        keep = left <= 3 * 1.4826 * np.median(left)
    variance = (left[keep] ** 2).sum() / max(keep.sum() - 3, 1)
    error = np.sqrt(variance * np.linalg.inv(rows[keep].T @ rows[keep])[0, 0])
    return float(solved[0]), float(error)


def ground_level(frames: list[Frame], found: list[FrameScale]) -> float:
    """Ground level in the units of the recorded height, for the dataset's own camera.

    frames have their height as recorded. The level that suits most frames is the median one.
    """
    recorded = np.array([frame.height_m for frame in frames])
    above = np.array([scale.gsd_m for scale in found]) / CAMERA_GSD_PER_M
    return float(np.nanmedian(recorded - above))


def agreed(found: list[FrameScale]) -> float | None:
    """The median gsd_per_m, if enough frames matched and most of them are close to it."""
    values = np.array([scale.gsd_per_m for scale in found])
    values = values[np.isfinite(values)]
    if len(values) < MIN_FRAMES:
        return None
    close = np.abs(values / np.median(values) - 1) <= AGREE
    if close.sum() < MIN_FRAMES or close.mean() <= 0.5:
        return None
    return float(np.median(values[close]))


def calibrate(
    frames: list[Frame],
    lat: np.ndarray,
    lon: np.ndarray,
    sat: SatelliteMap,
    measure: Callable[..., FrameScale] = frame_scale,
) -> tuple[float, list[FrameScale]]:
    """(gsd_per_m, what each frame gave) from frames with known positions.

    THIS IS WHERE TRUE POSITIONS GO IN. Pass only the frames flown while GPS was available,
    and only their positions. Nothing measured here may come from a later frame, and frames
    used here must not be used to score navigation.

    height_m of the frames must be above the ground (FlightConfig.above_ground).
    """
    if not len(frames) == len(lat) == len(lon):
        raise ValueError("need exactly one position per calibration frame")
    known = list(zip(frames, lat, lon, strict=True))

    # Try every scale on one frame after another, only until a few of them agree.
    found, rough = [], None
    for frame, *where in known:
        found.append(measure(frame, *where, sat))
        rough = agreed(found)
        if rough is not None:
            break
    if rough is None:
        raise ValueError(f"no scale that {MIN_FRAMES} of {len(frames)} frames agree on: {found}")

    # Then measure it on all of them, starting from that scale and looking closer.
    found = [measure(f, *w, sat, (rough * f.height_m,), MEASURE) for f, *w in known]
    final = agreed(found)
    if final is None:
        raise ValueError(f"the frames disagree about the scale: {found}")
    return final, found
