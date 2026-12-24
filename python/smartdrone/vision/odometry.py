"""Visual odometry: how far the aircraft moved between two frames, from their overlap.

The same ground features are found in both frames. Each is placed on the ground, in metres
east and north of the point below the aircraft, using that frame's height, heading and tilt.
The ground does not move, so the shift between the two sets of positions is the aircraft's own
motion. No map and no position is used.

Only features are turned north-up, not the pixels: it is faster and gives the same answer.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from smartdrone.data.uav_visloc import Frame

REDUCE = 4  # frames are decoded at a quarter of their size
KEYPOINTS = 2000


@dataclass(frozen=True)
class Limits:
    min_inliers: int = 30
    ransac_m: float = 3.0
    max_scale_change: float = 0.05  # height barely changes, so the ground must not either
    max_turn_deg: float = 15.0  # beyond what the recorded headings already explain
    max_speed_mps: float = 60.0


@dataclass(frozen=True)
class Noise:
    """Assumed sensor noise. Not measured, and not tuned on the true positions."""

    tilt_deg: float = 0.5  # random error of each tilt reading
    mount_deg: float = 2.0  # constant angle between the camera and the tilt sensor


@dataclass(frozen=True)
class Features:
    points: np.ndarray  # (n, 2) pixels right of and below the image centre, at full size
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class Step:
    """Motion of the aircraft in metres. East and north are nan unless ok."""

    ok: bool
    reason: str  # "ok", or the first check that failed
    de: float = float("nan")
    dn: float = float("nan")
    var_e: float = float("nan")
    var_n: float = float("nan")
    inliers: int = 0
    # How much the second frame must be enlarged to lie on the first, both already scaled for the
    # recorded height. Below 1 the ground has come closer. Not used here; the monitor watches it.
    zoom: float = float("nan")


def find_features(frame: Frame) -> Features:
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    keys, descriptors = cv2.SIFT_create(KEYPOINTS).detectAndCompute(image, None)
    height, width = image.shape
    centre = np.array([(width - 1) / 2, (height - 1) / 2])
    points = np.array([key.pt for key in keys]).reshape(-1, 2)
    return Features((points - centre) * REDUCE, descriptors)


def on_ground(points: np.ndarray, frame: Frame, gsd: float, use_tilt: bool = True) -> np.ndarray:
    """(east, north) in metres from the point below the aircraft, for pixels off the centre.

    Follows the line of sight through each pixel to flat ground. For the image centre this is
    geo.camera.tilt_offset; away from it a tilted view is also stretched, which matters here.
    """
    right, ahead = points[:, 0] * gsd, -points[:, 1] * gsd
    if frame.turned_deg:  # from the axes of a stored image to those of the aircraft
        cos, sin = np.cos(np.radians(frame.turned_deg)), np.sin(np.radians(frame.turned_deg))
        right, ahead = right * cos - ahead * sin, ahead * cos + right * sin
    down = np.full(len(points), frame.height_m)
    if use_tilt:
        pitch, roll = np.radians(frame.kappa_deg), np.radians(frame.omega_deg)
        ahead, down = (
            ahead * np.cos(pitch) + down * np.sin(pitch),
            down * np.cos(pitch) - ahead * np.sin(pitch),
        )
        right, down = (
            right * np.cos(roll) - down * np.sin(roll),
            down * np.cos(roll) + right * np.sin(roll),
        )
        ahead, right = ahead * frame.height_m / down, right * frame.height_m / down
    heading = np.radians(frame.phi1_deg)
    east = ahead * np.sin(heading) + right * np.cos(heading)
    north = ahead * np.cos(heading) - right * np.sin(heading)
    return np.c_[east, north]


def fit_motion(
    ground0: np.ndarray, ground1: np.ndarray, seconds: float, limits: Limits = Limits()
) -> Step:
    """Motion between two frames from matched ground positions, one row per match."""
    if len(ground0) < limits.min_inliers:
        return Step(False, "few matches")
    cv2.setRNGSeed(0)
    matrix, mask = cv2.estimateAffinePartial2D(
        ground1,
        ground0,
        method=cv2.RANSAC,
        ransacReprojThreshold=limits.ransac_m,
        maxIters=5000,
        confidence=0.999,
    )
    if matrix is None:
        return Step(False, "no fit")
    inliers = int(mask.sum())
    if inliers < limits.min_inliers:
        return Step(False, "few inliers", inliers=inliers)
    if abs(np.hypot(matrix[0, 0], matrix[1, 0]) - 1) > limits.max_scale_change:
        return Step(False, "scale", inliers=inliers)

    # Refit as a pure turn and shift, ground0 = turn(ground1) + shift, by least squares.
    keep = mask.ravel() > 0
    mean0, mean1 = ground0[keep].mean(axis=0), ground1[keep].mean(axis=0)
    a, b = ground1[keep] - mean1, ground0[keep] - mean0
    across, along = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()
    turn = np.arctan2(across, along)
    if abs(np.degrees(turn)) > limits.max_turn_deg:
        return Step(False, "turn", inliers=inliers)

    def rotate(points, angle):
        c, s = np.cos(angle), np.sin(angle)
        return points @ np.array([[c, s], [-s, c]])

    shift = mean0 - rotate(mean1, turn)
    # The two headings disagree by `turn`. Neither is more trustworthy, so meet halfway.
    de, dn = rotate(shift, -turn / 2)
    if np.hypot(de, dn) > limits.max_speed_mps * max(seconds, 1.0):
        return Step(False, "speed", inliers=inliers)
    var_e, var_n = (b - rotate(a, turn)).var(axis=0) / inliers
    zoom = float(np.hypot(across, along) / (a**2).sum())
    return Step(True, "ok", float(de), float(dn), float(var_e), float(var_n), inliers, zoom)


def match(features0: Features, features1: Features) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of the same ground features in two frames, row i with row i. Some are wrong."""
    if features0.descriptors is None or features1.descriptors is None:
        return np.empty((0, 2)), np.empty((0, 2))
    pairs = cv2.BFMatcher().knnMatch(features0.descriptors, features1.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    index0 = np.array([m.queryIdx for m in good], int)
    index1 = np.array([m.trainIdx for m in good], int)
    return features0.points[index0], features1.points[index1]


def motion(
    frame0: Frame,
    points0: np.ndarray,
    frame1: Frame,
    points1: np.ndarray,
    gsd: float,
    use_tilt: bool = True,
    noise: Noise = Noise(),
    gsd1: float | None = None,
) -> Step:
    """Aircraft motion from frame0 to frame1. gsd is metres per full-size frame pixel.

    gsd1 is the same for frame1, if its height above the ground gives it another scale.

    The variances cover errors that are new at every step. A constant heading or scale error
    is not in them, because it adds up along the flight instead of averaging out.
    """
    step = fit_motion(
        on_ground(points0, frame0, gsd, use_tilt),
        on_ground(points1, frame1, gsd if gsd1 is None else gsd1, use_tilt),
        frame1.t - frame0.t,
    )
    if not step.ok:
        return step
    tilt_var = 2 * (frame1.height_m * np.radians(noise.tilt_deg)) ** 2
    # A constant mount angle cancels while flying straight, but not across a turn.
    half_turn = np.radians(frame1.phi1_deg - frame0.phi1_deg) / 2
    mount = 2 * frame1.height_m * np.radians(noise.mount_deg) * np.sin(half_turn)
    extra = tilt_var + mount**2 / 2  # shared between east and north
    return replace(step, var_e=step.var_e + extra, var_n=step.var_n + extra)
