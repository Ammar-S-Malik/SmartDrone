"""The baseline: an extended Kalman filter with a gate against bad fixes and a way to restart.

It uses the same motion, turns and measurements as the particle filter, and also estimates
east, north, heading bias (radians, clockwise), scale and the offset that neighbouring fixes
share (see settings.py; it stays zero while offset_sigma_m is zero). The difference is that it
keeps one best state with one covariance, so it believes in one place at a time and each fix is
either used in full or rejected.

"Extended" means that turning a step by the heading bias, which is not linear, is replaced by
its slope at the current estimate. For biases of a few degrees the difference is negligible.
"""

from dataclasses import dataclass

import numpy as np

from smartdrone.data.records import Fix, MotionReader, Record, first_fix, matrix, usable_fix
from smartdrone.fusion.settings import MotionSettings

# Squared distances, in standard deviations, that 1% of correct measurements exceed. The first
# is for east and north, the second for east, north and rotation (chi-square tables).
GATE = {2: 9.21, 3: 11.34}

# (east, north, bias, scale, fix offset east, fix offset north) and its covariance
State = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class KalmanSettings(MotionSettings):
    # Rejected fixes in a row that must agree with each other before the filter starts again
    # from them. One can be chance; three on the same path rarely are, unless false fixes repeat.
    confirm: int = 3


def _start(fix: Fix, s: KalmanSettings) -> State:
    rotation = fix.quality.get("rotation_deg")
    bias_sigma = s.heading_sigma_deg if rotation is None else s.rotation_sigma_deg
    p = np.diag([0, 0, np.radians(bias_sigma) ** 2, s.scale_sigma**2, 0, 0])
    offset = np.eye(2) * s.offset_sigma_m**2
    p[:2, :2] = matrix(fix.cov) + offset
    p[4:, 4:] = offset
    # If the fix lies too far east, the position taken from it does too. So a positive offset
    # goes with a position that should be further west: the two are linked, with a minus sign.
    p[:2, 4:] = p[4:, :2] = -offset
    return np.array([fix.e, fix.n, np.radians(rotation or 0.0), 1.0, 0, 0]), p


def _predict(state: State, step, cov, turning: bool, s: KalmanSettings) -> State:
    """Move by one odometry step, turned clockwise by the bias and stretched by the scale."""
    x, p = state[0].copy(), state[1].copy()
    p[2, 2] += np.radians(s.heading_walk_deg) ** 2
    if turning:  # what was learned on the last leg no longer holds
        p[2, 2] += np.radians(s.heading_sigma_deg) ** 2
    p[3, 3] += s.scale_walk**2
    (de, dn), cos, sin = step, np.cos(x[2]), np.sin(x[2])
    turned = np.array([cos * de + sin * dn, cos * dn - sin * de])
    # How the new position shifts with each part of the old state. A little more bias pushes
    # the step sideways, which links position to bias, so later fixes can correct both.
    slope = np.eye(6)
    slope[:2, 2] = x[3] * np.array([turned[1], -turned[0]])
    slope[:2, 3] = turned
    x[:2] += x[3] * turned
    # The offset fades with distance, and as much new error comes in as has faded.
    kept = s.offset_kept(step)
    slope[4:, 4:] *= kept
    x[4:] *= kept
    p = slope @ p @ slope.T
    p[:2, :2] += cov + np.eye(2) * s.step_sigma_m**2
    p[4:, 4:] += np.eye(2) * (1 - kept**2) * s.offset_sigma_m**2
    return x, p


def _update(state: State, fix: Fix, s: KalmanSettings) -> State | None:
    """The state after a fix, or None if the fix is too far away to be believed."""
    x, p = state
    rotation = fix.quality.get("rotation_deg")
    size = 2 if rotation is None else 3
    noise = np.zeros((size, size))
    noise[:2, :2] = matrix(fix.cov)
    measured = [fix.e, fix.n]
    if rotation is not None:
        measured.append(np.radians(rotation))
        noise[2, 2] = np.radians(s.rotation_sigma_deg) ** 2
    seen = np.eye(6)[:size]  # a fix sees the first parts of the state directly
    seen[:2, 4:] = np.eye(2)  # and its position with the offset added
    gap = np.array(measured) - seen @ x
    total = seen @ p @ seen.T + noise  # how far apart the two should plausibly be
    if gap @ np.linalg.solve(total, gap) > GATE[size]:
        return None
    gain = p @ seen.T @ np.linalg.inv(total)  # trust the fix more when p is large
    p = (np.eye(6) - gain @ seen) @ p
    return x + gain @ gap, (p + p.T) / 2  # rounding would slowly make p lopsided


class KalmanFilter:
    """Call step() once per frame, in order."""

    def __init__(self, settings: KalmanSettings = KalmanSettings()) -> None:
        self._settings = settings
        self._motion = MotionReader(settings.missing_sigma_mps)
        self._state: State | None = None
        # A second filter fed only by fixes the main one rejected, and how many agreed so far.
        self._rival: State | None = None
        self._votes = 0

    def step(self, record: Record) -> tuple[np.ndarray, float]:
        """(position, radius holding 99%). nan and inf before the first fix."""
        s, fix = self._settings, usable_fix(record)
        motion = self._motion.step(record)
        if self._state is None:
            if fix is None:
                return np.full(2, np.nan), np.inf
            self._state = _start(fix, s)
        else:
            self._state = _predict(self._state, *motion, s)
            if self._rival:
                self._rival = _predict(self._rival, *motion, s)
            if fix is not None:
                self._use(fix)
        x, p = self._state
        # The circle round the widest axis, so it holds at least 99%.
        return x[:2].copy(), float(np.sqrt(GATE[2] * np.linalg.eigvalsh(p[:2, :2])[-1]))

    def radius(self, share: float) -> float:
        """The radius that holds this share, as in step(). For 0.99 the two agree."""
        if self._state is None:
            return np.inf
        # A Gaussian in two dimensions lies beyond r standard deviations with chance
        # exp(-r^2 / 2), so r^2 = -2 ln(1 - share). For 99% that is 9.21, the value in GATE.
        widest = np.linalg.eigvalsh(self._state[1][:2, :2])[-1]
        return float(np.sqrt(-2 * np.log(1 - share) * widest))

    def _use(self, fix: Fix) -> None:
        s = self._settings
        updated = _update(self._state, fix, s)
        if updated:
            self._state, self._rival = updated, None
            return
        agreed = _update(self._rival, fix, s) if self._rival else None
        if agreed:
            self._rival, self._votes = agreed, self._votes + 1
        else:
            self._rival, self._votes = _start(fix, s), 1
        # If enough rejected fixes agree on one path, it is the main filter that is lost.
        if self._votes >= s.confirm:
            self._state, self._rival = self._rival, None


def run_kalman(
    records: list[Record], settings: KalmanSettings = KalmanSettings()
) -> tuple[np.ndarray, np.ndarray]:
    """(positions, radii holding 99%) per record. nan and inf before the first fix."""
    first_fix(records)  # raises if there is none
    kalman = KalmanFilter(settings)
    steps = [kalman.step(record) for record in records]
    return np.array([position for position, _ in steps]), np.array([radius for _, radius in steps])
