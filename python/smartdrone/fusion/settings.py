"""What both filters assume about the aircraft, kept in one place so neither has an edge.

On flight 03 the heading bias was steady along each leg but jumped by about 5 degrees at each
turn, as a compass error that depends on direction would. That was learned from the flight's
true path, which is allowed because 03 is the development flight. The settings based on it are
round values, not the ones that score best.

The shared fix offset. Neighbouring fixes tend to be wrong in the same direction: a map laid a
few metres off, or a recorded tilt half a degree off, moves all of them alike. Ten such fixes
agree with each other and are still all wrong, so averaging them does not help. A filter that
takes them as ten independent measurements becomes surer than it should be. With offset_sigma_m
above zero the filters carry that shared error as an unknown of its own:

    fix = position + offset + noise of this fix alone

The offset fades with distance flown. After d metres a share exp(-d / offset_distance_m) of it
is left and new error has come in, so that its size stays the same on average. This is called a
first-order Gauss-Markov process. The reported radius then cannot shrink below what the offset
leaves open, however many fixes agree.
"""

from dataclasses import dataclass

import numpy as np

SHARED_OFFSET_M = 5.0


@dataclass(frozen=True)
class MotionSettings:
    step_sigma_m: float = 2.0  # added to every step, in case odometry claims to be perfect
    # When odometry fails: how far off, per second, the last known speed may be on each axis.
    # Measured on flights 03 and x01 without true positions, by predicting stretches that
    # odometry did cover. After a minute 95% of the predictions were within 106 m (03) and
    # 203 m (x01). With this value two standard deviations are about 200 m by then.
    missing_sigma_mps: float = 6.0
    # Starting guesses for an uncalibrated compass and height, and how fast they may change.
    heading_sigma_deg: float = 5.0  # also added again at every sharp turn
    heading_walk_deg: float = 0.3
    scale_sigma: float = 0.03
    scale_walk: float = 0.001
    # Spread of rotation_deg around the bias: matching error plus wobble in the recorded heading.
    rotation_sigma_deg: float = 1.0
    # The shared fix offset, per axis. Zero switches it off. SHARED_OFFSET_M is the value to use.
    offset_sigma_m: float = 0.0
    offset_distance_m: float = 600.0

    def offset_kept(self, step: np.ndarray) -> float:
        """The share of the fix offset that is left after one step."""
        return float(np.exp(-np.hypot(*step) / self.offset_distance_m))
