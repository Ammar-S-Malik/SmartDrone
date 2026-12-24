"""Measuring how the camera is mounted while GPS still works.

A camera that points slightly off vertical shifts every fix by the same amount relative to the
aircraft. No later fix can reveal that, because all of them share it. While GPS is available the
shift is simply the difference between fix and GPS, so it is measured then and removed after.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from smartdrone.data.records import Record, sharp_turns

# The spread over one leg misses errors that change slowly, such as the map being shifted
# somewhere else, so fixes are never trusted to better than this.
MIN_SIGMA_M = 5.0
MIN_FIXES = 10


@dataclass(frozen=True)
class Calibration:
    ahead_m: float  # where fixes land relative to the aircraft
    right_m: float
    spread_m: float  # per axis, as measured
    sigma_m: float  # per axis, as used: the spread, but at least MIN_SIGMA_M
    fixes: int  # how many it was measured from


def first_leg(headings_deg: Iterable[float | None]) -> int:
    """How many frames come before the first sharp turn."""
    turns = np.flatnonzero(sharp_turns(headings_deg))
    if not len(turns):
        raise ValueError("this flight has no sharp turn, so it has no first leg")
    return int(turns[0])


def _axes(record: Record) -> np.ndarray:
    """Unit vectors ahead and right of the aircraft, as rows of (east, north)."""
    if record.heading_deg is None:
        raise ValueError(f"frame {record.frame} has no heading, so ahead and right are unknown")
    heading = np.radians(record.heading_deg + record.fix.quality.get("rotation_deg", 0.0))
    return np.array([[np.sin(heading), np.cos(heading)], [np.cos(heading), -np.sin(heading)]])


def measure(gps_records: list[Record], gps_en: list[np.ndarray]) -> Calibration:
    """The mounting offset, from frames whose position is known.

    This is the ONLY calculation outside scoring that uses true positions. They stand for GPS
    before it is lost, so callers must pass that stretch and nothing after it.
    """
    offsets = np.array(
        [
            _axes(record) @ ((record.fix.e, record.fix.n) - np.asarray(known))
            for record, known in zip(gps_records, gps_en, strict=True)
            if record.fix is not None
        ]
    )
    if len(offsets) < MIN_FIXES:
        raise ValueError(f"only {len(offsets)} fixes while GPS worked; {MIN_FIXES} are needed")
    # Medians, so a few false fixes change nothing. 1.4826 turns a median distance from the
    # middle into the standard deviation of a Gaussian.
    middle = np.median(offsets, axis=0)
    spread = float(1.4826 * np.median(np.abs(offsets - middle), axis=0).max())
    ahead, right = map(float, middle)
    return Calibration(ahead, right, spread, max(spread, MIN_SIGMA_M), len(offsets))


def apply(record: Record, calibration: Calibration) -> Record:
    """The record with the offset taken out of its fix, and the measured spread put in."""
    if record.fix is None:
        return record
    offset = np.array([calibration.ahead_m, calibration.right_m])
    e, n = (record.fix.e, record.fix.n) - offset @ _axes(record)
    variance = calibration.sigma_m**2
    fix = replace(record.fix, e=float(e), n=float(n), cov=(variance, 0.0, variance))
    return replace(record, fix=fix)


class Calibrator:
    """Calibrates during a flight. Call step() once per frame, in order, before the filter.

    Pass the GPS position while there is one, and None from the frame where it is lost. Records
    from the GPS stretch come back unchanged: correcting them with an offset measured from those
    same frames would make them look better than they are. Later ones come back corrected.
    """

    def __init__(self) -> None:
        self.calibration: Calibration | None = None  # set at the first frame without GPS
        self._records: list[Record] = []
        self._gps_en: list[np.ndarray] = []

    def step(self, record: Record, gps_en: np.ndarray | None) -> Record:
        if self.calibration is not None:
            return apply(record, self.calibration)
        if gps_en is not None:
            self._records.append(record)
            self._gps_en.append(gps_en)
            return record
        self.calibration = measure(self._records, self._gps_en)
        return apply(record, self.calibration)
