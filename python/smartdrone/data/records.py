"""The one record per frame that the filters and the integrity monitor read.

Filters see only this stream, so they do not care which odometry or matcher made it. Positions
are east-north metres around an origin the caller picks. True positions never go in here: they
stay in truth.csv, which only evaluation opens.
"""

import json
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from smartdrone.data.uav_visloc import Frame
from smartdrone.geo.frames import LocalFrame

Cov = tuple[float, float, float]  # east variance, east-north covariance, north variance, m^2

# Standard deviation of a fix on each axis. The recorded roll and pitch vary by a little over
# one degree, which at 466 m moves the image centre by about 10 m; the rest is allowance for a
# camera that is not mounted perfectly straight and for the map's own position error.
FIX_SIGMA_M = 15.0

# Odometry across a sharp turn was tens of metres off on flight 03, much worse than its own
# variances say. That was learned from the flight's true path, which is allowed because 03 is
# the development flight. The value is round, and was not searched for the best score.
TURN_DEG = 30.0  # change in recorded heading between two frames that counts as a sharp turn
TURN_SIGMA_M = 30.0  # extra standard deviation per axis for such a step

# While odometry fails, the aircraft is taken to fly on at the speed of its last few good steps.
SPEED_STEPS = 5
START_SPEED_MPS = 30.0  # before any step was measured: more than these aircraft fly


@dataclass(frozen=True)
class Odometry:
    """Motion from the previous frame to this one. If ok is false the numbers mean nothing."""

    de: float
    dn: float
    cov: Cov
    ok: bool
    zoom: float | None = None  # change of scale between the two frames, see vision/odometry.py


@dataclass(frozen=True)
class Fix:
    """A position from matching the frame to the map. It may be wrong.

    quality may hold inliers, ratio, similarity, scale and rotation_deg. The last two are what
    the fit still had to do to a frame already turned and scaled by the recorded heading and
    height. rotation_deg is positive clockwise, so true heading = heading_deg + rotation_deg.
    """

    e: float
    n: float
    cov: Cov
    quality: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Record:
    flight: str
    frame: int
    t: float
    odom: Odometry
    fix: Fix | None = None  # None when matching gave nothing
    agl: float | None = None
    heading_deg: float | None = None


def write_records(records: Iterable[Record], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(asdict(record), allow_nan=False) + "\n")


def read_records(path: str | Path) -> list[Record]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        odom, fix = row.pop("odom"), row.pop("fix")
        odom["cov"] = tuple(odom["cov"])
        if fix is not None:
            fix["cov"] = tuple(fix["cov"])
        records.append(Record(odom=Odometry(**odom), fix=fix and Fix(**fix), **row))
    return records


def join_records(
    flight: str,
    odometry_csv: str | Path,
    fixes_csv: str | Path,
    origin: LocalFrame,
    frames: Iterable[Frame] = (),
    fix_sigma_m: float = FIX_SIGMA_M,
) -> list[Record]:
    """One record per odometry row, with the accepted fix for that frame if there is one.

    frames adds the recorded height and heading. If a frame has several accepted fixes, the
    one with the most inliers is used.
    """
    odometry = pd.read_csv(odometry_csv).sort_values("frame")
    fixes = pd.read_csv(fixes_csv)
    fixes = fixes[fixes.accepted.astype(bool)].dropna(subset=["lat", "lon"])
    fixes = fixes.sort_values("inliers", ascending=False).drop_duplicates("frame")
    fix_rows = {int(row.frame): row for row in fixes.itertuples()}
    sensors = {frame.index: frame for frame in frames}

    records = []
    for row in odometry.itertuples():
        ok = bool(row.ok) and bool(np.isfinite([row.de, row.dn, row.var_e, row.var_n]).all())
        if ok:
            cov = (float(row.var_e), 0.0, float(row.var_n))
            odom = Odometry(float(row.de), float(row.dn), cov, True, known(row, "zoom"))
        else:
            odom = Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)
        fix, found = None, fix_rows.get(int(row.frame))
        if found is not None:
            e, n = origin.to_en(found.lat, found.lon)
            quality = {
                "inliers": float(found.inliers),
                "ratio": float(found.inliers / max(found.matches, 1)),
                "similarity": float(found.similarity),
                "scale": float(getattr(found, "scale", np.nan)),
                "rotation_deg": float(getattr(found, "rotation_deg", np.nan)),
            }
            quality = {name: value for name, value in quality.items() if np.isfinite(value)}
            fix = Fix(float(e), float(n), (fix_sigma_m**2, 0.0, fix_sigma_m**2), quality)
        sensor = sensors.get(int(row.frame))
        records.append(
            Record(
                flight,
                int(row.frame),
                float(row.t),
                odom,
                fix,
                sensor and sensor.height_m,
                sensor and sensor.phi1_deg,
            )
        )
    return records


def known(row, name: str) -> float | None:
    """A number from a table row, or None if the table lacks it or it is not a number."""
    value = float(getattr(row, name, np.nan))
    return value if np.isfinite(value) else None


def usable_fix(record: Record) -> Fix | None:
    """The record's fix, or None if there is none or its position is not a number.

    One nan would otherwise spread to every particle weight and never leave the filter again.
    """
    fix = record.fix
    return fix if fix is not None and np.isfinite([fix.e, fix.n]).all() else None


def matrix(cov: Cov) -> np.ndarray:
    return np.array([[cov[0], cov[1]], [cov[1], cov[2]]])


def sharp_turns(headings_deg: Iterable[float | None]) -> np.ndarray:
    """True where the heading differs from the previous frame's by over TURN_DEG."""
    heading = np.array([np.nan if h is None else h for h in headings_deg], float)
    change = (np.diff(heading, prepend=np.nan) + 180) % 360 - 180
    return np.abs(change) > TURN_DEG  # nan, for an unknown heading, compares as False


class MotionReader:
    """Odometry one frame at a time, with gaps filled. Call step() once per record, in order.

    Over open water nothing on the ground stands still, so odometry can fail for a minute. The
    best guess is then that the aircraft flies on at the speed it had. Time and not the length of
    the last step sets the distance, because a camera need not fire at an even pace.

    The guess gets a standard deviation of missing_sigma_mps times the seconds, per axis. A sharp
    turn itself may take a minute and end close to where it began, so there the guess is that it
    did not move at all. After it no speed is known on the new course until odometry works again,
    and the old speed along the new heading is only a rough idea. Both guesses could be wrong by
    all of the distance flown, and get that as their standard deviation.
    """

    def __init__(self, missing_sigma_mps: float, turn_sigma_m: float = TURN_SIGMA_M) -> None:
        self._missing_sigma_mps, self._turn_sigma_m = missing_sigma_mps, turn_sigma_m
        self._before: Record | None = None
        # The last good steps on this course: east, north, seconds. Several, because the time of
        # a frame is only known to a second or so.
        self._recent: deque[tuple[float, float, float]] = deque(maxlen=SPEED_STEPS)
        self._speed_mps = START_SPEED_MPS

    def step(self, record: Record) -> tuple[np.ndarray, np.ndarray, bool]:
        """(motion since the last record, its covariance, whether the aircraft turned)."""
        before, self._before = self._before, record
        if before is None:  # nothing comes before the first frame
            return np.zeros(2), np.zeros((2, 2)), False
        turning = bool(sharp_turns([before.heading_deg, record.heading_deg])[1])
        if turning:
            self._recent.clear()
        seconds = max(record.t - before.t, 1.0)
        if record.odom.ok and np.isfinite([record.odom.de, record.odom.dn]).all():
            moved, cov = np.array([record.odom.de, record.odom.dn]), matrix(record.odom.cov)
            if not turning:  # a step across a turn belongs to neither course
                self._recent.append((record.odom.de, record.odom.dn, seconds))
                self._speed_mps = float(np.hypot(*self._velocity()))
        else:
            moved, sigma_mps = self._guess(record.heading_deg, turning)
            moved, cov = moved * seconds, np.eye(2) * (sigma_mps * seconds) ** 2
        if turning:
            cov = cov + np.eye(2) * self._turn_sigma_m**2
        return moved, cov, turning

    def _velocity(self) -> np.ndarray:
        east, north, seconds = np.sum(self._recent, axis=0)
        return np.array([east, north]) / seconds

    def _guess(self, heading_deg: float | None, turning: bool) -> tuple[np.ndarray, float]:
        """(velocity, its standard deviation per axis) while odometry gives nothing."""
        if self._recent:
            return self._velocity(), self._missing_sigma_mps
        if turning or heading_deg is None or not np.isfinite(heading_deg):
            return np.zeros(2), self._speed_mps
        course = np.radians(heading_deg)
        return self._speed_mps * np.array([np.sin(course), np.cos(course)]), self._speed_mps


def motions(
    records: list[Record], missing_sigma_mps: float, turn_sigma_m: float = TURN_SIGMA_M
) -> tuple[np.ndarray, np.ndarray]:
    """MotionReader over a whole flight: (steps, covariances), (n, 2) and (n, 2, 2)."""
    reader = MotionReader(missing_sigma_mps, turn_sigma_m)
    read = [reader.step(record) for record in records]
    return np.array([step for step, _, _ in read]), np.array([cov for _, cov, _ in read])


def sensors(records: list[Record], missing_sigma_mps: float) -> dict[str, np.ndarray]:
    """What the integrity monitor can use besides positions, named as run_monitor takes them.

    nan stands for a heading that was not recorded, and for a frame with no fix.
    """
    _, covs = motions(records, missing_sigma_mps)
    headings = [np.nan if r.heading_deg is None else r.heading_deg for r in records]
    found = {
        name: np.array([r.fix.quality.get(key, np.nan) if r.fix else np.nan for r in records])
        for name, key in (("rotations_deg", "rotation_deg"), ("scales", "scale"))
    }
    variances = np.diagonal(covs, axis1=1, axis2=2)
    found["zooms"] = np.array([r.odom.zoom if r.odom.zoom else np.nan for r in records], float)
    return {"variances": variances, "headings_deg": np.array(headings, float)} | found


def first_fix(records: list[Record]) -> int:
    """Index of the first record with a fix, where every filter starts."""
    for k, record in enumerate(records):
        if usable_fix(record) is not None:
            return k
    raise ValueError("no record has a fix, so there is nowhere to start")
