"""Breaking a recorded flight in one known way at a time, to see whether the system notices.

Every test takes (records, strength, seed) and returns (changed records, (first, last)), where
first and last are the frame numbers between which the input is wrong. The input records are
never changed. The seed decides where the fault goes and in which direction, so the same seed
gives the same fault. Some faults last the whole flight and have only a direction left to draw;
a heading or height error has just two, so more seeds than that only repeat them.

No test needs the true positions. Each one changes what the camera, compass and height sensor
would really have recorded, and nothing else:

* Rotation and scale of a fix follow the fault, because matching a frame to the map measures
  both. A heading that reads 5 degrees too high leaves 5 degrees less to turn.
* A fix that would need more rotation or scale than verify.py accepts is lost, as it would be in
  flight. So a large heading or height error also costs fixes.
* The inliers and similarity of a fix are left as they were, so a false-fix model gets no hint
  that anything is wrong. In that respect these are the hard versions of each fault.

Not modelled: a heading or height error also moves each fix by a few metres, through the tilt
correction, and makes the right place harder to retrieve. What faults do to the images is in
vision/degrade.py.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from smartdrone.data.records import Odometry, Record, first_fix, motions
from smartdrone.fusion.calibration import first_leg
from smartdrone.vision.odometry import Limits as OdometryLimits
from smartdrone.vision.verify import Limits

Span = tuple[int, int]
NO_ODOMETRY = Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)
ACCEPTED = Limits()  # the most rotation and scale a match may still need
ODOMETRY = OdometryLimits()
WRONG_FIX_SHIFT_M = 300.0
# Agreeing wrong fixes also agree on a wrong rotation and scale, each up to this far off. They
# would be easier to catch if they still measured the right ones.
WRONG_ROTATION_DEG = 10.0
WRONG_SCALE = 0.05
HILL_M = 3000.0  # rising ground: one third up, one third level, one third down
# Faults that come and go stay out of the first and last tenth of the flight, so the filter has
# settled beforehand and there is time to see whether it recovers.
CLEAR_SHARE = 0.1


def flown_m(records: list[Record]) -> np.ndarray:
    """Distance flown at each record according to odometry, so without using the truth."""
    steps, _ = motions(records, missing_sigma_mps=0.0)
    return np.cumsum(np.hypot(*steps.T))


def _place(records: list[Record], position: np.ndarray, length: float, seed: int) -> slice:
    """A random stretch of the given length, measured along position (metres or frame count)."""
    low = max(CLEAR_SHARE * position[-1], position[first_fix(records)])
    high = (1 - CLEAR_SHARE) * position[-1] - length
    if high < low:
        raise ValueError(f"the flight is too short for a fault of length {length:g}")
    begin = np.random.default_rng(seed).uniform(low, high)
    start, stop = np.searchsorted(position, [begin, begin + length])
    return slice(int(start), max(int(stop), int(start) + 1))


def _direction(seed: int) -> np.ndarray:
    # A second stream, so the direction does not depend on how the place was drawn.
    angle = np.random.default_rng([1, seed]).uniform(0, 2 * np.pi)
    return np.array([np.cos(angle), np.sin(angle)])


def _turned(vector: np.ndarray, degrees: float) -> np.ndarray:
    """(east, north) turned clockwise, as compass bearings are."""
    cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([cos * vector[0] + sin * vector[1], cos * vector[1] - sin * vector[0]])


def _span(records: list[Record]) -> Span:
    return records[0].frame, records[-1].frame


def _shift_fix(record: Record, shift: np.ndarray) -> Record:
    if record.fix is None:
        return record
    moved = replace(record.fix, e=record.fix.e + float(shift[0]), n=record.fix.n + float(shift[1]))
    return replace(record, fix=moved)


def _measure(record: Record, turned_deg: float, enlarged: float) -> Record:
    """The same record with a fix that finds this much more rotation and this times the scale.

    Without a fix, if verify.py would have refused one like that.
    """
    if record.fix is None:
        return record
    quality = dict(record.fix.quality)
    if "rotation_deg" in quality:
        quality["rotation_deg"] += float(turned_deg)
    if "scale" in quality:
        quality["scale"] *= float(enlarged)
    turned = abs(quality.get("rotation_deg", 0.0)) <= ACCEPTED.max_rotation_deg
    if not turned or not ACCEPTED.scale[0] <= quality.get("scale", 1.0) <= ACCEPTED.scale[1]:
        return replace(record, fix=None)
    return replace(record, fix=replace(record.fix, quality=quality))


def _change(records: list[Record], where: slice, change: Callable[[Record], Record]):
    part = [change(record) for record in records[where]]
    return records[: where.start] + part + records[where.stop :], _span(part)


def wrong_fixes(records: list[Record], frames: float, seed: int) -> tuple[list[Record], Span]:
    """Fixes that agree with each other on a place WRONG_FIX_SHIFT_M away, for some frames.

    This is what repetitive ground does: each match looks fine and so does the next one.
    """
    where = _place(records, np.arange(len(records)), frames, seed)
    shift = WRONG_FIX_SHIFT_M * _direction(seed)
    off = np.random.default_rng([4, seed]).uniform(-1, 1, 2)
    turned, enlarged = off[0] * WRONG_ROTATION_DEG, 1 + off[1] * WRONG_SCALE
    return _change(
        records, where, lambda record: _measure(_shift_fix(record, shift), turned, enlarged)
    )


def jump(records: list[Record], metres: float, seed: int) -> tuple[list[Record], Span]:
    """Leave out a stretch of the flight, as if the camera stopped and came back.

    The images either side of the gap do not overlap, so the first step after it has no
    odometry. How far the aircraft went meanwhile is not reported.
    """
    where = _place(records, flown_m(records), metres, seed)
    landing = replace(records[where.stop], odom=NO_ODOMETRY)
    changed = records[: where.start] + [landing] + records[where.stop + 1 :]
    return changed, _span([landing])


def fix_blackout(records: list[Record], metres: float, seed: int) -> tuple[list[Record], Span]:
    """No map fixes for a distance, while odometry carries on.

    That is ground which has changed since the map was made, or lies beyond its edge: frames
    still match each other. Cloud and open water spoil odometry as well, see camera_blind.
    """
    where = _place(records, flown_m(records), metres, seed)
    return _change(records, where, lambda record: replace(record, fix=None))


def odometry_dropout(records: list[Record], frames: float, seed: int) -> tuple[list[Record], Span]:
    """No motion updates for some frames, because they do not overlap. Fixes carry on."""
    where = _place(records, np.arange(len(records)), frames, seed)
    return _change(records, where, lambda record: replace(record, odom=NO_ODOMETRY))


def camera_blind(records: list[Record], metres: float, seed: int) -> tuple[list[Record], Span]:
    """Neither fixes nor odometry for a distance, as over cloud or open water.

    Both come from the same camera, so whatever hides the ground takes both away at once.
    """
    where = _place(records, flown_m(records), metres, seed)
    return _change(records, where, lambda record: replace(record, fix=None, odom=NO_ODOMETRY))


def _ramp(records: list[Record], drift: bool) -> np.ndarray:
    """1 for every record, or rising from 0 to 1 over the flight."""
    return np.linspace(0, 1, len(records)) if drift else np.ones(len(records))


def _sign(seed: int) -> float:
    return float(np.random.default_rng([2, seed]).choice([-1, 1]))


def heading_error(
    records: list[Record], degrees: float, seed: int, drift: bool = False
) -> tuple[list[Record], Span]:
    """The compass is off, so every odometry step is turned by that much.

    The rotation each fix measures makes up for the error, since the ground did not turn.
    """
    changed = []
    for record, error in zip(records, _sign(seed) * degrees * _ramp(records, drift), strict=True):
        de, dn = _turned(np.array([record.odom.de, record.odom.dn]), error)
        odom = replace(record.odom, de=float(de), dn=float(dn))
        heading = None if record.heading_deg is None else record.heading_deg + float(error)
        turned = replace(record, odom=odom, heading_deg=heading)
        changed.append(_measure(turned, -error, 1.0))
    return changed, _span(records)


def height_error(
    records: list[Record], percent: float, seed: int, drift: bool = False
) -> tuple[list[Record], Span]:
    """The height is off, so every odometry step is too long or too short by the same share.

    Metres per pixel are proportional to height, and so is any distance measured in pixels. The
    ground did not grow, so the scale of each fix makes up for the error. Flight 03 uses one
    fixed scale instead of the height, so there this stands for that scale being wrong.
    """
    errors = 1 + _sign(seed) * percent / 100 * _ramp(records, drift)
    changed = _stretch(records, errors)
    return [
        replace(record, agl=None if record.agl is None else record.agl * float(factor))
        for record, factor in zip(changed, errors, strict=True)
    ], _span(records)


def rising_ground(records: list[Record], percent: float, seed: int) -> tuple[list[Record], Span]:
    """A hill of this share of the flying height, over which the map does not match at all.

    The camera comes closer to the ground and nothing on board says so. Every step is measured
    too long, by 1 / (1 - share). The map stops matching because a hill looks different from
    above than the flat map assumes. It is the two together that hurt, so all fixes are taken
    away, which makes this the hard version. Test flight x05 is why this test exists. Its shape
    and strengths are round numbers and were not fitted to that flight.
    """
    flown = flown_m(records)
    where = _place(records, flown, HILL_M, seed)
    corners = flown[where.start] + HILL_M * np.array([0, 1 / 3, 2 / 3, 1])
    share = percent / 100 * np.interp(flown, corners, [0, 1, 1, 0])
    changed = _stretch(records, 1 / (1 - share))
    return _change(changed, where, lambda record: replace(record, fix=None))


def _stretch(records: list[Record], factors: np.ndarray) -> list[Record]:
    """Odometry steps times these factors, one per record, and all that a camera sees of it.

    Two frames in a row show the change between their factors as a change of scale, and a step
    whose change is more than odometry accepts is lost.
    """
    changed, before = [], factors[0]
    for record, factor in zip(records, map(float, factors), strict=True):
        odom, change = record.odom, float(before) / factor
        before = factor
        if odom.ok:
            odom = replace(
                odom,
                de=odom.de * factor,
                dn=odom.dn * factor,
                cov=tuple(value * factor**2 for value in odom.cov),
                zoom=None if odom.zoom is None else odom.zoom * change,
            )
            if odom.zoom is not None and abs(odom.zoom - 1) > ODOMETRY.max_scale_change:
                odom = NO_ODOMETRY
        changed.append(_measure(replace(record, odom=odom), 0.0, 1 / factor))
    return changed


def shifted_map(records: list[Record], metres: float, seed: int) -> tuple[list[Record], Span]:
    """The whole map is misplaced, so every fix is off by the same amount.

    A known blind spot: all fixes agree with each other and with the odometry, and nothing in
    the records shows that the map itself is wrong. It takes a camera whose mounting was
    measured beforehand, with a good map. See shifted_map_from_takeoff for the other case.
    """
    shift = metres * _direction(seed)
    return [_shift_fix(record, shift) for record in records], _span(records)


def shifted_map_from_takeoff(
    records: list[Record], metres: float, seed: int
) -> tuple[list[Record], Span]:
    """The whole map is misplaced, and the camera's mounting was measured against that map.

    This is what our own pipeline would do. On the first leg, with GPS, fusion/calibration.py
    takes a constant gap between fixes and GPS for a crooked camera, and removes it from then on
    in the aircraft's own axes. Flying the same way as on that leg, the shift is gone. Flying
    back, it is taken off in the wrong direction and counts double.
    """
    shift = metres * _direction(seed)
    leg = first_leg(record.heading_deg for record in records)
    heading = {
        record.frame: record.heading_deg + record.fix.quality.get("rotation_deg", 0.0)
        for record in records
        if record.fix is not None
    }
    # As the calibration sees it: ahead and right of the aircraft, the middle of all fixes.
    seen = [_turned(shift, -heading[r.frame]) for r in records[:leg] if r.fix is not None]
    if not seen:
        raise ValueError("no fix on the first leg, so there is nothing to calibrate with")
    seen = np.median(seen, axis=0)
    changed = [_shift_fix(record, shift) for record in records[:leg]]
    for record in records[leg:]:
        if record.fix is not None:
            record = _shift_fix(record, shift - _turned(seen, heading[record.frame]))
        changed.append(record)
    return changed, _span(records)


def wrong_map(records: list[Record], percent: float, seed: int) -> tuple[list[Record], Span]:
    """The map shows a different region, so there are no correct fixes at all.

    Strength is the share of frames where the matcher is fooled. Those fixes land anywhere in
    the box spanned by the original ones, independently of each other, with any rotation and
    scale that verify.py accepts. Accuracy, inliers and similarity are copied from an original
    fix, so the false ones look as good as true ones.
    """
    rng = np.random.default_rng([3, seed])
    donors = [record.fix for record in records if record.fix is not None]
    if not donors:
        raise ValueError("no record has a fix to copy")
    places = np.array([[fix.e, fix.n] for fix in donors])
    low, high = places.min(axis=0), places.max(axis=0)
    changed = []
    for record in records:
        # Drawn for every record, so a stronger setting adds fixes to the weaker one's.
        chance, donor, place = rng.random(), rng.integers(len(donors)), rng.uniform(low, high)
        rotation = rng.uniform(-ACCEPTED.max_rotation_deg, ACCEPTED.max_rotation_deg)
        scale = rng.uniform(*ACCEPTED.scale)
        quality = donors[donor].quality | {"rotation_deg": float(rotation), "scale": float(scale)}
        fix = replace(donors[donor], e=float(place[0]), n=float(place[1]), quality=quality)
        changed.append(replace(record, fix=fix if chance < percent / 100 else None))
    return changed, _span(records)


@dataclass(frozen=True)
class StressTest:
    name: str
    apply: Callable[[list[Record], float, int], tuple[list[Record], Span]]
    unit: str
    strengths: tuple[float, ...]
    expected: str
    # From this strength on, a miss is what the monitor's own documentation predicts.
    miss_from: float = np.inf
    whole_flight: bool = False  # no place to draw, only a direction


TESTS = (
    # 40 frames are over 3 km. The monitor looks back 2 km at most, so by then both ends of
    # every comparison lie among the wrong fixes, and only the witness keeps the alarm on.
    StressTest("wrong fixes", wrong_fixes, "frames", (5, 10, 20, 40), "PL grows, alarm"),
    StressTest("jump", jump, "m", (500, 1000, 3000), "alarm, then relocate"),
    StressTest("fix blackout", fix_blackout, "m", (2000, 5000, 15000), "COASTING, then LOST"),
    StressTest("odometry dropout", odometry_dropout, "frames", (3, 10, 30), "PL grows quickly"),
    StressTest("camera blind", camera_blind, "m", (500, 2000, 5000), "PL grows quickly"),
    StressTest(
        "heading bias", heading_error, "deg", (2, 5, 10), "PL stays honest", whole_flight=True
    ),
    StressTest(
        "heading drift",
        partial(heading_error, drift=True),
        "deg",
        (5, 10, 20),
        "PL stays honest",
        whole_flight=True,
    ),
    StressTest("height bias", height_error, "%", (2, 5, 10), "PL stays honest", whole_flight=True),
    StressTest(
        "height drift",
        partial(height_error, drift=True),
        "%",
        (5, 10, 20),
        "PL stays honest",
        whole_flight=True,
    ),
    StressTest("rising ground", rising_ground, "% of height", (10, 20, 40), "PL grows, alarm"),
    StressTest("shifted map", shifted_map, "m", (50, 150, 300), "missed", 0, True),
    StressTest(
        "shifted map from take-off",
        shifted_map_from_takeoff,
        "m",
        (50, 150, 300),
        "alarm at turns, else missed",
        0,
        True,
    ),
    StressTest(
        "wrong map",
        wrong_map,
        "% of frames",
        (2, 10, 50),
        "LOST, no false recovery",
        whole_flight=True,
    ),
)
