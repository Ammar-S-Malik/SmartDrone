"""The integrity monitor: how wrong could the position be right now?

At every frame it gives a protection level (a radius the true position should be inside), a
state and the reason that set the level. It reads only what any map-matching navigator has: a
position with a radius, odometry, and whether a map fix was accepted. So it can wrap our
filter or someone else's. It works frame by frame and never looks ahead.

The level is the largest of these bounds, because each covers a failure the others miss:

    filter      The radius the filter itself claims. Right when the filter's assumptions hold.
    separation  Compare the position with an older one carried forward by odometry alone. Say
                the old one was right to within its radius. Then the truth is now within
                    radius then + odometry error since
                of the carried position, so our error is at most that plus the gap between the
                two. If instead the current position is right, the filter bound covers it. We
                cannot tell which holds, so the larger one counts. This is what catches a run
                of agreeing false fixes: the filter believes them, but odometry never saw the
                jump. GPS receivers use the same idea, called solution separation.
    witness     Separation forgets. Once a false run is longer than the look-back, both ends of
                the comparison lie inside it and agree. So as soon as the position and an older
                one contradict each other, the older one is kept as a witness. The alarm stays
                on until the position agrees with it again, or until odometry has carried it so
                far that it proves nothing. This is what allows a short look-back, and with it
                a low level: the price of a long one is paid only after a contradiction.
    floor       Errors that neighbouring fixes share, so that no amount of agreement reveals
                them: map position, tilt, building height. The filter takes fix errors as
                independent, so averaging many of them makes its radius too small.

Odometry error since the older position can be a flat share of the distance (growth="flat"),
or be built from terms with a reason each. Causes that differ need different terms:

    noise    New at every step, so errors partly cancel and add up as the square root of the
             number of steps. Steps that odometry could not measure, over open water say, are
             guessed from the last known speed and count here too, with a much larger variance.
    heading  A compass bias bends every step the same way, so it grows in proportion to
             distance. It changes with flying direction and so jumps at every turn. Fixes
             measure it: the matcher reports how far it still had to rotate a frame that was
             already turned by the compass. The median of recent ones on the same leg is
             removed, and only the doubt left about it counts. After a turn that doubt is wide
             until enough new fixes have come in.
    scale    A wrong height stretches every step alike, so it is in proportion too. Fixes
             measure it as well: the matcher reports how far it still had to enlarge the frame
             to lay it on the map. More than 1 means each pixel covers more ground than
             assumed, so the steps came out too short, and odometry is multiplied by it. A
             height error does not depend on direction, so this median runs on through turns.

There are three ways to put the terms together:

    terms       Add them all. Safe whatever links them, but it assumes that every cause is at
                its worst at once, and in the worst direction.
    terms_root  Use what is known about how they combine. A heading error moves the carried
                position sideways and a scale error along the track. On one leg the two are at
                right angles, so together they are the root of their summed squares, even if
                one false fix spoils both. The legs are added, since they share a compass.
                Noise comes from matching frame to frame, heading and scale from matching to
                the map, and the radius then from older fixes. Those three are independent, and
                independent errors also add up as the root of their squares.

    terms_ground  terms_root, plus an answer to what it got wrong on test flight x05. There the
                ground probably rose, so the map stopped matching and odometry read half as much
                again as the truth, both at once. After 1000 m without a match, terms_root
                compares odometry with itself: both positions were carried by the same steps, so
                they agree however wrong those are. Two things change.
                First, a position is only remembered if a match supported it. Without matches
                the comparison then reaches ever further back, and the allowance keeps growing.
                Second, the scale is watched between matches too. Two frames in a row show the
                same ground at slightly different sizes. Added up since the last matches, those
                changes tell how much closer the ground has come. Every step is doubted by that
                much, plus the error of adding up. See _Ground.

terms_root was chosen for these arguments, but only after scores on flights 03 and x01 and on
invented flights had been seen. It is the version that the test flights were flown with, and it did
not beat simpler methods there. terms_ground was made afterwards, on flights 03 and x01 only. Both
the idea and its need come from a test flight, so it has to be confirmed on flights nobody has
looked at.

The price of the heading and scale terms is independence. They come from the very fixes under
suspicion, where plain odometry knows nothing of them. False fixes that agree on a wrong
rotation, and outnumber the right ones among the recent fixes of a leg, bend the comparison.
What limits it: the bend can hide a jump only if it points the same way, and by no more than
distance times sin(largest accepted bias), which is about 90 m over the 500 m window. A wrong
scale can hide 5% of the distance, 25 m there, along the track. Over long windows those limits
are loose, so there it is the median that protects, and once most recent fixes are false
nothing does.

A cross-leg between two survey legs is often too short for five fixes, so it keeps its wide
doubt. The last leg flown the same way probably had a similar bias, because a compass error
depends on direction. Using that bias in place of new fixes would not be safe. That it repeats
has been seen on one flight only. It would narrow the level just after a turn, when nothing
has yet been measured. And a false run on the older leg would get a second chance to bend the
comparison, long after it ended. As a first guess that a few new fixes must agree with, it
could be safe. It is not built.

Two rules go on top. With no accepted fix there is no new information, so the level never
shrinks. After the level has passed the alert limit, it comes back down only once several
fixes confirm the recovery. Start-up counts as a recovery, because a first fix can be false.

What it cannot see:

* A shifted map. Every fix is then wrong by the same amount, they all agree with each other,
  and odometry measures motion, not position, so it agrees too. Nothing here can notice. Only
  a second, independent map or sensor could.
* A false run that begins without a contradiction: before the first position is confirmed, or
  while odometry is blind, as over open water. Then there is no witness.
* A false run too close to the truth to contradict the witness, or one that outlasts it.
* A position dragged off so slowly that it looks like ordinary odometry error.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np


class State(StrEnum):
    NOMINAL = "NOMINAL"  # level within the alert limit, with a recent fix
    COASTING = "COASTING"  # level within the alert limit, on odometry only
    LOST = "LOST"  # level beyond the alert limit
    RECOVERING = "RECOVERING"  # fixes agree again but are not yet confirmed; still an alarm


Growth = Literal["flat", "terms", "terms_root", "terms_ground"]


@dataclass(frozen=True)
class MonitorSettings:
    alert_limit_m: float = 100.0  # the largest error the mission tolerates
    # Look-back distances. By distance and not by frame count, because odometry error grows
    # with distance, and a hovering aircraft gains no new evidence from more frames.
    windows_m: tuple[float, ...] = (500.0, 1000.0)
    # A contradiction with a position this far back also calls a witness. It does not raise the
    # level otherwise. This is for a position dragged off too slowly for the short windows.
    check_m: float = 2000.0
    witness: bool = True
    witness_m: float = 6000.0  # one leg: carried further than this, a witness proves little
    # How odometry error grows. Both kinds of terms need the recorded heading at every step.
    growth: Growth = "flat"
    # flat: error per metre flown, tan(heading error) plus scale error. 5% is what a compass
    # 3 degrees off causes. Too small a value makes the level dishonest.
    growth_share: float = 0.05
    # Possible error of a step where odometry failed, for a caller that has no guess of its own.
    missing_step_m: float = 300.0
    # What fixes share after the camera's mounting is calibrated on the first leg. A recorded
    # tilt that is 1 degree wrong moves a fix by 8 m at 466 m. A map shifted by 5 m counts
    # twice: the calibration mistakes it for a crooked camera, and on a leg flown the other way
    # corrects in the wrong direction. That makes 18 m, rounded up.
    floor_m: float = 20.0
    recent_fix_m: float = 300.0  # flying further than this without a fix is coasting
    confirm_fixes: int = 3  # accepted fixes needed to end an alarm

    # The terms. Separation decides the level only while the current position is wrong, which is
    # uncommon in itself, so each term is taken at two standard deviations and not three.
    step_sigma_m: float = 5.0  # per axis, for odometry that reports no variance of its own
    turn_deg: float = 30.0  # a heading this far from the leg's first one starts a new leg
    leg_fixes: int = 5  # the fewest whose median survives two false ones
    leg_memory: int = 15  # the median looks back this many fixes, about 1.5 km
    # Doubt before that. Flight x01's compass is 11 to 14 degrees off whenever it flies north,
    # so the 10 degrees that were enough for flight 03 are not enough.
    wide_deg: float = 15.0
    wander_deg: float = 1.0  # how far the bias may stray from the median within a leg
    rotation_sigma_deg: float = 1.0  # least spread of one measurement, however well they agree
    scale_share: float = 0.02  # doubt before leg_fixes: 9 m of height at 466 m, from weather
    scale_wander: float = 0.01  # the ground rising or falling by 5 m under the aircraft
    scale_sigma: float = 0.01  # least spread of one measurement, as for rotation
    # A larger error than this, 23 m of height, is more likely a fault than a bias. It is not
    # corrected, and the doubt becomes this wide.
    scale_limit: float = 0.05

    # terms_ground: the change of scale between two frames in a row. A camera that is not mounted
    # quite straight shows the same small change at every step, so the median is taken off. It is
    # learned only where the map matched, or a long climb of the ground would come to look usual.
    zoom_memory: int = 60  # over 4 km, so a hill that still matches does not change the median
    zoom_fewest: int = 15
    zoom_sigma: float = 0.001  # least spread of one change
    # The usual change differs between legs by about a third of one step's spread, on flights 03
    # and x01. That part does not cancel, so its square grows with the square of the steps.
    zoom_shared: float = 0.1
    zoom_missing: float = 0.01  # doubt for a step that shows no change: 5 m of ground at 466 m
    zoom_fixes: int = 3  # matches whose scale is carried on; the median survives a false one

    # Ideas for winning back availability. Off by default, to be judged one at a time.
    fit_growth: bool = False  # flat only: learn odometry's bias and spread in flight
    model_runs: bool = False  # track the chance of being inside a run of false fixes
    independent_exit: bool = False  # forget old positions after evidence from separate ground
    parallel_filters: bool = False  # compare with filters that each ignored some fixes

    # fit_growth
    fit_samples: int = 60  # how many recent comparisons to keep
    fit_least: int = 15  # with fewer than this, growth_share is used
    fit_quantile: float = 0.95
    fit_smallest: float = 0.005
    fit_limits: tuple[float, float] = (10.0, 0.05)  # believable degrees and scale error
    # model_runs, all per fix. Guesses until they can be counted on real false fixes.
    run_enter: float = 0.01  # chance that a false run starts
    run_leave: float = 0.1  # chance that it ends, so runs last about ten fixes
    run_area_m2: float = 4000.0**2  # where a false fix may land
    fix_sigma_m: float = 15.0  # standard deviation of a correct fix, per axis
    # independent_exit
    footprint_m: float = 550.0  # a frame's diagonal: fixes this far apart share no ground
    independent_m: float = 1500.0  # should be longer than any believable false run


@dataclass(frozen=True)
class Report:
    level_m: float
    state: State
    reason: str  # which bound or rule set the level


@dataclass(frozen=True)
class _Anchor:
    """A past position, with the odometry totals at that moment."""

    position: np.ndarray
    radius: float
    moved: np.ndarray  # sum of odometry steps so far
    flown: float  # distance so far
    failures: int  # odometry failures so far for which the caller had no guess
    variance: float  # sum of the steps' variances so far, per axis, guessed steps included
    guessed: float  # the part of it that comes from guessed steps
    leg: int
    strayed: float = 0.0  # terms_ground: error so far from ground that rose or fell
    trusted: bool = True


def _spread(values: Sequence[float]) -> float:
    """Standard deviation, ignoring a few wild values.

    1.48 times the median distance from the median is the standard deviation of a Gaussian.
    """
    return 1.48 * float(np.median(np.abs(np.array(values) - np.median(values))))


def _steady(
    values: Sequence[float], least_spread: float, settings: MonitorSettings
) -> tuple[float, float] | None:
    """(median, its error at two standard deviations), or None with too few values."""
    if len(values) < settings.leg_fixes:
        return None
    middle = float(np.median(values))
    spread = max(_spread(values), least_spread)
    # The median of n values has a standard deviation of 1.25 / sqrt(n) times theirs.
    return middle, 2 * 1.25 * spread / float(np.sqrt(len(values)))


class _Leg:
    """A stretch flown in one direction, over which the compass bias is taken as steady."""

    def __init__(self, heading_deg: float, start: np.ndarray, settings: MonitorSettings) -> None:
        self._s = settings
        self.heading_deg = heading_deg
        self.start = start  # sum of odometry steps before this leg
        self.rotations: deque[float] = deque(maxlen=settings.leg_memory)

    def spread_deg(self) -> float:
        """Standard deviation of one rotation around the bias."""
        s = self._s
        if len(self.rotations) < s.leg_fixes:
            return s.rotation_sigma_deg
        return max(_spread(self.rotations), s.rotation_sigma_deg)

    def bias(self) -> tuple[float, float]:
        """(heading bias, doubt about it) in radians, positive clockwise."""
        s = self._s
        found = _steady(self.rotations, s.rotation_sigma_deg, s)
        if found is None:
            return 0.0, np.radians(s.wide_deg)
        bias, doubt = found[0], s.wander_deg + found[1]
        if abs(bias) <= s.wide_deg:
            return np.radians(bias), np.radians(min(doubt, s.wide_deg))
        # More than a compass is believed to be off. It may still be true, so it counts as doubt.
        return 0.0, np.radians(abs(bias) + doubt)


class _Ground:
    """How wrong the scale of odometry may have become since the map last measured it.

    zoom is how much a frame has to be enlarged to lie on the one before it, both already scaled
    for the recorded height. Ground that comes closer looks larger, so zoom drops below 1, and so
    does the scale that a map match would find. Each recent match is carried to the present by the
    zooms since then, and the median of those answers is the scale now.
    """

    def __init__(self, settings: MonitorSettings) -> None:
        self._s = settings
        self._usual: deque[float] = deque(maxlen=settings.zoom_memory)  # logarithms, like all here
        self._matches: deque[tuple[float, float, int, int]] = deque(maxlen=settings.zoom_fixes)
        self._total, self._seen, self._unseen = 0.0, 0, 0  # sum of zooms, steps with and without
        self._latest: float | None = None

    def _with(self, zoom: float | None, turned: bool) -> tuple[float, int, int, float | None]:
        """The totals with one more step. Across a turn the camera's own tilt changes sides."""
        if zoom is None or turned or not (np.isfinite(zoom) and zoom > 0):
            return self._total, self._seen, self._unseen + 1, None
        change = float(np.log(zoom))
        return self._total + change, self._seen + 1, self._unseen, change

    def doubt(self, zoom: float | None, turned: bool, stretch: float) -> float:
        """Share by which the step that ends here may be off, if odometry is scaled by stretch."""
        s = self._s
        if len(self._matches) < s.zoom_fixes:
            return s.scale_limit
        total, seen, unseen, _ = self._with(zoom, turned)
        middle = self._matches[len(self._matches) // 2]
        steps, blind = seen - middle[2], unseen - middle[3]
        if len(self._usual) < s.zoom_fewest:
            usual, spread, steps, blind = 0.0, 0.0, 0, steps + blind
            scales = [match[0] for match in self._matches]
        else:
            usual, spread = float(np.median(self._usual)), max(_spread(self._usual), s.zoom_sigma)
            scales = [
                scale + (total - before) - usual * (seen - then)
                for scale, before, then, _ in self._matches
            ]
        off = abs(float(np.median(scales)) - float(np.log(stretch)))
        error = 2 * spread * float(np.sqrt(steps + s.zoom_shared * steps**2))
        # A step doubted by its whole length says nothing any more. Without this end, one wild
        # zoom could make the doubt infinite, and no later comparison would be a number.
        return min(float(np.expm1(off + error + s.zoom_missing * blind)), 1.0)

    def add(self, zoom: float | None, turned: bool) -> None:
        self._total, self._seen, self._unseen, self._latest = self._with(zoom, turned)

    def match(self, scale: float) -> None:
        """A map match at the present frame, which measured this scale."""
        if self._latest is not None:
            self._usual.append(self._latest)
        self._matches.append((float(np.log(scale)), self._total, self._seen, self._unseen))


class _GrowthFit:
    """Learns how odometry differs from the filter's own path: a steady part and a spread.

    Treat each displacement as a complex number, east + i north. Dividing the filter's by
    odometry's gives one number holding the turn (its angle) and the stretch (its length).
    The median of recent ones is the steady bias, which is corrected. What is left varies, and
    a high quantile of it becomes the growth share.

    A false run enters the samples as extra spread, which errs on the safe side.
    """

    def __init__(self, settings: MonitorSettings) -> None:
        self._s = settings
        self._samples: deque[complex] = deque(maxlen=settings.fit_samples)
        self.bias = 1 + 0j
        self.share = settings.growth_share

    def add(self, by_filter: np.ndarray, by_odometry: np.ndarray) -> None:
        self._samples.append(complex(*by_filter) / complex(*by_odometry))
        if len(self._samples) < self._s.fit_least:
            return
        ratios = np.array(self._samples)
        middle = complex(np.median(ratios.real), np.median(ratios.imag))
        # A larger "bias" than a compass or height error could cause is more likely a fault,
        # and correcting for a fault would hide it.
        turn, stretch = np.radians(self._s.fit_limits[0]), self._s.fit_limits[1]
        size = np.clip(abs(middle), 1 - stretch, 1 + stretch)
        self.bias = size * np.exp(1j * np.clip(np.angle(middle), -turn, turn))
        spread = np.quantile(np.abs(ratios - self.bias), self._s.fit_quantile)
        self.share = max(float(spread), self._s.fit_smallest)

    def carry(self, moved: np.ndarray) -> np.ndarray:
        """A displacement measured by odometry, with the steady bias removed."""
        turned = self.bias * complex(*moved)
        return np.array([turned.real, turned.imag])


class _RunModel:
    """The chance that the current fixes belong to a run of false ones (a hidden state).

    Treating fixes as independent is what fools a filter: ten agreeing false fixes look like
    ten confirmations. Here the state persists from fix to fix, so agreement with the previous
    fix says only that nothing changed. What carries information is a jump that odometry did
    not see. From a true state it most likely means a run began, from a false one that it ended.
    """

    def __init__(self, settings: MonitorSettings) -> None:
        self._s = settings
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self.chance = 0.5  # nothing is known about the first fix

    def add(self, fix: np.ndarray, moved: np.ndarray, growth_m: float) -> None:
        s = self._s
        if self._last is not None:
            jump = np.linalg.norm(fix - self._last[0] - (moved - self._last[1]))
            variance = 2 * s.fix_sigma_m**2 + growth_m**2
            same = np.exp(-(jump**2) / (2 * variance)) / (2 * np.pi * variance)
            new = 1 / s.run_area_m2
            true = (1 - self.chance) * (1 - s.run_enter) * same + self.chance * s.run_leave * new
            # A false run can also be replaced by another one straight away.
            false = (1 - self.chance) * s.run_enter * new
            false += self.chance * ((1 - s.run_leave) * same + s.run_enter * new)
            self.chance = float(false / (true + false))
        self._last = (fix, moved)


class Monitor:
    """Call step() once per frame, in order."""

    def __init__(self, settings: MonitorSettings = MonitorSettings()) -> None:
        if not settings.windows_m or min(settings.windows_m) <= 0:
            raise ValueError("at least one positive window is needed")
        if settings.fit_growth and settings.growth != "flat":
            raise ValueError("fit_growth learns the flat share, so it needs growth='flat'")
        self.settings = settings
        self._anchors: deque[_Anchor] = deque()
        self._moved, self._flown, self._failures = np.zeros(2), 0.0, 0
        self._last_step, self._variance, self._guessed = np.zeros(2), 0.0, 0.0
        self._legs: dict[int, _Leg] = {}  # by number, only those the anchors still need
        self._leg = 0
        self._scales: deque[float] = deque(maxlen=settings.leg_memory)
        self._ground = _Ground(settings) if settings.growth == "terms_ground" else None
        self._strayed = 0.0
        self._level, self._reason = np.inf, "no position"
        self._alarm = True  # until the first position is confirmed
        self._confirmed = 0
        self._witness: _Anchor | None = None  # the last position before a contradiction
        self._fix_flown = 0.0
        self._growth = _GrowthFit(settings)
        self._runs = _RunModel(settings)
        # For independent_exit: where the present stretch of agreement began, how many fixes
        # on separate ground it holds, and where the last of those was.
        self._fresh: _Anchor | None = None
        self._separate, self._separate_flown = 0, 0.0

    def step(
        self,
        position: Sequence[float],
        radius_m: float,
        motion: Sequence[float],
        motion_ok: bool,
        fixed: bool,
        fix: Sequence[float] | None = None,
        others: Sequence[tuple[Sequence[float], float]] = (),
        variance: Sequence[float] | None = None,
        heading_deg: float | None = None,
        rotation_deg: float | None = None,
        scale: float | None = None,
        zoom: float | None = None,
    ) -> Report:
        """Judge one frame.

        position and radius_m are the navigator's estimate and 99% radius (nan and inf if it
        has none), motion is the odometry since the previous frame, and fixed says whether a
        map fix was accepted. Where odometry failed, motion_ok is False and motion may hold a
        best guess; variance must then say how far off that guess may be. Without a variance
        the last step is repeated instead. model_runs also needs the fix itself.
        parallel_filters needs others: the (position, radius) of each filter that ignored some
        of the fixes.

        growth by terms needs heading_deg, the compass heading odometry was computed with. It
        also uses variance, the (east, north) noise of this step, and what this frame's fix
        still needed: rotation_deg (true heading = heading_deg + rotation_deg) and scale (true
        motion = scale * odometry). terms_ground uses zoom as well, the change of scale that
        odometry saw between the last frame and this one (see _Ground).
        """
        s = self.settings
        moved, added, guessed, unknown = self._read(motion, motion_ok, variance)
        if s.growth != "flat":
            turned = self._turned(heading_deg)
            if self._ground is not None:
                if motion_ok and not unknown:
                    self._strayed += self._astray(moved, zoom, turned)
                self._ground.add(zoom if motion_ok else None, turned)
            if turned:
                self._leg += bool(self._legs)
                self._legs[self._leg] = _Leg(float(heading_deg), self._moved, s)
        self._last_step = moved
        self._variance += added + self._wobble(moved, self._legs.get(self._leg))
        self._guessed += guessed
        self._failures += unknown
        self._moved = self._moved + moved
        self._flown += float(np.linalg.norm(moved))

        position = np.asarray(position, float)
        if not (np.isfinite(position).all() and np.isfinite(radius_m)):
            self._level, self._reason = np.inf, "no position"
            self._alarm, self._confirmed = True, 0
            return Report(self._level, State.LOST, self._reason)

        if fixed:
            if s.model_runs:
                if fix is None:
                    raise ValueError("model_runs needs the position of each accepted fix")
                growth_m = s.growth_share * (self._flown - self._fix_flown)
                self._runs.add(np.asarray(fix, float), self._moved, growth_m)
            self._fix_flown = self._flown
            if self._legs and rotation_deg is not None and np.isfinite(rotation_deg):
                self._legs[self._leg].rotations.append(float(rotation_deg))
            measured = scale is not None and np.isfinite(scale) and scale > 0
            if measured:
                self._scales.append(float(scale))
            if self._ground is not None:
                # A match that reports no scale still says that the assumed one was good enough.
                self._ground.match(float(scale) if measured else self._scale()[0])

        now = _Anchor(
            position,
            max(float(radius_m), s.floor_m),
            self._moved,
            self._flown,
            self._failures,
            self._variance,
            self._guessed,
            self._leg,
            self._strayed,
            trusted=not s.model_runs or self._runs.chance <= 0.5,
        )
        bounds = [(float(radius_m), "filter"), (s.floor_m, "floor")]
        if s.parallel_filters:
            # A filter that ignored the false fixes stays right, and this gap exposes the rest.
            for number, (other, other_radius) in enumerate(others):
                gap = float(np.linalg.norm(position - np.asarray(other, float)))
                bound = gap + float(other_radius) if np.isfinite(gap) else np.inf
                bounds.append((bound, f"parallel filter {number}"))
        else:
            if s.independent_exit and self._alarm:
                self._forget_if_confirmed(now, fixed)
            if s.witness:
                bounds += self._testimony(now)
            bounds += self._separation(position)
        self._remember(now, fixed)
        return self._decide(*max(bounds), fixed)

    def ahead(
        self,
        motion: Sequence[float],
        motion_ok: bool,
        variance: Sequence[float] | None = None,
        heading_deg: float | None = None,
        zoom: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """(displacement, how wrong it may be) of the next step, before step() judges it.

        By the same growth model, so that a search for the next fix covers what the monitor
        would allow. The arguments are those that step() will get. Nothing is judged here.
        """
        s = self.settings
        moved, added, guessed, unknown = self._read(motion, motion_ok, variance)
        missing = s.missing_step_m * unknown
        if s.growth == "flat":
            distance = float(np.linalg.norm(moved))
            growth = self._growth.share * distance + 2 * float(np.sqrt(guessed)) + missing
            return self._growth.carry(moved), growth
        turned = self._turned(heading_deg)
        leg = _Leg(float(heading_deg), self._moved, s) if turned else self._legs[self._leg]
        watched = self._ground is not None and motion_ok and not unknown
        astray = self._astray(moved, zoom, turned) if watched else 0.0
        return self._by_terms([(moved, leg)], added + self._wobble(moved, leg), missing, astray)

    def _read(
        self, motion: Sequence[float], motion_ok: bool, variance: Sequence[float] | None
    ) -> tuple[np.ndarray, float, float, int]:
        """(step, its variance, the part of that from guessing, 1 if nothing is known of it)."""
        added = self.settings.step_sigma_m**2 if variance is None else float(np.max(variance))
        # A nan in either would hide every gap from here on, so such a step counts as unknown.
        finite = bool(np.isfinite(motion).all() and np.isfinite(added))
        if finite and motion_ok:
            return np.asarray(motion, float), added, 0.0, 0
        if finite and variance is not None:
            return np.asarray(motion, float), added, added, 0
        return self._last_step, 0.0, 0.0, 1

    def _wobble(self, step: np.ndarray, leg: _Leg | None) -> float:
        """Variance of a step from the compass wobbling around its bias, new at every frame."""
        if leg is None:  # growth="flat" keeps no legs
            return 0.0
        return float(step @ step) * float(np.sin(np.radians(leg.spread_deg()))) ** 2

    def _turned(self, heading_deg: float | None) -> bool:
        """Whether this heading starts a new leg."""
        if heading_deg is None or not np.isfinite(heading_deg):
            raise ValueError("growth by terms needs the recorded heading at every step")
        if not self._legs:
            return True
        change = heading_deg - self._legs[self._leg].heading_deg
        return abs((change + 180) % 360 - 180) > self.settings.turn_deg

    def _scale(self) -> tuple[float, float]:
        """(what to multiply odometry by, doubt about it)."""
        s = self.settings
        found = _steady(self._scales, s.scale_sigma, s)
        if found is None:
            return 1.0, s.scale_share
        if abs(found[0] - 1) > s.scale_limit:
            return 1.0, s.scale_limit
        return found[0], min(s.scale_wander + found[1], s.scale_share)

    def _astray(self, step: np.ndarray, zoom: float | None, turned: bool) -> float:
        """Metres by which ground that rose or fell may spoil this step, beyond the usual doubt.

        The steps of one climb all err the same way, so these metres are simply added up.
        """
        stretch, doubt = self._scale()
        beyond = self._ground.doubt(zoom, turned, stretch) - doubt
        return max(beyond, 0.0) * float(np.linalg.norm(step))

    def _since(self, old: _Anchor) -> tuple[np.ndarray, float]:
        """(displacement by odometry since old, how wrong that may be)."""
        s = self.settings
        missing = s.missing_step_m * (self._failures - old.failures)
        if s.growth == "flat":
            carried = self._growth.carry(self._moved - old.moved)
            guessed = 2 * float(np.sqrt(max(self._guessed - old.guessed, 0.0)))
            return carried, self._growth.share * (self._flown - old.flown) + guessed + missing
        parts = []
        for number in range(old.leg, self._leg + 1):
            start = old.moved if number == old.leg else self._legs[number].start
            end = self._legs[number + 1].start if number < self._leg else self._moved
            parts.append((end - start, self._legs[number]))
        astray = self._strayed - old.strayed
        return self._by_terms(parts, self._variance - old.variance, missing, astray)

    def _by_terms(
        self, parts: list[tuple[np.ndarray, _Leg]], variance: float, missing: float, astray: float
    ) -> tuple[np.ndarray, float]:
        """_since for displacements split by leg, with the summed variance of their steps."""
        stretch, scale_doubt = self._scale()
        carried, turned, stretched, linked = np.zeros(2), 0.0, 0.0, astray
        for (east, north), leg in parts:
            bias, doubt = leg.bias()
            cos, sin = np.cos(bias), np.sin(bias)
            carried += (cos * east + sin * north, cos * north - sin * east)  # clockwise
            length = float(np.hypot(east, north))
            turned += np.tan(doubt) * length
            stretched += scale_doubt * length
            linked += np.hypot(np.tan(doubt), scale_doubt) * length  # sideways and along
        noise = 2 * np.sqrt(max(variance, 0.0))
        if self.settings.growth == "terms":
            together = noise + turned + stretched
        else:
            together = np.hypot(noise, linked)
        return stretch * carried, float(together + missing)

    def _compare(self, position: np.ndarray, old: _Anchor) -> tuple[float, float]:
        """(gap between position and the old one carried here, how wrong the carried one may be)."""
        carried, growth = self._since(old)
        gap = float(np.linalg.norm(position - old.position - carried))
        if self.settings.growth in ("terms_root", "terms_ground"):
            return gap, float(np.hypot(old.radius, growth))
        return gap, old.radius + growth

    def _bound(self, position: np.ndarray, old: _Anchor) -> float:
        """Largest error of position if the old one was right to within its radius."""
        return sum(self._compare(position, old))

    def _testimony(self, now: _Anchor) -> list[tuple[float, str]]:
        """The bound from a witness, if there is one. Calls one when positions contradict."""
        s = self.settings
        if self._witness is None:
            for window in (*sorted(s.windows_m), s.check_m):
                back = [a for a in self._anchors if self._flown - a.flown >= window]
                if back:
                    gap, allowed = self._compare(now.position, back[-1])
                    if gap > allowed + now.radius:  # both cannot be right
                        self._witness = back[-1]
                        break
        witness = self._witness
        if witness is None:
            return []
        gap, allowed = self._compare(now.position, witness)
        if gap <= allowed + now.radius:
            # On the old track again. The positions in between are the ones that were wrong, and
            # comparing with them would keep the alarm on for no reason.
            kept = [a for a in self._anchors if a.flown <= witness.flown]
            self._anchors, self._witness = deque(kept or [witness]), None
            return []
        if self._flown - witness.flown > s.witness_m:
            self._witness = None
            return []
        return [(gap + allowed, "witness")]

    def _separation(self, position: np.ndarray) -> list[tuple[float, str]]:
        usable = [a for a in self._anchors if a.trusted] or list(self._anchors)
        if not usable:
            return []
        bounds = []
        for window in self.settings.windows_m:
            # The newest one at least this far back, or the oldest there is early on.
            back = [a for a in usable if self._flown - a.flown >= window]
            old = back[-1] if back else usable[0]
            bounds.append((self._bound(position, old), f"separation {window:.0f} m"))
        if self.settings.model_runs and self._runs.chance > 0.5:
            # Probably inside a false run, so also ask the last position from before it.
            bounds.append((self._bound(position, usable[-1]), "separation, false run"))
        return bounds

    def _remember(self, now: _Anchor, fixed: bool) -> None:
        s, longest = self.settings, max(*self.settings.windows_m, self.settings.check_m)
        if s.fit_growth and fixed:
            back = [a for a in self._anchors if self._flown - a.flown >= longest]
            # Near a turn-around the net displacement is short and the ratio means little.
            if back and np.linalg.norm(self._moved - back[-1].moved) > longest / 2:
                old = back[-1]
                self._growth.add(now.position - old.position, self._moved - old.moved)
        # A position that odometry alone has carried here cannot be a witness about odometry.
        supported = fixed or s.growth != "terms_ground"
        # Spacing positions out keeps memory fixed even when hovering.
        spaced = not self._anchors or self._flown - self._anchors[-1].flown >= longest / 200
        if supported and spaced:
            self._anchors.append(now)
        # model_runs may have to reach past a false run for a trusted position.
        keep = longest * (2 if s.model_runs else 1)
        while len(self._anchors) > 1 and self._flown - self._anchors[1].flown >= keep:
            self._anchors.popleft()
        held = [a.leg for a in (*list(self._anchors)[:1], self._fresh, self._witness) if a]
        oldest = min(held, default=self._leg)
        for number in [n for n in self._legs if n < oldest]:
            del self._legs[number]

    def _forget_if_confirmed(self, now: _Anchor, fixed: bool) -> None:
        """Drop positions from before an alarm once fixes on separate ground agree.

        After a false run ends, windows still reach back into it and hold the level up.
        Agreement over ground that no two fixes share, for longer than a false run should
        last, is evidence enough to drop those positions. A still longer run would fool this.
        """
        s, start = self.settings, self._fresh
        if start is not None:
            # _bound adds start.radius and growth to the gap, so twice them is the allowance.
            allowed = 2 * (start.radius + self._since(start)[1])
            allowed += now.radius
            lost_track = self._failures > start.failures
            if lost_track or self._bound(now.position, start) > allowed:
                start = self._fresh = None
        if start is None:
            if fixed:
                self._fresh, self._separate, self._separate_flown = now, 1, self._flown
            return
        if fixed and self._flown - self._separate_flown >= s.footprint_m:
            self._separate, self._separate_flown = self._separate + 1, self._flown
        if self._separate >= s.confirm_fixes and self._flown - start.flown >= s.independent_m:
            while self._anchors and self._anchors[0].flown < start.flown:
                self._anchors.popleft()

    def _decide(self, level: float, reason: str, fixed: bool) -> Report:
        s = self.settings
        within = level <= s.alert_limit_m
        if not fixed and level < self._level:
            level, reason = self._level, self._reason
        if not within:
            self._alarm, self._confirmed, state = True, 0, State.LOST
        elif self._alarm:
            # Usable by the numbers, but not yet to be believed. A frame without a fix neither
            # confirms the recovery nor speaks against it.
            self._confirmed += fixed
            if fixed and self._confirmed >= s.confirm_fixes:
                self._alarm, self._fresh, state = False, None, State.NOMINAL
            else:
                level, reason = self._level, "unconfirmed recovery"
                state = State.RECOVERING if self._confirmed else State.LOST
        else:
            coasting = self._flown - self._fix_flown > s.recent_fix_m
            state = State.COASTING if coasting else State.NOMINAL
        self._level, self._reason = level, reason
        return Report(level, state, reason)


def excluded(
    flown_m: np.ndarray, number: int, groups: int = 4, block_m: float = 1500.0
) -> np.ndarray:
    """Which frames' fixes parallel filter `number` of `groups` must ignore (a mask).

    The flight is cut into blocks of block_m, and each filter ignores two neighbouring blocks
    in every `groups`, then takes fixes again. Ignoring two means that any false run no longer
    than one block falls wholly inside the part that some filter ignored.
    """
    if groups < 3 or not 0 <= number < groups:
        raise ValueError("need at least three groups and a number below that")
    block = (np.asarray(flown_m) // block_m).astype(int)
    return (block - number) % groups < 2


def run_monitor(
    positions: np.ndarray,
    radii_m: np.ndarray,
    motions: np.ndarray,
    motions_ok: np.ndarray,
    fixed: np.ndarray,
    settings: MonitorSettings = MonitorSettings(),
    fixes: np.ndarray | None = None,
    others: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    variances: np.ndarray | None = None,
    headings_deg: np.ndarray | None = None,
    rotations_deg: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    zooms: np.ndarray | None = None,
) -> tuple[np.ndarray, list[State], list[str]]:
    """(levels, states, reasons) for a whole recorded flight, one entry per frame.

    others holds one (positions, radii) pair per parallel filter. variances is (frames, 2).
    rotations_deg and scales are nan where a frame has no fix, zooms where odometry saw none.
    """
    monitor = Monitor(settings)
    reports = [
        monitor.step(
            positions[k],
            radii_m[k],
            motions[k],
            bool(motions_ok[k]),
            bool(fixed[k]),
            fixes[k] if fixes is not None and fixed[k] else None,
            [(where[k], radius[k]) for where, radius in others],
            None if variances is None else variances[k],
            None if headings_deg is None else headings_deg[k],
            None if rotations_deg is None else rotations_deg[k],
            None if scales is None else scales[k],
            None if zooms is None else zooms[k],
        )
        for k in range(len(positions))
    ]
    levels = np.array([report.level_m for report in reports])
    return levels, [report.state for report in reports], [report.reason for report in reports]
