"""Scoring a navigation run: how often was it dangerously wrong without saying so?

Four quantities, all per frame:

    PE  position error, the distance from the estimate to the truth
    PL  protection level, the radius the system claims contains the truth
    AL  alert limit, the largest error the mission tolerates
    an alarm is PL > AL: the system says it cannot promise to be within the limit

and three rates built from them:

    MI            PE > PL              the claim was false
    HMI           PE > AL and PL <= AL the claim was false, it mattered, and nobody was told
    availability  PL <= AL             the system offered a usable position

HMI and availability are only meaningful together: always alarming gives a perfect HMI and a
useless system. No function here returns one without the other.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

ALERT_LIMITS_M = (50.0, 100.0, 200.0)


@dataclass(frozen=True)
class Run:
    """One flight, or one stretch of it. All arrays have one entry per frame.

    A frame where the system offered no position has PL = inf and PE = nan. It counts as
    unavailable, never as an error: saying "I do not know" is honest. Leaving such frames out
    would flatter the result, so they must be present.
    """

    error_m: np.ndarray
    protection_m: np.ndarray
    t_s: np.ndarray
    distance_m: np.ndarray  # flown since the start, so it never decreases

    def __post_init__(self) -> None:
        for name in ("error_m", "protection_m", "t_s", "distance_m"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), float))
        if len({a.shape for a in vars(self).values()}) != 1 or self.error_m.ndim != 1:
            raise ValueError("all four arrays must be one-dimensional and equally long")
        if len(self.error_m) == 0:
            raise ValueError("a run needs at least one frame")
        if np.isnan(self.protection_m).any():
            raise ValueError("protection level is nan; use inf where nothing is promised")
        if (np.isnan(self.error_m) & np.isfinite(self.protection_m)).any():
            raise ValueError("a frame promises a protection level but has no position error")
        if (np.diff(self.t_s) < 0).any() or (np.diff(self.distance_m) < 0).any():
            raise ValueError("time and distance flown must never decrease")

    def __len__(self) -> int:
        return len(self.error_m)

    def split(self, length_m: float) -> list["Run"]:
        """Consecutive stretches of about length_m flown. A short remainder joins the last."""
        flown = self.distance_m - self.distance_m[0]
        count = max(1, int(flown[-1] // length_m))
        part = np.minimum(flown // length_m, count - 1)
        return [Run(*(a[part == i] for a in vars(self).values())) for i in np.unique(part)]


@dataclass(frozen=True)
class Event:
    """One stretch of frames with PE > AL, from the first such frame until PE is back inside.

    alerted     an alarm was on at some point before the error was back inside the limit
    alert_s/_m  time and distance from the first bad frame to the first alarm, 0 if the alarm
                was already on. If alerted is False these are how long the danger went unannounced
    cut_short   the flight ended first, so an unalerted event lasted at least that long

    Times are measured between frames, so they are only as fine as the frame spacing.
    """

    start: int
    alerted: bool
    alert_s: float
    alert_m: float
    cut_short: bool


def events(run: Run, alert_limit_m: float) -> list[Event]:
    alarm = run.protection_m > alert_limit_m
    # nan compares false both ways: a frame without a position neither starts nor ends an event.
    outside, inside = run.error_m > alert_limit_m, run.error_m <= alert_limit_m
    found, frame, last = [], 0, len(run) - 1
    while frame <= last:
        if not outside[frame]:
            frame += 1
            continue
        start = frame
        while frame <= last and not inside[frame]:
            frame += 1
        alarms = np.flatnonzero(alarm[start:frame])
        cut_short = frame > last
        until = start + alarms[0] if len(alarms) else min(frame, last)
        found.append(
            Event(
                start=start,
                alerted=len(alarms) > 0,
                alert_s=float(run.t_s[until] - run.t_s[start]),
                alert_m=float(run.distance_m[until] - run.distance_m[start]),
                cut_short=cut_short,
            )
        )
    return found


def _counts(runs: Sequence[Run], alert_limit_m: float, factor: float = 1.0) -> np.ndarray:
    """(frames, MI frames, HMI frames, available frames) for each run."""
    rows = []
    for run in runs:
        level = run.protection_m * factor
        available = level <= alert_limit_m
        hazardous = (run.error_m > alert_limit_m) & available
        rows.append((len(run), (run.error_m > level).sum(), hazardous.sum(), available.sum()))
    return np.array(rows, float)


def _percent(counts: np.ndarray) -> np.ndarray:
    """Pooled (MI, HMI, availability) in percent; blocks are on the second-to-last axis."""
    total = counts.sum(axis=-2)
    return 100 * total[..., 1:] / total[..., :1]


def bootstrap(
    blocks: Sequence[Run],
    alert_limit_m: float,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> np.ndarray:
    """Confidence intervals, as rows (low, high) by columns (MI, HMI, availability), in percent.

    Neighbouring frames share ground, light and filter state, so a thousand frames are nowhere
    near a thousand independent trials, and resampling frames would give intervals far too
    narrow. Whole blocks (flights or long stretches) are drawn with replacement instead: each
    bad run of frames then comes along whole or not at all.

    One block says nothing about how blocks vary, so its interval is nan. Below about ten
    blocks, treat the interval as a rough guide that is probably too narrow.
    """
    if len(blocks) < 2:
        return np.full((2, 3), np.nan)
    counts = _counts(blocks, alert_limit_m)
    draws = np.random.default_rng(seed).integers(0, len(blocks), (samples, len(blocks)))
    tail = 50 * (1 - confidence)
    return np.percentile(_percent(counts[draws]), [tail, 100 - tail], axis=0)


def zero_failure_bound(blocks: int, confidence: float = 0.95) -> float:
    """Highest failure probability per block still plausible after `blocks` clean ones.

    If the true probability were p, a clean record would happen (1 - p)^N of the time. Setting
    that to 5% and solving for p gives about 3 / N. A bootstrap cannot say this: resampling a
    record without failures only ever gives zero, which looks like certainty and is not.
    """
    if blocks < 1:
        raise ValueError("need at least one block")
    return 1 - (1 - confidence) ** (1 / blocks)


def evaluate(
    flights: Sequence[Run],
    alert_limits_m: Sequence[float] = ALERT_LIMITS_M,
    segment_m: float | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per alert limit.

    Rates pool every frame. Intervals resample flights, or stretches of segment_m when that is
    given; it should be much longer than a typical bad run. Events are always found on whole
    flights, so that a segment edge cannot cut one in two.

    alert_median_s covers alerted events only, and an event that never raised an alarm has no
    time to average. So read it next to missed_events and longest_silent_s, the longest
    wait for an alarm over all events, missed ones included.
    """
    blocks = [b for f in flights for b in (f.split(segment_m) if segment_m else [f])]
    rows = []
    for limit in alert_limits_m:
        counts = _counts(blocks, limit)
        rate, (low, high) = _percent(counts), bootstrap(blocks, limit, seed=seed)
        found = [event for flight in flights for event in events(flight, limit)]
        alerted = [event.alert_s for event in found if event.alerted]
        bad_blocks = int((counts[:, 2] > 0).sum())
        rows.append(
            {
                "alert_limit_m": limit,
                "frames": int(counts[:, 0].sum()),
                "blocks": len(blocks),
                "hmi_pct": rate[1],
                "hmi_low_pct": low[1],
                "hmi_high_pct": high[1],
                "availability_pct": rate[2],
                "availability_low_pct": low[2],
                "availability_high_pct": high[2],
                "mi_pct": rate[0],
                "blocks_with_hmi": bad_blocks,
                # Only defined for a clean record. Per block, so not comparable with hmi_pct.
                "clean_block_bound_pct": np.nan
                if bad_blocks
                else 100 * zero_failure_bound(len(blocks)),
                "error_events": len(found),
                "missed_events": len(found) - len(alerted),
                "alert_median_s": np.median(alerted) if alerted else np.nan,
                "longest_silent_s": max((e.alert_s for e in found), default=np.nan),
                "longest_silent_m": max((e.alert_m for e in found), default=np.nan),
            }
        )
    return pd.DataFrame(rows)


def tradeoff(
    flights: Sequence[Run], alert_limit_m: float, factors: np.ndarray | None = None
) -> pd.DataFrame:
    """HMI and availability as every protection level is multiplied by a common factor.

    Any method can buy a lower HMI by claiming less. Sweeping the factor traces what each one
    pays for it, so two methods can be compared at the same availability. Factor 1 is the
    method as it stands.
    """
    if factors is None:
        factors = np.geomspace(0.1, 10, 81)  # 81 points put factor 1 exactly in the middle
    rates = [_percent(_counts(flights, alert_limit_m, factor)) for factor in factors]
    return pd.DataFrame(
        {
            "factor": factors,
            "hmi_pct": [rate[1] for rate in rates],
            "availability_pct": [rate[2] for rate in rates],
        }
    )
