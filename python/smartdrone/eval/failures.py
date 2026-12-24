"""Sorting a flight's frames into kinds of failure, and failures into runs.

For deciding what to improve next. Almost everything here needs ground truth, so navigation
code must never import this file.

Runs matter more than single frames. A filter coasts over one bad frame on odometry, but ten
in a row let drift build up, and ten false fixes that agree with each other look like the truth.
"""

from dataclasses import dataclass

import cv2
import numpy as np

HIT_M = 150.0  # a retrieved place this close to the truth can be matched
FALSE_FIX_M = 30.0
AGREE_M = 100.0  # false fixes whose errors differ by less than this support each other


def retrieval_outcome(distance_m: np.ndarray, hit_m: float = HIT_M) -> np.ndarray:
    """ "first", "lower" or "missed" per frame, from (frames, candidates) distances to the truth.

    "lower" means the right place was among the candidates, but not at the top.
    """
    hit = distance_m <= hit_m
    return np.where(hit[:, 0], "first", np.where(hit.any(axis=1), "lower", "missed"))


def fix_outcome(
    accepted: np.ndarray, error_m: np.ndarray, false_m: float = FALSE_FIX_M
) -> np.ndarray:
    """ "right", "false" or "refused" per frame. error_m may be nan where nothing was accepted."""
    return np.where(~accepted, "refused", np.where(error_m <= false_m, "right", "false"))


@dataclass(frozen=True)
class Run:
    """Consecutive failures: frames first to last, both included."""

    first: int
    last: int
    metres: float  # flown between the good frames on either side

    @property
    def frames(self) -> int:
        return self.last - self.first + 1


def failure_runs(failed: np.ndarray, flown_m: np.ndarray) -> list[Run]:
    """Every run of failures, longest first. flown_m is the distance flown up to each frame.

    The length in metres is what the aircraft must cover without help, so it reaches from the
    last good frame before the run to the first one after it, or to the end of the flight.
    """
    edges = np.flatnonzero(np.diff(np.r_[False, failed, False].astype(int)))
    runs = []
    for first, after in zip(edges[::2], edges[1::2], strict=True):
        start, end = max(first - 1, 0), min(after, len(failed) - 1)
        runs.append(Run(int(first), int(after - 1), float(flown_m[end] - flown_m[start])))
    return sorted(runs, key=lambda run: (-run.frames, run.first))


def longest_agreement(error_en: np.ndarray, within_m: float = AGREE_M) -> int:
    """Most fixes in a row that are wrong by nearly the same (east, north) error.

    These are the dangerous ones: to a filter, a steady error looks like a steady position.
    """
    if len(error_en) == 0:
        return 0
    steady = np.linalg.norm(np.diff(error_en, axis=0), axis=1) <= within_m
    best = count = 1
    for agrees in steady:
        count = count + 1 if agrees else 1
        best = max(best, count)
    return best


def flight_legs(heading_deg: np.ndarray, turn_deg: float = 40.0) -> np.ndarray:
    """Leg number per frame, from 1. A new leg starts where the heading jumps."""
    change = np.abs((np.diff(heading_deg) + 180) % 360 - 180)
    return 1 + np.r_[0, np.cumsum(change > turn_deg)]


@dataclass(frozen=True)
class Ground:
    texture: float  # typical local contrast, in grey levels
    water: float  # share of the frame that is smooth and not yellow
    field: float  # share that is yellow, as ripe crops and stubble are

    @property
    def kind(self) -> str:
        if self.water >= 0.35:
            return "water"
        if self.field >= 0.35:
            return "field"
        return "built-up" if self.texture >= 11 else "mixed"


def ground(image_bgr: np.ndarray) -> Ground:
    """Rough look at what a frame shows, from a small (about 500 pixels wide) colour image.

    The limits were set by eye on UAV-VisLoc flight 03, flown over ripe rice in October. In
    another season or place green fields would count as "mixed", so check before reusing them.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = (15, 15)
    variance = cv2.blur(gray * gray, size) - cv2.blur(gray, size) ** 2
    contrast = np.sqrt(np.maximum(variance, 0))
    # In Lab colour, b runs from blue to yellow and 128 is neutral.
    yellow = cv2.blur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[..., 2], size) >= 134
    return Ground(
        texture=float(np.median(contrast)),
        water=float((~yellow & (contrast < 3)).mean()),
        field=float(yellow.mean()),
    )
