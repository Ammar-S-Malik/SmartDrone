"""Do two matchers put the same frame in the same place?

XFeat and ALIKED were trained separately, so a mistake one makes by chance is unlikely to be
repeated by the other at the same spot. Agreement is therefore evidence for a fix. It is not
proof: both look at the same two images, so ground that really does repeat (identical fields,
rows of houses) or a wrong map can fool both in the same way.

This file is plain NumPy; the matchers are run by scripts/cross_check_fixes.py.
"""

from dataclasses import dataclass

import numpy as np

from smartdrone.geo.frames import LocalFrame
from smartdrone.vision.verify import Fit


@dataclass(frozen=True)
class MapFit:
    """An accepted fit, placed on the map."""

    lat: float  # where the middle of the frame lands, not corrected for camera tilt
    lon: float
    scale: float
    rotation_deg: float


@dataclass(frozen=True)
class AgreementLimits:
    """How much two fits of the same ground may differ.

    Each limit allows about 10 m of difference on the ground. That is a third of the 30 m that
    makes a fix false, so two fits that agree are nearly always both right or both wrong. For
    rotation and scale it is measured at the frame's edge, about 200 m from its middle, where
    3 degrees moves a point 10 m and 5% moves it 10 m.

    Real agreement is much closer than this: on flight 03 (a development flight), matched at
    the true location, XFeat and ALIKED were typically half a metre apart.
    """

    distance_m: float = 10.0
    rotation_deg: float = 3.0
    scale_ratio: float = 1.05  # larger scale over smaller


@dataclass(frozen=True)
class CrossCheck:
    verdict: str  # "agree", "disagree", "one matcher only" or "no fit"
    distance_m: float = float("nan")
    rotation_deg: float = float("nan")
    scale_ratio: float = float("nan")

    @property
    def agree(self) -> bool:
        return self.verdict == "agree"


def on_map(fit: Fit, lat: float, lon: float, crop_px: int, m_per_px: float) -> MapFit | None:
    """Place a fit on the map, given the crop it was matched to. None if it was refused.

    (lat, lon) is the crop's centre.
    """
    if not fit.accepted:
        return None
    middle = (crop_px - 1) / 2
    east = (fit.centre[0] - middle) * m_per_px
    north = -(fit.centre[1] - middle) * m_per_px  # image rows run downwards
    return MapFit(*LocalFrame(lat, lon).to_latlon(east, north), fit.scale, fit.rotation_deg)


def distance_between(first: MapFit, second: MapFit) -> float:
    """Metres between two fits' positions."""
    return float(np.hypot(*LocalFrame(first.lat, first.lon).to_en(second.lat, second.lon)))


def cross_check(
    first: MapFit | None, second: MapFit | None, limits: AgreementLimits = AgreementLimits()
) -> CrossCheck:
    """Compare two matchers' fits of one frame. None stands for a matcher that found nothing.

    One missing fit is kept apart from disagreement. It means no second opinion, which is
    weaker evidence than agreement but does not speak against the fix as a clash does.
    """
    if first is None and second is None:
        return CrossCheck("no fit")
    if first is None or second is None:
        return CrossCheck("one matcher only")
    distance = distance_between(first, second)
    # The short way round, so that 359 and 1 degree are 2 apart.
    rotation = abs((first.rotation_deg - second.rotation_deg + 180) % 360 - 180)
    ratio = max(first.scale / second.scale, second.scale / first.scale)
    close = (
        distance <= limits.distance_m
        and rotation <= limits.rotation_deg
        and ratio <= limits.scale_ratio
    )
    return CrossCheck("agree" if close else "disagree", distance, rotation, ratio)
