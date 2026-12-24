"""An invented flight for testing the live loop: no camera, no real map, no network, no GPU.

The aircraft flies east on its first leg, turns round and flies back west, 90 m a frame. The
matcher's answer for each frame is written down beforehand, and is found only if the loop tries
a place near enough to it, as with real map crops.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from smartdrone.data.records import Odometry
from smartdrone.data.uav_visloc import Frame
from smartdrone.geo.frames import LocalFrame
from smartdrone.vision.search import Candidates

STEP_M = 90.0
FIRST_LEG = 14  # frames flown before the turn, all of them with GPS
MOUNT_M = 14.0  # the camera looks this far ahead of the aircraft
CROP_M = 300.0  # half the width of a map crop: how far from its middle a match can be found
ELSEWHERE = np.array([[2500.0, 2500.0], [-2500.0, 2500.0], [2500.0, -2500.0]])
NO_MOTION = Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)


def load_navigation():
    """scripts/run_navigation.py as a module.

    Importing it also imports the matchers, and those need PyTorch, which CI does not install.
    An empty stand-in is enough here because no test calls a real matcher.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(Path(__file__).parents[1] / "scripts")
        stand_in = SimpleNamespace(Matcher=object, load=None)
        patch.setitem(sys.modules, "smartdrone.vision.matchers", stand_in)
        import run_navigation

    return run_navigation


def headings(count: int) -> np.ndarray:
    return np.where(np.arange(count) < FIRST_LEG, 90.0, 270.0)


def true_path(count: int) -> np.ndarray:
    """(count, 2) metres east and north of the middle of the map."""
    steps = np.where(headings(count) == 90, STEP_M, -STEP_M)
    steps[0] = -700.0  # so the first leg is centred on the map
    return np.c_[np.cumsum(steps), np.full(count, 200.0)]


def frames(count: int) -> list[Frame]:
    return [
        Frame(k, 7.0 * k, Path(f"{k}.png"), 400.0, 0.0, 0.0, heading, heading)
        for k, heading in enumerate(headings(count))
    ]


class Front:
    """Takes the place of run_navigation.Live, with every answer written down beforehand."""

    def __init__(self, count: int, origin: LocalFrame) -> None:
        self._origin, self._steps = origin, np.diff(true_path(count), axis=0, prepend=np.nan)
        # Where the matcher finds each frame. Tests change this; nan means nowhere.
        ahead = np.c_[np.sin(np.radians(headings(count))), np.zeros(count)]
        self.found_at = true_path(count) + MOUNT_M * ahead
        self.blind: set[int] = set()  # frames whose odometry fails
        self.retrieved: list[int] = []  # frames for which the whole map was searched

    def odometry(self, frame: Frame) -> Odometry:
        if frame.index in self.blind:
            return NO_MOTION
        if frame.index == 0:
            return Odometry(0.0, 0.0, (0.0, 0.0, 0.0), True)
        return Odometry(*map(float, self._steps[frame.index]), (4.0, 0.0, 4.0), True)

    def retrieve(self, frame: Frame) -> Candidates:
        self.retrieved.append(frame.index)
        here = self.found_at[frame.index]
        places = np.r_[here[None], ELSEWHERE] if np.isfinite(here).all() else ELSEWHERE
        return Candidates(places, np.linspace(0.9, 0.3, len(places)))

    def match(self, frame: Frame, places: list) -> list[dict]:
        here = self.found_at[frame.index]
        lat, lon = self._origin.to_latlon(*here) if np.isfinite(here).all() else (np.nan, np.nan)
        rows = []
        for place in places:
            seen = bool(np.hypot(place.e - here[0], place.n - here[1]) < CROP_M)
            rows.append(
                {
                    "rank": place.rank,
                    "similarity": place.similarity,
                    "accepted": seen,
                    "matches": 200,
                    "inliers": 80 if seen else 5,
                    "scale": 1.0 if seen else np.nan,
                    "rotation_deg": 0.0 if seen else np.nan,
                    "image_lat": lat if seen else np.nan,
                    "image_lon": lon if seen else np.nan,
                    "kind": place.kind,
                }
            )
        return rows


def errors(path: pd.DataFrame, origin: LocalFrame) -> np.ndarray:
    """Metres between a path made by the loop and the true one."""
    east, north = origin.to_en(path.lat.to_numpy(), path.lon.to_numpy())
    return np.linalg.norm(np.c_[east, north] - true_path(len(path)), axis=1)
