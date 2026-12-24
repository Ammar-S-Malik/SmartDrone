"""Choosing which places on the map to compare one frame with.

Every place costs one run of the matcher, so the whole map cannot be tried at every frame.
What is worth trying depends on how far the present position can be believed:

    NOMINAL, COASTING  Look around the estimate, as far out as the protection level says the
                       aircraft could be. Now and then also try places that look like the frame
                       but lie far away. Without those checks a filter that has settled in the
                       wrong place would never see evidence against it.
    LOST               Ignore the estimate and try the places that look most like the frame,
                       anywhere on the map. Looking where a wrong estimate points can only find
                       support for it, so the way out of LOST must not depend on it.
    RECOVERING         Both. The estimate is probably right again, and the wide search goes on
                       until the monitor has confirmed it.

The number of places per frame never exceeds SearchSettings.most.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from smartdrone.integrity.monitor import State


class Kind(StrEnum):
    NEAR = "near"  # around the estimate
    DISTANT = "distant"  # looks alike but is far from the estimate: a check on it
    WIDE = "wide"  # looks alike, chosen without the estimate


@dataclass(frozen=True)
class Place:
    """Where to centre a map crop, in the caller's east-north metres."""

    e: float
    n: float
    kind: Kind
    rank: int = 0  # position in the retrieval list, best is 1; 0 for a place near the estimate
    similarity: float = float("nan")


@dataclass(frozen=True)
class Candidates:
    """Places that look like the frame, best first."""

    positions: np.ndarray  # (n, 2) metres
    similarity: np.ndarray  # (n,)


def crop_reach(crop_m: float) -> float:
    """How far from the centre of a map crop a frame can lie and still be found in it, in metres.

    A third of the crop's width: 200 m for the 600 m crops of flight 03. The crop is chosen in
    proportion to the frame (flight_config.crop_width), so at this distance at least 70% of the
    frame is still on the crop, whatever the flight and whichever way the frame is turned.

    Everything else about the search is counted in reaches, so it follows when the crop shrinks:

        one place near the estimate covers a level up to 1 reach, seven cover up to 2
        retrieval candidates are kept 1 reach apart, as closer ones show the same ground
        a distant check starts 1 reach beyond the level

    The price of a small crop is therefore places, not blind spots. With a reach of 100 m a
    level between 100 and 200 m costs seven matches, where a reach of 200 m needs one. The most
    places per frame stays the same, because it is what the computer has time for. That caps
    the wide search too: ten candidates cover less ground than before, so finding the way out
    of LOST depends more on retrieval being right.
    """
    return crop_m / 3


@dataclass(frozen=True)
class SearchSettings:
    reach_m: float = 200.0  # crop_reach() of a 600 m crop
    check_every: int = 5  # frames between distant checks
    check_places: int = 2
    wide_places: int = 10

    @property
    def most(self) -> int:
        """The most places one frame can cost."""
        return max(7 + self.check_places, 1 + self.wide_places)


class Search:
    """Call places() once per frame, in order."""

    def __init__(self, settings: SearchSettings = SearchSettings()) -> None:
        self.settings = settings
        self._since_check = 0

    def places(
        self,
        estimate: Sequence[float],
        level_m: float,
        state: State,
        found_last: bool,
        retrieve: Callable[[], Candidates],
    ) -> list[Place]:
        """Places to match for this frame.

        estimate and level_m are for this frame, before it has been matched, and state is the
        monitor's from the frame before. found_last says whether that frame gave a fix: if
        looking near the estimate found nothing, the estimate itself is suspect, so the next
        distant check is brought forward. retrieve runs the network, so it is called only when
        its answer is needed.
        """
        s = self.settings
        estimate = np.asarray(estimate, float)
        if state == State.LOST or not np.isfinite(estimate).all():
            self._since_check = 0
            return _alike(retrieve(), Kind.WIDE, s.wide_places)
        if state == State.RECOVERING:
            self._since_check = 0
            wide = _alike(retrieve(), Kind.WIDE, s.wide_places, estimate, s.reach_m)
            return self._near(estimate, 0.0) + wide

        places = self._near(estimate, level_m)
        self._since_check += 1
        if self._since_check >= s.check_every or not found_last:
            self._since_check = 0
            # Closer candidates would only find the ground the near places already cover.
            beyond = level_m + s.reach_m
            places += _alike(retrieve(), Kind.DISTANT, s.check_places, estimate, beyond)
        return places

    def _near(self, estimate: np.ndarray, radius_m: float) -> list[Place]:
        """Enough places to cover a circle of radius_m around the estimate.

        Each place covers a circle of radius reach. One is enough up to that radius. One in
        the middle and six around it, at sqrt(3) times the reach, exactly cover twice the
        radius. That is as wide as this gets. No crop is under 300 m, so it is at least 200 m,
        and beyond that the state is LOST at any alert limit we report.
        """
        places = [Place(*map(float, estimate), Kind.NEAR)]
        if radius_m > self.settings.reach_m:
            ring = np.sqrt(3) * self.settings.reach_m
            for angle in np.radians(np.arange(0, 360, 60)):
                e, n = estimate + ring * np.array([np.sin(angle), np.cos(angle)])
                places.append(Place(float(e), float(n), Kind.NEAR))
        return places


def _alike(
    found: Candidates,
    kind: Kind,
    count: int,
    away_from: np.ndarray | None = None,
    beyond_m: float = 0.0,
) -> list[Place]:
    """The best `count` candidates, leaving out those within beyond_m of away_from."""
    places = []
    for rank, (position, similarity) in enumerate(
        zip(found.positions, found.similarity, strict=True), start=1
    ):
        if away_from is not None and np.linalg.norm(position - away_from) <= beyond_m:
            continue
        places.append(Place(*map(float, position), kind, rank, float(similarity)))
        if len(places) == count:
            break
    return places
