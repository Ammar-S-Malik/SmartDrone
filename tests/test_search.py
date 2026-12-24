import numpy as np
import pytest
from smartdrone.integrity.monitor import State
from smartdrone.vision.search import Candidates, Kind, Search, SearchSettings, crop_reach

ESTIMATE = np.array([1000.0, -500.0])


def _candidates():
    """Three places by the estimate and twelve far from it, in mixed order."""
    angles = np.linspace(0, 5, 12)
    far = ESTIMATE + 3000 * np.c_[np.cos(angles), np.sin(angles)]
    near = ESTIMATE + [[50.0, 0.0], [-150.0, 100.0], [0.0, 260.0]]
    return Candidates(np.r_[near[:2], far[:6], near[2:], far[6:]], np.linspace(0.9, 0.2, 15))


def test_nominal_search_stays_near_but_still_checks_far_away():
    search, retrievals = Search(), []

    def retrieve():
        retrievals.append(1)
        return _candidates()

    frames = [search.places(ESTIMATE, 80.0, State.NOMINAL, True, retrieve) for _ in range(20)]
    for places in frames:
        near = [p for p in places if p.kind == Kind.NEAR]
        assert [(p.e, p.n) for p in near] == [tuple(ESTIMATE)]
        for place in places[1:]:
            assert place.kind == Kind.DISTANT
            assert np.hypot(place.e - ESTIMATE[0], place.n - ESTIMATE[1]) > 1000
    checked = [len(places) > 1 for places in frames]
    assert sum(checked) == 4 == len(retrievals)  # every fifth frame, and no other retrieval
    # Finding nothing near the estimate brings the next check forward.
    assert len(search.places(ESTIMATE, 80.0, State.NOMINAL, False, retrieve)) > 1


def test_lost_search_does_not_depend_on_the_estimate():
    here = Search().places(ESTIMATE, 500.0, State.LOST, True, _candidates)
    there = Search().places([-9000.0, 9000.0], 80.0, State.LOST, False, _candidates)
    nowhere = Search().places([np.nan, np.nan], np.inf, State.LOST, False, _candidates)
    assert here == there == nowhere
    assert [p.rank for p in here] == list(range(1, 11))


@pytest.mark.parametrize("crop_m", [600.0, 300.0])
def test_the_places_near_the_estimate_leave_no_gap_whatever_the_crop(crop_m):
    reach_m = crop_reach(crop_m)
    level = 2 * reach_m
    assert level >= 200.0  # the largest alert limit we report
    places = Search(SearchSettings(reach_m=reach_m)).places(
        ESTIMATE, level, State.NOMINAL, True, _candidates
    )
    centres = np.array([(place.e, place.n) for place in places])
    angle = np.linspace(0, 2 * np.pi, 721)[:, None, None]
    out = np.linspace(0, level, 41)[None, :, None]
    points = ESTIMATE + out * np.concatenate([np.sin(angle), np.cos(angle)], axis=2)
    away = np.linalg.norm(points[:, :, None] - centres, axis=3).min(axis=2)
    assert away.max() <= reach_m + 1e-6
