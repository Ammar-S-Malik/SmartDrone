import dataclasses

import pytest
from smartdrone.geo.frames import LocalFrame
from smartdrone.vision.cross_check import MapFit, cross_check, on_map
from smartdrone.vision.verify import Fit

LAT, LON = 32.3, 119.85
HERE = MapFit(LAT, LON, scale=1.0, rotation_deg=-3.0)


def _moved(east=0.0, north=0.0, **changes):
    lat, lon = LocalFrame(LAT, LON).to_latlon(east, north)
    return dataclasses.replace(HERE, lat=lat, lon=lon, **changes)


def test_fits_of_the_same_place_agree():
    # The same ground in two crops: 40 px right of and 16 px above the first crop's middle,
    # and in the middle of a second crop centred 25 m east and 10 m north of the first.
    lat, lon = LocalFrame(LAT, LON).to_latlon(25, 10)
    first = on_map(Fit(True, "ok", 50, (519.5, 463.5), 1.0, -3.0), LAT, LON, 960, 0.625)
    second = on_map(Fit(True, "ok", 90, (479.5, 479.5), 1.01, -2.5), lat, lon, 960, 0.625)
    result = cross_check(first, second)
    assert result.agree and result.distance_m < 0.01
    assert result.rotation_deg == pytest.approx(0.5) and result.scale_ratio == pytest.approx(1.01)


def test_fits_that_differ_in_any_one_way_disagree():
    for other in (_moved(east=9, north=9), _moved(rotation_deg=2.0), _moved(scale=0.9)):
        assert cross_check(HERE, other).verdict == "disagree"
    assert cross_check(HERE, _moved(east=9, north=9)).distance_m == pytest.approx(162**0.5)


def test_a_missing_fit_is_neither_agreement_nor_disagreement():
    refused = on_map(Fit(False, "few matches"), LAT, LON, 960, 0.625)
    assert refused is None
    for pair in ((HERE, refused), (refused, HERE)):
        result = cross_check(*pair)
        assert result.verdict == "one matcher only" and not result.agree
    assert cross_check(refused, refused).verdict == "no fit"
