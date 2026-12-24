"""The scale of each flight comes from its own table, and an unknown flight is refused."""

import pytest
from smartdrone.data import flight_config
from smartdrone.data.flight_config import crop_width
from smartdrone.data.uav_visloc import Frame


def _frame(height_m):
    return Frame(0, 0.0, None, height_m, 0.0, 0.0, 0.0, 0.0)


def test_flight_03_has_the_scale_behind_every_saved_result():
    config = flight_config.load("03")
    frame = _frame(466.14)  # its height was recorded above the ground
    assert config.above_ground([frame]) == [frame]
    assert config.gsd(frame) == pytest.approx(0.11517, abs=1e-5)


def test_the_matching_crops_follow_the_size_of_the_frames():
    # Frame sizes in pixels as stored; 396 m is the usual height of x01 above the ground.
    assert crop_width(3976, 2652, 0.1152) == 600 == flight_config.load("03").crop_m
    x01 = flight_config.load("x01")
    assert crop_width(1876, 1876, x01.gsd(_frame(396.0))) == 300 == x01.crop_m
    assert crop_width(1000, 1000, 0.05) == 300  # a finer picture would exceed the map


def test_an_unknown_flight_is_refused():
    with pytest.raises(LookupError, match="'no such flight' has no scale"):
        flight_config.load("no such flight")


def test_a_calibrated_scale_follows_the_height_above_the_ground():
    config = flight_config.FlightConfig("new", gsd_per_m=0.0002, ground_m=100.0)
    low, high = config.above_ground([_frame(300.0), _frame(500.0)])
    assert (low.height_m, high.height_m) == (200.0, 400.0)
    assert config.gsd(high) == pytest.approx(2 * config.gsd(low)) == pytest.approx(0.08)
    with pytest.raises(ValueError, match="not above ground_m"):
        config.above_ground([_frame(90.0)])
