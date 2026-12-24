import numpy as np
import pytest
from smartdrone.geo.camera import ground_sample_distance
from smartdrone.geo.frames import LocalFrame

LAT0, LON0 = 32.0, 119.0


def test_round_trip_is_under_one_centimetre():
    frame = LocalFrame(LAT0, LON0)
    lat = LAT0 + np.array([-0.05, 0.0, 0.03])
    lon = LON0 + np.array([0.04, 0.0, -0.05])
    east, north = frame.to_en(lat, lon)
    lat2, lon2 = frame.to_latlon(east, north)
    east2, north2 = frame.to_en(lat2, lon2)
    assert np.hypot(east2 - east, north2 - north).max() < 0.01


def test_east_and_north_are_not_swapped():
    frame = LocalFrame(LAT0, LON0)
    east, north = frame.to_en(LAT0 + 0.001, LON0)
    assert abs(east) < 0.01 and north > 100
    east, north = frame.to_en(LAT0, LON0 + 0.001)
    assert east > 90 and abs(north) < 0.01


def test_gsd_hand_worked_example():
    # 400 m up, 4 micrometre pixels, 8 mm lens: 400 * 0.000004 / 0.008 = 0.2 m per pixel.
    assert ground_sample_distance(400.0, 4e-6, 8e-3) == pytest.approx(0.2)


def test_gsd_rejects_non_positive_height():
    with pytest.raises(ValueError):
        ground_sample_distance(0.0, 4e-6, 8e-3)
