from pathlib import Path

import numpy as np
import pytest
from smartdrone.data.uav_visloc import Frame
from smartdrone.geo.camera import tilt_offset
from smartdrone.vision.odometry import fit_motion, motion, on_ground


def _frame(heading=0.0, omega=0.0, kappa=0.0, t=0.0):
    return Frame(0, t, Path("x.jpg"), 466.0, omega, kappa, heading, heading)


def test_image_centre_lands_where_the_tilt_says():
    ahead, right = tilt_offset(466.0, omega_deg=2.0, kappa_deg=3.0)
    assert ahead == pytest.approx(24.4, abs=0.1) and right == pytest.approx(-16.3, abs=0.1)
    # Flying east, ahead is east and right is south.
    east, north = on_ground(np.zeros((1, 2)), _frame(90, omega=2.0, kappa=3.0), 0.1)[0]
    np.testing.assert_allclose((east, north), (ahead, -right), atol=0.1)


def test_turning_round_on_the_spot_is_not_motion():
    pixels = np.random.default_rng(0).uniform(-1200, 1200, (100, 2))
    step = motion(_frame(30), pixels, _frame(210, t=7.0), -pixels, gsd=0.1)
    assert step.ok and np.hypot(step.de, step.dn) < 0.01


def test_finds_the_shift_and_refuses_impossible_motion():
    rng = np.random.default_rng(0)
    seen0 = rng.uniform(-200, 200, (200, 2))
    seen1 = seen0 - [80.0, -50.0] + rng.normal(0, 0.3, (200, 2))  # moved 80 east, 50 south
    seen1[:80] = rng.uniform(-200, 200, (80, 2))  # 40% wrong matches
    step = fit_motion(seen0, seen1, seconds=7)
    np.testing.assert_allclose((step.de, step.dn), (80, -50), atol=0.2)
    assert fit_motion(seen0, seen1, seconds=1).reason == "speed"
    assert fit_motion(seen0, seen1 * 1.2, seconds=7).reason == "scale"
    assert fit_motion(seen0[:10], seen1[:10], seconds=7).reason == "few matches"


def test_ground_that_comes_closer_shows_as_a_zoom_below_one():
    rng = np.random.default_rng(0)
    seen0 = rng.uniform(-200, 200, (200, 2))
    # At 3% less height the same ground looks 3% larger, as the height is taken to be unchanged.
    seen1 = (seen0 - [80.0, 0.0]) / 0.97 + rng.normal(0, 0.3, (200, 2))
    step = fit_motion(seen0, seen1, seconds=7)
    assert step.ok and step.zoom == pytest.approx(0.97, abs=0.001)
    assert np.isnan(fit_motion(seen0[:10], seen1[:10], seconds=7).zoom)
