import copy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from smartdrone.data.records import Fix, Odometry, Record
from smartdrone.eval.metrics import Run
from smartdrone.eval.stress import TESTS
from smartdrone.vision.degrade import DEGRADATIONS

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_stress import matched  # noqa: E402

BY_NAME = {test.name: test for test in TESTS}


def _flight(frames=300):
    """Out for half of the flight and back again, with a compass that reads 3 degrees too low."""
    rng = np.random.default_rng(0)
    cov = (4.0, 0.0, 4.0)
    ways = np.where(np.arange(frames) < frames // 2, 1, -1)
    return [
        Record(
            flight="synthetic",
            frame=k,
            t=7.0 * k,
            odom=Odometry(90.0 * way, 5.0, cov, True),
            fix=Fix(90.0 * k, 5.0 * k, cov, {"inliers": 50.0, "rotation_deg": 3.0, "scale": 1.0})
            if rng.random() < 0.7
            else None,
            agl=466.0,
            heading_deg=87.0 if way > 0 else 267.0,
        )
        for k, way in enumerate(ways)
    ]


@pytest.mark.parametrize("test", TESTS, ids=lambda test: test.name)
def test_faults_repeat_and_leave_the_input_alone(test):
    records = _flight()
    before = copy.deepcopy(records)
    changed, span = test.apply(records, test.strengths[1], 5)
    assert records == before
    assert changed != before and before[0].frame <= span[0] <= span[1] <= before[-1].frame
    assert test.apply(records, test.strengths[1], 5) == (changed, span)


def test_a_heading_error_does_not_turn_the_ground():
    """Heading plus measured rotation is the true heading, and a fix turned too far is lost."""
    records = _flight()
    changed, _ = BY_NAME["heading bias"].apply(records, 10.0, 0)
    for old, new in zip(records, changed, strict=True):
        if old.fix:
            assert new.heading_deg + new.fix.quality["rotation_deg"] == pytest.approx(
                old.heading_deg + old.fix.quality["rotation_deg"]
            )
    assert all(r.fix is None for r in BY_NAME["heading bias"].apply(records, 30.0, 0)[0])


def test_rising_ground_stretches_the_steps_and_shows_in_the_zoom():
    records = [replace(r, odom=replace(r.odom, zoom=0.99)) for r in _flight()]
    changed, (first, last) = BY_NAME["rising ground"].apply(records, 20, 3)
    steps = np.array([r.odom.de for r in changed]) / np.array([r.odom.de for r in records])
    assert steps.max() == pytest.approx(1 / 0.8)
    assert steps[first] == steps[last + 2] == pytest.approx(1)
    # The changes of scale add up to the hill: 20% closer on top of it, and level again after it.
    height = np.cumprod([r.odom.zoom / 0.99 for r in changed])
    assert height == pytest.approx(1 / steps)
    assert all(r.fix is None for r in changed[first : last + 1])


def test_a_map_shift_that_was_calibrated_away_counts_double_on_the_way_back():
    records = _flight()
    changed, _ = BY_NAME["shifted map from take-off"].apply(records, 300.0, 0)
    moved = np.array(
        [
            np.hypot(new.fix.e - old.fix.e, new.fix.n - old.fix.n) if old.fix else np.nan
            for old, new in zip(records, changed, strict=True)
        ]
    )
    assert np.nanmax(np.abs(moved[:150] - 300)) < 1e-6  # with GPS, so not corrected yet
    assert np.nanmax(np.abs(moved[150:] - 600)) < 1e-6


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_degraded_images_repeat_and_leave_the_input_alone(name):
    image = np.random.default_rng(0).integers(0, 256, (60, 80, 3), np.uint8)
    before = image.copy()
    worse = DEGRADATIONS[name](image, 0.5)
    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(worse, DEGRADATIONS[name](image, 0.5))
    assert worse.dtype == np.uint8 and not np.array_equal(worse, before)
    np.testing.assert_array_equal(DEGRADATIONS[name](image, 0), before)


def test_methods_are_compared_at_the_same_availability():
    where = np.arange(4.0)
    # Two placements of a fault. The levels are all too large to be usable at 100 m, and one is
    # out of all proportion too small for its error.
    blocks = [
        Run(
            np.array([10.0, 10.0, 300.0, 10.0]),
            np.array([200.0, 220.0, 210.0, 900.0]),
            where,
            where,
        ),
        Run(
            np.array([10.0, 10.0, 10.0, 10.0]), np.array([240.0, 250.0, 900.0, 900.0]), where, where
        ),
    ]
    row = matched(blocks, 100.0, 50.0)
    assert row["availability_matched_pct"] == 50  # the four smallest of eight levels
    assert row["hmi_matched_pct"] == 12.5  # one of them claims 100 m while 300 m off
    assert np.isnan(matched(blocks, 100.0, 0.0)["hmi_matched_pct"])
