from dataclasses import replace

import numpy as np
import pytest
from smartdrone.data.records import Fix, Odometry, Record, read_records, write_records
from smartdrone.fusion.calibration import Calibrator
from smartdrone.fusion.kalman import run_kalman
from smartdrone.fusion.particle import run_particles

AREA = 8000.0**2
FILTERS = {"kalman": run_kalman, "particles": lambda records: run_particles(records, AREA)}


def _flight(frames, fixes, missing=()):
    """Straight east at 90 m a step. fixes maps a frame to its error in metres north."""
    return [
        Record(
            "test",
            k,
            7.0 * k,
            Odometry(90.0, 0.0, (4.0, 0.0, 4.0), k not in missing),
            Fix(90.0 * k, fixes[k], (225.0, 0.0, 225.0)) if k in fixes else None,
        )
        for k in range(frames)
    ]


@pytest.mark.parametrize("name", FILTERS)
def test_one_wrong_fix_cannot_move_a_confident_filter(name):
    fixes = dict.fromkeys(range(30), 0.0)
    clean, _ = FILTERS[name](_flight(30, fixes))
    fooled, _ = FILTERS[name](_flight(30, fixes | {25: 2000.0}))
    assert np.linalg.norm(fooled - clean, axis=1).max() < 15


@pytest.mark.parametrize("name", FILTERS)
def test_uncertainty_grows_without_fixes(name):
    fixes = dict.fromkeys(range(10), 0.0)
    _, radii = FILTERS[name](_flight(40, fixes))
    coasting = radii[9::5]
    assert (np.diff(coasting) > 0).all()
    _, blind = FILTERS[name](_flight(40, fixes, missing=[20]))
    # One 7 s step guessed from the last speed: 6 m/s of doubt, so about 42 m per axis.
    assert blind[20] > radii[20] + 40


def test_rotation_teaches_the_heading_bias():
    # Odometry says east, but the aircraft really flies 5 degrees clockwise of that.
    records = _flight(41, {})
    along = 90 * np.array([np.cos(np.radians(5)), -np.sin(np.radians(5))])
    for k in range(11):
        fix = Fix(*map(float, k * along), (225.0, 0.0, 225.0), {"rotation_deg": 5.0})
        records[k] = replace(records[k], fix=fix)
    positions, _ = run_particles(records, AREA)
    assert np.linalg.norm(positions[40] - 40 * along) < 60  # uncorrected: 5 deg over 2700 m, 236 m


def test_kalman_recovers_from_a_false_start():
    records = _flight(20, dict.fromkeys(range(20), 0.0) | {0: 2000.0})
    positions, _ = run_kalman(records)
    assert abs(positions[2, 1]) > 1000  # two agreeing fixes are not enough
    assert abs(positions[5:, 1]).max() < 15


def test_calibration_removes_the_offset_only_once_gps_is_lost():
    # Fixes land 17 m ahead and 3 m left on every heading; the compass reads 5 degrees low.
    calibrator, errors = Calibrator(), []
    for k in range(40):
        heading = np.radians(20.0 * k)
        ahead = np.array([np.sin(heading), np.cos(heading)])
        e, n = 17 * ahead - 3 * np.array([ahead[1], -ahead[0]]) + (900 if k == 7 else 0)
        fix = Fix(float(e), float(n), (225.0, 0.0, 225.0), {"rotation_deg": 5.0})
        odom = Odometry(0.0, 0.0, (4.0, 0.0, 4.0), True)
        record = Record("test", k, 7.0 * k, odom, fix, 466.0, 20.0 * k - 5)
        fixed = calibrator.step(record, np.zeros(2) if k < 30 else None).fix
        errors.append(np.hypot(fixed.e, fixed.n))
    assert errors[29] == pytest.approx(np.hypot(17, 3)) and max(errors[30:]) < 1e-6
    assert calibrator.calibration.sigma_m == 5  # no spread here, but never trusted beyond 5 m


def test_same_seed_gives_the_same_result(tmp_path):
    records = _flight(20, dict.fromkeys(range(0, 20, 3), 5.0), missing=[8])
    write_records(records, tmp_path / "records.jsonl")
    first = run_particles(records, AREA, seed=3)
    again = run_particles(read_records(tmp_path / "records.jsonl"), AREA, seed=3)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
