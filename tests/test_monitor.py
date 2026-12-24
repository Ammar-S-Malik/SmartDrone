from dataclasses import replace

import numpy as np
from smartdrone.integrity.monitor import Monitor, MonitorSettings, State, run_monitor

STEP = np.array([95.0, 0.0])
GOOD_COMPASS = MonitorSettings(growth_share=0.02)


def _flight(frames=120):
    """A perfect flight east: (positions, radii, motions, motions_ok, fixed)."""
    motions = np.tile(STEP, (frames, 1))
    ones = np.ones(frames, bool)
    return np.cumsum(motions, axis=0), np.full(frames, 30.0), motions, ones, ones.copy()


def test_level_never_shrinks_without_fixes():
    positions, radii, motions, ok, fixed = _flight()
    positions[50:] += [0, 80]  # a gap that later slides out of every window
    fixed[55:] = False
    radii[55:] = np.random.default_rng(0).uniform(10, 60, 65)  # a filter that wobbles
    levels, _, _ = run_monitor(positions, radii, motions, ok, fixed, GOOD_COMPASS)
    assert np.isfinite(levels[55:]).all()
    assert (np.diff(levels[54:]) >= 0).all()


def test_a_run_of_agreeing_false_fixes_raises_an_alarm():
    positions, radii, motions, ok, fixed = _flight()
    positions[60:80] += [0, 300]  # the filter follows 20 false fixes and stays confident
    levels, states, _ = run_monitor(positions, radii, motions, ok, fixed, GOOD_COMPASS)
    assert states[59] is State.NOMINAL and levels[59] < 100  # so the alarm is not always on
    assert (levels[60:80] > 300).all()
    assert states[-1] is State.NOMINAL  # and it ends once the run is out of every window


def test_a_turn_widens_the_level_until_new_fixes_arrive():
    positions, radii, motions, ok, fixed = _flight(90)
    motions[60:] *= -1  # back west, where the compass may be off by a different amount
    positions = np.cumsum(motions, axis=0)
    heading = np.where(np.arange(90) < 60, 90.0, 270.0)
    settings = MonitorSettings(growth="terms", alert_limit_m=1000)

    def levels(fixed):
        given = {"headings_deg": heading, "rotations_deg": np.where(fixed, 0.0, np.nan)}
        return run_monitor(positions, radii, motions, ok, fixed, settings, **given)[0]

    with_fixes = levels(fixed)
    assert with_fixes[63] > with_fixes[59] + 30
    assert with_fixes[66] < with_fixes[63] - 30  # the fifth fix on this leg was frame 64
    fixed[60:] = False
    assert (np.diff(levels(fixed)[59:]) >= 0).all() and levels(fixed)[66] > with_fixes[63]


def test_a_step_that_is_not_a_number_counts_as_a_failed_one():
    # nan never wins max(), so it would silently end the comparison with older positions.
    def fly(broken_step, ok, variance=None):
        monitor = Monitor(MonitorSettings(alert_limit_m=200.0, growth="flat"))
        levels = []
        for number in range(60):
            broken = number == 20
            step = broken_step if broken else (100.0, 0.0)
            wrong = 300.0 if number >= 40 else 0.0  # then the fixes jump to a wrong place
            position = (100.0 * number, wrong)
            spread = variance if broken else None
            seen = position, 10.0, step, ok or not broken, True
            levels.append(monitor.step(*seen, variance=spread).level_m)
        return levels

    levels = fly((np.nan, np.nan), True)
    assert levels == fly((0.0, 0.0), False)
    assert levels == fly((100.0, 0.0), True, variance=(4.0, np.nan))
    assert levels[40] > 300


def test_a_false_run_longer_than_the_look_back_is_not_trusted():
    # After 1000 m both ends of every window lie inside the run. Only the witness is older.
    positions, radii, motions, ok, fixed = _flight()
    positions[60:100] += [0, 300]
    settings = MonitorSettings(growth_share=0.02, alert_limit_m=200.0)
    levels, states, reasons = run_monitor(positions, radii, motions, ok, fixed, settings)
    assert (levels[60:100] > 300).all() and "witness" in reasons[75:100]
    assert states[102] is State.NOMINAL  # three fixes after it ended, not another 1000 m
    forgetful = replace(settings, witness=False)
    levels, _, _ = run_monitor(positions, radii, motions, ok, fixed, forgetful)
    assert (levels[75:100] < 100).all()


def _climb(growth, share=0.35, frames=30, zooms=None):
    """(levels, errors) while the ground rises under the aircraft and the map stops matching.

    Every step is measured too long, and the position follows it, as it did on flight x05.
    """
    true, radii, motions, ok, fixed = _flight(60 + frames)
    rise = np.r_[np.zeros(60), np.linspace(0, share, frames + 1)[1:]]
    motions /= (1 - rise)[:, None]
    fixed[60:] = False
    positions = np.cumsum(motions, axis=0)
    rng = np.random.default_rng(0)
    seen = 0.99 * (1 - rise) / (1 - np.r_[0, rise[:-1]]) + rng.normal(0, 0.002, len(rise))
    levels, _, _ = run_monitor(
        positions,
        radii,
        motions,
        ok,
        fixed,
        MonitorSettings(growth=growth, alert_limit_m=200.0),
        variances=np.full_like(motions, 25.0),
        headings_deg=np.full(len(rise), 90.0),
        rotations_deg=np.where(fixed, rng.normal(0, 1, len(rise)), np.nan),
        scales=np.where(fixed, rng.normal(1, 0.01, len(rise)), np.nan),
        zooms=np.where(np.isnan(zooms), seen, zooms) if zooms is not None else seen,
    )
    return levels, np.linalg.norm(positions - true, axis=1)


def test_ground_that_rises_while_nothing_matches_raises_an_alarm():
    levels, errors = _climb("terms_root")
    assert errors.max() > 500 and levels[60:].max() < 200  # as on test flight x05
    levels, errors = _climb("terms_ground")
    assert (levels >= errors).all() and levels[-1] > 200
    # The steady 1% per step is the camera's tilt, so level ground does not count as a climb.
    flat, _ = _climb("terms_ground", share=0.0)
    assert flat[59] < 100 and flat[70] < 130


def test_a_wild_zoom_cannot_silence_the_monitor():
    zooms = np.full(90, np.nan)
    zooms[40:44] = 1e-300, 1e300, 0.0, np.inf
    levels, errors = _climb("terms_ground", zooms=zooms)
    assert not np.isnan(levels).any() and (levels >= errors).all()


def test_without_matches_the_level_keeps_growing():
    # No step shows a usable zoom here, so only the distance since the last match can count.
    for growth, grows in (("terms_root", False), ("terms_ground", True)):
        levels, _ = _climb(growth, 0.0, 70, zooms=np.zeros(130))
        assert (levels[-1] > levels[-40] + 100) == grows
