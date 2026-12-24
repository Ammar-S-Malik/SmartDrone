import numpy as np
import pytest
from smartdrone.eval.metrics import Run, evaluate, events, tradeoff, zero_failure_bound

# Worked by hand for an alert limit of 100 m, one frame every 7 s and 100 m:
#   frames 2-4   the error is outside, the alarm comes 2 frames late
#   frames 6-7   the error is outside and no alarm ever comes
#   frames 9-11  the alarm is on when the error starts, then switches off too early
ERROR = [50, 60, 120, 130, 140, 20, 150, 160, 30, 110, 120, 130]
LEVEL = [50, 50, 50, 50, 150, 150, 80, 80, 100, 150, 90, 90]


def _run(error=ERROR, level=LEVEL):
    return Run(error, level, 7.0 * np.arange(len(error)), 100.0 * np.arange(len(error)))


def test_hand_computed_table():
    row = evaluate([_run()], [100.0]).iloc[0]
    assert row.hmi_pct == pytest.approx(100 * 6 / 12)  # frames 2 3 6 7 10 11
    assert row.availability_pct == pytest.approx(100 * 9 / 12)  # all but 4 5 9; 8 is exactly AL
    assert row.mi_pct == pytest.approx(100 * 7 / 12)  # the HMI frames and 1; 0 is exactly PL
    assert (row.error_events, row.missed_events) == (3, 1)
    assert row.alert_median_s == 7  # of 14 s and 0 s; the missed event has no time
    assert (row.longest_silent_s, row.longest_silent_m) == (14, 200)


def test_time_to_alert_of_each_event():
    late, missed, early = events(_run(), 100.0)
    assert (late.start, late.alerted, late.alert_s, late.alert_m) == (2, True, 14, 200)
    assert (missed.start, missed.alerted, missed.cut_short) == (6, False, False)
    assert (early.start, early.alerted, early.alert_s) == (9, True, 0)
    # The same flight ending during the missed event: it lasted at least one frame gap.
    *_, last = events(_run(ERROR[:8], LEVEL[:8]), 100.0)
    assert (last.alerted, last.cut_short, last.alert_s) == (False, True, 7)


def test_offering_no_position_is_an_alarm_and_not_an_error():
    run = _run([10, 150, np.nan, 10], [50, 50, np.inf, 50])
    (event,) = events(run, 100.0)
    assert event.alerted and event.alert_s == 7
    assert evaluate([run], [100.0]).availability_pct[0] == 75
    with pytest.raises(ValueError):
        _run([np.nan], [50])


def test_intervals_come_from_blocks():
    good, bad = _run([10] * 12, [50] * 12), _run()
    row = evaluate([good, bad, good, bad], [100.0]).iloc[0]
    assert row.hmi_low_pct == 0 and row.hmi_low_pct < row.hmi_pct < row.hmi_high_pct
    assert row.equals(evaluate([good, bad, good, bad], [100.0]).iloc[0])  # same seed
    assert np.isnan(evaluate([bad], [100.0]).hmi_low_pct[0])  # one block has no spread
    parts = bad.split(500)
    assert [len(part) for part in parts] == [5, 7]  # 1100 m: the last 100 m joins the second
    assert zero_failure_bound(300) == pytest.approx(0.01, rel=0.01)


def test_tradeoff_passes_through_the_method_as_it_stands():
    curve = tradeoff([_run()], 100.0)
    now = curve[np.isclose(curve.factor, 1)].iloc[0]
    assert (now.hmi_pct, now.availability_pct) == (50, 75)
    assert (np.diff(curve.availability_pct) <= 0).all() and (np.diff(curve.hmi_pct) <= 0).all()
