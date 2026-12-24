import numpy as np
from smartdrone.eval.failures import Run, failure_runs, longest_agreement


def test_failures_are_grouped_into_runs():
    #                  0  1  2  3  4  5  6  7
    failed = np.array([0, 1, 1, 1, 0, 0, 1, 1], bool)
    flown = np.arange(8) * 100.0
    # Frames 1 to 3 lie between good frames 0 and 4. The last run ends with the flight.
    assert failure_runs(failed, flown) == [Run(1, 3, 400.0), Run(6, 7, 200.0)]
    assert failure_runs(failed, flown)[0].frames == 3
    assert failure_runs(np.zeros(8, bool), flown) == []


def test_agreeing_false_fixes_are_counted_in_a_row():
    errors = np.array([[500, 0], [900, 0], [910, 20], [905, 40], [-300, 0]], float)
    assert longest_agreement(errors) == 3
    assert longest_agreement(errors[:1]) == 1 and longest_agreement(errors[:0]) == 0
