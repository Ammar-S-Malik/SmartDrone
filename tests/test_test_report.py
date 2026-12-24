import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run
from smartdrone.eval.plots import CONSTANT, KALMAN, LIVE, MONITOR_ROOT, ODOMETRY, OWN

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import test_report as report  # noqa: E402


def flight(error, level):
    count = np.arange(len(error), dtype=float)
    return Run(np.array(error, float), np.array(level, float), count, 1000 * count)


def test_the_comparison_by_hand():
    # Ours answers on half of the frames and is never wrong there. The baseline claims 10 m
    # everywhere, so all its levels scale together: it cannot be available on only half. It is
    # counted as answering on a random half, and one frame in four is 300 m off: 12.5%.
    ours = flight([5, 5, 5, 300], [50, 50, 500, 500])
    theirs = flight([5, 5, 5, 300], [10, 10, 10, 10])
    row = report.compare([ours] * 4, [theirs] * 4, 200.0)
    assert row["availability_pct"] == 50
    assert (row["monitor_hmi_pct"], row["baseline_hmi_pct"]) == (0, 12.5)
    assert row["verdict"] == "better than the baseline"
    # A monitor that alarms on the good frames and is silent on the bad one is worse than none.
    fooled = flight([5, 5, 5, 300], [500, 500, 50, 50])
    assert "FAILS: more" in report.compare([fooled] * 4, [ours] * 4, 200.0)["verdict"]
    never = flight([5, 5], [np.inf, np.inf])
    assert "never available" in report.compare([never], [never], 200.0)["verdict"]


def test_a_collapsed_radius_is_not_held_against_the_baseline():
    ours, theirs = flight([5, 300], [50, 500]), flight([5, 300], [40, 0])
    row = report.compare([ours] * 4, [theirs] * 4, 200.0)
    assert row["baseline_hmi_pct"] == 0
    assert row["verdict"] == "no difference shown"


def test_one_good_flight_of_four_shows_nothing():
    clean, saved = flight([5, 5], [50, 500]), flight([5, 300], [50, 500])
    wrong = flight([5, 300], [10, 10])
    row = report.compare([saved, *[clean] * 3], [wrong, *[clean] * 3], 200.0)
    assert row["difference_pct"] > 0
    assert row["verdict"] == "no difference shown"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    report.OUT.mkdir(parents=True)
    return tmp_path


def saved(name: str, setup: dict, error=None):
    about = {"flight": name, "frames": 12, "gps_frames": 4} | setup
    (report.RESULTS / f"setup_{name}.json").write_text(json.dumps(about))
    if error is None:
        return
    rows, methods = [], (ODOMETRY, KALMAN, CONSTANT, OWN, MONITOR_ROOT, report.SHORT, LIVE)
    for method in methods:
        level = {ODOMETRY: np.inf, MONITOR_ROOT: 90.0}.get(method, 40.0)
        for limit in ALERT_LIMITS_M:
            table = pd.DataFrame({"error_m": error, "protection_m": level})
            table["t_s"] = table["distance_m"] = np.arange(8.0) * 1000
            rows.append(table.assign(method=method, alert_limit_m=limit, bad_reference=False))
    table = pd.concat(rows)
    table.to_csv(report.OUT / f"scored_{name}.csv", index=False)
    table = table[table.method.isin(report.NAMES.values())]
    table = pd.concat([table.assign(wrong_fixes=5, placement=place, frame=0) for place in (0, 1)])
    table.to_csv(report.OUT / f"injected_{name}.csv", index=False)


def test_a_flight_that_could_not_be_navigated_counts_against_every_method(folder, capsys):
    saved("x01", {}, np.full(8, 5.0))
    saved("x02", {"stopped": "only 3 of 50 frames match"})
    report.pool(["x01", "x02"])
    assert "TRIAL" in capsys.readouterr().out  # neither is a test flight
    table = pd.read_csv(report.OUT / "trial_table.csv").set_index(["flight", "method"])
    assert table.loc[("x01", MONITOR_ROOT), "availability_100m"] == 100
    assert table.loc[("all", MONITOR_ROOT), "availability_100m"] == 50
    assert table.loc[("all", OWN), "availability_100m"] == 50
    flights = pd.read_csv(report.OUT / "trial_flights.csv").set_index("flight")
    assert flights.why_not["x02"] == "only 3 of 50 frames match"
    fair = pd.read_csv(report.OUT / "trial_matched.csv")
    assert set(fair.case) == {report.AS_FLOWN, report.PUT_IN}
    # The extra row is reported, but no verdict is about it.
    assert ("all", report.SHORT) in table.index and report.SHORT not in set(fair.baseline)


def test_a_flight_that_was_never_run_stops_the_report(folder):
    with pytest.raises(SystemExit, match="x05 has not been run yet"):
        report.pool(["x05"])
