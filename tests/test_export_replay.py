import sys
from pathlib import Path

import numpy as np

# The export lives in a script, not in the package.
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from export_replay import run_entry  # noqa: E402


def test_the_exported_numbers_give_the_evaluators_scores():
    """The page works alarms out from rounded numbers, next to scores from the exact ones.

    200.04 and 199.96 both round to 200.0, but only one of them is an alarm at 200 m.
    """
    truth = np.c_[np.zeros(6), 100.0 * np.arange(6)]
    error = np.array([1.0, 200.04, 199.96, 250.0, 5.0, np.nan])
    level = np.array([30.0, 199.96, 200.04, 100.0, 200.0, np.inf])
    points = truth + np.c_[error, np.zeros(6)]
    states = ["NOMINAL", "NOMINAL", "LOST", "COASTING", "NOMINAL", "RECOVERING"]

    entry = run_entry("a run", points, level, states, 7.0 * np.arange(6), truth, first=1)

    assert entry["state"] == "NNLCNR"
    assert entry["radius"][-1] is None and entry["error"][-1] is None and entry["e"][-1] is None
    for row in entry["scores"]:
        limit, judged = row["alert_limit_m"], range(1, 6)
        usable = [
            k for k in judged if entry["radius"][k] is not None and entry["radius"][k] <= limit
        ]
        wrong = [k for k in usable if entry["error"][k] > limit]
        assert row["availability_pct"] == 100 * len(usable) / 5
        assert row["hmi_pct"] == 100 * len(wrong) / 5
    assert entry["scores"][-1]["hmi_pct"] == 40
