import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from smartdrone.eval.metrics import Run, evaluate

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from main_table import read_run, scaled_to  # noqa: E402


def test_refuses_what_cannot_be_compared(tmp_path):
    names = "path_a_03.csv", "path_b_03.csv", "truth.csv"
    a, b, truth = (tmp_path / name for name in names)
    flight = pd.DataFrame({"frame": range(4), "t": range(4), "lat": 32.0, "lon": 119.9, "pl_m": 9})
    for path in (a, truth):
        flight.to_csv(path, index=False)
    flight.drop(index=2).to_csv(b, index=False)

    assert len(read_run(a, truth, first=1)) == 3
    with pytest.raises(SystemExit, match="path_b_03.csv does not have exactly the frames"):
        read_run(b, truth, first=0)


def test_matching_availability_by_hand():
    # Nothing is available at a 100 m limit. Dividing the levels by 3 lets in 150 and 300 but
    # not 400, and the frame with 150 is 120 m off, so half of what is offered is hazardous.
    steps = np.arange(4.0)
    run = Run([120, 20, 10, np.nan], [150, 300, 400, np.inf], steps, steps)
    row = evaluate(scaled_to([run], 100, 50), (100,)).iloc[0]
    assert (row.availability_pct, row.hmi_pct) == (50, 25)
    assert scaled_to([run], 100, 90) is None  # the last frame promises nothing at any scale
