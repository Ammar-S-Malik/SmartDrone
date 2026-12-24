import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from ablate import FULL, navigate, watch  # noqa: E402
from run_monitor import SYNTHETIC_AREA_M2, apply_all, legged_flight  # noqa: E402
from smartdrone.fusion.kalman import run_kalman  # noqa: E402
from smartdrone.fusion.particle import run_particles  # noqa: E402
from smartdrone.integrity.monitor import MonitorSettings  # noqa: E402


def test_with_nothing_removed_it_is_the_monitor_that_run_monitor_scores():
    records = legged_flight(np.random.default_rng([3, 0]))[0][:150]
    track = navigate(FULL, records, "invented", SYNTHETIC_AREA_M2, seed=0)
    scored = run_particles(records, SYNTHETIC_AREA_M2, seed=0)
    assert np.array_equal(track[0], scored[0], equal_nan=True)

    settings = MonitorSettings(alert_limit_m=200.0)
    methods = apply_all(records, scored, run_kalman(records), SYNTHETIC_AREA_M2, settings)
    levels = watch(FULL, records, track, 200.0)
    assert np.array_equal(levels, methods["monitor_terms_root"][1])
    assert (levels <= 200).any()
    # Nothing left but the filter's radius and the floor, so far below the full level.
    without = watch("solution separation", records, track, 200.0)
    assert np.nanmedian(without) < np.nanmedian(levels) / 2
