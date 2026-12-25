"""A true position from after GPS is lost must not reach the estimate.

The whole of scripts/run_navigation.py runs on an invented flight, with only its networks
replaced. Each run gets a different truth.csv, and the saved paths are compared byte for byte.
"""

import inspect
import sys
from pathlib import Path

import invented_flight as invented
import numpy as np
import pandas as pd
import pytest
import rasterio
from invented_flight import FIRST_LEG
from rasterio.transform import from_origin
from smartdrone.data import flight_config
from smartdrone.geo.frames import LocalFrame

COUNT = 26
PACKAGE = Path(flight_config.__file__).parents[1]
nav = invented.load_navigation()


@pytest.fixture
def navigate(tmp_path, monkeypatch):
    """A function that runs the script with a given truth table and returns what it saved."""
    raw, prepared = tmp_path / "raw" / "invented", tmp_path / "data" / "processed" / "invented"
    raw.mkdir(parents=True)
    prepared.mkdir(parents=True)
    (tmp_path / "results").mkdir()
    # A black map, about 8 km wide. Its content is never looked at, only its edges.
    shape = {"width": 100, "height": 80, "count": 3, "dtype": "uint8", "crs": "EPSG:4326"}
    where = from_origin(119.0, 32.04, 8.4e-4, 9e-4)
    with rasterio.open(raw / "satelliteinvented.tif", "w", transform=where, **shape) as ds:
        ds.write(np.zeros((3, 80, 100), np.uint8))
        origin = LocalFrame((ds.bounds.bottom + ds.bounds.top) / 2, 119.042)
    rows = [
        (f.index, f.t, f.image_path, f.height_m, 0, 0, f.phi1_deg, f.phi2_deg)
        for f in invented.frames(COUNT)
    ]
    names = ["frame", "t", "filename", "height_m", "omega", "kappa", "phi1", "phi2"]
    pd.DataFrame(rows, columns=names).to_csv(prepared / "frames.csv", index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_navigation.py", "raw", "invented"])
    config = flight_config.FlightConfig("invented", gsd_m=0.1)
    monkeypatch.setattr(flight_config, "load", lambda flight: config)
    monkeypatch.setattr(nav, "Live", lambda config, sat, origin: invented.Front(COUNT, origin))

    def run(truth: pd.DataFrame) -> tuple[bytes, bytes]:
        truth.to_csv(prepared / "truth.csv", index=False)
        for old in Path("outputs").rglob("*.*"):
            old.unlink()
        try:
            nav.main()
        except KeyError:  # scoring needs every frame, and by then the path has been saved
            assert len(truth) < COUNT
        saved = Path("outputs/phase2")
        path = (saved / "navigation_invented_terms_ground.csv").read_bytes()
        return path, (saved / "navigation_calibration_invented_terms_ground.json").read_bytes()

    lat, lon = origin.to_latlon(*invented.true_path(COUNT).T)
    return run, pd.DataFrame({"frame": range(COUNT), "lat": lat, "lon": lon})


def test_the_path_does_not_depend_on_truth_after_gps_is_lost(navigate):
    run, truth = navigate
    path, calibration = run(truth)
    assert f'"gps_frames": {FIRST_LEG}'.encode() in calibration
    metrics = pd.read_csv("results/phase2_navigation_invented_terms_ground.csv")
    assert metrics.first_frame.eq(FIRST_LEG).all() and metrics.median_error_m.max() < 5

    assert run(truth[:FIRST_LEG]) == (path, calibration)  # the later rows do not exist
    poisoned = truth.copy()
    poisoned.loc[FIRST_LEG:, ["lat", "lon"]] += 0.05  # about 7 km away
    assert run(poisoned) == (path, calibration)
    # The poison was really read, but only by the scoring.
    metrics = pd.read_csv("results/phase2_navigation_invented_terms_ground.csv")
    assert metrics.median_error_m.min() > 5000

    # The comparison can fail: other GPS positions do give another path.
    moved = truth.copy()
    moved.loc[: FIRST_LEG - 1, "lat"] += 0.0003
    assert run(moved)[0] != path


def test_nothing_the_loop_calls_can_open_the_truth_file():
    # The run above replaces Live, so what it calls is checked by reading the code instead.
    folders = ("vision", "fusion", "integrity", "geo")
    files = [path for folder in folders for path in (PACKAGE / folder).glob("*.py")]
    code = {path.name: path.read_text(encoding="utf-8") for path in files}
    code |= {part.__name__: inspect.getsource(part) for part in (nav.Live, nav.navigate)}
    assert len(code) > 20
    for name, text in code.items():
        assert "load_truth" not in text and "truth.csv" not in text, name
