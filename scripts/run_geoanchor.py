"""Run GeoAnchor, somebody else's system for the same task, and score it beside ours.

GeoAnchor (Yusuf Gunel, MIT licence, https://github.com/YusufGUNEL/GeoAnchor) also joins visual
odometry with satellite matching in a particle filter. It is not part of this project: its code
sits unmodified in data/raw/external/geoanchor, with its own environment beside it, and this
script only starts it and reads what it writes. See docs/geoanchor_baseline.md.

    uv run python scripts/run_geoanchor.py data/raw/uav_visloc_sample 03
    uv run python scripts/run_geoanchor.py data/raw/uav_visloc_sample 03 --trial 60
    uv run python scripts/run_geoanchor.py data/raw/uav_visloc_sample 03 --score-only

It runs as its authors ship it: their script for whole flights, no options but the flight. It
reports a standard deviation and an "unreliable" flag, and no radius. How those become a
protection level was fixed before the first run, so that the result could not choose the rule:

    3 sigma    the main rule. No level while its flag is on
    2 sigma    the same with 2, because its authors calibrated the sigma to hold 2 sigma
    flag only  no radius: usable at every alert limit unless its flag is on

Two windows are scored. The first starts after BOTH calibrations (its first 20% of the flight,
our first leg), so neither system is judged on frames it was fitted to. The second starts where
our main table does; GeoAnchor was fitted on the beginning of that one.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import first_scored, read_run
from main_table import SEGMENT_M, flight_runs, live_first, split_of, summarise
from smartdrone.data.held_out import check
from smartdrone.eval.metrics import ALERT_LIMITS_M

HOME = Path("data/processed/geoanchor")
OUT = Path("outputs/phase2/geoanchor")
MAIN, TWO, FLAG = "GeoAnchor, 3 sigma", "GeoAnchor, 2 sigma", "GeoAnchor, flag only"

# Runs inside GeoAnchor's environment. Its scale (metres per pixel) comes from true positions
# of frame pairs spread over the flight, so this notes which frames its own function opens and
# what the same function says when it only gets the calibration stretch.
PROBE = """
import json, sys
sys.path.insert(0, ".")
from src import paths, pipeline
from src.flight import load_flight

flight = load_flight(paths.FULL, sys.argv[1])
opened, image_path = [], flight.image_path
flight.image_path = lambda i: opened.append(int(i)) or image_path(i)
frames = flight.n_frames
calibration = max(12, int(frames * pipeline.CAL_FRAC))
used = pipeline.estimate_drone_gsd(flight)
last = max(opened)
flight.df = flight.df.iloc[:calibration]
early = pipeline.estimate_drone_gsd(flight)
print(json.dumps({"frames": frames, "calibration_frames": calibration,
                  "scale_m_per_px": used, "scale_last_frame_opened": last,
                  "scale_from_calibration_frames_only": early}))
"""


def lay_out(dataset: Path, flight: str, home: Path, frames: int | None) -> None:
    """Give GeoAnchor the folders it expects, without a second copy of the images and the map.

    The images are a directory junction and the map a hard link to our raw files, which it only
    reads. Never delete this folder with a recursive delete: that could follow the junction.
    """
    source, place = dataset / flight, home / "full" / flight
    place.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(source / f"{flight}.csv", dtype=str)
    table.head(frames or len(table)).to_csv(place / f"{flight}.csv", index=False)
    if not (place / f"satellite{flight}.tif").exists():
        os.link(source / f"satellite{flight}.tif", place / f"satellite{flight}.tif")
    if not (place / "drone").exists():
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str((source / "drone").resolve()), str(place / "drone"))
        else:
            (place / "drone").symlink_to((source / "drone").resolve())


def start(external: Path, home: Path, *command: str) -> str:
    """Run something with GeoAnchor's own Python, from its folder, and return what it printed."""
    folder = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    settings = {
        "GEOANCHOR_DATA": str(home.resolve()),
        "HF_HOME": str((HOME / "huggingface").resolve()),  # weights stay out of the user's cache
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # never send a login that may be on this PC
        "PYTHONIOENCODING": "utf-8",
    }
    process = subprocess.Popen(
        [str((external / "geoanchor-env" / folder).resolve()), *command],
        cwd=external / "geoanchor",
        env=os.environ | settings,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait():
        raise SystemExit(f"GeoAnchor stopped with code {process.returncode}")
    return "".join(lines)


def fly(external: Path, home: Path, flight: str, tag: str) -> None:
    """Its own script for whole flights, with nothing chosen but the flight and a file name."""
    results = external / "geoanchor" / "results"
    names = [f"20_multiflight_{tag}.json", f"20_flight_{flight}_{tag}.npz"]
    for name in names:
        (results / name).unlink(missing_ok=True)  # it skips a flight it finds a result for
    start(external, home, "scripts/20_multiflight.py", "--flights", flight, "--tag", tag)
    summary = json.loads((results / names[0]).read_text(encoding="utf-8"))[flight]
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (results / name).exists():
            shutil.move(results / name, OUT / name)  # leaves its folder as we found it
    if summary["durum"] != "tamam":  # its word for "done"
        raise SystemExit(f"GeoAnchor did not finish: {summary['durum']}")


def to_path(external: Path, flight: str, tag: str) -> pd.DataFrame:
    """Its result as one of our path files, with the sigma and flag of its own health code.

    Its script saves the signed error (north, east) and not the position. Adding the true
    position back gives exactly the position it had estimated; nothing else is taken from truth.
    """
    sys.path.insert(0, str(external / "geoanchor"))
    from src.flight import load_flight
    from src.geo import local_m_to_latlon
    from src.health import HealthMonitor

    given = load_flight(HOME / "full", flight)
    frames = pd.read_csv(f"data/processed/{flight}/frames.csv")
    if given.df.filename.tolist() != frames.filename.tolist():
        raise SystemExit("refused: GeoAnchor's frames are not in the order of ours")
    saved = np.load(OUT / f"20_flight_{flight}_{tag}.npz")
    north = given.df.north_m.to_numpy() + saved["err_ne"][:, 0]
    east = given.df.east_m.to_numpy() + saved["err_ne"][:, 1]
    lat, lon = local_m_to_latlon(north, east, given.lat0, given.lon0)

    steps = np.vstack([[np.nan, np.nan], np.c_[saved["odo_dn"], saved["odo_de"]]])
    monitor, sigma, reliable = HealthMonitor(), [], []
    for covariance, measured, step in zip(saved["cov"], saved["measured"], steps, strict=True):
        health = monitor.update(covariance, bool(measured), *step)
        sigma.append(health["sigma_m"])
        reliable.append(health["guvenilir"])  # "reliable"
    reliable = np.array(reliable) & np.isfinite(lat)
    return pd.DataFrame(
        {
            "frame": frames.frame,
            "t": frames.t,
            "lat": lat,
            "lon": lon,
            "pl_m": np.where(reliable, 3 * np.array(sigma), np.nan),
            "sigma_m": sigma,
            "reliable": reliable,
            "measured": saved["measured"],
            "inliers": saved["inliers"].astype(int),
        }
    )


def as_methods(path_csv: Path, truth_csv: Path, first: int) -> dict:
    """GeoAnchor under each rule: method -> alert limit -> runs, as main_table.py wants them."""
    run = read_run(path_csv, truth_csv, first)
    path = pd.read_csv(path_csv)[first:]
    sigma = np.where(path.reliable, path.sigma_m, np.inf)
    methods = {
        name: dict.fromkeys(ALERT_LIMITS_M, [replace(run, protection_m=factor * sigma)])
        for name, factor in ((MAIN, 3), (TWO, 2))
    }
    methods[FLAG] = {
        limit: [replace(run, protection_m=np.where(path.reliable, limit, np.inf))]
        for limit in ALERT_LIMITS_M
    }
    return methods


def score(external: Path, flight: str, path_csv: Path, probe: dict) -> pd.DataFrame:
    truth_csv = Path("data/processed") / flight / "truth.csv"
    ours = max(first_scored(flight), live_first(flight))
    both = max(ours, probe["calibration_frames"])
    rows = []
    for first, note in ((both, "after both calibrations"), (ours, "as in the main table")):
        methods = as_methods(path_csv, truth_csv, first) | flight_runs(flight, truth_csv, first)
        for name, runs in methods.items():
            frames = len(runs[ALERT_LIMITS_M[0]][0])
            about = {"first_frame": first, "frames": frames, "window": note}
            rows.append(about | summarise(name, runs, SEGMENT_M))
    # What its authors publish is over every frame, calibration included, so ours is too here.
    whole = as_methods(path_csv, truth_csv, 0)[MAIN]
    about = {"first_frame": 0, "frames": probe["frames"], "window": "every frame, as published"}
    rows.append(about | summarise("GeoAnchor, our run", whole, SEGMENT_M))
    published = external / "geoanchor" / "results" / "20_multiflight.json"
    theirs = json.loads(published.read_text(encoding="utf-8"))[flight]  # this flight only
    rows.append(
        about
        | {"method": "GeoAnchor, published", "position_given_pct": 100 * theirs["kapsama"]}
        | {"median_m": theirs["medyan_m"], "p90_m": theirs["p90_m"], "max_m": theirs["max_m"]}
    )
    table = pd.DataFrame(rows)
    table.insert(0, "split", split_of(flight))
    table.insert(0, "flight", flight)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="folder that holds the flight's folder")
    parser.add_argument("flight")
    parser.add_argument("--external", type=Path, default=Path("data/raw/external"))
    parser.add_argument("--trial", type=int, metavar="N", help="only the first N frames, unscored")
    parser.add_argument("--score-only", action="store_true", help="use the run already made")
    args = parser.parse_args()
    check(args.flight)  # GeoAnchor's own loader would open a test flight without asking

    if args.trial:
        lay_out(args.dataset, args.flight, HOME / "trial", args.trial)
        fly(args.external, HOME / "trial", args.flight, "smartdrone_trial")
        return
    probe_json = OUT / f"truth_use_{args.flight}.json"
    path_csv = Path(f"outputs/phase2/path_geoanchor_{args.flight}.csv")
    if not args.score_only:
        lay_out(args.dataset, args.flight, HOME, None)
        fly(args.external, HOME, args.flight, "smartdrone")
        probe = start(args.external, HOME, "-c", PROBE, args.flight).splitlines()[-1]
        probe_json.write_text(probe, encoding="utf-8")
        table = to_path(args.external, args.flight, "smartdrone")
        table.to_csv(path_csv, index=False, float_format="%.9g")

    probe = json.loads(probe_json.read_text(encoding="utf-8"))
    table = score(args.external, args.flight, path_csv, probe)
    out = Path(f"results/phase2_geoanchor_{args.flight}.csv")
    table.to_csv(out, index=False, float_format="%.4g")
    shown = ["first_frame", "frames", "method", "median_m", "p90_m", "max_m"]
    shown += [f"{key}_{limit:.0f}m" for limit in ALERT_LIMITS_M for key in ("hmi", "availability")]
    print(table[shown].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\ntrue positions it used: {probe}\npath in {path_csv}, table in {out}")


if __name__ == "__main__":
    main()
