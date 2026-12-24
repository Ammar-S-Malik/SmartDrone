"""Pack one flight into the small data file that web/index.html replays.

Two runs go in. The clean one is the live run of the whole loop, saved by run_navigation.py. For
the other, a fault is injected into the recorded map matches of the same flight: a stretch of
them is moved to one wrong place, as repetitive ground would do (wrong_fixes in eval/stress.py).
The particle filter and the monitor then run on those records with the settings of the live run.
The filter's own radius is kept as well, to show what a system without the monitor would claim.

    uv run python scripts/export_replay.py data/raw/uav_visloc_sample 03

This writes web/data/03.js. It holds positions in metres from the middle of the map and other
numbers, no pictures, because the imagery may not be published. It is a script and not plain JSON
because a page opened straight from disk may not read other files, but may load a script. To
show another flight, export it and add its <script> line to web/index.html.

The file holds true positions, so it is for showing results and is never an input to them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.data.records import Record, motions, read_records, sensors
from smartdrone.data.uav_visloc import load_truth
from smartdrone.eval.metrics import Run, evaluate
from smartdrone.eval.stress import WRONG_FIX_SHIFT_M, wrong_fixes
from smartdrone.fusion.particle import run_particles
from smartdrone.fusion.settings import MotionSettings
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.monitor import MonitorSettings, run_monitor

SEGMENT_M = 5000.0  # stretches counted as separate trials, as in run_navigation.py
SCORES = ["alert_limit_m", "hmi_pct", "availability_pct", "blocks", "blocks_with_hmi"]
SCORES += ["clean_block_bound_pct"]
# Shown on the page: where a flight comes from, and what a reader should know about its result.
ABOUT = {
    "03": (
        "Flight 03 of the UAV-VisLoc dataset (github.com/IntelliSensing/UAV-VisLoc).",
        "Flight 03 is a development flight: the system was built and adjusted while looking at it, "
        "so this is not a test result. On the test flights the monitor did no better than simpler "
        "ways of claiming a radius (docs/test_protocol.md, docs/writeup.md).",
    ),
    "x01": (
        "Flight 01 of the extended UAV-VisLoc set (Zenodo 24442075, CC BY 4.0), with positions "
        "changed to metres and rounded.",
        "Flight x01 is a development flight too, so this is not a test result.",
    ),
}


def numbers(values: np.ndarray) -> list:
    """Tenths of a metre, with null where there is no value (JSON has no nan or infinity)."""
    return [round(float(v), 1) if np.isfinite(v) else None for v in values]


def rounded_up(values: np.ndarray) -> list:
    """As numbers(), but never rounded down.

    The page compares these with a whole number of metres. Rounding 200.04 to 200.0 would turn an
    alarm at 200 m off, and the page would then disagree with the scores.
    """
    return numbers(np.ceil(np.round(values * 10, 6)) / 10)


def track(points: np.ndarray, truth: np.ndarray) -> dict:
    """A path of (east, north) rows and its distance from the truth."""
    error = np.linalg.norm(points - truth, axis=1)
    return {"e": numbers(points[:, 0]), "n": numbers(points[:, 1]), "error": rounded_up(error)}


def scores(error, level, t, truth, first: int) -> list[dict]:
    """One row per alert limit from frame `first` on, by the project's own evaluator."""
    flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
    judged = Run(*(values[first:] for values in (error, level, t, flown)))
    table = evaluate([judged], segment_m=SEGMENT_M)[SCORES].astype(object)
    return table.where(table.notna(), None).to_dict("records")


def run_entry(name: str, points, level, states, t, truth, first: int) -> dict:
    """One run as the page reads it. states holds one word per frame, kept as its first letter."""
    error = np.linalg.norm(points - truth, axis=1)
    return {
        "name": name,
        **track(points, truth),
        "radius": rounded_up(level),
        "state": "".join(str(state)[0] for state in states),
        "scores": scores(error, level, t, truth, first),
    }


def read_live(path_csv: Path, origin: LocalFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(table, positions, radii) of a path file. An empty radius means nothing is promised."""
    path = pd.read_csv(path_csv)
    points = np.full((len(path), 2), np.nan)
    given = (path.lat.notna() & path.lon.notna()).to_numpy()
    points[given] = np.c_[origin.to_en(path.lat[given].to_numpy(), path.lon[given].to_numpy())]
    return path, points, path.pl_m.fillna(np.inf).to_numpy(float)


def judge(records: list[Record], area_m2: float, limit_m: float, growth: str) -> tuple:
    """(positions, the filter's own radii, the monitor's radii, states) for recorded matches."""
    points, own = run_particles(records, area_m2)
    missing = MotionSettings().missing_sigma_mps
    steps, _ = motions(records, missing)
    level, states, _ = run_monitor(
        points,
        own,
        steps,
        np.array([record.odom.ok for record in records]),
        np.array([record.fix is not None for record in records]),
        MonitorSettings(alert_limit_m=limit_m, growth=growth),
        np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in records]),
        **sensors(records, missing),
    )
    return points, own, level, states


def odometry_only(records: list[Record], truth: np.ndarray, first: int) -> np.ndarray:
    """Motion steps added up from the last position that GPS gave."""
    steps, _ = motions(records, MotionSettings().missing_sigma_mps)
    points = np.full(truth.shape, np.nan)
    points[first - 1] = truth[first - 1]
    points[first:] = truth[first - 1] + np.cumsum(steps[first:], axis=0)
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument(
        "--alert-limit", type=float, default=200.0, help="the one the live run was made with"
    )
    parser.add_argument("--growth", default="terms_root", help="likewise")
    parser.add_argument("--fault-frames", type=int, default=20, help="length of the injected run")
    parser.add_argument("--fault-seed", type=int, default=0, help="its place and direction")
    parser.add_argument("--out", type=Path, help="default: web/data/FLIGHT.js")
    args = parser.parse_args()

    source, flight = Path("outputs/phase2"), args.flight
    if flight not in ABOUT:
        raise SystemExit(f"say in ABOUT where flight {flight} comes from before showing it")
    name = f"{flight}_al{args.alert_limit:.0f}"
    live_csv = source / f"navigation_{name}.csv"
    records_path = source / f"records_{flight}.jsonl"
    calibration = source / f"navigation_calibration_{name}.json"
    missing = [str(p) for p in (live_csv, records_path, calibration) if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}. Run run_navigation.py and run_fusion.py")

    # The same origin as run_fusion.py, which wrote the records.
    with SatelliteMap(args.dataset / flight / f"satellite{flight}.tif") as sat:
        west, south, east, north = sat.bounds
    origin = LocalFrame((south + north) / 2, (west + east) / 2)
    size = np.array(origin.to_en(north, east)) - np.array(origin.to_en(south, west))
    records = read_records(records_path)
    path, points, level = read_live(live_csv, origin)
    table = load_truth(Path("data/processed") / flight)
    if not table.frame.tolist() == path.frame.tolist() == [r.frame for r in records]:
        raise SystemExit("the live run, the records and the truth do not have the same frames")
    truth = np.c_[origin.to_en(table.lat.to_numpy(), table.lon.to_numpy())]
    t = path.t.to_numpy(float)
    first = json.loads(calibration.read_text())["gps_frames"]

    broken, span = wrong_fixes(records, args.fault_frames, args.fault_seed)
    where = [k for k, record in enumerate(records) if span[0] <= record.frame <= span[1]]
    if where[0] <= first:
        raise SystemExit("the fault would start while GPS still works: try another --fault-seed")
    found, own, bound, states = judge(broken, float(np.prod(size)), args.alert_limit, args.growth)

    clean = run_entry("Clean flight", points, level, path.state, t, truth, first)
    injected = run_entry("Injected fault", found, bound, states, t, truth, first)
    error = np.linalg.norm(found - truth, axis=1)
    injected["fault"] = {
        "first": where[0],
        "last": where[-1],
        "matches": sum(records[k].fix is not None for k in where),
        "moved_m": WRONG_FIX_SHIFT_M,
    }
    injected["filter"] = {"radius": rounded_up(own), "scores": scores(error, own, t, truth, first)}
    data = {
        "flight": flight,
        "source": ABOUT[flight][0],
        "note": ABOUT[flight][1],
        "gps_frames": first,
        "monitor_limit_m": args.alert_limit,
        "frame": [int(frame) for frame in path.frame],
        "t": numbers(t),
        "truth": {"e": numbers(truth[:, 0]), "n": numbers(truth[:, 1])},
        "odometry": track(odometry_only(records, truth, first), truth),
        "runs": [clean, injected],
    }

    out = args.out or Path("web/data") / f"{flight}.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = f"addFlight({json.dumps(data, separators=(',', ':'), allow_nan=False)});\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"scored from frame {first} on, where GPS is lost; fault in frames {span[0]}-{span[1]}")
    for label, rows in (
        ("clean flight, monitor", clean["scores"]),
        ("INJECTED fault, monitor", injected["scores"]),
        ("INJECTED fault, filter alone", injected["filter"]["scores"]),
    ):
        for row in rows:
            print(
                f"{label:28s} limit {row['alert_limit_m']:3.0f} m: "
                f"HMI {row['hmi_pct']:5.2f}%, available {row['availability_pct']:5.1f}%"
            )
    print(f"{len(t)} frames, {len(text) / 1000:.0f} kB in {out}; open web/index.html")


if __name__ == "__main__":
    main()
