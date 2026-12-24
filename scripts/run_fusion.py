"""Phase 2: fuse odometry with map fixes, and score the result against odometry alone.

Reads outputs/phase2/odometry_<flight>.csv and outputs/phase1/fixes_<flight>.csv. Every method
starts from the first accepted fix.

The aircraft is assumed to have GPS for the first leg (or --gps-frames). True positions from
that stretch, and no others, are used to measure how the camera is mounted, and every later fix
is corrected. Everything is also run without the correction, and the two are compared on the
frames after the stretch only: the result rows with first_frame above 0. The rows with
first_frame 0 cover the whole flight and use no GPS at all.

    uv run python scripts/run_fusion.py data/raw/uav_visloc_sample 03
    uv run python scripts/run_fusion.py --synthetic 20
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.data import flight_config
from smartdrone.data.records import (
    Fix,
    Odometry,
    Record,
    first_fix,
    join_records,
    motions,
    read_records,
    write_records,
)
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.fusion.calibration import Calibrator, first_leg
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import run_particles
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap

SYNTHETIC_AREA_M2 = 8000.0**2


def run_all(records: list[Record], area_m2: float, seed: int) -> dict[str, tuple]:
    """(positions, radii) per method. Odometry alone claims no radius."""
    start = first_fix(records)
    steps, _ = motions(records, KalmanSettings().missing_sigma_mps)
    steps[: start + 1] = 0
    fix = records[start].fix
    odometry = np.array([fix.e, fix.n]) + np.cumsum(steps, axis=0)
    odometry[:start] = np.nan
    return {
        "odometry": (odometry, np.full(len(records), np.nan)),
        "kalman": run_kalman(records),
        "particle": run_particles(records, area_m2, seed=seed),
    }


def score(tracks: dict[str, list[tuple]], truths: list[np.ndarray]) -> pd.DataFrame:
    """Position error of each method over all flights, from the first fix onwards."""
    rows = []
    for name, runs in tracks.items():
        error = np.concatenate(
            [np.linalg.norm(p - truth, axis=1) for (p, _), truth in zip(runs, truths, strict=True)]
        )
        radius = np.concatenate([r for _, r in runs])
        seen = np.isfinite(error)
        error, radius = error[seen], radius[seen]
        rows.append(
            {
                "method": name,
                "frames": len(error),
                "median_m": np.median(error),
                "p90_m": np.quantile(error, 0.9),
                "max_m": error.max(),
                "median_radius_m": np.median(radius),
                "outside_radius_pct": np.nan
                if np.isnan(radius).all()
                else 100 * (error > radius).mean(),
            }
        )
    return pd.DataFrame(rows)


def synthetic_flight(
    rng: np.random.Generator, frames: int = 400
) -> tuple[list[Record], np.ndarray]:
    """Invented flight with a compass bias, lone false fixes and runs of agreeing false fixes."""
    course = np.cumsum(rng.normal(0, 0.05, frames))
    steps = 90 * np.c_[np.sin(course), np.cos(course)]
    truth = np.cumsum(steps, axis=0)
    a, scale = np.radians(rng.normal(0, 3)), rng.normal(1, 0.02)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    measured = scale * steps @ turn + rng.normal(0, 2, (frames, 2))
    fixes = truth + rng.normal(0, 12, (frames, 2))
    lone = rng.random(frames) < 0.03
    fixes[lone] += rng.uniform(-3000, 3000, (lone.sum(), 2))
    for start in rng.integers(40, frames - 40, 2):
        angle, length = rng.uniform(0, 2 * np.pi), rng.integers(3, 15)
        shift = rng.uniform(150, 600) * np.array([np.cos(angle), np.sin(angle)])
        fixes[start : start + length] = truth[start : start + length] + shift
    has_fix, has_odometry = rng.random(frames) < 0.7, rng.random(frames) > 0.01
    # The invented odometry is turned clockwise by a, so a right fix finds a rotation of -a.
    wrong = np.linalg.norm(fixes - truth, axis=1) > 100
    rotation = np.where(wrong, rng.uniform(-20, 20, frames), rng.normal(-np.degrees(a), 1, frames))
    records = [
        Record(
            "synthetic",
            k,
            7.0 * k,
            Odometry(*map(float, measured[k]), (4.0, 0.0, 4.0), bool(has_odometry[k])),
            Fix(*map(float, fixes[k]), (225.0, 0.0, 225.0), {"rotation_deg": float(rotation[k])})
            if has_fix[k]
            else None,
        )
        for k in range(frames)
    ]
    return records, truth


def show(summary: pd.DataFrame) -> None:
    print(summary.set_index("method").T.to_string(float_format=lambda v: f"{v:.1f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--synthetic", type=int, metavar="N", help="run N invented flights")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--gps-frames",
        type=int,
        help="leading frames with GPS, used to calibrate (default: the first leg; 0: none)",
    )
    args = parser.parse_args()

    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        flights = [synthetic_flight(rng) for _ in range(args.synthetic)]
        runs = [run_all(records, SYNTHETIC_AREA_M2, args.seed) for records, _ in flights]
        print(f"{args.synthetic} INVENTED flights: for checking the code, not a result")
        show(
            score({name: [run[name] for run in runs] for name in runs[0]}, [t for _, t in flights])
        )
        return
    if args.dataset is None or args.flight is None:
        parser.error("give a dataset and a flight, or --synthetic N")

    out_dir = Path("outputs/phase2")
    odometry_csv = out_dir / f"odometry_{args.flight}.csv"
    fixes_csv = Path("outputs/phase1") / f"fixes_{args.flight}.csv"
    missing = [str(path) for path in (odometry_csv, fixes_csv) if not path.exists()]
    if missing:
        raise SystemExit(
            f"missing input: {', '.join(missing)}. Make it first, then run this again."
        )

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    with SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat:
        west, south, east, north = sat.bounds
    # The middle of the map: a fixed point that says nothing about where the flight was.
    lat0, lon0 = (south + north) / 2, (west + east) / 2
    origin = LocalFrame(lat0, lon0)
    origin_path = out_dir / f"origin_{args.flight}.json"
    origin_path.write_text(json.dumps({"lat": lat0, "lon": lon0}) + "\n", encoding="utf-8")
    low, high = np.array(origin.to_en(south, west)), np.array(origin.to_en(north, east))

    records_path = out_dir / f"records_{args.flight}.jsonl"
    # The filters and the monitor use the height too, so it has to be above the ground.
    frames = flight_config.load(args.flight).above_ground(
        load_frames(prepared, flight_dir / "drone")
    )
    write_records(join_records(args.flight, odometry_csv, fixes_csv, origin, frames), records_path)
    raw = read_records(records_path)
    area_m2 = float(np.prod(high - low))
    records, runs = raw, {False: run_all(raw, area_m2, args.seed)}

    truth = load_truth(prepared).set_index("frame").loc[[record.frame for record in raw]]
    true_en = np.c_[origin.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    gps = args.gps_frames
    if gps is None:
        gps = first_leg(record.heading_deg for record in raw)
    if gps:
        calibrator = Calibrator()
        records = [
            calibrator.step(record, true_en[k] if k < gps else None) for k, record in enumerate(raw)
        ]
        write_records(records, records_path)
        runs[True] = run_all(records, area_m2, args.seed)
        details = {"gps_frames": gps} | asdict(calibrator.calibration)
        path = out_dir / f"calibration_{args.flight}.json"
        path.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        print(f"calibration: {details}")
    tracks = runs[bool(gps)]

    # One file per method. A blank pl_m means the method claims no radius for that frame, and a
    # blank position means there has been no fix to start from yet.
    index = [record.frame for record in records]
    for name, (positions, radii) in tracks.items():
        lat, lon = origin.to_latlon(positions[:, 0], positions[:, 1])
        table = pd.DataFrame(
            {
                "frame": index,
                "t": [record.t for record in records],
                "lat": lat,
                "lon": lon,
                "pl_m": radii,
            }
        ).replace([np.inf, -np.inf], np.nan)
        path = out_dir / f"path_{name}_{args.flight}.csv"
        table.to_csv(path, index=False, float_format="%.9g")

    # Scoring.
    parts = []
    for first, calibrated in [(0, False)] + ([(gps, False), (gps, True)] if gps else []):
        judged = {name: [(p[first:], r[first:])] for name, (p, r) in runs[calibrated].items()}
        table = score(judged, [true_en[first:]])
        print(f"\nfrom frame {first}, {'with' if calibrated else 'without'} calibration")
        show(table)
        table.insert(0, "calibrated", calibrated)
        table.insert(0, "first_frame", first)
        parts.append(table)
    out_csv = Path("results") / f"phase2_fusion_{args.flight}.csv"
    pd.concat(parts).to_csv(out_csv, index=False, float_format="%.4g")
    fixes = sum(record.fix is not None for record in records)
    gaps = sum(not record.odom.ok for record in records[1:])
    print(f"\n{len(records)} frames, {fixes} with a fix, {gaps} without odometry")
    print(f"paths and records in {out_dir}, summary in {out_csv}")


if __name__ == "__main__":
    main()
