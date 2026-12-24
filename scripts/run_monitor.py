"""Phase 3: put a protection level and a state on every frame of a finished flight.

Reads outputs/phase2/path_particle_<flight>.csv and records_<flight>.jsonl, and writes one
path file per method to outputs/phase3/. The plain monitor takes odometry error as a flat share
of distance. "terms" and "terms_root" build it from step noise, heading bias and scale, added
up or as the root of squares. Each availability idea is tried alone on the plain monitor.

    uv run python scripts/run_monitor.py data/raw/uav_visloc_sample 03 --score
    uv run python scripts/run_monitor.py --synthetic 40

--score opens ground truth, once the paths are saved, and judges the frames after GPS was lost.
It also shows how HMI compares at equal availability, which evaluate_run.py does not. --synthetic
scores the methods on invented flights. Those numbers are for checking the design
and say nothing about real performance.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.data.records import Fix, Odometry, Record, motions, read_records, sensors
from smartdrone.eval.metrics import Run, evaluate, tradeoff
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import run_particles
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.baselines import constant, particle_bound, three_sigma
from smartdrone.integrity.monitor import MonitorSettings, excluded, run_monitor

IDEAS = ("fit_growth", "model_runs", "independent_exit", "parallel_filters")
# Every monitor tried: its name, how odometry error grows, and the idea switched on.
MONITORS = [("monitor", "flat", "")]
MONITORS += [(f"monitor_{idea}", "flat", idea) for idea in IDEAS]
MONITORS += [(f"monitor_{growth}", growth, "") for growth in ("terms", "terms_root")]
SYNTHETIC_AREA_M2 = 8000.0**2
GROUPS = 4  # parallel filters
CONSTANT_M = 50.0
SEGMENT_M = 5000.0  # stretches of one real flight resampled for the intervals


def apply_all(
    records: list[Record],
    particle: tuple[np.ndarray, np.ndarray],
    kalman: tuple[np.ndarray, np.ndarray],
    area_m2: float,
    settings: MonitorSettings,
    seed: int = 0,
) -> dict[str, tuple[np.ndarray, np.ndarray, list, list]]:
    """(positions, levels, states, reasons) per method. Baselines have empty states."""
    steps, _ = motions(records, KalmanSettings().missing_sigma_mps)
    flown = np.cumsum(np.linalg.norm(steps, axis=1))
    ok = np.array([record.odom.ok for record in records])
    fixed = np.array([record.fix is not None for record in records])
    fixes = np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in records])
    measured = sensors(records, KalmanSettings().missing_sigma_mps)
    others = []
    for number in range(GROUPS):
        ignore = excluded(flown, number, GROUPS)
        kept = [replace(r, fix=None) if ignore[k] else r for k, r in enumerate(records)]
        others.append(run_particles(kept, area_m2, seed=seed + 1 + number))

    positions, radii = particle
    blank = [""] * len(records)
    methods = {
        "constant": (positions, constant(positions, CONSTANT_M), blank, blank),
        "kalman_3sigma": (kalman[0], three_sigma(kalman[1]), blank, blank),
        "particle_bound": (positions, particle_bound(radii), blank, blank),
    }
    for name, growth, idea in MONITORS:
        if growth != "flat" and settings.fit_growth:
            continue  # that idea only applies to the flat share
        tried = replace(settings, growth=growth, **({idea: True} if idea else {}))
        given = others if tried.parallel_filters else ()
        out = run_monitor(positions, radii, steps, ok, fixed, tried, fixes, given, **measured)
        methods[name] = (positions, *out)
    return methods


def legged_flight(rng: np.random.Generator) -> tuple[list[Record], np.ndarray]:
    """Invented survey flight: eight parallel legs, with a new compass bias after every turn.

    Two runs of agreeing false fixes are put in. Each also agrees on one wrong rotation and
    scale, which is the hard case for a monitor that learns both from fixes.
    """
    course = np.concatenate(
        [np.r_[np.full(45, 90.0 + 180 * (leg % 2)), np.full(3, 0.0)] for leg in range(8)]
    )
    frames = len(course)
    a = np.radians(course)
    truth = np.cumsum(90 * np.c_[np.sin(a), np.cos(a)], axis=0)
    leg = np.cumsum(np.diff(course, prepend=course[0]) != 0)
    bias = rng.normal(0, 5, leg[-1] + 1)[leg] + np.cumsum(rng.normal(0, 0.05, frames))
    heading = course - bias  # true = recorded + bias
    b, scale = np.radians(bias), rng.normal(1, 0.01)
    steps = np.diff(truth, axis=0, prepend=np.zeros((1, 2)))
    # Odometry computed with a heading that reads too low is turned back by the bias.
    measured = (
        scale
        * np.c_[
            np.cos(b) * steps[:, 0] - np.sin(b) * steps[:, 1],
            np.sin(b) * steps[:, 0] + np.cos(b) * steps[:, 1],
        ]
    )
    measured += rng.normal(0, 5, (frames, 2))

    fixes, rotation = truth + rng.normal(0, 12, (frames, 2)), bias + rng.normal(0, 1, frames)
    lone = rng.random(frames) < 0.03
    fixes[lone] += rng.uniform(-3000, 3000, (lone.sum(), 2))
    rotation[lone] = rng.uniform(-20, 20, lone.sum())
    runs = []
    for start in rng.integers(40, frames - 40, 2):
        runs.append(run := slice(start, start + rng.integers(3, 15)))
        angle, size = rng.uniform(0, 2 * np.pi), rng.uniform(150, 600)
        fixes[run] = truth[run] + size * np.array([np.cos(angle), np.sin(angle)])
        rotation[run] = rng.uniform(-10, 10) + rng.normal(0, 1, len(rotation[run]))
    has_fix, has_odometry = rng.random(frames) < 0.8, rng.random(frames) > 0.003
    # A step measured too long means the frame needs shrinking to fit the map.
    enlarge = 1 / scale + rng.normal(0, 0.01, frames)
    enlarge[lone] = rng.uniform(0.8, 1.25, lone.sum())
    for run in runs:
        enlarge[run] += rng.uniform(-0.1, 0.1)
    records = [
        Record(
            "synthetic",
            k,
            7.0 * k,
            Odometry(*map(float, measured[k]), (25.0, 0.0, 25.0), bool(has_odometry[k])),
            Fix(
                *map(float, fixes[k]),
                (225.0, 0.0, 225.0),
                {"rotation_deg": float(rotation[k]), "scale": float(enlarge[k])},
            )
            if has_fix[k]
            else None,
            heading_deg=float(heading[k] % 360),
        )
        for k in range(frames)
    ]
    return records, truth


def _synthetic_flight(job: tuple[int, MonitorSettings]) -> dict[str, tuple[Run, list]]:
    seed, settings = job
    records, truth = legged_flight(np.random.default_rng([3, seed]))
    particle = run_particles(records, SYNTHETIC_AREA_M2, seed=seed)
    methods = apply_all(records, particle, run_kalman(records), SYNTHETIC_AREA_M2, settings, seed)
    flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
    t = np.array([record.t for record in records])
    return {
        name: (Run(np.linalg.norm(positions - truth, axis=1), levels, t, flown), states)
        for name, (positions, levels, states, _) in methods.items()
    }


def hmi_at(runs: list[Run], limit: float, availability_pct: float) -> float:
    """Lowest HMI a method reaches while still offering this much availability."""
    curve = tradeoff(runs, limit, np.geomspace(0.02, 50, 121))
    return curve.hmi_pct[curve.availability_pct >= availability_pct].min()


def tabulate(runs: dict[str, list[Run]], limit: float, segment_m: float | None) -> pd.DataFrame:
    """One row per method. HMI alone means little, so it comes with availability."""
    rows = []
    for name, flown in runs.items():
        row = evaluate(flown, [limit], segment_m=segment_m).iloc[0]
        kept = ["hmi_pct", "hmi_low_pct", "hmi_high_pct", "availability_pct", "mi_pct"]
        kept += ["missed_events", "error_events", "longest_silent_s"]
        rows.append({"method": name} | row[kept].to_dict())
        for share in (25, 50, 75):
            rows[-1][f"hmi_at_{share}_available"] = hmi_at(flown, limit, share)
    return pd.DataFrame(rows).set_index("method")


def synthetic(flights: int, settings: MonitorSettings, out_dir: Path) -> None:
    with ProcessPoolExecutor(2) as pool:
        scored = list(pool.map(_synthetic_flight, [(k, settings) for k in range(flights)]))
    runs = {name: [flight[name][0] for flight in scored] for name in scored[0]}
    limit = settings.alert_limit_m
    table = tabulate(runs, limit, None)
    table.to_csv(out_dir / f"synthetic_monitor_{limit:.0f}m.csv", float_format="%.4g")
    print(f"{flights} INVENTED flights, alert limit {limit:.0f} m: not a result")
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    for name in ("monitor", "monitor_terms", "monitor_terms_root"):
        if name in runs:
            states = pd.Series([state for flight in scored for state in flight[name][1]])
            shares = (100 * states.value_counts(normalize=True)).round(1)
            print(f"states of {name}, %: {shares.to_dict()}")


def score(names: list[str], flight: str, limit: float, out_dir: Path) -> None:
    """Judge the saved paths of a real flight. The only use of ground truth in this script."""
    from evaluate_run import first_scored, read_run

    truth_csv, first = Path("data/processed") / flight / "truth.csv", first_scored(flight)
    runs = {
        name: [read_run(out_dir / f"path_{name}_{flight}.csv", truth_csv, first)] for name in names
    }
    table = tabulate(runs, limit, SEGMENT_M)
    table.insert(0, "first_frame", first)
    table.to_csv(out_dir / f"score_monitor_{flight}_{limit:.0f}m.csv", float_format="%.4g")
    print(f"\nscored from frame {first} on, alert limit {limit:.0f} m")
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    # The floor is there for errors the filter does not know of. This checks it, and must not
    # be used to choose it.
    (bound,) = runs["particle_bound"]
    floored = np.maximum(bound.protection_m, MonitorSettings().floor_m)
    outside, still = (100 * np.mean(bound.error_m > r) for r in (bound.protection_m, floored))
    print(f"largest error {np.nanmax(bound.error_m):.0f} m; beyond the filter's 99% radius in")
    print(f"{outside:.1f}% of frames, beyond the larger of radius and floor in {still:.1f}%")


def read_path(path_csv: Path, origin: LocalFrame) -> tuple[np.ndarray, np.ndarray]:
    path = pd.read_csv(path_csv)
    positions = np.full((len(path), 2), np.nan)
    given = (path.lat.notna() & path.lon.notna()).to_numpy()
    positions[given] = np.c_[origin.to_en(path.lat[given].to_numpy(), path.lon[given].to_numpy())]
    return positions, path.pl_m.fillna(np.inf).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--synthetic", type=int, metavar="N", help="score N invented flights")
    parser.add_argument("--alert-limit", type=float, default=MonitorSettings().alert_limit_m)
    parser.add_argument("--growth-share", type=float, default=MonitorSettings().growth_share)
    parser.add_argument("--score", action="store_true", help="judge the saved paths by the truth")
    parser.add_argument(
        "--also", nargs="*", choices=IDEAS, default=[], help="ideas switched on in every monitor"
    )
    args = parser.parse_args()
    settings = MonitorSettings(alert_limit_m=args.alert_limit, growth_share=args.growth_share)
    settings = replace(settings, **dict.fromkeys(args.also, True))
    out_dir = Path("outputs/phase3")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        synthetic(args.synthetic, settings, out_dir)
        return
    if args.dataset is None or args.flight is None:
        parser.error("give a dataset and a flight, or --synthetic N")

    source = Path("outputs/phase2")
    inputs = [source / f"path_particle_{args.flight}.csv", source / f"records_{args.flight}.jsonl"]
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise SystemExit(f"missing input: {', '.join(missing)}. Run scripts/run_fusion.py first.")

    # The same origin as run_fusion.py, so that paths and fixes share coordinates.
    with SatelliteMap(args.dataset / args.flight / f"satellite{args.flight}.tif") as sat:
        west, south, east, north = sat.bounds
    origin = LocalFrame((south + north) / 2, (west + east) / 2)
    low, high = np.array(origin.to_en(south, west)), np.array(origin.to_en(north, east))
    records = read_records(inputs[1])
    particle = read_path(inputs[0], origin)
    if len(particle[0]) != len(records):
        raise SystemExit("the path and the records do not have the same frames")
    area_m2 = float(np.prod(high - low))
    methods = apply_all(records, particle, run_kalman(records), area_m2, settings)

    print(f"alert limit {settings.alert_limit_m:.0f} m, {len(records)} frames")
    for name, (positions, levels, states, reasons) in methods.items():
        lat, lon = origin.to_latlon(positions[:, 0], positions[:, 1])
        table = pd.DataFrame(
            {
                "frame": [record.frame for record in records],
                "t": [record.t for record in records],
                "lat": lat,
                "lon": lon,
                "pl_m": levels,
                "state": states,
                "reason": reasons,
            }
        ).replace([np.inf, -np.inf], np.nan)
        table.to_csv(out_dir / f"path_{name}_{args.flight}.csv", index=False, float_format="%.9g")
        share = 100 * np.mean(levels <= settings.alert_limit_m)
        print(f"{name:26s} available {share:5.1f}%, median level {np.median(levels):6.0f} m")
    print(f"paths in {out_dir}; scripts/evaluate_run.py scores them in more detail")
    if args.score:
        score(list(methods), args.flight, settings.alert_limit_m, out_dir)


if __name__ == "__main__":
    main()
