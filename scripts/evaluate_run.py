"""Score a finished run: hazardous frames, availability and time to alert.

The path file has one row for EVERY frame of the truth file: frame, t, lat, lon, pl_m. Where
the system gave no position, leave lat, lon and pl_m empty; the frame counts as unavailable.
Give --run once per flight. --first-frame N leaves out the first N frames, which were flown with
GPS; "auto" reads N from the summary that run_fusion.py wrote for the flight.

    uv run python scripts/evaluate_run.py --run path.csv data/processed/03/truth.csv
    uv run python scripts/evaluate_run.py --synthetic

--synthetic scores made-up flights from toy_integrity.py, to show the evaluator working. Its
noise levels are invented, so its numbers say nothing about the real system.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run, evaluate, tradeoff
from smartdrone.eval.plots import stanford_diagram, tradeoff_curve
from smartdrone.geo.frames import LocalFrame


def first_scored(flight: str) -> int:
    """How many frames at the start were flown with GPS, from the summary of run_fusion.py."""
    summary = Path(f"results/phase2_fusion_{flight}.csv")
    if not summary.exists():
        raise SystemExit(f"{summary} does not exist, so give the first scored frame: --first-frame")
    table = pd.read_csv(summary)
    if "first_frame" not in table:
        raise SystemExit(f"{summary} does not say which frames are scored: run run_fusion.py again")
    return int(table.first_frame.max())


def read_run(path_csv: Path, truth_csv: Path, first: int = 0) -> Run:
    """The run from frame `first` on. The files must still hold every frame of the flight."""
    path, truth = pd.read_csv(path_csv), pd.read_csv(truth_csv)
    if path.frame.tolist() != truth.frame.tolist():
        # Dropping the frames a system could not handle would make it look better than it is.
        raise SystemExit(f"refused: {path_csv} does not have exactly the frames of {truth_csv}")
    if first >= len(path):
        raise SystemExit(f"scoring starts at frame {first}, but there are only {len(path)}")
    local = LocalFrame(truth.lat[0], truth.lon[0])
    east, north = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    given = (path.lat.notna() & path.lon.notna()).to_numpy()
    error = np.full(len(path), np.nan)
    at_e, at_n = local.to_en(path.lat[given].to_numpy(), path.lon[given].to_numpy())
    error[given] = np.hypot(at_e - east[given], at_n - north[given])
    flown = np.r_[0.0, np.cumsum(np.hypot(np.diff(east), np.diff(north)))]
    level = path.pl_m.fillna(np.inf).to_numpy()
    return Run(*(values[first:] for values in (error, level, path.t.to_numpy(), flown)))


def report(name: str, runs: list[Run], segment_m: float | None, out: Path, stem: str) -> None:
    table = evaluate(runs, segment_m=segment_m)
    table.to_csv(out / f"{stem}_metrics.csv", index=False, float_format="%.4g")
    print(f"\n{name}: {len(runs)} flight(s), intervals over {table.blocks[0]} blocks")
    print(table.set_index("alert_limit_m").T.to_string(float_format=lambda v: f"{round(v, 2):g}"))
    for limit in ALERT_LIMITS_M:
        stanford_diagram(runs, limit, out / f"{stem}_stanford_{limit:.0f}m.png", name)


def synthetic(out: Path, flights: int = 60) -> None:
    import toy_integrity as toy

    rng = np.random.default_rng(7)
    train = [toy.flight(rng) for _ in range(20)]
    tests = [toy.flight(rng) for _ in range(flights)]
    seen = [np.isfinite(f[2][:, 0]) for f in train]
    quality = np.concatenate([f[3][s] for f, s in zip(train, seen, strict=True)])
    false = np.concatenate([f[4][s] for f, s in zip(train, seen, strict=True)]).astype(float)
    weights = toy.fitlog(quality, false)

    methods = {"Particle filter": [], "With solution separation": []}
    for number, flight in enumerate(tests):
        estimate = toy.pf(flight, weights, rng)
        true = flight[0]
        error = np.linalg.norm(estimate[:, :2] - true, axis=1)
        flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(true, axis=0), axis=1))]
        seconds = 7.0 * np.arange(len(true))  # frame spacing like flight 03
        separated = toy.separation(flight, estimate)
        for runs, level in zip(methods.values(), (estimate[:, 2], separated), strict=True):
            runs.append(Run(error, level, seconds, flown))
        if number == 0:  # one flight as files, to try --run on
            local = LocalFrame(32.32, 119.85)
            frame = np.arange(len(true))
            for name, points, extra in (
                ("path", estimate[:, :2], {"t": seconds, "pl_m": separated}),
                ("truth", true, {}),
            ):
                lat, lon = local.to_latlon(*points.T)
                pd.DataFrame({"frame": frame, "lat": lat, "lon": lon} | extra).to_csv(
                    out / f"synthetic_{name}.csv", index=False
                )
    for name, runs in methods.items():
        stem = "synthetic_" + name.lower().replace(" ", "_")
        report(f"SYNTHETIC: {name.lower()}", runs, None, out, stem)
    curves = {name: tradeoff(runs, 100.0) for name, runs in methods.items()}
    tradeoff_curve(
        curves, 100.0, out / "synthetic_tradeoff_100m.png", "SYNTHETIC: the price of safety"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", nargs=2, type=Path, action="append", metavar=("PATH", "TRUTH"))
    source.add_argument("--synthetic", action="store_true", help="score made-up flights")
    parser.add_argument("--name", default="run", help="used in titles and file names")
    parser.add_argument(
        "--segment-km",
        type=float,
        default=5.0,
        help="length of the stretches resampled for intervals; 0 resamples whole flights",
    )
    parser.add_argument(
        "--first-frame",
        default="0",
        help="where scoring starts, or auto to read it from the flight's fusion summary",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        synthetic(args.out)
    else:
        runs = []
        for path_csv, truth_csv in args.run:
            # The truth file sits in the folder named after its flight.
            auto = args.first_frame == "auto"
            first = first_scored(truth_csv.parent.name) if auto else int(args.first_frame)
            runs.append(read_run(path_csv, truth_csv, first))
            print(f"{path_csv}: {len(runs[-1])} frames scored, from row {first}")
        report(args.name, runs, 1000 * args.segment_km or None, args.out, args.name)
    print(f"\ntables and pictures in {args.out}")


if __name__ == "__main__":
    main()
