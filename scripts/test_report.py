"""The report on the test flights: what docs/test_protocol.md promised, computed one way only.

    uv run python scripts/test_report.py save x01
    uv run python scripts/test_report.py pool x05 x06 x08 x10

`save` is a stage of a flight's run. It opens the truth and keeps, for every method, the error
and the claimed radius of each frame flown without GPS. `pool` joins the saved flights, so it
opens no flight again. It writes three tables and prints the verdicts:

    results/test_table.csv      every method on every flight, and on all of them together
    results/test_matched.csv    monitor against each baseline at the same availability
    results/test_flights.csv    what became of each flight

Together, frames are pooled and whole flights are resampled for the intervals, because frames
of one flight fail together. A flight that could not be navigated counts as one where no method
ever gave a position. Frames with a wrong reference (configs/splits.toml) are not scored; a row
marked "all frames" shows what they would have changed.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import first_scored
from main_table import (
    LIVE_LIMIT_M,
    MONITOR_ROOT,
    SEGMENT_M,
    Runs,
    flight_runs,
    live_first,
    scaled_to,
    summarise,
)
from smartdrone.data import held_out
from smartdrone.data.uav_visloc import bad_reference
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run
from smartdrone.eval.plots import CONSTANT, KALMAN, LIVE, ODOMETRY, OWN

OUT, RESULTS = Path("outputs/evaluation"), Path("results")
BASELINES = (KALMAN, CONSTANT, OWN)
SAMPLES = 10000
RUN_COLUMNS = ["error_m", "protection_m", "t_s", "distance_m"]


# --- One flight ---------------------------------------------------------------------------


def save_flight(flight: str) -> None:
    held_out.check(flight)
    prepared = Path("data/processed") / flight
    first = max(first_scored(flight), live_first(flight))
    names = pd.read_csv(prepared / "frames.csv").filename[first:]
    bad = bad_reference(flight, names)
    parts = []
    for method, by_limit in flight_runs(flight, prepared / "truth.csv", first).items():
        for limit, (run,) in by_limit.items():
            table = pd.DataFrame(vars(run)).assign(method=method, alert_limit_m=limit)
            parts.append(table.assign(frame=first + np.arange(len(run)), bad_reference=bad))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"scored_{flight}.csv"
    pd.concat(parts).to_csv(out, index=False, float_format="%.6g")
    print(f"{len(names)} frames from frame {first} on, {bad.sum()} with a wrong reference: {out}")


def read_flight(flight: str, with_bad: bool = False) -> Runs:
    table = pd.read_csv(OUT / f"scored_{flight}.csv")
    if not with_bad:
        table = table[~table.bad_reference]
    runs: Runs = {}
    for (method, limit), rows in table.groupby(["method", "alert_limit_m"], sort=False):
        runs.setdefault(method, {})[limit] = [Run(*(rows[name] for name in RUN_COLUMNS))]
    return runs


def nothing(frames: int) -> Run:
    """A flight, or part of one, where no position was ever given."""
    count = np.arange(frames, dtype=float)
    return Run(np.full(frames, np.nan), np.full(frames, np.inf), count, count)


# --- The comparison -----------------------------------------------------------------------


def hazardous(runs: Sequence[Run], limit_m: float) -> np.ndarray:
    """Hazardous frames in each flight."""
    return np.array(
        [((r.error_m > limit_m) & (r.protection_m <= limit_m)).sum() for r in runs], float
    )


def compare(ours: list[Run], theirs: list[Run], limit_m: float) -> dict:
    """Our HMI against a baseline's, with its levels scaled until it is available as often.

    One factor serves all flights. A constant level can only be available everywhere or
    nowhere, so it is taken as answering on a random part of the frames, as many as we do.

    The interval resamples whole flights, the same ones for both, because a hard flight is hard
    for every method. With four flights it leaves out zero only if at least three of them point
    the same way: a draw misses two given flights in 1 of 16 cases, which is more than 2.5%.
    """
    frames = np.array([len(run) for run in ours], float)
    available = sum((run.protection_m <= limit_m).sum() for run in ours) / frames.sum()
    row = {"availability_pct": 100 * available}
    if available == 0:
        return row | {"verdict": "FAILS: the monitor is never available"}
    same = scaled_to(theirs, limit_m, 100 * available)
    if same is None:
        return row | {"verdict": "the baseline is not available this often at any scale"}
    reached = sum((run.protection_m <= limit_m).sum() for run in same) / frames.sum()
    our_bad, their_bad = hazardous(ours, limit_m), hazardous(same, limit_m) * available / reached
    draws = np.random.default_rng(0).integers(0, len(ours), (SAMPLES, len(ours)))
    gain = 100 * (their_bad - our_bad)  # positive: the monitor had fewer hazardous frames
    spread = gain[draws].sum(axis=1) / frames[draws].sum(axis=1)
    low, high = np.percentile(spread, [2.5, 97.5]) if len(ours) > 1 else (np.nan, np.nan)
    mean = gain.sum() / frames.sum()
    if mean < 0:
        verdict = "FAILS: more hazardous frames than the baseline"
    elif low > 0:
        verdict = "better than the baseline"
    else:
        verdict = "no difference shown"
    return row | {
        "monitor_hmi_pct": 100 * our_bad.sum() / frames.sum(),
        "baseline_hmi_pct": 100 * their_bad.sum() / frames.sum(),
        "difference_pct": mean,
        "low_pct": low,
        "high_pct": high,
        "verdict": verdict,
    }


# --- All flights --------------------------------------------------------------------------


def fate(flight: str) -> dict:
    """What became of a flight: how far it got, and why it stopped if it did."""
    path = RESULTS / f"setup_{flight}.json"
    if not path.exists():
        raise SystemExit(f"{flight} has not been run yet: there is no {path.as_posix()}")
    setup = json.loads(path.read_text(encoding="utf-8"))
    row = {name: setup.get(name) for name in ("flight", "frames", "gps_frames")}
    scored = (OUT / f"scored_{flight}.csv").exists()
    why = "" if scored else setup.get("stopped", "stopped after set-up: see the run's log")
    return row | {"navigated": scored, "why_not": why}


def rows_for(flight: str, runs: Runs, segment_m: float | None) -> list[dict]:
    return [
        {"flight": flight} | summarise(method, by_limit, segment_m)
        for method, by_limit in runs.items()
    ]


def pool(flights: list[str]) -> None:
    fates = [fate(flight) for flight in flights]
    flown = {row["flight"]: read_flight(row["flight"]) for row in fates if row["navigated"]}
    if not flown:
        raise SystemExit("no flight could be navigated, so there is nothing to compare")
    rows, everything = [], {}
    for flight, runs in flown.items():
        rows += rows_for(flight, runs, SEGMENT_M)
        if pd.read_csv(OUT / f"scored_{flight}.csv").bad_reference.any():
            rows += rows_for(f"{flight}, all frames", read_flight(flight, True), SEGMENT_M)
    for method in next(iter(flown.values())):
        for limit in ALERT_LIMITS_M:
            joined = [
                flown[row["flight"]][method][limit][0]
                if row["navigated"]
                else nothing(row["frames"] - row["gps_frames"])
                for row in fates
            ]
            everything.setdefault(method, {})[limit] = joined
    rows += rows_for("all", everything, None)
    table = pd.DataFrame(rows).rename(columns={"stretches": "blocks"})
    # The live loop was told one limit. Judged at another, its alarms end at the wrong moment.
    for limit in set(ALERT_LIMITS_M) - {LIVE_LIMIT_M}:
        table.loc[table.method == LIVE, table.columns.str.endswith(f"_{limit:.0f}m")] = np.nan
    fair = [
        {"alert_limit_m": limit, "baseline": baseline}
        | compare(everything[MONITOR_ROOT][limit], everything[baseline][limit], limit)
        for limit in ALERT_LIMITS_M
        for baseline in BASELINES
    ]
    fair = pd.DataFrame(fair)
    RESULTS.mkdir(exist_ok=True)
    roles = {held_out.is_test(flight) for flight in flights}
    kind = "test" if roles == {True} else "trial"  # not a result on flights we developed on
    folder = RESULTS if kind == "test" else OUT
    pd.DataFrame(fates).to_csv(folder / f"{kind}_flights.csv", index=False)
    table.to_csv(folder / f"{kind}_table.csv", index=False, float_format="%.4g")
    fair.to_csv(folder / f"{kind}_matched.csv", index=False, float_format="%.4g")

    if kind == "trial":
        print("TRIAL: not only test flights, so this shows the procedure and is no result\n")
    print(pd.DataFrame(fates).to_string(index=False))
    for limit in ALERT_LIMITS_M:
        shown = ["flight", "method", "median_m", "p90_m"]
        names = ("hmi", "hmi_low", "hmi_high", "availability", "availability_low")
        shown += [f"{name}_{limit:.0f}m" for name in (*names, "availability_high")]
        shown += [f"{name}_{limit:.0f}m" for name in ("error_events", "missed_events")]
        shown += [f"alert_median_s_{limit:.0f}m"]
        part = table.loc[table.method != ODOMETRY, shown]
        part.columns = part.columns.str.removesuffix(f"_{limit:.0f}m")
        print(f"\nalert limit {limit:.0f} m, HMI and availability in %")
        print(part.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\n{MONITOR_ROOT}, against each baseline at the same availability")
    print(fair.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\ntables in {folder.as_posix()}/{kind}_*.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("save", "pool"))
    parser.add_argument("flights", nargs="+", metavar="flight")
    args = parser.parse_args()
    if args.what == "save":
        for flight in args.flights:
            save_flight(flight)
    else:
        pool(args.flights)


if __name__ == "__main__":
    main()
