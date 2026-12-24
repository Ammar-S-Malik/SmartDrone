"""The report on the test flights: what docs/test_protocol.md promised, computed one way only.

    uv run python scripts/test_report.py save x01
    uv run python scripts/test_report.py inject x01
    uv run python scripts/test_report.py pool x05 x06 x08 x10

`save` and `inject` are stages of a flight's run. `save` opens the truth and keeps, for every
method, the error and the claimed radius of each frame flown without GPS. `inject` does the same
after putting wrong fixes that agree into the flight, because a flight may hold no dangerous
error of its own, and then it cannot show what a monitor is for. `pool` joins the saved flights,
so it opens no flight again. It writes these tables and prints the verdicts:

    results/test_table.csv             every method on every flight, and on all of them together
    results/test_matched.csv           monitor against each baseline at the same availability,
                                       on the flights as flown and with wrong fixes put in
    results/test_injected.csv          every method with wrong fixes put in, by how many
    results/test_flights.csv           what became of each flight

Together, frames are pooled and whole flights are resampled for the intervals, because frames
of one flight fail together. A flight that could not be navigated counts as one where no method
ever gave a position. Frames with a wrong reference (configs/splits.toml) are not scored; a row
marked "all frames" shows what they would have changed.
"""

import argparse
import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from download_uav_visloc import CONVERTED
from evaluate_run import first_scored
from main_table import (
    LIVE_LIMIT_M,
    MONITOR_ROOT,
    SEGMENT_M,
    Runs,
    flight_runs,
    live_first,
    monitor_levels,
    saved_filter,
    scaled_to,
    summarise,
)
from run_stress import Case, load_flight, pooled, run_case, seeds
from smartdrone.data import held_out
from smartdrone.data.uav_visloc import bad_reference
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run, evaluate
from smartdrone.eval.plots import CONSTANT, KALMAN, LIVE, ODOMETRY, OWN
from smartdrone.eval.stress import TESTS

OUT, RESULTS = Path("outputs/evaluation"), Path("results")
BASELINES = (KALMAN, CONSTANT, OWN)
SAMPLES = 10000
# A single fix is only good to about 6 m, so no filter can honestly claim less than this. The
# particle filter does so when one particle is left with all the weight, for a frame, after a
# stretch without odometry (1 of 817 frames of x01).
COLLAPSED_M = 5.0
RUN_COLUMNS = ["error_m", "protection_m", "t_s", "distance_m"]
# NOT the system. The ablation could not say whether the 1,000 m look-back earns its price, so
# the frozen monitor is also scored without it. It takes no part in any verdict.
SHORT = "Extra: monitor without the 1,000 m look-back"
SHORT_WINDOWS_M = (500.0,)
PLACEMENTS = 10  # of each length of a run of wrong fixes, in each flight
INJECTED = "wrong fixes"
INJECTED_COLUMNS = ["wrong_fixes", "placement", "method", "alert_limit_m", "frame", *RUN_COLUMNS]
INJECTED_COLUMNS += ["bad_reference"]
AS_FLOWN, PUT_IN = "as flown", "wrong fixes put in"
NAMES = {
    "kalman 3 sigma": KALMAN,
    "constant": CONSTANT,
    "particles": OWN,
    "monitor terms_root": MONITOR_ROOT,
}


# --- One flight ---------------------------------------------------------------------------


def save_flight(flight: str) -> None:
    held_out.check(flight)
    prepared = Path("data/processed") / flight
    first = max(first_scored(flight), live_first(flight))
    names = pd.read_csv(prepared / "frames.csv").filename[first:]
    bad = bad_reference(flight, names)
    parts, runs = [], flight_runs(flight, prepared / "truth.csv", first)
    records, particle = saved_filter(flight)
    runs[SHORT] = {
        limit: [
            replace(
                runs[OWN][limit][0],
                protection_m=monitor_levels(
                    records, particle, limit, "terms_root", windows_m=SHORT_WINDOWS_M
                )[first:],
            )
        ]
        for limit in ALERT_LIMITS_M
    }
    for method, by_limit in runs.items():
        for limit, (run,) in by_limit.items():
            table = pd.DataFrame(vars(run)).assign(method=method, alert_limit_m=limit)
            parts.append(table.assign(frame=first + np.arange(len(run)), bad_reference=bad))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"scored_{flight}.csv"
    pd.concat(parts).to_csv(out, index=False, float_format="%.6g")
    print(f"{len(names)} frames from frame {first} on, {bad.sum()} with a wrong reference: {out}")


def inject(flight: str, dataset: Path, workers: int = 2) -> None:
    """Fly the saved records again with runs of wrong fixes put in, and keep every judged frame."""
    held_out.check(flight)
    number = [test.name for test in TESTS].index(INJECTED)
    flown, cases = load_flight(dataset, flight, 0), []
    for strength in TESTS[number].strengths:
        try:
            chosen = seeds(flown, number, strength, PLACEMENTS)
        except ValueError as problem:  # the flight is too short for a run this long
            print(f"{strength:g} frames: left out, {problem}")
            continue
        cases += [
            Case(dataset, flight, (), ("terms_root",), seed, number, strength) for seed in chosen
        ]
    frames = pd.read_csv(Path("data/processed") / flight / "frames.csv")
    t, bad = frames.t.to_numpy(), bad_reference(flight, frames.filename)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the processes started below inherit this
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_case, cases))
    parts = [pd.DataFrame(columns=INJECTED_COLUMNS)]
    for case, scored in results:
        for (method, limit), part in scored.items():
            frame = np.abs(part.run.t_s[:, None] - t).argmin(axis=1)
            table = pd.DataFrame(vars(part.run)).assign(
                method=NAMES[method], alert_limit_m=limit, frame=frame, bad_reference=bad[frame]
            )
            parts.append(table.assign(wrong_fixes=case.strength, placement=case.seed))
    out = OUT / f"injected_{flight}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.concat([part for part in parts if len(part)] or parts)
    table[INJECTED_COLUMNS].to_csv(out, index=False, float_format="%.6g")
    print(f"{len(cases)} flights with wrong fixes put in: {out}")


def read_flight(flight: str, with_bad: bool = False) -> Runs:
    table = pd.read_csv(OUT / f"scored_{flight}.csv")
    if not with_bad:
        table = table[~table.bad_reference]
    runs: Runs = {}
    for (method, limit), rows in table.groupby(["method", "alert_limit_m"], sort=False):
        runs.setdefault(method, {})[limit] = [Run(*(rows[name] for name in RUN_COLUMNS))]
    return runs


def read_injected(flight: str) -> dict[float, Runs]:
    """The judged stretches by number of wrong fixes, each placement as a run of its own."""
    table = pd.read_csv(OUT / f"injected_{flight}.csv")
    table = table[~table.bad_reference.astype(bool)]
    runs: dict[float, Runs] = {}
    keys = ["wrong_fixes", "method", "alert_limit_m", "placement"]
    for (count, method, limit, _), rows in table.groupby(keys, sort=False):
        by_limit = runs.setdefault(count, {}).setdefault(method, {})
        by_limit.setdefault(limit, []).append(Run(*(rows[name] for name in RUN_COLUMNS)))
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

    A frame where the baseline's radius had collapsed is never held against it. That is a fault
    in the filter's arithmetic and not a claim, and counting it would make us look better.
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
    meant = [
        replace(new, error_m=np.where(old.protection_m < COLLAPSED_M, 0, new.error_m))
        for new, old in zip(same, theirs, strict=True)
    ]
    our_bad, their_bad = hazardous(ours, limit_m), hazardous(meant, limit_m) * available / reached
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
    injected = (OUT / f"injected_{flight}.csv").exists()
    return row | {"navigated": scored, "wrong_fixes_put_in": injected, "why_not": why}


def injected_rows(flight: str, by_count: dict[float, Runs]) -> list[dict]:
    """One row per length of the run of wrong fixes, method and limit."""
    kept = ["frames", "hmi_pct", "availability_pct", "mi_pct"]
    kept += ["error_events", "missed_events", "alert_median_s", "longest_silent_s"]
    rows = []
    for count, runs in by_count.items():
        for method, by_limit in runs.items():
            for limit, placed in by_limit.items():
                about = {"flight": flight, "wrong_fixes": count, "method": method}
                about |= {"alert_limit_m": limit, "placements": len(placed)}
                rows.append(about | evaluate(placed, (limit,)).iloc[0][kept].to_dict())
    return rows


def verdicts(case: str, runs: Runs) -> list[dict]:
    """The monitor against each baseline at the same availability, one run per flight."""
    return [
        {"case": case, "alert_limit_m": limit, "baseline": baseline, "flights": len(ours)}
        | compare(ours, runs[baseline][limit], limit)
        for limit in ALERT_LIMITS_M
        if (ours := runs[MONITOR_ROOT][limit])
        for baseline in BASELINES
    ]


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
    fair = verdicts(AS_FLOWN, everything)

    # A flight that was not navigated has nowhere to put wrong fixes, so it is not in this part.
    broken = {
        row["flight"]: read_injected(row["flight"]) for row in fates if row["wrong_fixes_put_in"]
    }
    injected, by_count, by_flight = [], {}, {}
    for flight, counts in broken.items():
        injected += injected_rows(flight, counts)
        for method in NAMES.values():
            for limit in ALERT_LIMITS_M:
                placed = [run for runs in counts.values() for run in runs[method][limit]]
                by_flight.setdefault(method, {}).setdefault(limit, []).append(pooled(placed))
                for count, runs in counts.items():
                    joined = by_count.setdefault(count, {}).setdefault(method, {})
                    joined.setdefault(limit, []).extend(runs[method][limit])
    injected += injected_rows("all", by_count)
    if broken:
        fair += verdicts(PUT_IN, by_flight)
    injected, fair = pd.DataFrame(injected), pd.DataFrame(fair)
    RESULTS.mkdir(exist_ok=True)
    roles = {held_out.is_test(flight) for flight in flights}
    kind = "test" if roles == {True} else "trial"  # not a result on flights we developed on
    folder = RESULTS if kind == "test" else OUT
    pd.DataFrame(fates).to_csv(folder / f"{kind}_flights.csv", index=False)
    table.to_csv(folder / f"{kind}_table.csv", index=False, float_format="%.4g")
    fair.to_csv(folder / f"{kind}_matched.csv", index=False, float_format="%.4g")
    injected.to_csv(folder / f"{kind}_injected.csv", index=False, float_format="%.4g")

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
    if broken:
        together = injected[(injected.flight == "all") & (injected.alert_limit_m == LIVE_LIMIT_M)]
        print(f"\nwrong fixes put in, all flights, alert limit {LIVE_LIMIT_M:.0f} m")
        print(together.drop(columns=["flight", "alert_limit_m"]).round(2).to_string(index=False))
    print(f"\n{MONITOR_ROOT}, against each baseline at the same availability")
    print(fair.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\ntables in {folder.as_posix()}/{kind}_*.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("save", "inject", "pool"))
    parser.add_argument("flights", nargs="+", metavar="flight")
    parser.add_argument("--dataset", type=Path, default=CONVERTED, help="where the maps are")
    args = parser.parse_args()
    if args.what == "save":
        for flight in args.flights:
            save_flight(flight)
    elif args.what == "inject":
        for flight in args.flights:
            inject(flight, args.dataset)
    else:
        pool(args.flights)


if __name__ == "__main__":
    main()
