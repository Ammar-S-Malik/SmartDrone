"""Phase 4: break one thing at a time and see whether the system says so before it matters.

Each test in smartdrone/eval/stress.py is run at several strengths, each at several places. Every
method gets the same broken records, and is scored from the first broken frame until 5 km after
the last one, so a short fault is not hidden by a long quiet flight. The unbroken flight is
scored over the same stretch, to tell what the fault caused from what was wrong already. Rows
with hazardous frames are never left out. "expected miss" marks faults that the monitor cannot
see by design.

"alarms anyway" marks a method that is hardly available even without a fault. Always alarming
gives a perfect HMI, so a clean row from such a method proves nothing. For the same reason every
method is scored a second time with its levels scaled until it is available as often as the
reference monitor on the same frames (the columns ending in "matched").

    uv run python scripts/run_stress.py data/raw/uav_visloc_sample 03
    uv run python scripts/run_stress.py data/raw/uav_visloc_sample 03 --only "wrong fixes" jump
    uv run python scripts/run_stress.py --synthetic
    uv run python scripts/run_stress.py data/raw/uav_visloc_sample 03 \\
        --only "rising ground" "wrong fixes" --growth terms_root terms_ground \\
        --out results/phase4_rising_ground_03.csv

--only runs some of the tests and puts their rows into the table of earlier runs, so a long run
can be done in pieces. Real flights need outputs/phase2/records_<flight>.jsonl from run_fusion.py.
All placements lie in ONE flight, and stretches of them overlap, so the intervals say nothing
about other flights and are too narrow even for this one. --synthetic uses invented flights and
checks the code; its numbers say nothing about the real system.
"""

import argparse
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import first_scored
from main_table import scaled_to
from run_monitor import CONSTANT_M, SEGMENT_M, SYNTHETIC_AREA_M2, legged_flight
from smartdrone.data.records import Record, motions, read_records, sensors
from smartdrone.data.uav_visloc import load_truth
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run, bootstrap, evaluate, events
from smartdrone.eval.stress import TESTS, Span
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import run_particles
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.baselines import constant, particle_bound, three_sigma
from smartdrone.integrity.monitor import MonitorSettings, State, run_monitor

RECOVERY_M = 5000.0
USABLE_PCT = 10.0  # availability without a fault, below which a clean row means nothing
WHOLE_FLIGHT_RUNS = 4  # faults that last the whole flight have no place to vary
MONITOR_OPTIONS = ("fit_growth", "model_runs", "independent_exit")
GROWTHS = ("flat", "terms", "terms_root", "terms_ground")
FALSE_FIX_M = 60.0  # five standard deviations of the invented fixes
UNBROKEN = "nothing broken"

# What a method claims at one alert limit: (positions, protection levels, states or None).
Track = tuple[np.ndarray, np.ndarray, list[State] | None]


@dataclass(frozen=True)
class Flight:
    records: list[Record]
    truth: np.ndarray  # (east, north) by frame number, for scoring only
    area_m2: float
    first: int = 0  # frames before this one were flown with GPS and are not judged


@dataclass(frozen=True)
class Case:
    """One fault at one place, or the unbroken flight if test is None."""

    dataset: Path | None  # None for an invented flight
    flight: str
    options: tuple[str, ...]
    growths: tuple[str, ...]
    seed: int
    test: int | None = None
    strength: float = 0.0


@dataclass(frozen=True)
class Scored:
    run: Run
    states: list[State]
    unbroken: Run  # the same stretch without the fault


def records_path(flight: str) -> Path:
    return Path("outputs/phase2") / f"records_{flight}.jsonl"


@lru_cache(maxsize=2)
def load_flight(dataset: Path | None, flight: str, number: int) -> Flight:
    if dataset is None:
        records, truth = legged_flight(np.random.default_rng([4, number]))
        # These flights come with false fixes of their own. Here each test should break one
        # thing only, so they are taken out first.
        records = [
            replace(record, fix=None)
            if record.fix and np.hypot(*(truth[k] - (record.fix.e, record.fix.n))) > FALSE_FIX_M
            else record
            for k, record in enumerate(records)
        ]
        return Flight(records, truth, SYNTHETIC_AREA_M2)
    # The same origin as run_fusion.py, which wrote the records.
    with SatelliteMap(dataset / flight / f"satellite{flight}.tif") as sat:
        west, south, east, north = sat.bounds
    origin = LocalFrame((south + north) / 2, (west + east) / 2)
    size = np.array(origin.to_en(north, east)) - np.array(origin.to_en(south, west))
    truth = load_truth(Path("data/processed") / flight)
    truth_en = np.c_[origin.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    records = read_records(records_path(flight))
    return Flight(records, truth_en, float(np.prod(size)), first_scored(flight))


def navigate(
    records: list[Record],
    area_m2: float,
    seed: int,
    options: tuple[str, ...],
    growths: tuple[str, ...],
) -> dict[tuple[str, float], Track]:
    """The track per (method, alert limit). This is all a real system would see."""
    if all(record.fix is None for record in records):
        positions, radii = np.full((len(records), 2), np.nan), np.full(len(records), np.inf)
        kalman = positions, radii
    else:
        kalman = run_kalman(records)
        positions, radii = run_particles(records, area_m2, seed=seed)
    # With the gaps filled as the filters fill them. The raw numbers of a failed step are zeros.
    motion, _ = motions(records, KalmanSettings().missing_sigma_mps)
    motion_ok = np.array([record.odom.ok for record in records])
    fixed = np.array([record.fix is not None for record in records])
    fixes = np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in records])
    measured = sensors(records, KalmanSettings().missing_sigma_mps)
    tracks = {}
    for limit in ALERT_LIMITS_M:
        tracks["constant", limit] = positions, constant(positions, CONSTANT_M), None
        tracks["kalman 3 sigma", limit] = kalman[0], three_sigma(kalman[1]), None
        tracks["particles", limit] = positions, particle_bound(radii), None
        # The monitor's rule for ending an alarm depends on the limit, so each has its own run.
        for growth in growths:
            # fit_growth learns the flat share, so the other models do without it.
            on = [option for option in options if growth == "flat" or option != "fit_growth"]
            settings = MonitorSettings(
                alert_limit_m=limit, growth=growth, **dict.fromkeys(on, True)
            )
            levels, states, _ = run_monitor(
                positions, radii, motion, motion_ok, fixed, settings, fixes, **measured
            )
            tracks[f"monitor {growth}", limit] = positions, levels, states
    return tracks


def score(
    records: list[Record], track: Track, flight: Flight, span: Span
) -> tuple[Run, list[State]]:
    """The judged stretch, and the monitor's states over it."""
    (positions, levels, states), truth = track, flight.truth
    frames = np.array([record.frame for record in records])
    # Measured along the whole flight, so ground skipped by a jump still counts as flown.
    flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
    judged = (frames >= max(span[0], flight.first)) & (flown[frames] <= flown[span[1]] + RECOVERY_M)
    error = np.linalg.norm(positions - truth[frames], axis=1)
    t = np.array([record.t for record in records])
    run = Run(error[judged], levels[judged], t[judged], flown[frames][judged])
    return run, [states[k] for k in np.flatnonzero(judged)] if states else []


@lru_cache(maxsize=2)
def unbroken(
    dataset: Path | None,
    flight_name: str,
    number: int,
    options: tuple[str, ...],
    growths: tuple[str, ...],
) -> tuple[Flight, dict]:
    flight = load_flight(dataset, flight_name, number)
    return flight, navigate(flight.records, flight.area_m2, 0, options, growths)


def run_case(case: Case) -> tuple[Case, dict[tuple[str, float], Scored]]:
    number = case.seed if case.dataset is None else 0  # which invented flight
    flight, before = unbroken(case.dataset, case.flight, number, case.options, case.growths)
    records, span = flight.records, (flight.records[0].frame, flight.records[-1].frame)
    tracks = before
    if case.test is not None:
        records, span = TESTS[case.test].apply(records, case.strength, case.seed)
        tracks = navigate(records, flight.area_m2, case.seed, case.options, case.growths)
    return case, {
        key: Scored(
            *score(records, track, flight, span),
            score(flight.records, before[key], flight, span)[0],
        )
        for key, track in tracks.items()
    }


def seeds(flight: Flight, test: int, strength: float, runs: int) -> list[int]:
    """Seeds that give different faults, and none that starts while GPS still works."""
    found, seen, whole = [], [], TESTS[test].whole_flight
    for seed in range(4 * runs):
        records, span = TESTS[test].apply(flight.records, strength, seed)
        if (whole or span[0] >= flight.first) and records not in seen:
            found.append(seed)
            seen.append(records)
        if len(found) == (min(runs, WHOLE_FLIGHT_RUNS) if whole else runs):
            break
    return found


def pooled(runs: list[Run]) -> Run:
    """All frames as one run, for rates only: its time and distance mean nothing."""
    error, level = (
        np.concatenate([getattr(r, n) for r in runs]) for n in ("error_m", "protection_m")
    )
    return Run(error, level, np.zeros(len(error)), np.zeros(len(error)))


def blocks_of(runs: list[Run], whole: bool) -> list[Run]:
    """What the intervals resample: placements, or stretches of ground.

    A fault that lasts the whole flight has no placements. Its runs all cover the same ground,
    so each stretch of that ground is drawn or left out in all of them together.
    """
    if not whole:
        return runs
    return [pooled(list(parts)) for parts in zip(*(r.split(SEGMENT_M) for r in runs), strict=True)]


def matched(blocks: list[Run], limit: float, target_pct: float) -> dict[str, float]:
    """HMI once the levels are scaled so that this share of the same frames is available.

    The factor is picked with hindsight, for each fault by itself, which favours the method.
    """
    names = ("availability_matched_pct", "hmi_matched_pct", "hmi_matched_low_pct")
    names = (*names, "hmi_matched_high_pct")
    scaled = scaled_to(blocks, limit, target_pct)
    if scaled is None:
        return dict.fromkeys(names, np.nan)
    rates = evaluate([pooled(scaled)], (limit,)).iloc[0]
    low, high = bootstrap(scaled, limit)[:, 1]
    return dict(zip(names, (rates.availability_pct, rates.hmi_pct, low, high), strict=True))


def summarise(parts: list[Scored], limit: float, whole: bool) -> dict:
    """Rates, intervals and alarms for one method, over every placement of one fault."""
    runs, before = [part.run for part in parts], [part.unbroken for part in parts]
    blocks = blocks_of(runs, whole)
    rates = evaluate(blocks, (limit,)).iloc[0]
    kept = ["hmi_pct", "hmi_low_pct", "hmi_high_pct", "availability_pct"]
    kept += ["availability_low_pct", "availability_high_pct", "mi_pct"]
    row = {"runs": len(runs), "frames": sum(map(len, runs)), "blocks": len(blocks)}
    row["interval_over"] = "5 km stretches" if whole else "placements"
    row |= rates[kept].to_dict()
    row["runs_with_hmi"] = sum(
        bool(((run.error_m > limit) & (run.protection_m <= limit)).any()) for run in runs
    )
    # Without failures a bootstrap only gives zero. This is what the count still allows.
    row["clean_block_bound_pct"] = rates.clean_block_bound_pct

    found, on_anyway = [], 0
    for run, quiet in zip(runs, before, strict=True):
        for event in events(run, limit):
            found.append(event)
            at = min(np.searchsorted(quiet.t_s, run.t_s[event.start]), len(quiet) - 1)
            on_anyway += bool(quiet.protection_m[at] > limit)
    alerted = [event for event in found if event.alerted]
    row["error_events"], row["missed_events"] = len(found), len(found) - len(alerted)
    row["alarm_on_without_fault_events"] = on_anyway
    row["alert_median_s"] = np.median([e.alert_s for e in alerted]) if alerted else np.nan
    row["alert_median_m"] = np.median([e.alert_m for e in alerted]) if alerted else np.nan
    row["longest_silent_s"] = max((e.alert_s for e in found), default=np.nan)
    row["longest_silent_m"] = max((e.alert_m for e in found), default=np.nan)

    quiet = evaluate([pooled(before)], (limit,)).iloc[0]
    row["hmi_without_fault_pct"] = quiet.hmi_pct
    row["availability_without_fault_pct"] = quiet.availability_pct
    states = [state for part in parts for state in part.states]
    for state in State:
        share = 100 * states.count(state) / len(states) if states else np.nan
        row[f"{state.lower()}_pct"] = share
    error = np.concatenate([run.error_m for run in runs])
    row["median_error_m"] = np.nan if np.isnan(error).all() else np.nanmedian(error)
    return row


def outcome(row: dict) -> str:
    if row["hmi_pct"] > 0:
        return "expected miss" if row["expected_miss"] else "HAZARD"
    if row["availability_without_fault_pct"] < USABLE_PCT:
        return "alarms anyway"
    return "no hazard" if row["availability_pct"] else "never available"


def tabulate(results: list[tuple[Case, dict]], reference: str) -> pd.DataFrame:
    """One row per test, strength, method and alert limit."""
    grouped = {}
    for case, scored in results:
        for (method, limit), part in scored.items():
            methods = grouped.setdefault((case.test, case.strength, limit), {})
            methods.setdefault(method, []).append(part)
    invented = results[0][0].dataset is None  # then every run is a flight of its own
    rows = []
    for (number, strength, limit), methods in grouped.items():
        test = None if number is None else TESTS[number]
        whole = not invented and (test is None or test.whole_flight)
        about = {
            "test": test.name if test else UNBROKEN,
            "strength": strength,
            "unit": test.unit if test else "",
            "expected": test.expected if test else "",
            "expected_miss": test is not None and strength >= test.miss_from,
        }
        found = {name: summarise(parts, limit, whole) for name, parts in methods.items()}
        target = found[reference]["availability_pct"]
        for name, parts in methods.items():
            row = about | {"method": name, "alert_limit_m": limit} | found[name]
            blocks = blocks_of([part.run for part in parts], whole)
            row |= matched(blocks, limit, target)
            rows.append(row | {"outcome": outcome(row)})
    return pd.DataFrame(rows)


def merge(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    """The new rows, with the rows of other tests that an earlier run left in the file."""
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False, na_values=[""])
        same = old.settings == table.settings[0]
        if not same.all():
            print(f"{(~same).sum()} rows from other records or settings are dropped from {path}")
        table = pd.concat([old[same & ~old.test.isin(table.test)], table])
    order = [UNBROKEN, *(test.name for test in TESTS)]
    return table.sort_values("test", key=lambda names: names.map(order.index), kind="stable")


def show(table: pd.DataFrame, limit_m: float) -> None:
    print("without: the figure before it, over the same stretch of the unbroken flight.")
    print("matched: HMI once the method is made as available as the reference monitor.")
    print("alert: median wait for an alarm once the error is too large. missed: such events that")
    print("never raised one, out of all events.\n")
    part = table[table.alert_limit_m == limit_m]
    view = pd.DataFrame(
        {
            "test": part.test,
            "strength": [f"{s:g} {u}" for s, u in zip(part.strength, part.unit, strict=True)],
            "runs": part.runs,
            "method": part.method,
            "hmi_%": part.hmi_pct.map("{:.1f}".format),
            "without": part.hmi_without_fault_pct.map("{:.1f}".format),
            "avail_%": part.availability_pct.map("{:.1f}".format),
            "without ": part.availability_without_fault_pct.map("{:.1f}".format),
            "matched": part.hmi_matched_pct.map("{:.1f}".format),
            "alert_s": part.alert_median_s.map("{:.0f}".format),
            "alert_m": part.alert_median_m.map("{:.0f}".format),
            "missed": [
                f"{m}/{n}" for m, n in zip(part.missed_events, part.error_events, strict=True)
            ],
            "median_err_m": part.median_error_m.map("{:.0f}".format),
            "outcome": part.outcome,
        }
    )
    print(view.replace("nan", "-").to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--synthetic", action="store_true", help="use invented flights")
    parser.add_argument("--runs", type=int, default=10, help="flights, or placements in one flight")
    parser.add_argument(
        "--only", nargs="+", metavar="TEST", choices=[test.name for test in TESTS], default=[]
    )
    parser.add_argument(
        "--options",
        nargs="*",
        default=[],
        choices=MONITOR_OPTIONS,
        help="monitor options to use (default: none, as in flight)",
    )
    parser.add_argument(
        "--growth",
        nargs="+",
        default=["flat", "terms_root"],
        choices=GROWTHS,
        help="drift models to compare; the last one is the reference for matched availability",
    )
    parser.add_argument("--show-limit", type=float, default=200.0, choices=ALERT_LIMITS_M)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, help="default: results/, or outputs/ if invented")
    args = parser.parse_args()
    if args.synthetic == (args.dataset is not None) or (args.dataset and not args.flight):
        parser.error("give a dataset and a flight, or --synthetic")
    name = "synthetic" if args.synthetic else args.flight
    if not args.synthetic and not records_path(name).exists():
        raise SystemExit(f"missing input: {records_path(name)}. Run scripts/run_fusion.py first.")

    options, growths = tuple(args.options), tuple(args.growth)
    first = Case(args.dataset, name, options, growths, 0)
    cases = [replace(first, seed=k) for k in range(args.runs)] if args.synthetic else [first]
    for number, test in enumerate(TESTS):
        if args.only and test.name not in args.only:
            continue
        for strength in test.strengths:
            if args.synthetic:
                chosen = range(args.runs)
            else:
                chosen = seeds(load_flight(args.dataset, name, 0), number, strength, args.runs)
            cases += [replace(first, seed=k, test=number, strength=strength) for k in chosen]
    if args.synthetic:
        cases.sort(key=lambda case: case.seed)  # each worker then stays on a few flights

    start = time.perf_counter()
    if args.workers > 1:
        # One thread per process; the processes started below inherit this.
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(run_case, cases, chunksize=4))
    else:
        results = [run_case(case) for case in cases]
    results.sort(key=lambda result: (result[0].test is not None, result[0].test or 0))
    table = tabulate(results, f"monitor {growths[-1]}")
    table.insert(0, "flight", "SYNTHETIC" if args.synthetic else name)
    made = b"" if args.synthetic else records_path(name).read_bytes()
    made += repr((options, growths, args.runs)).encode()
    table["settings"] = hashlib.sha1(made).hexdigest()[:8]

    default = "outputs/phase4/stress_synthetic.csv"
    if not args.synthetic:
        default = f"results/phase4_stress_{name}.csv"
    out_csv = args.out or Path(default)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table = table.round(4)
    merge(table, out_csv).to_csv(out_csv, index=False, float_format="%.6g")
    what = f"{args.runs} INVENTED flights, not a result" if args.synthetic else f"Flight {name}"
    print(f"\n{what}, alert limit {args.show_limit:.0f} m")
    print(f"monitor options: {', '.join(options) or 'none'}")
    show(table, args.show_limit)
    print(f"\n{len(cases)} runs in {time.perf_counter() - start:.0f} s, all limits in {out_csv}")


if __name__ == "__main__":
    main()
