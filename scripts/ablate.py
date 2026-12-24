"""Phase 3: take out one part of the system at a time and measure what changes.

It answers "how do you know that part is needed?". Every row removes or replaces ONE part, runs
the rest again on the same input, and is compared with the system as it stands.

    uv run python scripts/ablate.py data/raw/uav_visloc_sample 03 --odometry   (once, 1 minute)
    uv run python scripts/ablate.py data/raw/uav_visloc_sample 03
    uv run python scripts/ablate.py --invented

The first command measures odometry without tilt correction from the images and saves it. The
second works on the saved records of a real flight, the third on invented flights. Each replaces
its own rows in results/phase3_ablation_*.csv and leaves the others alone. --quick is a trial
that writes to outputs/ instead.

A part can only show its worth where it is needed, and a real flight may never need it. So the
flight is also flown with faults from smartdrone/eval/stress.py put into its records:

    wrong fixes   20 fixes in a row agree on a place 300 m away
    blackout      no fix for 5 km
    jump          3 km of the flight are missing, so the aircraft reappears somewhere else

A faulty flight is judged from the first broken frame until 5 km after the last one. Its
placements lie in ONE flight, so they are not independent flights and the intervals are narrower
than they would be over new flights.

Changes are paired: both systems get the same flight, fault and random numbers, and are compared
on the same frames. That shows much smaller differences than two separate intervals would.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from run_monitor import SYNTHETIC_AREA_M2, legged_flight
from run_stress import RECOVERY_M, Flight, load_flight
from run_stress import score as judge
from smartdrone.data.records import FIX_SIGMA_M, Record, first_fix, motions, sensors
from smartdrone.eval.metrics import Run, bootstrap, evaluate, tradeoff
from smartdrone.eval.stress import fix_blackout, jump, wrong_fixes
from smartdrone.fusion import particle
from smartdrone.fusion.calibration import Calibration, apply
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import ParticleSettings, run_particles
from smartdrone.integrity.monitor import MonitorSettings, run_monitor

FULL = "nothing removed"
SEGMENT_M = 5000.0  # stretches of one unbroken flight resampled for the intervals
LIMITS_M = (100.0, 200.0)
MATCHED_PCT = (50, 75)  # availabilities at which the monitors are compared on invented flights
FACTORS = np.geomspace(0.02, 50, 121)  # the same scan as hmi_at in run_monitor.py
SAMPLES = 1000  # resamples per interval
# Flights 0 to 39 were looked at while the monitor was being designed, so these are new ones.
INVENTED_FROM = 1000

FAULTS = {
    "unbroken": None,
    "wrong fixes": (wrong_fixes, 20),
    "blackout": (fix_blackout, 5000),
    "jump": (jump, 3000),
}

# --- The parts ------------------------------------------------------------------------------

TILT, MOUNTING = "tilt correction in odometry", "camera mounting calibration"
NAVIGATION = {
    FULL: "",
    TILT: "odometry assumes the camera points straight down",
    MOUNTING: "fixes as measured, not corrected with the first leg flown with GPS",
    "heading from each map match": "rotation_deg is dropped; positions alone reveal the bias",
    "scale correction": "every step is taken at the length odometry gives it",
    "recovery particles near a fix": "none are put there, so the filter cannot restart",
    "false-fix share": "every fix counts as right (share 1e-12 in place of 5%)",
    "particle filter": "replaced by the Kalman filter",
}
# Invented odometry has no camera behind it, so nothing in it can be tilted or crooked.
CAMERA_PARTS = (TILT, MOUNTING)

ZERO, NAN = 0.0, np.nan
# Per part: what is done instead, changed settings, and inputs overwritten with one value.
MONITOR: dict[str, tuple[str, dict, dict]] = {
    FULL: ("", {}, {}),
    # With parallel_filters the monitor compares with other filters INSTEAD of older positions.
    # It is given no other filter, so only the filter's radius and the floor are left.
    "solution separation": ("filter radius and floor only", {"parallel_filters": True}, {}),
    "500 m window": ("", {"windows_m": (1000.0,)}, {}),
    "1000 m window": ("", {"windows_m": (500.0,)}, {}),
    "witness": ("an alarm ends when the windows agree", {"witness": False}, {}),
    "far check for a contradiction": ("nothing beyond 1000 m calls one", {"check_m": 1000.0}, {}),
    "noise term": ("step noise is zero, compass wobble stays", {}, {"variances": ZERO}),
    "heading term": (
        "compass taken as exact",
        {"wide_deg": 0.0, "rotation_sigma_deg": 0.0},
        {"rotations_deg": NAN},
    ),
    "heading measured by fixes": ("15 degrees of doubt at all times", {}, {"rotations_deg": NAN}),
    "scale term": ("height taken as exact", {"scale_share": 0.0, "scale_limit": 0.0}, {}),
    "scale measured by fixes": ("2% of doubt at all times", {}, {"scales": NAN}),
    "terms of the drift model": ("a flat 5% of distance", {"growth": "flat"}, {}),
    "root of summed squares": ("a plain sum of the terms", {"growth": "terms"}, {}),
    "known floor": ("", {"floor_m": 0.0}, {}),
    "confirmation before leaving LOST": ("one fix is enough", {"confirm_fixes": 1}, {}),
    # The rows that add something: these are off in the system as it stands.
    "independent_exit, ADDED": ("it is off by default", {"independent_exit": True}, {}),
    "2000 m window, ADDED": ("", {"windows_m": (500.0, 1000.0, 2000.0)}, {}),
    "2000 m window, no witness": (
        "as it was before the witness",
        {"windows_m": (500.0, 1000.0, 2000.0), "witness": False},
        {},
    ),
}


def level_odometry(flight: str) -> Path:
    return Path("outputs/phase3") / f"odometry_no_tilt_{flight}.csv"


def without_tilt(records: list[Record], flight: str) -> list[Record]:
    """The same records with the steps that were measured without tilt correction."""
    steps = pd.read_csv(level_odometry(flight)).set_index("frame")
    changed = []
    for record in records:
        step = steps.loc[record.frame]
        odom = record.odom
        if odom.ok:  # a step that a fault has removed stays removed
            cov = (float(step.var_e), 0.0, float(step.var_n))
            odom = replace(odom, de=float(step.de), dn=float(step.dn), cov=cov, ok=bool(step.ok))
        changed.append(replace(record, odom=odom))
    return changed


def uncalibrated(records: list[Record], flight: str) -> list[Record]:
    """Undo the correction for the camera's mounting that run_fusion.py put into the records."""
    path = Path("outputs/phase2") / f"calibration_{flight}.json"
    details = json.loads(path.read_text(encoding="utf-8"))
    gps = details.pop("gps_frames")
    used = Calibration(**details)
    back = replace(used, ahead_m=-used.ahead_m, right_m=-used.right_m, sigma_m=FIX_SIGMA_M)
    return [apply(record, back) if record.frame >= gps else record for record in records]


def without_rotation(record: Record) -> Record:
    if record.fix is None:
        return record
    kept = {name: value for name, value in record.fix.quality.items() if name != "rotation_deg"}
    return replace(record, fix=replace(record.fix, quality=kept))


def navigate(
    part: str, records: list[Record], name: str, area_m2: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(positions, 99% radii) of the navigator without one part."""
    settings, limits = ParticleSettings(), particle.E_LIMITS
    if part == "particle filter":
        return run_kalman(records)
    if part == TILT:
        records = without_tilt(records, name)
    elif part == MOUNTING:
        records = uncalibrated(records, name)
    elif part == "heading from each map match":
        records = [without_rotation(record) for record in records]
    elif part == "scale correction":
        settings = replace(settings, scale_sigma=0.0, scale_walk=0.0)
    elif part == "recovery particles near a fix":
        settings = replace(settings, lost=0.0)
    elif part == "false-fix share":
        # The filter never goes below E_LIMITS, whatever share it is given, so the limit itself
        # has to move. Not to exactly 0: after a far fix all weights would then be 0 / 0.
        limits = (1e-12, 1e-12)
    with mock.patch.object(particle, "E_LIMITS", limits):
        return run_particles(records, area_m2, seed=seed, settings=settings)


def watch(
    part: str, records: list[Record], track: tuple[np.ndarray, np.ndarray], limit_m: float
) -> np.ndarray:
    """Protection levels of the monitor without one part, for the navigator as it stands."""
    _, changes, overwritten = MONITOR[part]
    settings = MonitorSettings(alert_limit_m=limit_m, **{"growth": "terms_root"} | changes)
    missing_sigma_mps = KalmanSettings().missing_sigma_mps
    steps, _ = motions(records, missing_sigma_mps)
    ok = np.array([record.odom.ok for record in records])
    fixed = np.array([record.fix is not None for record in records])
    fixes = np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in records])
    measured = sensors(records, missing_sigma_mps)
    for name, value in overwritten.items():
        measured[name] = np.full_like(measured[name], value)
    return run_monitor(*track, steps, ok, fixed, settings, fixes, **measured)[0]


# --- Flying ---------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def flight_of(dataset: Path | None, name: str, number: int) -> Flight:
    if dataset is not None:
        return load_flight(dataset, name, 0)
    rng = np.random.default_rng([3, INVENTED_FROM + number])
    return Flight(*legged_flight(rng), SYNTHETIC_AREA_M2)


def fly(job: tuple) -> dict[tuple, Run]:
    """One flight, or one placement of one fault, with every part left out in turn.

    Gives the judged stretch by ("navigation", part) and ("monitor", part, alert limit). The
    truth is used only to judge, and to skip the frames after the judged stretch: no filter
    looks ahead, so they cannot matter.
    """
    dataset, name, fault, number, with_monitor = job
    flight = flight_of(dataset, name, number if dataset is None else 0)
    records, span = flight.records, (flight.records[0].frame, flight.records[-1].frame)
    if FAULTS[fault]:
        break_it, strength = FAULTS[fault]
        records, span = break_it(records, strength, number)
    flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(flight.truth, axis=0), axis=1))]
    records = [r for r in records if flown[r.frame] <= flown[span[1]] + RECOVERY_M]

    def judged(positions, levels, first) -> Run:
        track = positions, levels, None
        return judge(records, track, replace(flight, first=first), span)[0]

    runs = {}
    # Nothing can be claimed or judged before the first fix of an invented flight.
    start = max(flight.first, records[first_fix(records)].frame)
    for part in NAVIGATION:
        if dataset is None and part in CAMERA_PARTS:
            continue
        if part == TILT and not level_odometry(name).exists():
            continue
        track = navigate(part, records, name, flight.area_m2, number)
        runs["navigation", part] = judged(*track, start)
        if part == FULL:
            full = track
    if with_monitor:
        for part in MONITOR:
            for limit in LIMITS_M:
                levels = watch(part, records, full, limit)
                runs["monitor", part, limit] = judged(full[0], levels, flight.first)
    return runs


def together(runs: list[Run]) -> Run:
    """Repeats of the same frames with other random numbers, as one run.

    Each frame appears once per repeat, next to its twins. So a stretch of flight stays one block
    however often it was repeated, and repeats do not pass for new evidence.
    """
    if len(runs) == 1:
        return runs[0]
    columns = [np.array([getattr(run, name) for run in runs]).T.ravel() for name in vars(runs[0])]
    return Run(*columns)


# --- Scoring --------------------------------------------------------------------------------


def percentile_90(values: np.ndarray) -> float:
    return float(np.quantile(values, 0.9))


def share_pct(values: np.ndarray) -> float:
    return 100 * float(np.mean(values))


def resampled(stat: Callable, blocks: list[np.ndarray], other: list[np.ndarray] | None = None):
    """(low, high) of a statistic over blocks drawn with replacement, or of its change from
    `other`, where the same blocks are drawn from both.

    The same resampling as metrics.bootstrap, which only does percentages of one method.
    """
    if len(blocks) < 2:
        return np.nan, np.nan
    draws = np.random.default_rng(0).integers(0, len(blocks), (SAMPLES, len(blocks)))
    found = []
    for draw in draws:
        value = stat(np.concatenate([blocks[k] for k in draw]))
        if other is not None:
            value -= stat(np.concatenate([other[k] for k in draw]))
        found.append(value)
    return tuple(np.percentile(found, [2.5, 97.5]))


def compared(name: str, stat: Callable, blocks: list, full: list | None) -> dict[str, float]:
    """The change of a statistic from the full system, with its interval. None: it is the full."""
    if full is None:
        return {}
    change = stat(np.concatenate(blocks)) - stat(np.concatenate(full))
    low, high = resampled(stat, blocks, full)
    return {f"{name}_change": change, f"{name}_change_low": low, f"{name}_change_high": high}


def navigation_row(blocks: list[Run], full: list[Run] | None) -> dict[str, float]:
    row = {"blocks": len(blocks), "frames": sum(map(len, blocks))}
    errors = [run.error_m for run in blocks]
    before = full and [run.error_m for run in full]
    for name, stat in (("median_m", np.median), ("p90_m", percentile_90)):
        row[name] = stat(np.concatenate(errors))
        row[f"{name}_low"], row[f"{name}_high"] = resampled(stat, errors)
        row |= compared(name, stat, errors, before)
    inside = [run.error_m <= run.protection_m for run in blocks]
    row["coverage_pct"] = share_pct(np.concatenate(inside))
    # The first column is how often the error is OUTSIDE the radius. The limit plays no part.
    outside = bootstrap(blocks, LIMITS_M[0], samples=SAMPLES)[:, 0]
    row["coverage_pct_low"], row["coverage_pct_high"] = 100 - outside[::-1]
    before = full and [run.error_m <= run.protection_m for run in full]
    return row | compared("coverage_pct", share_pct, inside, before)


def monitor_row(blocks: list[Run], full: list[Run] | None, limit_m: float) -> dict[str, float]:
    def frames(runs, name):
        available = [run.protection_m <= limit_m for run in runs]
        if name == "availability_pct":
            return available
        return [a & (run.error_m > limit_m) for a, run in zip(available, runs, strict=True)]

    table = evaluate(blocks, (limit_m,)).iloc[0]
    row = {"blocks": len(blocks), "frames": sum(map(len, blocks))}
    for name in ("hmi_pct", "availability_pct"):
        row[name] = table[name]
        stem = name.removesuffix("_pct")
        row[f"{name}_low"], row[f"{name}_high"] = (
            table[f"{stem}_low_pct"],
            table[f"{stem}_high_pct"],
        )
        row |= compared(name, share_pct, frames(blocks, name), full and frames(full, name))
    return row | {"mi_pct": table.mi_pct, "blocks_with_hmi": table.blocks_with_hmi}


def scaled(runs: list[Run], limit_m: float, availability_pct: float) -> list[Run] | None:
    """The runs with every level multiplied by the largest factor that leaves this much
    availability, so that methods can be compared without rewarding the one that claims least.
    """
    curve = tradeoff(runs, limit_m, FACTORS)
    enough = curve.factor[curve.availability_pct >= availability_pct]
    if enough.empty:
        return None
    return [replace(run, protection_m=run.protection_m * enough.max()) for run in runs]


def matched_columns(blocks: list[Run], full: list[Run] | None, limit_m: float) -> dict:
    """HMI at equal availability. The factor is not refitted inside the resampling."""
    row = {}
    for share in MATCHED_PCT:
        name, same = f"hmi_at_{share}_available", scaled(blocks, limit_m, share)
        if same is None:
            continue
        table = evaluate(same, (limit_m,)).iloc[0]
        row[name] = table.hmi_pct
        row[f"{name}_low"], row[f"{name}_high"] = table.hmi_low_pct, table.hmi_high_pct

        def hazardous(runs):
            return [(r.protection_m <= limit_m) & (r.error_m > limit_m) for r in runs]

        before = full and hazardous(scaled(full, limit_m, share))
        row |= compared(name, share_pct, hazardous(same), before)
    return row


def tabulate(blocks: dict[tuple, dict[tuple, list[Run]]], flight: str) -> tuple:
    """(navigation table, monitor table), one row per case, part and alert limit."""
    invented = flight == "invented"
    navigation, monitor = [], []
    for fault, by_key in blocks.items():
        about = {"flight": flight, "data": "INVENTED" if invented else "real", "case": fault}
        for (kind, part, *limit), runs in by_key.items():
            full = None if part == FULL else by_key[kind, FULL, *limit]
            if kind == "navigation":
                about_part = {"part": part, "instead": NAVIGATION[part]}
                navigation.append(about | about_part | navigation_row(runs, full))
                continue
            row = about | {"part": part, "instead": MONITOR[part][0], "alert_limit_m": limit[0]}
            row |= monitor_row(runs, full, limit[0])
            if invented:
                row |= matched_columns(runs, full, limit[0])
            monitor.append(row)
    return pd.DataFrame(navigation), pd.DataFrame(monitor)


def save(table: pd.DataFrame, path: Path) -> None:
    """Replace this flight's rows and keep those of other flights."""
    if path.exists():
        old = pd.read_csv(path, dtype={"flight": str})
        table = pd.concat([old[~old.flight.isin(table.flight)], table], ignore_index=True)
    table.to_csv(path, index=False, float_format="%.4g")


# --- Printing -------------------------------------------------------------------------------


def with_change(row: pd.Series, name: str, digits: int) -> str:
    text = f"{row[name]:.{digits}f}"
    if f"{name}_change" not in row or np.isnan(row[f"{name}_change"]):
        return text
    low, high = row[f"{name}_change_low"], row[f"{name}_change_high"]
    return f"{text} ({low:+.{digits}f} to {high:+.{digits}f})"


def show(table: pd.DataFrame, columns: dict[str, int]) -> None:
    for keys, group in table.groupby(
        ["case"] + ["alert_limit_m"] * ("alert_limit_m" in table), sort=False
    ):
        limit = f", alert limit {keys[1]:.0f} m" if len(keys) > 1 else ""
        first = group.iloc[0]
        print(f"\n{first.flight} ({first.data}), {keys[0]}{limit}, {first.blocks} blocks")
        view = {"left out": group.part}
        for name, digits in columns.items():
            if name in group and group[name].notna().any():
                view[name] = [with_change(row, name, digits) for _, row in group.iterrows()]
        print(pd.DataFrame(view).to_string(index=False))


def make_level_odometry(dataset: Path, flight: str) -> None:
    """Measure the steps again from the images, without tilt correction. No GPU, no truth."""
    import cv2
    from run_odometry import track
    from smartdrone.data import flight_config
    from smartdrone.data.uav_visloc import load_frames

    config = flight_config.load(flight)
    frames = load_frames(Path("data/processed") / flight, dataset / flight / "drone")
    cv2.setNumThreads(1)
    steps = track(config.above_ground(frames), config.gsd)["no tilt correction"]
    columns = ["frame", "t", "de", "dn", "var_e", "var_n", "ok"]
    steps[columns].to_csv(level_odometry(flight), index=False, float_format="%.6g")
    print(f"{len(steps)} frames in {level_odometry(flight)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--invented", action="store_true", help="use invented flights")
    parser.add_argument("--odometry", action="store_true", help="only make odometry without tilt")
    parser.add_argument("--quick", action="store_true", help="a trial of about a minute")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.invented == (args.flight is not None):
        parser.error("give a dataset and a flight, or --invented")
    out_dir = Path("outputs/phase3")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.odometry:
        make_level_odometry(args.dataset, args.flight)
        return

    if args.invented:
        name, dataset = "invented", None
        jobs = [(None, name, "unbroken", k, True) for k in range(4 if args.quick else 30)]
    else:
        name, dataset = args.flight, args.dataset
        if not level_odometry(name).exists():
            print(f"no {level_odometry(name)}: make it with --odometry. That row is left out.")
        # Number 0 is the run that run_monitor.py scores, so only that one gets the monitor.
        jobs = [(dataset, name, "unbroken", k, k == 0) for k in range(1 if args.quick else 4)]
        for fault, placements in (("wrong fixes", 16), ("blackout", 8), ("jump", 8)):
            for k in range(2 if args.quick else placements):
                jobs.append((dataset, name, fault, k, fault == "wrong fixes"))

    start = time.perf_counter()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the processes started below inherit this
    with ProcessPoolExecutor(args.workers) as pool:
        flown = list(pool.map(fly, jobs))

    grouped = defaultdict(lambda: defaultdict(list))
    for (_, _, fault, _, _), runs in zip(jobs, flown, strict=True):
        for key, run in runs.items():
            grouped[fault][key].append(run)
    if dataset is not None:  # repeats of one flight: pool them, then cut it into stretches
        for key, runs in grouped["unbroken"].items():
            grouped["unbroken"][key] = together(runs).split(SEGMENT_M)
    navigation, monitor = tabulate(grouped, name)

    folder = out_dir if args.quick else Path("results")
    stem = "ablation_quick" if args.quick else "phase3_ablation"
    save(navigation, folder / f"{stem}_navigation.csv")
    save(monitor, folder / f"{stem}_monitor.csv")
    print("In brackets: 95% interval of the change from the full system, on the same frames.")
    show(navigation, {"median_m": 1, "p90_m": 1, "coverage_pct": 1})
    rates = {"hmi_pct": 2, "availability_pct": 1, "mi_pct": 2}
    show(monitor, rates | {f"hmi_at_{share}_available": 2 for share in MATCHED_PCT})
    print(f"\n{len(jobs)} flights in {time.perf_counter() - start:.0f} s, tables in {folder}")


if __name__ == "__main__":
    main()
