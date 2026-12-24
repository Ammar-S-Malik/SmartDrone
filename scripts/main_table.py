"""The main table: every method on one flight, over exactly the same frames.

Hazardous frames (HMI) and availability always share a cell, because either one alone can be
made perfect: a system that always alarms is never hazardous, and one that never does is always
available. The second table removes that choice. It scales each method's protection levels until
all are equally available, and compares what is left.

    uv run python scripts/main_table.py 03
    uv run python scripts/main_table.py --invented 60

Everything is made from the records and paths that run_fusion.py saved, so no older file can slip
in. The monitor is run once per alert limit, because the limit decides when it ends an alarm: a
monitor told 100 m and then judged at 200 m would look more available than the real one. The live
loop is the exception. It was flown once, for one limit, and is judged at all three.

--invented scores the same methods on made-up flights with planted wrong fixes. A real flight
without a single dangerous error cannot show what a monitor is for, but these can. Their
numbers check the design and say nothing about real performance, so they stay in outputs/.
"""

import argparse
import json
import os
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import first_scored, read_run
from run_monitor import CONSTANT_M, SYNTHETIC_AREA_M2, legged_flight
from smartdrone.data.records import Record, motions, read_records, sensors
from smartdrone.eval.metrics import ALERT_LIMITS_M, Run, evaluate, tradeoff
from smartdrone.eval.plots import CONSTANT, KALMAN, LIVE, MONITOR_FLAT, MONITOR_ROOT, ODOMETRY, OWN
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import run_particles
from smartdrone.geo.frames import LocalFrame
from smartdrone.integrity.baselines import constant, particle_bound, three_sigma
from smartdrone.integrity.monitor import MonitorSettings, run_monitor

SEGMENT_M = 5000.0  # stretches resampled for the intervals, as in evaluate_run.py
LIVE_LIMIT_M = 200.0  # what the live loop was told
SAMPLES = 2000
OUT = Path("outputs/evaluation")
INVENTED_FRAMES, INVENTED_CURVES = OUT / "invented_frames.csv", OUT / "invented_tradeoff.csv"
KEPT = (
    "hmi_pct",
    "hmi_low_pct",
    "hmi_high_pct",
    "availability_pct",
    "availability_low_pct",
    "availability_high_pct",
    "mi_pct",
    "error_events",
    "missed_events",
    "alert_median_s",
    "longest_silent_s",
    "clean_block_bound_pct",
)
# One method at every alert limit, a list with one run per flight.
Runs = dict[str, dict[float, list[Run]]]


# --- Runs ---------------------------------------------------------------------------------


def monitor_levels(
    records: list[Record],
    particle: tuple[np.ndarray, np.ndarray],
    limit_m: float,
    growth: str,
    **changes,
) -> np.ndarray:
    """The monitor's level per frame, on top of the particle filter's (positions, radii).

    changes are settings of the monitor that differ from the default.
    """
    steps, _ = motions(records, KalmanSettings().missing_sigma_mps)
    levels, _, _ = run_monitor(
        *particle,
        steps,
        np.array([record.odom.ok for record in records]),
        np.array([record.fix is not None for record in records]),
        MonitorSettings(alert_limit_m=limit_m, growth=growth, **changes),
        np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in records]),
        **sensors(records, KalmanSettings().missing_sigma_mps),
    )
    return levels


def claims(
    records: list[Record],
    particle: tuple[np.ndarray, np.ndarray],
    kalman_radii: np.ndarray,
    limit_m: float,
) -> dict[str, np.ndarray]:
    """The protection level per frame of every method that works from saved records."""
    positions, radii = particle
    return {
        KALMAN: three_sigma(kalman_radii),
        CONSTANT: constant(positions, CONSTANT_M),
        OWN: particle_bound(radii),
        MONITOR_FLAT: monitor_levels(records, particle, limit_m, "flat"),
        MONITOR_ROOT: monitor_levels(records, particle, limit_m, "terms_root"),
    }


def saved_filter(flight: str) -> tuple[list[Record], tuple[np.ndarray, np.ndarray]]:
    """The records of a flight and the particle filter's (positions, radii), as saved."""
    source = Path("outputs/phase2")
    origin = json.loads((source / f"origin_{flight}.json").read_text("utf-8"))
    table = pd.read_csv(source / f"path_particle_{flight}.csv")
    local = LocalFrame(origin["lat"], origin["lon"])
    positions = np.c_[local.to_en(table.lat.to_numpy(), table.lon.to_numpy())]
    radii = table.pl_m.fillna(np.inf).to_numpy()
    return read_records(source / f"records_{flight}.jsonl"), (positions, radii)


def flight_runs(flight: str, truth_csv: Path, first: int) -> Runs:
    """Every method on a real flight, from the files of run_fusion.py and run_navigation.py."""
    source = Path("outputs/phase2")
    records_path, origin_path = source / f"records_{flight}.jsonl", source / f"origin_{flight}.json"
    paths = {name: source / f"path_{name}_{flight}.csv" for name in ("odometry", "kalman")}
    paths |= {"particle": source / f"path_particle_{flight}.csv", "live": live_path(flight)}
    if missing := [str(p) for p in (records_path, origin_path, *paths.values()) if not p.exists()]:
        raise SystemExit(f"missing input: {', '.join(missing)}")
    made = records_path.stat().st_mtime
    offline = [path for name, path in paths.items() if name != "live"]
    if old := [str(path) for path in offline if path.stat().st_mtime < made]:
        raise SystemExit(f"refused: older than {records_path}, so make again: {', '.join(old)}")

    scored = {name: read_run(path, truth_csv, first) for name, path in paths.items()}
    records, particle = saved_filter(flight)
    kalman_radii = pd.read_csv(paths["kalman"]).pl_m.fillna(np.inf).to_numpy()

    runs = {ODOMETRY: dict.fromkeys(ALERT_LIMITS_M, [scored["odometry"]])}
    for limit in ALERT_LIMITS_M:
        for name, levels in claims(records, particle, kalman_radii, limit).items():
            run = scored["kalman" if name == KALMAN else "particle"]
            judged = [replace(run, protection_m=levels[first:])]
            runs.setdefault(name, {})[limit] = judged
    return runs | {LIVE: dict.fromkeys(ALERT_LIMITS_M, [scored["live"]])}


def live_path(flight: str) -> Path:
    return Path(f"outputs/phase2/navigation_{flight}_al{LIVE_LIMIT_M:.0f}.csv")


def live_first(flight: str) -> int:
    """The first frame that the live loop flew without GPS, from its own summary."""
    summary = Path("results") / f"phase2_navigation_{flight}_al{LIVE_LIMIT_M:.0f}.csv"
    if not summary.exists():
        raise SystemExit(f"missing input: {summary}")
    return int(pd.read_csv(summary).first_frame.max())


def invented_flight(number: int) -> dict[str, dict[float, Run]]:
    """All methods on one made-up flight, except the live loop, which needs images."""
    records, truth = legged_flight(np.random.default_rng([3, number]))
    particle = run_particles(records, SYNTHETIC_AREA_M2, seed=number)
    kalman = run_kalman(records)
    flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
    t = np.array([record.t for record in records])
    runs = {}
    for limit in ALERT_LIMITS_M:
        for name, levels in claims(records, particle, kalman[1], limit).items():
            positions = kalman[0] if name == KALMAN else particle[0]
            error = np.linalg.norm(positions - truth, axis=1)
            runs.setdefault(name, {})[limit] = Run(error, levels, t, flown)
    return runs


def invented_runs(flights: int, first_number: int) -> Runs:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread for each of the two processes
    with ProcessPoolExecutor(2) as pool:
        numbers = range(first_number, first_number + flights)
        flown = list(pool.map(invented_flight, numbers))
    return {
        name: {limit: [flight[name][limit] for flight in flown] for limit in ALERT_LIMITS_M}
        for name in flown[0]
    }


# --- Scores -------------------------------------------------------------------------------


def error_quantiles(blocks: list[Run], shares: tuple[float, ...]) -> np.ndarray:
    """(value, low, high) of the error's quantiles, with whole blocks resampled as in metrics."""
    errors = [block.error_m[np.isfinite(block.error_m)] for block in blocks]
    errors = [error for error in errors if len(error)]  # no position, so no error to speak of
    if not errors:
        return np.full((len(shares), 3), np.nan)
    draws = np.random.default_rng(0).integers(0, len(errors), (SAMPLES, len(errors)))
    drawn = [np.quantile(np.concatenate([errors[i] for i in draw]), shares) for draw in draws]
    low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
    if len(errors) < 2:  # one block says nothing about how blocks vary
        low = high = np.full(len(shares), np.nan)
    return np.c_[np.quantile(np.concatenate(errors), shares), low, high]


def summarise(name: str, runs: dict[float, list[Run]], segment_m: float | None) -> dict:
    some = next(iter(runs.values()))  # the errors are the same at every limit
    error = np.concatenate([run.error_m for run in some])
    row = {"method": name, "position_given_pct": 100 * np.isfinite(error).mean()}
    blocks = [b for run in some for b in (run.split(segment_m) if segment_m else [run])]
    for key, values in zip(("median", "p90"), error_quantiles(blocks, (0.5, 0.9)), strict=True):
        row |= dict(zip((f"{key}_m", f"{key}_low_m", f"{key}_high_m"), values, strict=True))
    row["max_m"] = np.nanmax(error)
    promises = any(np.isfinite(run.protection_m).any() for run in some)
    for limit, judged in runs.items():
        line = evaluate(judged, (limit,), segment_m=segment_m).iloc[0]
        for key in KEPT:
            # A method that never gives a level is not a very cautious one: it has no score.
            row[f"{key.removesuffix('_pct')}_{limit:.0f}m"] = line[key] if promises else np.nan
        row["stretches"] = int(line["blocks"])
    return row


def scaled_to(runs: list[Run], limit_m: float, availability_pct: float) -> list[Run] | None:
    """The runs with their levels multiplied so that this share of frames is available.

    A frame becomes available once the factor falls to limit / level, so sorting those ratios
    gives the exact factor. Frames with equal levels change together, so the share can come out
    higher than asked. None if too many frames promise nothing at any factor.
    """
    with np.errstate(divide="ignore"):  # a level of zero is available at any factor
        ratios = np.sort(limit_m / np.concatenate([run.protection_m for run in runs]))[::-1]
    needed = int(np.ceil(availability_pct / 100 * len(ratios) - 1e-9))
    if needed == 0 or ratios[needed - 1] == 0:
        return None
    factor = np.nextafter(ratios[needed - 1], 0)  # so that rounding cannot tip it over
    with np.errstate(over="ignore"):  # after an endless factor, only the zeros stay available
        return [replace(run, protection_m=run.protection_m * factor) for run in runs]


def matched(runs: Runs, reference: str, segment_m: float | None) -> pd.DataFrame:
    """HMI of every method at the availability the reference method has on its own."""
    rows, rates = [], ["availability_pct", "hmi_pct", "hmi_low_pct", "hmi_high_pct"]
    for limit in ALERT_LIMITS_M:
        levels = np.concatenate([run.protection_m for run in runs[reference][limit]])
        target = 100 * float((levels <= limit).mean())
        for name, by_limit in runs.items():
            if not any(np.isfinite(run.protection_m).any() for run in by_limit[limit]):
                continue
            row = {"alert_limit_m": limit, "method": name, "target_availability_pct": target}
            own = by_limit[limit]
            same = own if name == reference else scaled_to(own, limit, target)
            if target > 0 and same is not None:
                row |= evaluate(same, (limit,), segment_m).iloc[0][rates].to_dict()
            rows.append(row)
    return pd.DataFrame(
        rows, columns=["alert_limit_m", "method", "target_availability_pct", *rates]
    )


# --- Markdown -----------------------------------------------------------------------------


def percent(value: float) -> str:
    return "<0.1%" if 0 < value < 0.1 else f"{value:.1f}%" if value else "0%"


def markdown(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "|---" * len(rows[0]) + "|")
    return "\n".join(lines)


def alert_words(row: pd.Series) -> str:
    """Time to alert at the largest limit that the error ever passed. The CSV has all three."""
    if np.isnan(row[f"error_events_{ALERT_LIMITS_M[0]:.0f}m"]):
        return "gives no level"
    passed = [limit for limit in ALERT_LIMITS_M if row[f"error_events_{limit:.0f}m"] > 0]
    if not passed:
        return f"error never over {ALERT_LIMITS_M[0]:.0f} m"
    at = f"{passed[-1]:.0f}m"
    events, missed = row[f"error_events_{at}"], row[f"missed_events_{at}"]
    if missed == events:
        return f"no alarm in {events:.0f} errors over {passed[-1]:.0f} m"
    wait = f"{row[f'alert_median_s_{at}']:.0f} s"
    return f"{wait} at {passed[-1]:.0f} m, {missed:.0f} of {events:.0f} missed"


def main_markdown(table: pd.DataFrame) -> str:
    head = ["Method", "Median error", "90th percentile"]
    head += [f"Hazardous / available at {limit:.0f} m" for limit in ALERT_LIMITS_M]
    rows = [[*head, "Error outside the radius", "Time to alert"]]
    for _, row in table.iterrows():
        cells = [row.method]
        for key in ("median", "p90"):
            value, low, high = (row[f"{key}{part}_m"] for part in ("", "_low", "_high"))
            cells.append(f"{value:.1f} m ({low:.1f} to {high:.1f})")
        for limit in ALERT_LIMITS_M:
            hmi, available, low, high = (
                row[f"{key}_{limit:.0f}m"]
                for key in ("hmi", "availability", "availability_low", "availability_high")
            )
            both = f"{percent(hmi)} / {percent(available)}"
            if low < high:
                both += f" ({low:.0f} to {high:.0f})"
            cells.append("gives no level" if np.isnan(hmi) else both)
        outside = row[f"mi_{ALERT_LIMITS_M[-1]:.0f}m"]
        cells.append("gives no level" if np.isnan(outside) else percent(outside))
        rows.append([*cells, alert_words(row)])
    return markdown(rows)


def matched_markdown(table: pd.DataFrame) -> str:
    head, cells = ["Method"], {name: [name] for name in table.method.unique()}
    for limit, group in table.groupby("alert_limit_m", sort=False):
        target = group.target_availability_pct.iloc[0]
        head.append(f"Hazardous at {limit:.0f} m, {percent(target)} available")
        for _, row in group.iterrows():
            if np.isnan(row.hmi_pct):
                words = "cannot reach it" if target else "nothing to match"
            else:
                words = percent(row.hmi_pct)
                # Resampling a record without failures only gives zero, which is not certainty.
                if row.hmi_pct and not np.isnan(row.hmi_low_pct):
                    words += f" ({percent(row.hmi_low_pct)} to {percent(row.hmi_high_pct)})"
                if abs(row.availability_pct - target) > 1:
                    words += f", but {percent(row.availability_pct)} available"
            cells[row.method].append(words)
    return markdown([head, *cells.values()])


def split_of(flight: str) -> str:
    splits = tomllib.loads(Path("configs/splits.toml").read_text(encoding="utf-8"))
    roles = ("development", "calibration", "test")
    return next((role for role in roles if flight in splits[role]), "unlisted")


def notes(table: pd.DataFrame, flight: str | None, frame_gap_s: float) -> str:
    row = table.iloc[0]
    if flight is None:
        lines = [f"INVENTED FLIGHTS, not a result: {row.stretches} flights, {row.frames} frames."]
    else:
        lines = [f"Flight {flight} ({row.split} flight), {row.frames} frames."]
        lines.append(f"The first {row.first_frame} were flown with GPS and are not scored.")
        if row.split == "development":
            lines.append("Settings were chosen on this flight, so expect worse on a new one.")
        lines.append(f"{table[table.method == LIVE].iloc[0].note}")
    lines.append(
        "Hazardous: the error is over the limit and the system says it is not. Available: the "
        "system promises to be within the limit. The error should be outside the radius in "
        "about 1% of frames at most. Time to alert is the median over errors that "
        f"raised an alarm, and frames are typically {frame_gap_s:.0f} s apart."
    )
    over = f"{row.stretches} stretches of about {SEGMENT_M / 1000:.0f} km of this one flight"
    lines.append(
        f"Intervals are 95%, from resampling {over if flight else 'whole flights'}"
        + (", so they do not cover how much flights differ." if flight else ".")
    )
    bounds = table.filter(like="clean_block_bound_").to_numpy()
    if np.isfinite(bounds).any():
        lines.append(
            f"0% hazardous means none was seen in {row.stretches} "
            f"{'stretches' if flight else 'flights'}, which still allows it in up to "
            f"{np.nanmax(bounds):.0f}% of them."
        )
    if not (table.filter(regex=r"^hmi_\d") > 0).any(axis=None):
        lines.append(
            "No method was ever hazardous here, so these frames show what a monitor costs and "
            "not what it catches."
        )
    if (table.position_given_pct < 100).any():
        lines.append("Errors cover only frames with a position; the others are unavailable.")
    return " ".join(lines)


# --- Commands -----------------------------------------------------------------------------


def report(runs: Runs, flight: str | None, about: dict, note: dict[str, str], out: Path) -> None:
    """Score all runs, save both tables as <out>.csv and <out>_matched.csv, and print them."""
    segment_m = SEGMENT_M if flight else None  # invented flights are resampled whole
    table = pd.DataFrame([summarise(name, by, segment_m) for name, by in runs.items()])
    some = runs[MONITOR_ROOT][ALERT_LIMITS_M[0]]
    about = about | {"frames": sum(map(len, some))}
    fair = matched(runs, MONITOR_ROOT, segment_m)
    for place, (name, value) in enumerate(about.items(), 1):
        table.insert(place, name, value)
        fair.insert(place + 1, name, value)
    table["note"] = [note.get(name, "") for name in table.method]
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(f"{out}.csv", index=False, float_format="%.4g")
    fair.to_csv(f"{out}_matched.csv", index=False, float_format="%.4g")

    print(main_markdown(table))
    print(f"\n{notes(table, flight, float(np.median(np.diff(some[0].t_s))))}")
    print(f"\nLevels scaled so that every method is available as often as: {MONITOR_ROOT}\n")
    print(matched_markdown(fair))
    print(f"\ntables in {out.as_posix()}.csv and {out.name}_matched.csv")


def real_table(flight: str) -> None:
    offline, live = first_scored(flight), live_first(flight)
    first = max(offline, live)  # a frame counts only if no method had GPS on it
    truth_csv = Path("data/processed") / flight / "truth.csv"
    runs = flight_runs(flight, truth_csv, first)
    frames = "The live loop is judged on the same frames as the others"
    if offline != live:
        frames += f" (it lost GPS at frame {live}, they at {offline}, so scoring starts at {first})"
    note = {
        LIVE: f"{frames}. It was flown once, told a limit of {LIVE_LIMIT_M:.0f} m, and that one "
        "run is judged at all three limits."
    }
    about = {"data": "real", "split": split_of(flight), "first_frame": first}
    report(runs, flight, about, note, Path("results") / f"main_table_{flight}")


def invented_table(flights: int, first_number: int) -> None:
    """The same for invented flights, plus the files that make_figures.py draws from."""
    runs = invented_runs(flights, first_number)
    about = {"data": "INVENTED", "split": "", "first_frame": 0}
    report(runs, None, about, {}, OUT / "invented_main_table")
    curves, frames = [], []
    for name, by_limit in runs.items():
        for limit, judged in by_limit.items():
            curves.append(tradeoff(judged, limit).assign(method=name, alert_limit_m=limit))
            if name in (OWN, MONITOR_ROOT):  # the two that the Stanford diagram compares
                frames += [
                    pd.DataFrame(
                        {
                            "method": name,
                            "alert_limit_m": limit,
                            "flight": first_number + number,
                            "error_m": run.error_m,
                            "pl_m": run.protection_m,
                        }
                    )
                    for number, run in enumerate(judged)
                ]
    pd.concat(curves).to_csv(INVENTED_CURVES, index=False, float_format="%.6g")
    pd.concat(frames).to_csv(INVENTED_FRAMES, index=False, float_format="%.6g")
    print(f"for the figures: {INVENTED_CURVES.as_posix()} and {INVENTED_FRAMES.as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--invented", type=int, metavar="N", help="score N invented flights")
    # The monitor was designed while looking at flights 0 to 39, so those are not used here.
    parser.add_argument("--first-number", type=int, default=1000, help="which invented flights")
    args = parser.parse_args()
    if (args.flight is None) == (args.invented is None):
        parser.error("give a flight, or --invented N")
    if args.invented:
        invented_table(args.invented, args.first_number)
    else:
        real_table(args.flight)


if __name__ == "__main__":
    main()
