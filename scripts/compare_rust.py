"""Phase 5: does the Rust filter and monitor give the same answers as the Python ones?

    cd rust; cargo build --release; cd ..
    uv run python scripts/compare_rust.py data/raw/uav_visloc_sample 03

Three questions, on the recorded flight and on invented ones with runs of false fixes, failed
odometry and a new compass bias on every leg:

same       The Kalman filter and the monitor draw no random numbers, so every frame must agree,
           state and reason included. What is left is rounding in the files.
particle   Two languages never draw the same random numbers. (tests/golden covers that case: there
           both are given the same ones.) So the scores are compared, over several seeds. The
           spread between seeds shows how large a difference means nothing.
latency    What one frame costs the Rust filter and monitor together on this computer. Images are
           not part of it: matching stays in Python and takes far longer.

The Python paths are made here again from the saved records, and ground truth is used only to
score. Everything is saved in results/phase5_rust_<flight>.json.
"""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import first_scored
from run_monitor import SYNTHETIC_AREA_M2, legged_flight
from smartdrone.data.records import Record, motions, read_records, sensors, write_records
from smartdrone.data.uav_visloc import load_truth
from smartdrone.eval.metrics import Run, evaluate
from smartdrone.fusion.kalman import KalmanSettings, run_kalman
from smartdrone.fusion.particle import run_particles
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.monitor import MonitorSettings, run_monitor

PROGRAM = Path("rust/target/release") / (
    "smartdrone-replay.exe" if sys.platform == "win32" else "smartdrone-replay"
)
GROWTHS = ("flat", "terms", "terms_root", "terms_ground")
LIMIT_M = 200.0
INVENTED = 20  # flights


class Flight:
    """Records, truth in metres around the origin, and the files that the Rust program reads."""

    def __init__(self, records: list[Record], truth: np.ndarray, area_m2: float, origin, folder):
        self.records, self.truth, self.area_m2 = records, truth, area_m2
        self.local = LocalFrame(origin["lat"], origin["lon"])
        self.records_path = folder / "records.jsonl"
        self.origin_path, self.out = folder / "origin.json", folder / "path.csv"
        folder.mkdir()
        write_records(records, self.records_path)
        self.origin_path.write_text(json.dumps(origin), encoding="utf-8")
        self.steps, _ = motions(records, KalmanSettings().missing_sigma_mps)

    def rust(self, filter_name: str, growth: str, seed: int = 0) -> pd.DataFrame:
        """The path that the Rust program writes, with east and north in metres added."""
        command = [PROGRAM, self.records_path, "--origin", self.origin_path, "--out", self.out]
        command += ["--filter", filter_name, "--area-m2", self.area_m2, "--seed", seed]
        command += ["--growth", growth.replace("_", "-"), "--alert-limit", LIMIT_M]
        subprocess.run([str(part) for part in command], check=True, stdout=subprocess.DEVNULL)
        table = pd.read_csv(self.out)
        table["e"], table["n"] = self.local.to_en(table.lat.to_numpy(), table.lon.to_numpy())
        return table

    def python(self, track: tuple[np.ndarray, np.ndarray], growth: str) -> pd.DataFrame:
        """The same columns from the Python monitor, on a path of a Python filter."""
        levels, states, reasons = run_monitor(
            *track,
            self.steps,
            np.array([record.odom.ok for record in self.records]),
            np.array([record.fix is not None for record in self.records]),
            MonitorSettings(alert_limit_m=LIMIT_M, growth=growth),
            **sensors(self.records, KalmanSettings().missing_sigma_mps),
        )
        columns = {"e": track[0][:, 0], "n": track[0][:, 1], "pl_m": levels}
        return pd.DataFrame(columns | {"state": [s.value for s in states], "reason": reasons})

    def run(self, path: pd.DataFrame, first: int) -> Run:
        error = np.hypot(path.e - self.truth[:, 0], path.n - self.truth[:, 1])
        flown = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.truth, axis=0), axis=1))]
        t = [record.t for record in self.records]
        level = path.pl_m.fillna(np.inf)
        return Run(*(np.asarray(values)[first:] for values in (error, level, t, flown)))


def recorded(dataset: Path, number: str, folder: Path) -> Flight:
    # Opening the map refuses a test flight whose settings are not frozen yet.
    with SatelliteMap(dataset / number / f"satellite{number}.tif") as sat:
        west, south, east, north = sat.bounds
    source = Path("outputs/phase2")
    origin = json.loads((source / f"origin_{number}.json").read_text(encoding="utf-8"))
    local = LocalFrame(origin["lat"], origin["lon"])
    low, high = np.array(local.to_en(south, west)), np.array(local.to_en(north, east))
    records = read_records(source / f"records_{number}.jsonl")
    truth = load_truth(Path("data/processed") / number).set_index("frame")
    truth = truth.loc[[record.frame for record in records]]
    true_en = np.c_[local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    return Flight(records, true_en, float(np.prod(high - low)), origin, folder)


def largest_gap(a: pd.Series, b: pd.Series) -> float:
    """In metres. Infinite where only one of the two gives a number."""
    if (a.isna() != b.isna()).any():
        return np.inf
    return float((a - b).abs().max()) if a.notna().any() else 0.0


def same(flights: list[Flight]) -> list[dict]:
    """Frame by frame, on the Kalman filter's path."""
    tracks = [run_kalman(flight.records) for flight in flights]
    rows = []
    for growth in GROWTHS:
        gaps, differ, frames, alarms = [], 0, 0, 0
        for flight, track in zip(flights, tracks, strict=True):
            ours, theirs = flight.python(track, growth), flight.rust("kalman", growth)
            ours = ours.replace(np.inf, np.nan)
            gaps.append([largest_gap(ours[name], theirs[name]) for name in ("e", "n", "pl_m")])
            differ += int(((ours.state != theirs.state) | (ours.reason != theirs.reason)).sum())
            frames, alarms = frames + len(ours), alarms + int((ours.pl_m.isna()).sum())
            alarms += int((ours.pl_m > LIMIT_M).sum())
        east, north, level = np.max(gaps, axis=0)
        rows.append(
            {
                "growth": growth,
                "frames": frames,
                "alarm_frames": alarms,
                "position_gap_m": max(east, north),
                "level_gap_m": level,
                "frames_with_another_state_or_reason": differ,
            }
        )
    return rows


def score(runs: list[Run]) -> dict[str, float]:
    error = np.concatenate([run.error_m for run in runs])
    row = evaluate(runs, [LIMIT_M]).iloc[0]
    return {
        "median_m": float(np.nanmedian(error)),
        "p90_m": float(np.nanquantile(error, 0.9)),
        "hmi_pct": float(row.hmi_pct),
        "availability_pct": float(row.availability_pct),
    }


def particle(flights: list[Flight], seeds: range, first: int, growth: str) -> tuple[dict, list]:
    """Scores per language over the seeds, and the microseconds of every Rust frame."""
    scores, times = {"python": [], "rust": []}, []
    for seed in seeds:
        ours, theirs = [], []
        for flight in flights:
            track = run_particles(flight.records, flight.area_m2, seed=seed)
            ours.append(flight.run(flight.python(track, growth), first))
            path = flight.rust("particle", growth, seed)
            theirs.append(flight.run(path, first))
            times += path.step_us.tolist()
        scores["python"].append(score(ours))
        scores["rust"].append(score(theirs))
    table = {}
    for language, rows in scores.items():
        rows = pd.DataFrame(rows)
        table[language] = {
            name: {"mean": rows[name].mean(), "low": rows[name].min(), "high": rows[name].max()}
            for name in rows
        }
    return table, times


def processor() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as entry:
            return winreg.QueryValueEx(entry, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--seeds", type=int, default=5, help="runs of the particle filter")
    args = parser.parse_args()
    if not PROGRAM.exists():
        raise SystemExit(f"{PROGRAM} is missing: run cargo build --release in rust/ first")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        real = recorded(args.dataset, args.flight, folder / "real")
        invented = []
        for number in range(INVENTED):
            records, truth = legged_flight(np.random.default_rng([5, number]))
            origin = {"lat": 32.0, "lon": 119.0}
            made = Flight(records, truth, SYNTHETIC_AREA_M2, origin, folder / str(number))
            invented.append(made)

        result = {"alert_limit_m": LIMIT_M, "first_scored_frame": first_scored(args.flight)}
        result["same"] = {args.flight: same([real]), "invented": same(invented)}
        growth = "terms_ground"  # what the live loop uses
        on_real, times = particle([real], range(args.seeds), result["first_scored_frame"], growth)
        on_invented, _ = particle(invented, range(1), 0, growth)
        result["particle"] = {args.flight: on_real, "invented": on_invented}
        shares = np.quantile(times, [0.5, 0.95, 0.99, 1.0]).round(1).tolist()
        result["latency_us"] = {
            "processor": processor(),
            "what": "particle filter with 4000 particles and monitor, no images",
            "frames": len(times),
            **dict(zip(("p50", "p95", "p99", "most"), shares, strict=True)),
        }

    out = Path("results") / f"phase5_rust_{args.flight}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, rows in result["same"].items():
        print(f"\n{name}: Kalman filter and monitor, frame by frame")
        print(pd.DataFrame(rows).set_index("growth").to_string(float_format="{:.1e}".format))
    for name, table in result["particle"].items():
        print(f"\n{name}: particle filter and monitor, mean (lowest to highest seed)")
        for language, row in table.items():
            cells = [
                f"{k} {v['mean']:.2f} ({v['low']:.2f} to {v['high']:.2f})" for k, v in row.items()
            ]
            print(f"  {language:7s}" + "  ".join(cells))
    print(f"\nlatency: {result['latency_us']}\nsaved in {out}")


if __name__ == "__main__":
    main()
