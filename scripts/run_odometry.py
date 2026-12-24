"""Phase 2: track the aircraft from frame-to-frame motion alone, and measure the drift.

The motion is worked out and saved first. Ground truth is opened only afterwards, for the
start point and the score.

    uv run python scripts/run_odometry.py data/raw/uav_visloc_sample 03
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.frames import LocalFrame
from smartdrone.vision.odometry import Step, find_features, match, motion

THREADS = 4
CHUNK = 64  # frames whose features are held in memory at once
SEGMENT_M = 2000.0  # drift is also measured over every stretch of about this length


METHODS = {"tilt corrected": True, "no tilt correction": False}


def track(frames, scale) -> dict[str, pd.DataFrame]:
    """Per method, one row per frame: the motion that led to it. The first has not moved.

    scale gives a frame's metres per full-size pixel.
    """

    def both_ways(frame0, features0, frame1, features1):
        points0, points1 = match(features0, features1)
        return {
            name: motion(
                frame0, points0, frame1, points1, scale(frame0), use_tilt, gsd1=scale(frame1)
            )
            for name, use_tilt in METHODS.items()
        }

    with ThreadPoolExecutor(THREADS) as pool:
        steps = []
        for start in range(0, len(frames) - 1, CHUNK):
            part = frames[start : start + CHUNK + 1]
            features = list(pool.map(find_features, part))
            steps += pool.map(both_ways, part, features, part[1:], features[1:])

    first = Step(True, "start", 0.0, 0.0, 0.0, 0.0)
    where = pd.DataFrame({"frame": [f.index for f in frames], "t": [f.t for f in frames]})
    return {
        name: where.join(pd.DataFrame([vars(first)] + [vars(step[name]) for step in steps]))
        for name in METHODS
    }


def score(name: str, steps: pd.DataFrame, true_en: np.ndarray) -> dict:
    moved = steps[["de", "dn"]].to_numpy()
    true_moved = np.diff(true_en, axis=0, prepend=true_en[:1])
    error = np.linalg.norm(moved - true_moved, axis=1)[1:]
    # A failed step is bridged by repeating the last good one.
    path = true_en[0] + np.cumsum(pd.DataFrame(moved).ffill().to_numpy(), axis=0)
    path_error = np.linalg.norm(path - true_en, axis=1)
    distance = np.cumsum(np.linalg.norm(true_moved, axis=1))

    drift = []
    for start in range(len(steps)):
        end = np.searchsorted(distance, distance[start] + SEGMENT_M)
        if end < len(steps):
            gap = (path[end] - path[start]) - (true_en[end] - true_en[start])
            drift.append(100 * np.linalg.norm(gap) / (distance[end] - distance[start]))
    return {
        "method": name,
        "steps": len(error),
        "ok_pct": 100 * steps.ok[1:].mean(),
        "step_error_median_m": np.nanmedian(error),
        "step_error_p95_m": np.nanpercentile(error, 95),
        "drift_2km_median_pct": np.median(drift),
        "drift_2km_p90_pct": np.percentile(drift, 90),
        "distance_km": distance[-1] / 1000,
        "end_error_m": path_error[-1],
        "end_drift_pct": 100 * path_error[-1] / distance[-1],
        "max_error_m": path_error.max(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    args = parser.parse_args()

    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, args.dataset / args.flight / "drone"))
    out_dir = Path("outputs/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)  # the pool below already uses several threads

    start = time.perf_counter()
    runs = track(frames, config.gsd)
    print(f"{len(frames)} frames in {time.perf_counter() - start:.0f} s")
    print(runs["tilt corrected"].reason[1:].value_counts().to_string())
    out = out_dir / f"odometry_{args.flight}.csv"
    columns = ["frame", "t", "de", "dn", "var_e", "var_n", "ok", "zoom"]
    runs["tilt corrected"][columns].to_csv(out, index=False, float_format="%.6g")

    # Scoring. Ground truth is used from here on only.
    truth = load_truth(prepared)
    local = LocalFrame(truth.lat[0], truth.lon[0])
    true_en = np.c_[local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    summary = pd.DataFrame(score(name, steps, true_en) for name, steps in runs.items())
    out_csv = Path("results") / f"phase2_odometry_{args.flight}.csv"
    summary.to_csv(out_csv, index=False, float_format="%.4g")
    print(summary.set_index("method").T.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"steps in {out}, summary in {out_csv}")


if __name__ == "__main__":
    main()
