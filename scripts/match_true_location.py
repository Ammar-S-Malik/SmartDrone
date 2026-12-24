"""Phase 1: match each frame to the map around its TRUE position, to test the matcher alone.

The map crop is chosen with ground truth, so these results say how well a matcher does when
it is already looking in the right place. They are not navigation results. The crop centre
is moved by a random amount so that a fit which just stays in the middle scores badly.

    uv run python scripts/match_true_location.py data/raw/uav_visloc_sample 03
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import torch
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame
from smartdrone.vision.matchers import NAMES, load

JITTER_M = 40.0
FALSE_FIX_M = 30.0
PAUSE_S = 0.25  # between frames with --gentle


def error_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One summary line per matcher.

    The camera appears to look slightly ahead of the recorded position. That fixed offset is
    estimated from the first half of the flight and judged only on the second half.
    """
    summary = []
    half = rows.frame.max() / 2
    for name, group in rows.groupby("matcher", sort=False):
        good = group[group.accepted]
        error = np.hypot(good.east_m, good.north_m)
        first, second = good[good.frame <= half], good[good.frame > half]
        ahead, right = first.ahead_m.median(), first.right_m.median()
        corrected = np.hypot(second.ahead_m - ahead, second.right_m - right)
        summary.append(
            {
                "matcher": name,
                "frames": len(group),
                "accepted_pct": 100 * len(good) / len(group),
                "median_m": error.median(),
                "p90_m": error.quantile(0.9),
                "over_30m_pct": 100 * (error > FALSE_FIX_M).mean(),
                "max_m": error.max(),
                "offset_ahead_m": ahead,
                "offset_right_m": right,
                "half2_accepted": len(second),
                "half2_median_m": np.hypot(second.east_m, second.north_m).median(),
                "half2_corrected_median_m": corrected.median(),
                "half2_corrected_p90_m": corrected.quantile(0.9),
                "half2_corrected_over_30m_pct": 100 * (corrected > FALSE_FIX_M).mean(),
                "median_ms": group.ms.median(),
            }
        )
    return pd.DataFrame(summary)


def disagreement(rows: pd.DataFrame) -> pd.Series:
    """Median distance in metres between two matchers' positions for the same frame.

    Small values beside larger errors mean the matchers agree on where the frame is, so the
    error comes from something they share: camera geometry, the map or the recorded position.
    """
    good = rows[rows.accepted].set_index("frame")
    names = list(good.matcher.unique())
    result = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = good[good.matcher == a].merge(
                good[good.matcher == b],
                left_index=True,
                right_index=True,
                suffixes=("_a", "_b"),
            )
            gap = np.hypot(both.east_m_a - both.east_m_b, both.north_m_a - both.north_m_b)
            result[f"{a} vs {b} ({len(gap)} frames)"] = gap.median()
    return pd.Series(result, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame (trial runs)")
    parser.add_argument("--matchers", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument(
        "--crop-m", type=float, help="ground width of the pictures, instead of the flight's own"
    )
    parser.add_argument("--resume", action="store_true", help="carry on after an interrupted run")
    parser.add_argument(
        "--gentle",
        action="store_true",
        help="for a shared PC: give GPU memory back after every match and pause between frames",
    )
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    crop_m = args.crop_m or config.crop_m
    gsd = crop_m / SIZE_PX
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone"))
    truth = load_truth(prepared)
    matchers = {name: load(name) for name in args.matchers}
    out_dir = Path("outputs/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.every == 1 else "_trial"
    if args.crop_m:
        suffix += f"_crop{crop_m:.0f}"
    per_frame = out_dir / f"true_location_{args.flight}{suffix}.csv"

    # A GPU driver reset ends the process, so progress is saved as it goes.
    rows = []
    if args.gentle:
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
    if args.resume and per_frame.exists():
        rows = pd.read_csv(per_frame).to_dict("records")
        print(f"resuming with {len(rows)} results already saved")
    # Matchers can be run in separate sessions, so progress is kept per frame and matcher.
    done = {(row["frame"], row["matcher"]) for row in rows}
    todo = [
        frame
        for frame in frames[:: args.every]
        if any((frame.index, name) not in done for name in matchers)
    ]

    def save() -> pd.DataFrame:
        table = pd.DataFrame(rows)
        table.to_csv(per_frame, index=False, float_format="%.5g")
        return table

    # GDAL otherwise caches map tiles up to a share of all RAM.
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        for count, frame in enumerate(todo):
            warped, inside = prepare_frame(frame, config.gsd(frame), crop_m)

            rng = np.random.default_rng(frame.index)
            jitter_e, jitter_n = rng.uniform(-JITTER_M, JITTER_M, 2)
            lat, lon = truth.loc[frame.index, ["lat", "lon"]]
            crop_lat, crop_lon = LocalFrame(lat, lon).to_latlon(jitter_e, jitter_n)
            crop = sat.crop(crop_lat, crop_lon, crop_m, gsd)
            crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

            heading = np.radians(frame.phi1_deg)
            for name, match in matchers.items():
                if (frame.index, name) in done:
                    continue
                start = time.perf_counter()
                fit, matches = fit_frame(match, warped, inside, crop)
                torch.cuda.synchronize()
                millis = 1000 * (time.perf_counter() - start)
                if args.gentle:
                    torch.cuda.empty_cache()
                record = {
                    "frame": frame.index,
                    "matcher": name,
                    "accepted": fit.accepted,
                    "reason": fit.reason,
                    "matches": matches,
                    "inliers": fit.inliers,
                    "scale": fit.scale,
                    "rotation_deg": fit.rotation_deg,
                    "ms": millis,
                }
                if fit.centre is not None:
                    middle = (SIZE_PX - 1) / 2
                    east = (fit.centre[0] - middle) * gsd + jitter_e
                    north = -(fit.centre[1] - middle) * gsd + jitter_n
                    record |= {
                        "east_m": east,
                        "north_m": north,
                        "ahead_m": east * np.sin(heading) + north * np.cos(heading),
                        "right_m": east * np.cos(heading) - north * np.sin(heading),
                    }
                rows.append(record)
            if args.gentle:
                time.sleep(PAUSE_S)
            if count % 25 == 24:
                save()
                print(f"frame {frame.index}", flush=True)

    table = save()
    print(f"peak GPU memory held by PyTorch: {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
    summary = error_table(table)
    # Only every frame with every matcher is allowed to write the committed summary.
    full = args.every == 1 and len(table) == len(frames) * len(NAMES) and not args.crop_m
    folder = Path("results") if full else out_dir
    out_csv = folder / f"phase1_true_location_{args.flight}{suffix}.csv"
    summary.to_csv(out_csv, index=False, float_format="%.4g")

    print(summary.set_index("matcher").T.to_string(float_format=lambda v: f"{v:.1f}"))
    print("\nmedian distance between matchers, metres:")
    print(disagreement(table).to_string(float_format=lambda v: f"{v:.1f}"))
    print("\nwhy frames were rejected:")
    print(table[~table.accepted].groupby(["matcher", "reason"]).size().to_string())
    print(f"summary in {out_csv}")


if __name__ == "__main__":
    main()
