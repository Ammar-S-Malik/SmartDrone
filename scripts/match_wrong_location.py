"""Phase 1: match each frame to places it cannot be, and count the fits accepted anyway.

The crops are chosen with ground truth so that none can overlap the frame's ground. Every
accepted fit is therefore a false accept. Two kinds of wrong place are tried:

    near  750 to 1500 m away, so usually the same sort of terrain
    far   more than 2000 m away, anywhere on the map

    uv run python scripts/match_wrong_location.py data/raw/uav_visloc_sample 03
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
from smartdrone.eval.wrong import wrong_position
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame
from smartdrone.vision.matchers import NAMES, load

KINDS = {"near": (750.0, 1500.0), "far": (2000.0, float("inf"))}
INLIER_LEVELS = (8, 10, 15, 20, 30)
PAUSE_S = 0.25  # between frames with --gentle


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for (name, kind), group in rows.groupby(["matcher", "kind"], sort=False):
        line = {
            "matcher": name,
            "kind": kind,
            "attempts": len(group),
            "false_accepts": int(group.accepted.sum()),
            "max_inliers": int(group.inliers.max()),
            "median_inliers": group.inliers.median(),
        }
        # How often the inlier count alone would have let a wrong place through.
        for level in INLIER_LEVELS:
            line[f"inliers_ge_{level}"] = int((group.inliers >= level).sum())
        summary.append(line)
    return pd.DataFrame(summary)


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
    parser.add_argument("--gentle", action="store_true", help="free GPU memory and pause often")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    crop_m = args.crop_m or config.crop_m
    gsd = crop_m / SIZE_PX
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone"))
    truth = load_truth(prepared)
    out_dir = Path("outputs/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.every == 1 else "_trial"
    if args.crop_m:
        suffix += f"_crop{crop_m:.0f}"
    per_attempt = out_dir / f"wrong_location_{args.flight}{suffix}.csv"

    rows = []
    if args.resume and per_attempt.exists():
        rows = pd.read_csv(per_attempt).to_dict("records")
        print(f"resuming with {len(rows)} results already saved")
    done = {(row["frame"], row["kind"], row["matcher"]) for row in rows}
    matchers = {name: load(name) for name in args.matchers}

    def save() -> pd.DataFrame:
        table = pd.DataFrame(rows)
        table.to_csv(per_attempt, index=False, float_format="%.5g")
        return table

    local = LocalFrame(truth.lat[0], truth.lon[0])
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        west, south, east, north = sat.bounds
        low, high = local.to_en(south, west), local.to_en(north, east)
        margin = crop_m / 2 + 20  # keep every crop wholly on the map
        area = (low[0] + margin, low[1] + margin, high[0] - margin, high[1] - margin)

        for count, frame in enumerate(frames[:: args.every]):
            missing = [
                (kind, name)
                for kind in KINDS
                for name in matchers
                if (frame.index, kind, name) not in done
            ]
            if not missing:
                continue
            warped, inside = prepare_frame(frame, config.gsd(frame), crop_m)
            here = local.to_en(truth.lat[frame.index], truth.lon[frame.index])
            rng = np.random.default_rng([1, frame.index])
            # Both places are always drawn, so a resumed run gets the same ones.
            places = {kind: wrong_position(rng, here, area, *KINDS[kind]) for kind in KINDS}
            crops = {}
            for kind, name in missing:
                if kind not in crops:
                    lat, lon = local.to_latlon(*places[kind])
                    crops[kind] = cv2.cvtColor(sat.crop(lat, lon, crop_m, gsd), cv2.COLOR_RGB2GRAY)
                fit, matches = fit_frame(matchers[name], warped, inside, crops[kind])
                if args.gentle:
                    torch.cuda.empty_cache()
                distance = float(np.hypot(places[kind][0] - here[0], places[kind][1] - here[1]))
                rows.append(
                    {
                        "frame": frame.index,
                        "kind": kind,
                        "matcher": name,
                        "accepted": fit.accepted,
                        "reason": fit.reason,
                        "matches": matches,
                        "inliers": fit.inliers,
                        "scale": fit.scale,
                        "rotation_deg": fit.rotation_deg,
                        "distance_m": distance,
                    }
                )
            if args.gentle:
                time.sleep(PAUSE_S)
            if count % 25 == 24:
                save()
                print(f"frame {frame.index}", flush=True)

    table = save()
    summary = summarise(table)
    full = args.every == 1 and len(table) == len(frames) * len(KINDS) * len(NAMES)
    full = full and not args.crop_m
    folder = Path("results") if full else out_dir
    out_csv = folder / f"phase1_wrong_location_{args.flight}{suffix}.csv"
    summary.to_csv(out_csv, index=False, float_format="%.4g")

    print(summary.set_index(["matcher", "kind"]).T.to_string(float_format=lambda v: f"{v:.0f}"))
    print("\nwhy attempts were rejected:")
    print(table[~table.accepted].groupby(["matcher", "reason"]).size().to_string())
    print(f"summary in {out_csv}")


if __name__ == "__main__":
    main()
