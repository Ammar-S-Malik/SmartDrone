"""Measure a new flight's scale from its first stretch, while GPS is still available.

Only the first frames and their positions are used, as the drone could do before losing GPS.
Prints the entry to add to configs/flights.toml. Leave the same frames out when scoring.

    uv run python scripts/calibrate_scale.py data/raw/uav_visloc_sample 03 --ground-m 0

--matcher xfeat needs the GPU. It copes with plain fields, where SIFT finds almost nothing, and
also estimates the height above the ground, which shows whether --ground-m is right.

For a flight of the extended set, setup_flight.py does all of this without being told anything.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from smartdrone.data.flight_config import FlightConfig
from smartdrone.data.uav_visloc import Frame, load_frames, load_truth
from smartdrone.geo.maps import SatelliteMap
from smartdrone.geo.scale import FrameScale, calibrate, frame_scale, height_from_tilt, with_matcher


def measure_flight(
    flight_dir: Path,
    prepared: Path,
    gps_frames: int,
    sample: int,
    matcher: str = "sift",
    ground_m: float = 0.0,
) -> tuple[list[Frame], float, list[FrameScale]]:
    """(the frames used, gsd_per_m, what each frame gave), from the first gps_frames only."""
    measure = frame_scale
    if matcher == "xfeat":
        from smartdrone.vision.matchers import load

        measure = with_matcher(load("xfeat"))

    flight = flight_dir.name
    # The scale here is a stand-in that is never read; only the ground level matters.
    heights = FlightConfig(flight, gsd_per_m=1.0, ground_m=ground_m)
    frames = load_frames(prepared, flight_dir / "drone")[:gps_frames]
    chosen = np.unique(np.linspace(0, len(frames) - 1, sample).round().astype(int))
    frames = heights.above_ground([frames[i] for i in chosen])
    known = load_truth(prepared).iloc[chosen]  # positions of these frames and no others
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{flight}.tif") as sat,
    ):
        lat, lon = known.lat.to_numpy(), known.lon.to_numpy()
        return frames, *calibrate(frames, lat, lon, sat, measure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument(
        "--ground-m",
        type=float,
        required=True,
        help="ground level in the units of the recorded height; 0 only if that height is "
        "already above the ground. A wrong value goes unnoticed here (see geo/scale.py)",
    )
    parser.add_argument("--gps-frames", type=int, default=90, help="frames flown with GPS")
    parser.add_argument("--sample", type=int, default=24, help="how many of them to match")
    parser.add_argument("--matcher", choices=("sift", "xfeat"), default="sift")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    prepared = Path("data/processed") / args.flight
    frames, gsd_per_m, found = measure_flight(
        args.dataset / args.flight,
        prepared,
        args.gps_frames,
        args.sample,
        args.matcher,
        args.ground_m,
    )

    table = pd.DataFrame([vars(scale) for scale in found])
    out = Path("outputs/calibration") / f"scale_{args.flight}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.6g")
    height = np.median([frame.height_m for frame in frames])
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(
        f"{table.gsd_m.notna().sum()} of {len(table)} frames matched; at {height:.0f} m above "
        f"the ground one pixel covers {gsd_per_m * height:.4f} m"
    )
    if args.matcher == "xfeat":
        above, error = height_from_tilt(frames, found)
        print(f"height above the ground from tilt: {above:.0f} m, give or take {2 * error:.0f}")
    print("\nFor configs/flights.toml:\n")
    print(f"[{args.flight}]")
    first, last = frames[0].index, frames[-1].index
    print(f"# Measured on frames {first} to {last} by scripts/calibrate_scale.py.")
    print(f"gsd_per_m = {gsd_per_m:.6g}\nground_m = {args.ground_m:g}")


if __name__ == "__main__":
    main()
