"""Phase 1: locate every frame on the whole map, with no hint of where it is.

Takes the places found by retrieve_tiles.py, matches the frame to the map around each one
with XFeat, and keeps the accepted fit with the most inliers. All candidates are tried, even
after a good fit, because the best fit found anywhere else is a warning sign worth recording.

The fixes are saved first; ground truth is opened only afterwards, to score them.

    uv run python scripts/locate_frames.py data/raw/uav_visloc_sample 03
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.camera import tilt_offset
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.fix import CROP_M, SIZE_PX, fit_frame, prepare_frame
from smartdrone.vision.matchers import load

ELSEWHERE_M = 100.0  # a fit further than this from the chosen one is a rival place
FALSE_FIX_M = 30.0
GATE_MEDIAN_M, GATE_ACCEPTED_PCT = 20.0, 50.0  # Phase 1 exit gate


def attempt(match, frame, inputs, places: pd.DataFrame, crop_m: float = CROP_M) -> list[dict]:
    """Match one frame to every candidate place. crop_m is the width of the images in metres."""
    (warped, inside), crops = inputs
    gsd = crop_m / SIZE_PX
    rows = []
    for place, crop in zip(places.itertuples(), crops, strict=True):
        fit, matches = fit_frame(match, warped, inside, crop)
        row = {
            "frame": frame.index,
            "rank": place.rank,
            "similarity": place.similarity,
            "accepted": fit.accepted,
            "reason": fit.reason,
            "matches": matches,
            "inliers": fit.inliers,
            "scale": fit.scale,
            "rotation_deg": fit.rotation_deg,
            "image_lat": np.nan,
            "image_lon": np.nan,
        }
        if fit.centre is not None:
            middle = (SIZE_PX - 1) / 2
            east, north = (fit.centre[0] - middle) * gsd, -(fit.centre[1] - middle) * gsd
            local = LocalFrame(place.lat, place.lon)
            row["image_lat"], row["image_lon"] = local.to_latlon(east, north)
        rows.append(row)
    return rows


def choose(frame, attempts: pd.DataFrame) -> dict:
    """The fix for one frame from all its attempts."""
    best = attempts.sort_values(["accepted", "inliers"], ascending=False).iloc[0]
    others = attempts.drop(index=best.name)
    if best.accepted:
        # Neighbouring crops can find the same, correct place; only other places are rivals.
        east, north = LocalFrame(best.image_lat, best.image_lon).to_en(
            others.image_lat.to_numpy(), others.image_lon.to_numpy()
        )
        others = others[~(np.hypot(east, north) <= ELSEWHERE_M)]
    fix = {
        "frame": frame.index,
        "lat": np.nan,
        "lon": np.nan,
        "inliers": best.inliers,
        "matches": best.matches,
        "similarity": best.similarity,
        "accepted": bool(best.accepted),
        "rank": best["rank"],
        "runner_up_inliers": others.inliers.max() if len(others) else 0,
        "scale": best["scale"],
        "rotation_deg": best.rotation_deg,
        "image_lat": np.nan,
        "image_lon": np.nan,
    }
    if best.accepted:
        # The fit says where the camera looks. The aircraft is that point minus the tilt offset.
        ahead, right = tilt_offset(frame.height_m, frame.omega_deg, frame.kappa_deg)
        heading = np.radians(frame.phi1_deg)
        east = ahead * np.sin(heading) + right * np.cos(heading)
        north = ahead * np.cos(heading) - right * np.sin(heading)
        fix["image_lat"], fix["image_lon"] = best.image_lat, best.image_lon
        local = LocalFrame(best.image_lat, best.image_lon)
        fix["lat"], fix["lon"] = local.to_latlon(-east, -north)
    return fix


def score(name: str, lat, lon, truth: pd.DataFrame, heading_deg, frames: int) -> dict:
    """Errors of accepted fixes. truth and heading_deg have one row per accepted fix."""
    local = LocalFrame(truth.lat.iloc[0], truth.lon.iloc[0])
    east, north = local.to_en(lat.to_numpy(), lon.to_numpy())
    true_east, true_north = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    east, north = east - true_east, north - true_north
    error = np.hypot(east, north)
    heading = np.radians(heading_deg)
    return {
        "position": name,
        "frames": frames,
        "accepted_pct": 100 * len(error) / frames,
        "median_m": np.median(error),
        "p90_m": np.quantile(error, 0.9),
        "over_30m_pct": 100 * (error > FALSE_FIX_M).mean(),
        "over_1km_pct": 100 * (error > 1000).mean(),
        "max_m": error.max(),
        # A fixed offset left over here is reported, never removed.
        "offset_ahead_m": np.median(east * np.sin(heading) + north * np.cos(heading)),
        "offset_right_m": np.median(east * np.cos(heading) - north * np.sin(heading)),
    }


def draw(mosaic, truth: pd.DataFrame, fixes: pd.DataFrame, out: Path) -> None:
    """True path in white, fixes in green or (over 30 m off) red, frames without a fix orange."""
    image = cv2.cvtColor(mosaic.image // 3 * 2, cv2.COLOR_RGB2BGR)
    west, south, east, north = mosaic.bounds
    height, width = image.shape[:2]

    def pixel(lat, lon):
        x = (np.asarray(lon) - west) / (east - west) * width
        y = (north - np.asarray(lat)) / (north - south) * height
        return np.c_[x, y].round().astype(np.int32)

    true, found = pixel(truth.lat, truth.lon), pixel(fixes.lat.fillna(0), fixes.lon.fillna(0))
    cv2.polylines(image, [true], False, (255, 255, 255), 1, cv2.LINE_AA)
    local = LocalFrame(truth.lat.iloc[0], truth.lon.iloc[0])
    error = np.hypot(
        *np.subtract(
            local.to_en(fixes.lat.to_numpy(), fixes.lon.to_numpy()),
            local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy()),
        )
    )
    for start, end, metres, accepted in zip(true, found, error, fixes.accepted, strict=True):
        start, end = tuple(map(int, start)), tuple(map(int, end))
        if not accepted:
            cv2.circle(image, start, 4, (0, 165, 255), -1, cv2.LINE_AA)
        elif metres <= FALSE_FIX_M:
            cv2.circle(image, end, 3, (0, 255, 0), -1, cv2.LINE_AA)
        else:
            cv2.line(image, start, end, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(image, end, 5, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(out), image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame (trial runs)")
    parser.add_argument("--resume", action="store_true", help="carry on after an interrupted run")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    map_path = flight_dir / f"satellite{args.flight}.tif"
    out_dir = Path("outputs/phase1")
    suffix = "" if args.every == 1 else "_trial"
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone")[:: args.every])
    candidates = dict(list(pd.read_csv(out_dir / f"retrieval_{args.flight}.csv").groupby("frame")))
    per_attempt = out_dir / f"fix_attempts_{args.flight}{suffix}.csv"

    rows = []
    if args.resume and per_attempt.exists():
        rows = pd.read_csv(per_attempt).to_dict("records")
        print(f"resuming with {len(rows)} attempts already saved")
    done = {row["frame"] for row in rows}
    todo = [frame for frame in frames if frame.index not in done]
    match = load("xfeat")

    def save() -> pd.DataFrame:
        table = pd.DataFrame(rows)
        table.to_csv(per_attempt, index=False, float_format="%.10g")
        return table

    with rasterio.Env(GDAL_CACHEMAX=128), SatelliteMap(map_path) as sat:

        def read(frame):
            places = candidates[frame.index].itertuples()
            crops = [sat.crop(p.lat, p.lon, config.crop_m, config.crop_m / SIZE_PX) for p in places]
            return prepare_frame(frame, config.gsd(frame), config.crop_m), [
                cv2.cvtColor(c, cv2.COLOR_RGB2GRAY) for c in crops
            ]

        # One worker reads the next frame's images while the GPU matches this one.
        with ThreadPoolExecutor(1) as pool:
            ahead = pool.submit(read, todo[0]) if todo else None
            for count, frame in enumerate(todo):
                inputs = ahead.result()
                if count + 1 < len(todo):
                    ahead = pool.submit(read, todo[count + 1])
                rows += attempt(match, frame, inputs, candidates[frame.index], config.crop_m)
                if count % 25 == 24:
                    save()
                    print(f"frame {frame.index}", flush=True)

        attempts = dict(list(save().groupby("frame")))
        fixes = pd.DataFrame([choose(frame, attempts[frame.index]) for frame in frames])
        out = out_dir / f"fixes_{args.flight}{suffix}.csv"
        fixes.to_csv(out, index=False, float_format="%.10g")
        print(f"fixes in {out}", flush=True)
        mosaic = sat.mosaic(4.5)

    # Scoring. Ground truth is used from here on only.
    truth = load_truth(prepared).loc[[frame.index for frame in frames]].reset_index(drop=True)
    good = fixes.accepted
    heading = np.array([frame.phi1_deg for frame in frames])[good]
    summary = pd.DataFrame(
        score(name, fixes.loc[good, lat], fixes.loc[good, lon], truth[good], heading, len(frames))
        for name, lat, lon in [
            ("uncorrected", "image_lat", "image_lon"),
            ("tilt_corrected", "lat", "lon"),
        ]
    )
    folder = Path("results") if args.every == 1 else out_dir
    out_csv = folder / f"phase1_location_{args.flight}{suffix}.csv"
    summary.to_csv(out_csv, index=False, float_format="%.4g")
    picture = out_dir / f"location_{args.flight}{suffix}.jpg"
    draw(mosaic, truth, fixes, picture)

    print(summary.set_index("position").T.to_string(float_format=lambda v: f"{v:.1f}"))
    for row in summary.itertuples():
        passed = row.median_m < GATE_MEDIAN_M and row.accepted_pct >= GATE_ACCEPTED_PCT
        print(f"exit gate, {row.position}: {'pass' if passed else 'FAIL'}")
    print(f"summary in {out_csv}, picture in {picture}")


if __name__ == "__main__":
    main()
