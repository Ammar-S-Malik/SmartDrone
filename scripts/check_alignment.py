"""Phase 0 exit gate: does the true path line up with the map?

Draws the flight path on the map, then registers sample frames against the map crop at
their TRUE position and reports how far off the assumed heading, scale and position are.
This uses ground truth throughout, so it is a data check, never part of navigation.

    uv run python scripts/check_alignment.py data/raw/uav_visloc_sample 03
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.northup import north_up

MAP_GSD = 0.3  # metres per pixel used for comparison
CROP_M = 700.0
MIN_INLIERS = 15
# A fit that shrinks or stretches the frame more than this is not a real registration.
SCALE_RANGE = (0.8, 1.25)


def draw_path(map_path: Path, truth: pd.DataFrame, out: Path) -> None:
    import rasterio

    with rasterio.open(map_path) as ds:
        width = 2000
        height = round(width * ds.height / ds.width)
        image = np.moveaxis(ds.read([1, 2, 3], out_shape=(3, height, width)), 0, -1)
        col, row = ~ds.transform @ (truth["lon"].to_numpy(), truth["lat"].to_numpy())
        points = np.c_[col * width / ds.width, row * height / ds.height].astype(np.int32)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.polylines(image, [points], False, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(image, tuple(points[0]), 9, (0, 255, 0), -1)
    cv2.circle(image, tuple(points[-1]), 9, (0, 0, 255), -1)
    cv2.imwrite(str(out), image)


def register(frame_gray, mask, map_gray):
    """Similarity transform taking the north-up frame onto the map crop, or None."""
    sift = cv2.SIFT_create(8000)
    keys_a, desc_a = sift.detectAndCompute(frame_gray, cv2.erode(mask, np.ones((9, 9))))
    keys_b, desc_b = sift.detectAndCompute(map_gray, None)
    if desc_a is None or desc_b is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(desc_a, desc_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    src = np.float32([keys_a[m.queryIdx].pt for m in good])
    dst = np.float32([keys_b[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=20000, confidence=0.999
    )
    if matrix is None or inliers.sum() < MIN_INLIERS:
        return None
    if not SCALE_RANGE[0] <= np.hypot(matrix[0, 0], matrix[1, 0]) <= SCALE_RANGE[1]:
        return None
    return matrix, int(inliers.sum())


def blend(frame_rgb, mask, map_rgb):
    """Checkerboard of frame and map, so roads and field edges can be followed across."""
    rows, cols = np.indices(mask.shape)
    use_frame = ((rows // 150 + cols // 150) % 2 == 0) & (mask > 0)
    return np.where(use_frame[..., None], frame_rgb, map_rgb)


def report_by_direction(matched: pd.DataFrame, truth: pd.DataFrame, local: LocalFrame) -> None:
    """Split the offset into ahead/right of the direction of travel, per flying direction.

    An offset that flips on the map but stays "ahead" in both directions belongs to the
    aircraft (camera tilt or timing), not to the map.
    """
    east, north = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    course = np.arctan2(np.gradient(east), np.gradient(north))[matched.frame.to_numpy()]
    table = matched.assign(
        direction=np.where(np.sin(course) < 0, "westward", "eastward"),
        ahead_m=matched.east_m * np.sin(course) + matched.north_m * np.cos(course),
        right_m=matched.east_m * np.cos(course) - matched.north_m * np.sin(course),
    )
    groups = table.groupby("direction")
    print("medians by flying direction:")
    print(groups[["heading_fix_deg", "ahead_m", "right_m"]].median().round(1).to_string())
    print(f"frames in each: {groups.size().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=20, help="check every Nth frame")
    parser.add_argument("--yaw", choices=["phi1", "phi2"], default="phi1")
    parser.add_argument("--drone-gsd", type=float, default=0.1143, help="metres per frame pixel")
    parser.add_argument("--overlay", type=int, nargs="*", default=[200, 320, 640, 700])
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    frames = load_frames(prepared, flight_dir / "drone")
    truth = load_truth(prepared)
    map_path = flight_dir / f"satellite{args.flight}.tif"
    out_dir = Path("outputs") / f"alignment_{args.flight}"
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_path(map_path, truth, out_dir / "path.jpg")

    rows = []
    sample = sorted(set(range(0, len(frames), args.every)) | set(args.overlay))
    with SatelliteMap(map_path) as sat:
        for i in sample:
            frame = frames[i]
            lat, lon = truth.loc[i, ["lat", "lon"]]
            heading = frame.phi1_deg if args.yaw == "phi1" else frame.phi2_deg
            image = cv2.cvtColor(cv2.imread(str(frame.image_path)), cv2.COLOR_BGR2RGB)
            out_px = round(CROP_M / MAP_GSD)
            warped, mask = north_up(image, heading, args.drone_gsd, MAP_GSD, out_px)
            crop = sat.crop(lat, lon, CROP_M, MAP_GSD)
            if i in args.overlay:
                picture = cv2.cvtColor(blend(warped, mask, crop), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_dir / f"overlay_{i:04d}.jpg"), picture)
                # The same ground side by side: frame on the left, map on the right.
                middle = slice(out_px // 6, -out_px // 6)
                pair = np.hstack([warped[middle, middle], crop[middle, middle]])
                pair = cv2.cvtColor(pair, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_dir / f"pair_{i:04d}.jpg"), pair)

            row = {"frame": i, "matched": False}
            result = register(
                cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY),
                mask,
                cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY),
            )
            if result is not None:
                matrix, inliers = result
                centre = (out_px - 1) / 2
                dx, dy = matrix @ [centre, centre, 1.0] - centre
                scale = np.hypot(matrix[0, 0], matrix[1, 0])
                row.update(
                    matched=True,
                    inliers=inliers,
                    # image rows run downwards, so a positive angle here is clockwise
                    heading_fix_deg=np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])),
                    drone_gsd_m=args.drone_gsd * scale,
                    east_m=dx * MAP_GSD,
                    north_m=-dy * MAP_GSD,
                    height_m=frame.height_m,
                )
            rows.append(row)

    table = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out_csv = Path("results") / f"phase0_alignment_{args.flight}_{args.yaw}.csv"
    table.to_csv(out_csv, index=False, float_format="%.5g")

    local = LocalFrame(truth.lat[0], truth.lon[0])
    east, north = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    steps = np.hypot(np.diff(east), np.diff(north))
    print(f"frames {len(frames)}, path {steps.sum() / 1000:.1f} km")
    print(f"median step between frames {np.median(steps):.0f} m")

    matched = table[table["matched"]]
    print(f"registered {len(matched)} of {len(table)} sampled frames ({args.yaw})")
    if len(matched):
        offset = np.hypot(matched.east_m, matched.north_m)
        for name in ["heading_fix_deg", "drone_gsd_m", "east_m", "north_m"]:
            q = matched[name].quantile([0.25, 0.5, 0.75]).to_numpy()
            print(f"{name:16s} median {q[1]:9.4f}   quartiles {q[0]:9.4f} .. {q[2]:9.4f}")
        print(
            f"{'offset_m':16s} median {offset.median():9.4f}   90th pct {offset.quantile(0.9):9.4f}"
        )
        report_by_direction(matched, truth, local)
    print(f"pictures in {out_dir}, table in {out_csv}")


if __name__ == "__main__":
    main()
