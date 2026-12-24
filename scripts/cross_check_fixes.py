"""Phase 1: ask a second matcher about the places XFeat chose.

For every frame, ALIKED is matched to the winning candidate from locate_frames.py and to the
runner-up, the best candidate that XFeat did not place at the same spot. Agreement on the
winner supports the fix. Any fit on the runner-up is a warning that the frame looks like two
places.

The features of every ALIKED fit, refused ones included, go to a second file. The places that
retrieval picked wrongly are the hard examples the false-fix model needs.

Both files are saved first; ground truth is opened only afterwards, to score the comparison.

    uv run python scripts/cross_check_fixes.py data/raw/uav_visloc_sample 03
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import torch
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.camera import tilt_offset
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.features import summary_features
from smartdrone.vision.cross_check import MapFit, cross_check, distance_between, on_map
from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame
from smartdrone.vision.matchers import load

ELSEWHERE_M = 100.0  # as in locate_frames.py: further from the winner is another place
FALSE_FIX_M = 30.0
PAUSE_S = 0.25  # between frames with --gentle


def pick(attempts: pd.DataFrame) -> dict[str, pd.Series]:
    """The winning candidate and the best one elsewhere, from one frame's XFeat attempts."""
    ranked = attempts.sort_values(["accepted", "inliers", "similarity"], ascending=False)
    winner, others = ranked.iloc[0], ranked.iloc[1:]
    if winner.accepted:
        # Neighbouring crops can find the same, correct place; that is not a rival.
        east, north = LocalFrame(winner.image_lat, winner.image_lon).to_en(
            others.image_lat.to_numpy(), others.image_lon.to_numpy()
        )
        others = others[~(np.hypot(east, north) <= ELSEWHERE_M)]
    chosen = {"winner": winner}
    if len(others):
        chosen["runner_up"] = others.iloc[0]
    return chosen


def compare(match, prepared, candidates: list, gsd: float) -> tuple[list[dict], list[dict]]:
    """One frame's rows for the comparison file and for the feature file.

    gsd is the metres per pixel of the crops.
    """
    rows, fits, placed = [], [], []
    for candidate, tried, place, crop in candidates:
        fit, matches = fit_frame(match, *prepared, crop, with_features=True)
        aliked = on_map(fit, place.lat, place.lon, SIZE_PX, gsd)
        xfeat = None
        if tried.accepted:
            xfeat = MapFit(tried.image_lat, tried.image_lon, tried["scale"], tried.rotation_deg)
        result = cross_check(xfeat, aliked)
        fits.append(fit)
        placed.append(aliked)
        rows.append(
            {
                "frame": int(tried.frame),
                "candidate": candidate,
                "accepted_xfeat": bool(tried.accepted),
                "accepted_aliked": fit.accepted,
                "inliers_xfeat": int(tried.inliers),
                "inliers_aliked": fit.inliers,
                "distance_m": result.distance_m,
                "agree": result.agree,
                "verdict": result.verdict,
                "rotation_gap_deg": result.rotation_deg,
                "scale_ratio": result.scale_ratio,
                "rank": int(tried["rank"]),
                "matches_aliked": matches,
                "lat_xfeat": xfeat.lat if xfeat else np.nan,
                "lon_xfeat": xfeat.lon if xfeat else np.nan,
                "lat_aliked": aliked.lat if aliked else np.nan,
                "lon_aliked": aliked.lon if aliked else np.nan,
            }
        )

    # The two crops can overlap, so ALIKED may find one place in both. Then neither is a rival.
    two_places = len(fits) == 2 and not (
        placed[0] and placed[1] and distance_between(*placed) <= ELSEWHERE_M
    )
    features = []
    for i, (row, fit) in enumerate(zip(rows, fits, strict=True)):
        measured = dict(fit.features)
        if fit.homography is not None:
            context = summary_features(
                fit.inliers,
                row["matches_aliked"],
                fit.scale,
                fit.rotation_deg,
                # Counts from different matchers do not compare, so the rival's is ALIKED's too.
                runner_up_inliers=fits[1 - i].inliers if two_places else np.nan,
                matcher_gap_m=row["distance_m"],  # known only where both matchers accepted
            )
            measured |= {name: float(context[name]) for name in ("margin", "log_matcher_gap")}
        head = {"frame": row["frame"], "candidate": row["candidate"]}
        features.append(head | {"accepted": fit.accepted, "reason": fit.reason} | measured)
    return rows, features


def errors(table: pd.DataFrame, frames: list, truth: pd.DataFrame) -> np.ndarray:
    """Metres between each row's position and the truth: XFeat's fit, or ALIKED's if alone."""
    info = pd.DataFrame([vars(frame) for frame in frames]).set_index("index").loc[table.frame]
    lat = table.lat_xfeat.fillna(table.lat_aliked).to_numpy()
    lon = table.lon_xfeat.fillna(table.lon_aliked).to_numpy()
    local = LocalFrame(truth.lat.iloc[0], truth.lon.iloc[0])
    east, north = local.to_en(lat, lon)
    actual = truth.loc[table.frame]
    true_east, true_north = local.to_en(actual.lat.to_numpy(), actual.lon.to_numpy())
    # The fits say where the camera looks; truth is the aircraft, so take the tilt out.
    ahead, right = tilt_offset(
        info.height_m.to_numpy(), info.omega_deg.to_numpy(), info.kappa_deg.to_numpy()
    )
    heading = np.radians(info.phi1_deg.to_numpy())
    east = east - (ahead * np.sin(heading) + right * np.cos(heading))
    north = north - (ahead * np.cos(heading) - right * np.sin(heading))
    return np.hypot(east - true_east, north - true_north)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for (candidate, verdict), group in table.groupby(["candidate", "verdict"]):
        line = {"candidate": candidate, "verdict": verdict, "frames": len(group)}
        if verdict != "no fit":
            line["right"] = (group.error_m <= FALSE_FIX_M).sum()
            line[f"over_{FALSE_FIX_M:.0f}m"] = (group.error_m > FALSE_FIX_M).sum()
            line[f"over_{ELSEWHERE_M:.0f}m"] = (group.error_m > ELSEWHERE_M).sum()
        summary.append(line)
    return pd.DataFrame(summary).sort_values(["candidate", "verdict"], ascending=[False, True])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame (trial runs)")
    parser.add_argument("--resume", action="store_true", help="carry on after an interrupted run")
    parser.add_argument("--gentle", action="store_true", help="free GPU memory and pause often")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared_dir = Path("data/processed") / args.flight
    out_dir = Path("outputs/phase1")
    suffix = "" if args.every == 1 else "_trial"
    out = out_dir / f"cross_check_{args.flight}{suffix}.csv"
    features_out = out_dir / f"cross_check_features_{args.flight}{suffix}.csv"
    if args.gentle or args.device == "cpu":
        cv2.setNumThreads(2)
        torch.set_num_threads(2)

    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared_dir, flight_dir / "drone")[:: args.every])
    places = pd.read_csv(out_dir / f"retrieval_{args.flight}.csv").set_index(["frame", "rank"])
    attempts = pd.read_csv(out_dir / f"fix_attempts_{args.flight}.csv")
    attempts = dict(list(attempts.groupby("frame")))
    missing = [frame.index for frame in frames if frame.index not in attempts]
    if missing and args.every == 1:
        raise SystemExit(f"{len(missing)} frames have no XFeat attempts: run locate_frames.py")
    frames = [frame for frame in frames if frame.index in attempts]

    rows, features = [], []
    if args.resume and out.exists() and features_out.exists():
        rows = pd.read_csv(out).to_dict("records")
        features = pd.read_csv(features_out).to_dict("records")
        # A run can stop between writing the two files; only frames in both are finished.
        done = {row["frame"] for row in rows} & {row["frame"] for row in features}
        rows = [row for row in rows if row["frame"] in done]
        features = [row for row in features if row["frame"] in done]
        print(f"resuming with {len(done)} frames already saved")
    done = {row["frame"] for row in rows}
    todo = [frame for frame in frames if frame.index not in done]
    match = load("aliked", args.device)

    def save() -> pd.DataFrame:
        for data, path in ((features, features_out), (rows, out)):
            table = pd.DataFrame(data).sort_values("frame", kind="stable", ignore_index=True)
            table.to_csv(path, index=False, float_format="%.10g")
        return table

    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):

        def read(frame):
            candidates = []
            for candidate, tried in pick(attempts[frame.index]).items():
                place = places.loc[(frame.index, tried["rank"])]
                crop = sat.crop(place.lat, place.lon, config.crop_m, config.crop_m / SIZE_PX)
                candidates.append((candidate, tried, place, cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)))
            return prepare_frame(frame, config.gsd(frame), config.crop_m), candidates

        # One worker reads the next frame's images while this one is matched.
        with ThreadPoolExecutor(1) as pool:
            ahead = pool.submit(read, todo[0]) if todo else None
            for count, frame in enumerate(todo):
                inputs = ahead.result()
                if count + 1 < len(todo):
                    ahead = pool.submit(read, todo[count + 1])
                new_rows, new_features = compare(match, *inputs, config.crop_m / SIZE_PX)
                rows += new_rows
                features += new_features
                if args.gentle:
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                    time.sleep(PAUSE_S)
                if count % 25 == 24:
                    save()
                    print(f"frame {frame.index}", flush=True)
    table = save()
    print(f"comparisons in {out}, ALIKED's features in {features_out}")

    # Scoring. Ground truth is used from here on only.
    table["error_m"] = errors(table, frames, load_truth(prepared_dir))
    print(f"{len(frames)} frames. Right means within {FALSE_FIX_M:.0f} m of the true position.")
    print(summarise(table).to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.0f}"))
    agreed = table[table.agree]
    wrong = agreed[agreed.error_m > FALSE_FIX_M]
    if len(agreed):
        right = 100 * (1 - len(wrong) / len(agreed))
        print(f"\nWhen the matchers agree, the position is right {right:.1f}% of the time.")
    print(
        f"BOTH MATCHERS AGREED ON A WRONG POSITION {len(wrong)} TIMES in {len(agreed)}, "
        f"{(wrong.error_m > ELSEWHERE_M).sum()} of them over {ELSEWHERE_M:.0f} m off."
    )
    if len(wrong):
        print(f"  frames: {', '.join(map(str, wrong.frame.unique()[:20]))}")
    print(
        "Two networks looking at the same images can fail together, so agreement is evidence\n"
        "and not proof, and a count of zero here does not show that it cannot happen."
    )


if __name__ == "__main__":
    main()
