"""Where in a flight the system fails, and what those places look like.

Writes one self-contained HTML page: a map of the flight coloured by outcome, the longest runs
of failures, a breakdown by flight leg and ground, and the worst cases beside the map. It is
for deciding what to improve next. Ground truth is used throughout, so nothing here may feed
back into navigation, and results from tuning on it need a different flight to confirm them.

The page holds map imagery and frames, so it stays in outputs/ and must not be published.

    uv run python scripts/failure_atlas.py data/raw/uav_visloc_sample 03
"""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.eval.failures import (
    AGREE_M,
    FALSE_FIX_M,
    HIT_M,
    failure_runs,
    fix_outcome,
    flight_legs,
    ground,
    longest_agreement,
    retrieval_outcome,
)
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.northup import north_up

PAGE = Path(__file__).with_suffix(".html")  # the page, with a gap where the data goes
MAP_GSD = 7.0  # metres per pixel of the overview map
VIEW_M, VIEW_PX = 420.0, 300  # comparison pictures
RUNS_SHOWN, CASES_SHOWN = 12, 8
FAILURES = {
    "missed": "Right place not in the ten",
    "not_first": "Right place not at the top",
    "no_fix": "No correct fix",
    "false": "False fix",
    "odometry": "Odometry step failed",
}


def jpeg(image_bgr: np.ndarray, quality: int = 80) -> str:
    data = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def describe_ground(frames, truth: pd.DataFrame, sat: SatelliteMap) -> pd.DataFrame:
    """What each frame shows. Fields are split by whether the map shows them ripe as well."""

    def look(frame):
        return ground(cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_COLOR_8))

    with ThreadPoolExecutor(2) as pool:
        seen = list(pool.map(look, frames))
    rows = []
    for frame, found in zip(frames, seen, strict=True):
        kind = found.kind
        if kind == "field":
            place = truth.loc[frame.index]
            crop = cv2.cvtColor(sat.crop(place.lat, place.lon, 300, 0.9), cv2.COLOR_RGB2BGR)
            ripe = ground(crop).field >= 0.35
            kind = "field, map matches" if ripe else "field, map differs"
        rows.append({"texture": found.texture, "ground": kind})
    return pd.DataFrame(rows)


def list_runs(table: pd.DataFrame, flown: np.ndarray, error_en: np.ndarray | None) -> list[dict]:
    failed = {
        "missed": table.retrieval == "missed",
        "not_first": table.retrieval != "first",
        "odometry": ~table.odometry_ok,
    }
    if error_en is not None:
        failed |= {"no_fix": table.fix != "right", "false": table.fix == "false"}
    rows = []
    for kind, mask in failed.items():
        for run in failure_runs(mask.to_numpy(), flown):
            part = table.loc[run.first : run.last]
            row = {"kind": kind, "first": run.first, "last": run.last, "frames": run.frames}
            row |= {"metres": round(run.metres), "leg": int(part.leg.iloc[0])}
            row["ground"] = part.ground.mode().iloc[0]
            if kind == "false":
                row["agreeing"] = longest_agreement(error_en[run.first : run.last + 1])
            rows.append(row)
    return rows


def pick_cases(table: pd.DataFrame, runs: list[dict]) -> list[tuple[int, str]]:
    """Frames worth looking at: fixes in a wrong place, unmatched right places, long misses."""

    def spread(frames, count: int) -> list[int]:
        # Neighbours show the same ground, so take one frame from each stretch of 10.
        seen = {}
        for frame in frames:
            seen.setdefault(int(frame) // 10, int(frame))
        return list(seen.values())[:count]

    cases = []
    if "fix" in table:
        # A fix just over the limit looks right in a picture, so only wrong places are shown.
        wrong = table[(table.fix == "false") & (table.fix_error_m > AGREE_M)]
        wrong = wrong.sort_values("inliers", ascending=False)
        cases += [(frame, "wrong place") for frame in spread(wrong.index, CASES_SHOWN // 2)]
        unmatched = table[(table.fix == "refused") & (table.retrieval != "missed")]
        cases += [(frame, "found but not matched") for frame in spread(unmatched.index, 3)]
    misses = [run for run in runs if run["kind"] == "missed"]
    for run in misses[: CASES_SHOWN - len(cases)]:
        cases.append(((run["first"] + run["last"]) // 2, "missed"))
    return cases


def view(sat: SatelliteMap, lat: float, lon: float, tile_m: float) -> str:
    crop = sat.crop(lat, lon, VIEW_M, VIEW_M / VIEW_PX)
    return framed(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), tile_m)


def framed(image: np.ndarray, tile_m: float) -> str:
    """A picture with the square that retrieval compares, tile_m wide, marked on it."""
    image = image.copy()
    low = round((VIEW_M - tile_m) / 2 / VIEW_M * VIEW_PX)
    cv2.rectangle(image, (low, low), (VIEW_PX - low, VIEW_PX - low), (255, 255, 255), 1)
    return jpeg(image, 85)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    args = parser.parse_args()
    cv2.setNumThreads(1)

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone"))
    truth = load_truth(prepared)
    local = LocalFrame(truth.lat[0], truth.lon[0])
    true_en = np.c_[local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    flown = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true_en, axis=0), axis=1))]

    # One row per frame. Retrieval saves the same number of candidates for every frame.
    found = pd.read_csv(f"outputs/phase1/retrieval_{args.flight}.csv").sort_values(
        ["frame", "rank"]
    )
    if found.frame.nunique() != len(frames):
        raise SystemExit("retrieval does not cover every frame; run scripts/retrieve_tiles.py")
    found_en = np.c_[local.to_en(found.lat.to_numpy(), found.lon.to_numpy())]
    distance = np.linalg.norm(found_en.reshape(len(frames), -1, 2) - true_en[:, None], axis=2)
    top = found[found["rank"] == 1].reset_index(drop=True)
    odometry = pd.read_csv(f"outputs/phase2/odometry_{args.flight}.csv")
    table = pd.DataFrame(
        {
            "leg": flight_legs(np.array([frame.phi1_deg for frame in frames])),
            "retrieval": retrieval_outcome(np.nan_to_num(distance, nan=np.inf)),
            "top_distance_m": distance[:, 0],
            "similarity": top.similarity,
            "odometry_ok": odometry.ok.astype(bool),
        }
    )
    fixes_path = Path(f"outputs/phase1/fixes_{args.flight}.csv")
    fixes, error_en = None, None
    if fixes_path.exists():
        fixes = pd.read_csv(fixes_path)
        error_en = np.c_[local.to_en(fixes.lat.to_numpy(), fixes.lon.to_numpy())] - true_en
        table["fix_error_m"] = np.linalg.norm(error_en, axis=1)
        accepted = fixes.accepted.to_numpy(bool)
        table["fix"] = fix_outcome(accepted, table.fix_error_m.to_numpy())
        table.loc[~accepted, "fix_error_m"] = np.nan
        table["inliers"] = fixes.inliers

    out_dir = Path("outputs/failures")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        table = table.join(describe_ground(frames, truth, sat))
        runs = list_runs(table, flown, error_en)
        cases = []
        for index, why in pick_cases(table, runs):
            frame, row = frames[index], table.loc[index]
            image = cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_COLOR_4)
            gsd = 4 * config.gsd(frame)
            turned = north_up(image, frame.top_deg, gsd, VIEW_M / VIEW_PX, VIEW_PX)[0]
            if why == "wrong place":
                chosen = fixes.lat[index], fixes.lon[index]
                note = f"{row.fix_error_m:,.0f} m off, {row.inliers:.0f} inliers"
            else:
                rank = 0 if why == "missed" else int(np.nanargmin(distance[index]))
                chosen = found[found.frame == index].iloc[rank][["lat", "lon"]]
                note = f"candidate {rank + 1} is {distance[index, rank]:,.0f} m off"
            case = {"frame": index, "why": why, "note": note, "leg": int(row.leg)}
            case |= {"ground": row.ground, "seen": framed(turned, config.tile_m)}
            case |= {
                "chosen": view(sat, *chosen, config.tile_m),
                "true": view(sat, *truth.loc[index, ["lat", "lon"]], config.tile_m),
            }
            cases.append(case)
        mosaic = sat.mosaic(MAP_GSD)

    # Position of every frame on the overview, and the part of the map worth showing.
    west, south, east, north = mosaic.bounds
    height, width = mosaic.image.shape[:2]
    x = (truth.lon - west) / (east - west) * width
    y = (north - truth.lat) / (north - south) * height
    gray = cv2.cvtColor(mosaic.image, cv2.COLOR_RGB2GRAY)
    muted = cv2.addWeighted(
        cv2.cvtColor(mosaic.image, cv2.COLOR_RGB2BGR),
        0.55,
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        0.25,
        0,
    )

    table.insert(0, "frame", range(len(table)))
    csv = out_dir / f"frames_{args.flight}.csv"
    table.to_csv(csv, index=False, float_format="%.5g")
    data = {
        "flight": args.flight,
        "map": {"image": jpeg(muted, 72), "width": width, "height": height},
        "x": x.round(1).tolist(),
        "y": y.round(1).tolist(),
        "table": {
            name: [None if pd.isna(v) else v for v in table[name].tolist()]
            for name in table.columns
            if name != "texture"
        },
        "runs": runs,
        "kinds": FAILURES,
        "cases": cases,
        "limits": {"hit": HIT_M, "false": FALSE_FIX_M, "agree": AGREE_M, "shown": RUNS_SHOWN},
        "km": round(float(flown[-1]) / 1000, 1),
    }
    page = PAGE.read_text(encoding="utf-8").replace(
        "/*DATA*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    )
    out = out_dir / f"atlas_{args.flight}.html"
    out.write_text(page, encoding="utf-8")

    for name in ["retrieval", "fix"]:
        if name in table:
            for by in ["ground", "leg"]:
                counts = pd.crosstab(table[by], table[name])
                print(f"\n{name} by {by}, frames:\n{counts.to_string()}")
    print("\nlongest runs:")
    shown = pd.DataFrame(runs).sort_values("frames", ascending=False).groupby("kind", sort=False)
    print(shown.head(4).to_string(index=False))
    print(f"\npage in {out}, one row per frame in {csv}")


if __name__ == "__main__":
    main()
