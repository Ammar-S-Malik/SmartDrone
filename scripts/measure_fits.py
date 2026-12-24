"""Phase 3: measure what every saved fit looked like, as examples for the false-fix model.

locate_frames.py keeps a fit's counts, scale and rotation. How closely the inliers fit, how
evenly they spread and how sharp the frame was can only be measured on the images again. Most
places gave no fit at all and leave nothing to judge, so only the few that did are matched
again, with XFeat as before.

    uv run python scripts/measure_fits.py data/processed/uav_visloc_extended x02

Needs the files of retrieve_tiles.py and locate_frames.py for the whole flight. Ground truth is
not used here; train_false_fix.py adds it.
"""

import argparse
from pathlib import Path

import cv2
import pandas as pd
import rasterio
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame
from smartdrone.vision.matchers import load

FOLDER = Path("outputs/phase1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame (trial runs)")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    config = flight_config.load(args.flight)
    frames = load_frames(Path("data/processed") / args.flight, flight_dir / "drone")
    frames = {frame.index: frame for frame in config.above_ground(frames)[:: args.every]}
    places = pd.read_csv(FOLDER / f"retrieval_{args.flight}.csv").set_index(["frame", "rank"])
    tried = pd.read_csv(FOLDER / f"fix_attempts_{args.flight}.csv")
    fitted = tried[tried["scale"].notna() & tried.frame.isin(frames)]
    suffix = "" if args.every == 1 else "_trial"
    out = FOLDER / f"fit_features_{args.flight}{suffix}.csv"

    cv2.setNumThreads(2)
    match = load("xfeat")
    rows, changed = [], 0
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        for count, (index, group) in enumerate(fitted.groupby("frame")):
            prepared = prepare_frame(frames[index], config.gsd(frames[index]), config.crop_m)
            for before in group.itertuples():
                place = places.loc[(index, before.rank)]
                crop = sat.crop(place.lat, place.lon, config.crop_m, config.crop_m / SIZE_PX)
                crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                fit, matches = fit_frame(match, *prepared, crop, with_features=True)
                changed += (matches, fit.inliers) != (before.matches, before.inliers)
                rows.append({"frame": index, "rank": before.rank} | fit.features)
            if count % 100 == 99:
                print(f"frame {index}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"{len(rows)} fits of {fitted.frame.nunique()} frames measured, in {out}")
    # A network can give slightly different matches in another run. The features then describe
    # this fit, and its position is the saved one's.
    print(f"{changed} of them did not repeat the saved numbers of matches and inliers exactly")


if __name__ == "__main__":
    main()
