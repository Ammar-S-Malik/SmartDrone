"""Phase 1: search the whole map for the tiles that look most like each frame.

Unlike the matcher tests, nothing here is told where the frame is. The candidates are found
and saved first; ground truth is opened only afterwards, to score them.

The scale of the frames and the width of the tiles come from configs/flights.toml.

A candidate counts as a hit within 150 m of the true position, close enough for a 600 m crop
around it to be matched. Recall at k is the share of frames with a hit in the first k.

    uv run python scripts/retrieve_tiles.py data/raw/uav_visloc_sample 03
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.dinov2 import BATCH, TILE_PX, frame_tile, load
from smartdrone.vision.retrieval import TileIndex, tile_corners

STRIDE_M = 75.0
SEPARATION_M = 200.0  # between two candidates for the same frame
HIT_M = 150.0
LEVELS = (1, 5, 10)


def embed_map(embed, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    parts = []
    for start in range(0, len(corners), BATCH):
        tiles = [image[y : y + TILE_PX, x : x + TILE_PX] for x, y in corners[start : start + BATCH]]
        parts.append(embed(tiles))
    return np.concatenate(parts)


def recall_row(name: str, distance: np.ndarray, tile_distance: np.ndarray) -> dict:
    """distance is (frames, candidates); tile_distance is (frames, all tiles). Both in metres."""
    row = {"descriptor": name, "frames": len(distance), "tiles": tile_distance.shape[1]}
    for k in LEVELS:
        row[f"recall_at_{k}_pct"] = 100 * (distance[:, :k] <= HIT_M).any(axis=1).mean()
    # What picking tiles at random would score.
    share = (tile_distance <= HIT_M).mean(axis=1)
    for k in LEVELS:
        row[f"random_at_{k}_pct"] = 100 * (1 - (1 - share) ** k).mean()
    row["first_median_m"] = np.median(distance[:, 0])
    row["first_over_1km_pct"] = 100 * (distance[:, 0] > 1000).mean()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame (trial runs)")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone")[:: args.every])
    tile_gsd = config.tile_m / TILE_PX  # metres per pixel of the frame tiles and the map tiles
    embed = load()

    start = time.perf_counter()
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        mosaic = sat.mosaic(tile_gsd)
    height, width = mosaic.image.shape[:2]
    corners = tile_corners(width, height, TILE_PX, STRIDE_M / tile_gsd)
    lat, lon = mosaic.latlon(*(corners + TILE_PX / 2).T)
    local = LocalFrame(*mosaic.latlon(width / 2, height / 2))
    positions = np.c_[local.to_en(lat, lon)]
    tile_cells = embed_map(embed, mosaic.image, corners)
    print(f"{len(corners)} map tiles described in {time.perf_counter() - start:.0f} s")

    def describe(frame):
        return frame_tile(frame, config.gsd(frame), config.tile_m)

    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        frame_cells = embed(list(pool.map(describe, frames)))
    print(f"{len(frames)} frames described in {time.perf_counter() - start:.0f} s")

    # The second descriptor averages the cells into one, to show what the layout adds.
    found = {}
    for name, pick in {
        "grid": lambda cells: cells,
        "average": lambda cells: cells.mean(axis=1, keepdims=True),
    }.items():
        index = TileIndex(pick(tile_cells), positions)
        found[name] = index.search(pick(frame_cells), max(LEVELS), SEPARATION_M)

    best, scores = found["grid"]
    suffix = "" if args.every == 1 else "_trial"
    out_dir = Path("outputs/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"retrieval_{args.flight}{suffix}.csv"
    # On a small map there may be fewer distinct places than asked for; those rows are dropped.
    pd.DataFrame(
        {
            "frame": np.repeat([frame.index for frame in frames], best.shape[1]),
            "rank": np.tile(np.arange(1, best.shape[1] + 1), len(frames)),
            "lat": lat[best].ravel(),
            "lon": lon[best].ravel(),
            "similarity": scores.ravel(),
        }
    ).dropna().to_csv(out, index=False, float_format="%.9g")

    # Scoring. Ground truth is used from here on only.
    truth = load_truth(prepared).loc[[frame.index for frame in frames]]
    true_en = np.c_[local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    tile_distance = np.linalg.norm(positions[None] - true_en[:, None], axis=2)
    summary = pd.DataFrame(
        recall_row(
            name,
            np.where(best < 0, np.inf, np.take_along_axis(tile_distance, best, axis=1)),
            tile_distance,
        )
        for name, (best, _) in found.items()
    )
    folder = Path("results") if args.every == 1 else out_dir
    out_csv = folder / f"phase1_retrieval_{args.flight}{suffix}.csv"
    summary.to_csv(out_csv, index=False, float_format="%.4g")
    print(summary.set_index("descriptor").T.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"candidates in {out}, summary in {out_csv}")


if __name__ == "__main__":
    main()
