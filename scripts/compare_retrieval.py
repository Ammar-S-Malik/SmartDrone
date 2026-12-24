"""Development check: does hiding colour help retrieval where the map is from another season?

On flight 03 most retrieval misses fall on fields that look different on the map. This scores
five alternatives to today's colour images on the same frames: three preparations from
vision/appearance.py, and two that merge colour with a preparation. Only equalised and edges
are merged with colour, because grayscale is too close to colour to add a second opinion.

Results are given for the changed fields and for all other frames separately, since a gain on
one can hide a loss on the other. The rule for recommending an option was fixed before the
first full run: the best recall at 10 over all frames, among options that find no fewer of the
other frames than colour does.

Needs outputs/failures/frames_<flight>.csv from scripts/failure_atlas.py. Ground truth is used
only for scoring, and in that file for sorting the frames.

    uv run python scripts/compare_retrieval.py data/raw/uav_visloc_sample 03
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
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.appearance import PREPARATIONS, combine_rankings
from smartdrone.vision.dinov2 import BATCH, TILE_PX, frame_tile, load
from smartdrone.vision.retrieval import TileIndex, tile_corners

STRIDE_M = 75.0  # these four are the same as in retrieve_tiles.py
SEPARATION_M = 200.0
HIT_M = 150.0
LEVELS = (1, 5, 10)
MERGED = (("colour", "equalised"), ("colour", "edges"))
CHANGED = "field, map differs"
CAUTION = """\
DEVELOPMENT RESULT. Changed fields were first noticed among flight 03's failures, and the colour
limits that define them were set by eye there. On any flight they are a few stretches of one
area, not independent samples. A gain has to show on another flight too before any default is
changed."""


def describe(embed, prepare, images, count: int) -> np.ndarray:
    """Cells of prepared images. images(start, stop) returns a list, so few are held at once."""
    cells = None
    for start in range(0, count, BATCH):
        part = embed([prepare(image) for image in images(start, min(start + BATCH, count))])
        if cells is None:
            cells = np.empty((count, *part.shape[1:]), np.float32)
        cells[start : start + len(part)] = part
    return cells


def score(hit_rank: dict[str, np.ndarray], groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """hit_rank holds each frame's first correct rank per option, inf if there is none."""
    rows = []
    top, today = max(LEVELS), hit_rank["colour"]
    for option, rank in hit_rank.items():
        for group, member in groups.items():
            row = {"option": option, "group": group, "frames": int(member.sum())}
            for k in LEVELS:
                row[f"recall_at_{k}_pct"] = 100 * (rank[member] <= k).mean()
            # Frames won and lost against today's method, so that a trade cannot hide.
            row["found_now"] = int(((rank <= top) & (today > top))[member].sum())
            row["lost_now"] = int(((rank > top) & (today <= top))[member].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def recommend(table: pd.DataFrame) -> str:
    recall = table.pivot(index="option", columns="group", values=f"recall_at_{max(LEVELS)}_pct")
    safe = recall[recall["other frames"] >= recall.loc["colour", "other frames"]]
    best = safe["all"].idxmax()
    if safe.loc[best, "all"] <= recall.loc["colour", "all"]:
        return "keep colour: nothing beats it without losing other frames"
    return f"try '{best}' on another flight"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=1, help="only every Nth frame")
    parser.add_argument("--tile-every", type=int, default=1, help="only every Nth map tile")
    parser.add_argument("--cpu", action="store_true", help="for trying the script out")
    args = parser.parse_args()
    trial = args.every > 1 or args.tile_every > 1

    sorted_frames = Path("outputs/failures") / f"frames_{args.flight}.csv"
    if not sorted_frames.exists():
        raise SystemExit(f"missing input: {sorted_frames}. Run scripts/failure_atlas.py first.")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone")[:: args.every])
    tile_gsd = config.tile_m / TILE_PX
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        mosaic = sat.mosaic(tile_gsd)
    height, width = mosaic.image.shape[:2]
    corners = tile_corners(width, height, TILE_PX, STRIDE_M / tile_gsd)[:: args.tile_every]
    local = LocalFrame(*mosaic.latlon(width / 2, height / 2))
    positions = np.c_[local.to_en(*mosaic.latlon(*(corners + TILE_PX / 2).T))]

    def cut_tile(frame):
        return frame_tile(frame, config.gsd(frame), config.tile_m)

    with ThreadPoolExecutor(2) as pool:
        frame_images = list(pool.map(cut_tile, frames))

    def map_images(start: int, stop: int) -> list[np.ndarray]:
        cut = corners[start:stop]
        return [mosaic.image[y : y + TILE_PX, x : x + TILE_PX] for x, y in cut]

    device = "cpu" if args.cpu else "cuda"
    embed = load(device)
    # Twice as many as are scored, so that merging has something to promote.
    depth = 2 * max(LEVELS)
    found, cost = {}, {}
    for name, prepare in PREPARATIONS.items():
        start = time.perf_counter()
        cells = describe(embed, prepare, map_images, len(corners))
        map_s = time.perf_counter() - start
        index = TileIndex(cells, positions)
        index_mb = cells.nbytes / 1e6
        del cells
        start = time.perf_counter()
        cells = describe(embed, prepare, lambda a, b: frame_images[a:b], len(frames))
        frame_ms = 1000 * (time.perf_counter() - start) / len(frames)
        found[name] = index.search(cells, depth, SEPARATION_M)[0]
        cost[name] = {"map_s": map_s, "frame_ms": frame_ms, "index_mb": index_mb}
        del index, cells
        print(f"{name}: {len(corners)} tiles in {map_s:.0f} s", flush=True)
    for pair in MERGED:
        name = " + ".join(pair)
        found[name] = combine_rankings(
            found[pair[0]], found[pair[1]], positions, depth, SEPARATION_M
        )
        # Merging needs both searches, so it costs what they cost together.
        cost[name] = {key: sum(cost[part][key] for part in pair) for key in cost["colour"]}
    gpu_mb = 0 if args.cpu else torch.cuda.max_memory_allocated() / 1e6

    # Scoring. Ground truth is used from here on only.
    numbers = [frame.index for frame in frames]
    truth = load_truth(prepared).loc[numbers]
    true_en = np.c_[local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())]
    hit_rank = {}
    for name, tiles in found.items():
        hit = (np.linalg.norm(positions[tiles] - true_en[:, None], axis=2) <= HIT_M) & (tiles >= 0)
        hit_rank[name] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1.0, np.inf)
    ground = pd.read_csv(sorted_frames).set_index("frame").ground.loc[numbers]
    changed = (ground == CHANGED).to_numpy()
    groups = {"all": np.ones(len(frames), bool), "changed fields": changed}
    groups["other frames"] = ~changed
    table = score(hit_rank, {name: member for name, member in groups.items() if member.any()})
    table = table.join(pd.DataFrame(cost).T, on="option")
    table["gpu_peak_mb"] = gpu_mb

    out_dir = Path("outputs/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_trial" if trial else ""
    out = out_dir / f"retrieval_options_{args.flight}{suffix}.csv"
    table.to_csv(out, index=False, float_format="%.4g")
    ranks = pd.DataFrame(hit_rank).assign(frame=numbers, ground=ground.to_numpy())
    ranks.to_csv(out_dir / f"retrieval_options_{args.flight}{suffix}_ranks.csv", index=False)

    shown = table.drop(columns=["map_s", "frame_ms", "index_mb", "gpu_peak_mb"])
    print("\n" + shown.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\ncost of each option:")
    print(pd.DataFrame(cost).T.to_string(float_format=lambda v: f"{v:.0f}"))
    print(f"peak GPU memory {gpu_mb:.0f} MB")
    stretches = int(np.diff(np.r_[False, changed].astype(int)).clip(0).sum())
    print(f"\n{CAUTION}")
    print(f"The {changed.sum()} changed-field frames form {stretches} stretches.")
    if trial:
        print("TRIAL on part of the frames or map: the recall figures mean nothing.")
    else:
        print(f"By the rule fixed in advance: {recommend(table)}.")
    print(f"table in {out}")


if __name__ == "__main__":
    main()
