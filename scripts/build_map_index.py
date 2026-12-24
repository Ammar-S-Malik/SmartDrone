"""Describe the map once and save the result, so that searching it needs no GeoTIFF.

Writes data/processed/<flight>/map_index/:

    map_index.json    everything needed to read the rest, including how pixels map to degrees
    descriptors.npz   the searchable tiles (see TileIndex.save)
    tiles/*.png       the map as square images at the matcher's scale

The JSON file is written last, so a build that was interrupted cannot be loaded. The index is
derived from map imagery and keeps the map's terms: it stays in a folder git ignores.

The tiles are as wide as the flight's tile_m in configs/flights.toml, and that is part of the
settings, so an index made for another tile width is refused and built again.

    uv run python scripts/build_map_index.py data/raw/uav_visloc_sample 03
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from smartdrone.data import flight_config
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.dinov2 import BATCH, GRID, TILE_GSD, TILE_PX, WEIGHTS, load
from smartdrone.vision.fix import GSD
from smartdrone.vision.retrieval import (
    FORMAT_VERSION,
    INDEX_DESCRIPTORS,
    INDEX_JSON,
    TileIndex,
    fingerprint,
    load_map_index,
    tile_corners,
)

STRIDE_M = 75.0
IMAGE_TILE_PX = 512
SPARE_BYTES = 1e9  # left free on the disk after writing

# Whatever changes the saved numbers belongs here: it is part of the index's fingerprint.
SETTINGS = {
    "model": Path(WEIGHTS).stem,
    "search_tile_px": TILE_PX,
    "search_m_per_px": TILE_GSD,
    "search_stride_m": STRIDE_M,
    "cells_per_side": GRID,
    "image_m_per_px": GSD,
    "image_tile_px": IMAGE_TILE_PX,
}


def settings_for(tile_m: float) -> dict:
    """SETTINGS with search tiles tile_m metres wide. SETTINGS itself has flight 03's 210 m.

    The width is search_tile_px * search_m_per_px, so only the second number has to change.
    """
    return SETTINGS | {"search_m_per_px": tile_m / TILE_PX}


PIXEL_TO_LATLON = (
    "For either image size (width, height) given here: lat = north - (north - south) * y / "
    "height and lon = west + (east - west) * x / width, in WGS84 degrees. x runs right and y "
    "down, and (0, 0) is the OUTER CORNER of the top-left pixel, so the centre of the pixel in "
    "column c and row r is x = c + 0.5, y = r + 0.5. Pixel (c, r) of the image tile in tile "
    "column C and tile row R is column C * tile_px + c and row R * tile_px + r of the whole "
    "image. Tiles past the right and bottom edges are filled with black."
)


def index_folder(flight: str) -> Path:
    return Path("data/processed") / flight / "map_index"


def embed_map(embed, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    parts = []
    for start in range(0, len(corners), BATCH):
        tiles = [image[y : y + TILE_PX, x : x + TILE_PX] for x, y in corners[start : start + BATCH]]
        parts.append(embed(tiles))
    return np.concatenate(parts)


def write_image_tiles(map_path: Path, folder: Path, width: int, height: int) -> tuple[int, int]:
    """Save the map, resampled to width x height, as PNG tiles. Returns (columns, rows).

    One row of tiles is read at a time, because the whole image would need about 500 MB.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    size = IMAGE_TILE_PX
    columns, rows = -(-width // size), -(-height // size)
    with rasterio.open(map_path) as ds:
        for row in range(rows):
            lines = min(size, height - row * size)
            window = Window(
                0, row * size * ds.height / height, ds.width, lines * ds.height / height
            )
            strip = np.zeros((3, size, columns * size), np.uint8)
            strip[:, :lines, :width] = ds.read(
                [1, 2, 3],
                window=window,
                out_shape=(3, lines, width),
                resampling=Resampling.average,
            )
            strip = cv2.cvtColor(np.ascontiguousarray(np.moveaxis(strip, 0, -1)), cv2.COLOR_RGB2BGR)
            for column in range(columns):
                tile = strip[:, column * size : (column + 1) * size]
                path = folder / f"r{row:03d}_c{column:03d}.png"
                if not cv2.imwrite(str(path), tile):
                    raise OSError(f"could not write {path}")
    return columns, rows


def build(map_path: Path, folder: Path, settings: dict) -> None:
    tile_gsd = settings["search_m_per_px"]
    folder.mkdir(parents=True, exist_ok=True)
    # From here until the new JSON file is written, nothing in the folder can be loaded.
    (folder / INDEX_JSON).unlink(missing_ok=True)

    with SatelliteMap(map_path) as sat:
        mosaic = sat.mosaic(tile_gsd)
    height, width = mosaic.image.shape[:2]
    corners = tile_corners(width, height, TILE_PX, STRIDE_M / tile_gsd)
    lat, lon = mosaic.latlon(*(corners + TILE_PX / 2).T)
    origin = mosaic.latlon(width / 2, height / 2)
    positions = np.c_[LocalFrame(*origin).to_en(lat, lon)]
    cells = embed_map(load(), mosaic.image, corners)

    image_width, image_height = (round(side * tile_gsd / GSD) for side in (width, height))
    # PNG never needs much more than the raw pixels, and usually a good deal less.
    needed = 1.05 * 3 * image_width * image_height + 2 * cells.size + SPARE_BYTES
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise SystemExit(f"needs {needed / 1e9:.1f} GB free on the disk, found {free / 1e9:.1f} GB")

    TileIndex(cells, positions).save(folder / INDEX_DESCRIPTORS)
    columns, rows = write_image_tiles(map_path, folder / "tiles", image_width, image_height)
    info = {
        "format_version": FORMAT_VERSION,
        "fingerprint": fingerprint(map_path, settings),
        "source_map": map_path.name,
        "settings": settings,
        "bounds_deg": dict(zip(("west", "south", "east", "north"), mosaic.bounds, strict=True)),
        "pixel_to_latlon": PIXEL_TO_LATLON,
        "origin": {
            "lat": origin[0],
            "lon": origin[1],
            "projection": "+proj=aeqd +lat_0=<lat> +lon_0=<lon> +datum=WGS84 +units=m",
        },
        "search": {
            "file": INDEX_DESCRIPTORS,
            "width": width,
            "height": height,
            "tiles": len(cells),
            "cells": cells.shape[1],
            "features": cells.shape[2],
        },
        "image": {
            "files": "tiles/r<tile row, 3 digits>_c<tile column, 3 digits>.png",
            "width": image_width,
            "height": image_height,
            "m_per_px": GSD,
            "tile_px": IMAGE_TILE_PX,
            "tile_columns": columns,
            "tile_rows": rows,
        },
    }
    (folder / INDEX_JSON).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    args = parser.parse_args()
    map_path = args.dataset / args.flight / f"satellite{args.flight}.tif"
    folder = index_folder(args.flight)
    settings = settings_for(flight_config.load(args.flight).tile_m)

    try:
        load_map_index(folder, map_path, settings)
    except FileNotFoundError:
        pass
    except ValueError:
        print("the saved index is out of date, so it is being rebuilt")
    else:
        print(f"{folder} is already up to date")
        return

    start = time.perf_counter()
    # GDAL otherwise caches map tiles up to a share of all RAM.
    with rasterio.Env(GDAL_CACHEMAX=128):
        build(map_path, folder, settings)
    index, info = load_map_index(folder, map_path, settings)
    size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
    print(
        f"{len(index.positions)} search tiles and "
        f"{info['image']['tile_columns']} x {info['image']['tile_rows']} image tiles, "
        f"{size / 1e6:.0f} MB in {folder}, {time.perf_counter() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
