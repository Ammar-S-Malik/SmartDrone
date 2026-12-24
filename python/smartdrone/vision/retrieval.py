"""Finding the map tiles that look most like a frame, anywhere on the map.

Every image is described by a grid of cells, each a vector from a neural network. Frames are
already north-up and at the map's scale, so cell i of a frame shows the same ground as cell i
of the right tile, and comparing cell by cell keeps the layout that a single average loses.

This file is plain NumPy; the network is in dinov2.py. An index can be saved with everything
needed to search it, so the map has to be described only once (scripts/build_map_index.py).
"""

import hashlib
import json
from pathlib import Path

import numpy as np

INDEX_JSON = "map_index.json"
INDEX_DESCRIPTORS = "descriptors.npz"
FORMAT_VERSION = 1  # of the saved folder; raise it when the layout or meaning changes


def tile_corners(width: int, height: int, tile_px: int, stride_px: float) -> np.ndarray:
    """(x, y) of the top-left pixel of every tile that fits wholly inside an image."""
    if tile_px > min(width, height):
        raise ValueError("the image is smaller than one tile")
    columns = np.arange(0, width - tile_px + 1, stride_px).astype(int)
    rows = np.arange(0, height - tile_px + 1, stride_px).astype(int)
    x, y = np.meshgrid(columns, rows)
    return np.c_[x.ravel(), y.ravel()]


def _describe(cells: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """One unit vector per image from its cells, shaped (images, cells, features)."""
    centred = cells - mean
    # Unit length per cell, so that one high-contrast cell cannot dominate the rest.
    centred /= np.linalg.norm(centred, axis=2, keepdims=True) + 1e-9
    centred /= np.sqrt(centred.shape[1])  # in place: for a whole map this is about 500 MB
    return centred.reshape(len(centred), -1)


class TileIndex:
    """Map tiles that can be searched by cosine similarity."""

    def __init__(self, cells: np.ndarray, positions: np.ndarray) -> None:
        """cells is (tiles, cells, features); positions is (tiles, 2), centres in metres."""
        if len(cells) != len(positions):
            raise ValueError("need exactly one position per tile")
        # What all tiles have in common says nothing about where a frame is, so it is removed.
        self._mean = cells.mean(axis=(0, 1))
        self._tiles = _describe(cells, self._mean)
        self.positions = positions

    def save(self, path: str | Path) -> None:
        """Write an uncompressed .npz holding three arrays.

        tiles      (tiles, cells * features) half precision: one unit vector per tile, made
                   by subtracting the mean, scaling every cell to unit length, joining the
                   cells in reading order and dividing by the square root of their number
        mean       (features,): what to subtract from each cell of a frame
        positions  (tiles, 2): tile centres, metres east and north of the index's origin

        Half precision halves the file. Each value is off by at most about one part in 2000,
        and at random, so the errors all but cancel in a sum over thousands of values.
        """
        tiles = self._tiles.astype(np.float16)
        np.savez(path, tiles=tiles, mean=self._mean, positions=self.positions)

    @classmethod
    def load(cls, path: str | Path) -> "TileIndex":
        """Read what save() wrote. Use load_map_index() where the map may have changed."""
        index = cls.__new__(cls)
        with np.load(path) as saved:
            index._mean = saved["mean"]
            index._tiles = saved["tiles"].astype(np.float32)
            index.positions = saved["positions"]
        return index

    def search(
        self, cells: np.ndarray, count: int, min_separation_m: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """(tile numbers, similarities) of the best `count` places per frame, best first.

        Tiles overlap, so the runners-up are mostly the winner's neighbours. A tile closer
        than min_separation_m to a better one is skipped, which makes the results distinct
        places. If the map runs out of places, the rest are -1 with similarity nan.
        """
        similarity = _describe(cells, self._mean) @ self._tiles.T
        found = np.full((len(cells), count), -1)
        scores = np.full((len(cells), count), np.nan)
        for row, line in enumerate(similarity):
            line = line.copy()
            for rank in range(count):
                best = int(line.argmax())
                if line[best] == -np.inf:
                    break
                found[row, rank], scores[row, rank] = best, line[best]
                gap = np.linalg.norm(self.positions - self.positions[best], axis=1)
                line[gap < min_separation_m] = -np.inf
                line[best] = -np.inf
        return found, scores


def fingerprint(map_path: str | Path, settings: dict) -> str:
    """A hash that changes if the map file, any setting or the saved format changes."""
    with open(map_path, "rb") as file:
        map_hash = hashlib.file_digest(file, "sha256").hexdigest()
    contents = {"format_version": FORMAT_VERSION, "map": map_hash, "settings": settings}
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def load_map_index(
    folder: str | Path, map_path: str | Path, settings: dict
) -> tuple[TileIndex, dict]:
    """(index, contents of its JSON file), refusing one made from another map or settings.

    An out-of-date index would still return confident-looking candidates, so it is an error
    and not a warning.
    """
    folder = Path(folder)
    info = json.loads((folder / INDEX_JSON).read_text(encoding="utf-8"))
    if info["fingerprint"] != fingerprint(map_path, settings):
        raise ValueError(
            f"{folder} was built from a different map or with different settings; "
            "run scripts/build_map_index.py again"
        )
    return TileIndex.load(folder / INDEX_DESCRIPTORS), info
