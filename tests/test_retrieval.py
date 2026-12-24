import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from smartdrone.data import flight_config
from smartdrone.geo.frames import LocalFrame
from smartdrone.vision.retrieval import TileIndex, tile_corners

SCRIPT = Path(__file__).parents[1] / "scripts" / "retrieve_tiles.py"


def _index(seed, tiles=50):
    """Tiles at random places in a 1 km square, each with 4 random cells."""
    rng = np.random.default_rng(seed)
    cells = rng.normal(size=(tiles, 4, 16)) + 5  # +5: a large part shared by every tile
    return cells, TileIndex(cells, rng.uniform(0, 1000, (tiles, 2)))


def test_corners_cover_the_image_and_stay_inside():
    corners = tile_corners(width=1000, height=600, tile_px=200, stride_px=80.5)
    assert len(np.unique(corners, axis=0)) == 10 * 5  # columns times rows
    assert corners.min() == 0
    assert (corners + 200 <= [1000, 600]).all()
    assert (corners.max(axis=0) + 200 > np.array([1000, 600]) - 81).all()
    with pytest.raises(ValueError):
        tile_corners(100, 600, 200, 80)


def test_similarity_is_the_average_cosine_of_matching_cells():
    cells, index = _index(0)
    frame = cells[7] + np.random.default_rng(1).normal(0, 0.5, (4, 16))
    frame[2] *= 3  # one high-contrast cell
    a, b = frame - cells.mean(axis=(0, 1)), cells - cells.mean(axis=(0, 1))
    cosine = (a * b).sum(axis=2) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=2)
    expected = cosine.mean(axis=1)

    # The second frame must not affect the first one's answer.
    best, scores = index.search(np.stack([frame, cells[31]]), count=50, min_separation_m=0)
    assert best[:, 0].tolist() == [7, 31]
    assert best[0].tolist() == np.argsort(-expected).tolist()
    np.testing.assert_allclose(scores[0], np.sort(expected)[::-1], atol=1e-6)


def test_layout_matters():
    cells, index = _index(1)
    shuffled = cells[[7]][:, [1, 2, 3, 0]]  # the same content in the wrong places
    _, right = index.search(cells[[7]], 1, 0)
    _, wrong = index.search(shuffled, 1, 0)
    assert right[0, 0] == pytest.approx(1, abs=1e-5) and wrong[0, 0] < 0.7


def test_candidates_are_distinct_places_until_the_map_runs_out():
    cells, index = _index(2)
    ranking = index.search(cells[:1], count=50, min_separation_m=0)[0][0]
    expected = []
    for tile in ranking:
        gaps = [np.hypot(*(index.positions[tile] - index.positions[kept])) for kept in expected]
        if all(gap >= 250 for gap in gaps):
            expected.append(int(tile))
    assert 3 < len(expected) < 20

    best, scores = index.search(cells[:1], count=20, min_separation_m=250)
    assert best[0].tolist() == expected + [-1] * (20 - len(expected))
    assert np.isnan(scores[0]).tolist() == [tile == -1 for tile in best[0]]


def test_searching_leaves_its_inputs_alone():
    cells, index = _index(3)
    frames = cells[:2] + 0.1
    before = cells.copy(), frames.copy(), index.positions.copy()
    first = index.search(frames, 5, 250)
    TileIndex(cells, index.positions)
    for was, now in zip(before, (cells, frames, index.positions), strict=True):
        np.testing.assert_array_equal(was, now)
    np.testing.assert_array_equal(first, index.search(frames, 5, 250))


def test_candidates_are_found_without_the_truth_file(tmp_path, monkeypatch):
    # A 2.6 km map of random blocks, and one "frame" cut out of it. No truth.csv exists.
    px, tile = 1e-4, 32
    blocks = np.random.default_rng(4).integers(0, 256, (32, 32, 3), np.uint8)
    image = cv2.resize(blocks, (256, 256), interpolation=cv2.INTER_NEAREST)
    flight, prepared = tmp_path / "raw" / "03", tmp_path / "data" / "processed" / "03"
    (flight / "drone").mkdir(parents=True)
    prepared.mkdir(parents=True)
    profile = {"driver": "GTiff", "width": 256, "height": 256, "count": 3, "dtype": "uint8"}
    profile |= {"crs": "EPSG:4326", "transform": from_origin(119.8, 0.0128, px, px)}
    with rasterio.open(flight / "satellite03.tif", "w", **profile) as ds:
        ds.write(np.moveaxis(image, -1, 0))
    cv2.imwrite(str(flight / "drone" / "a.png"), image[150 : 150 + tile, 60 : 60 + tile])
    header = "frame,t,filename,height_m,omega,kappa,phi1,phi2"
    (prepared / "frames.csv").write_text(f"{header}\n0,0,a.png,466,0,0,0,0\n")

    # Stands in for the network, so this runs without PyTorch: a cell is its average colour.
    def embed(tiles):
        small = [cv2.resize(t, (4, 4), interpolation=cv2.INTER_AREA) for t in tiles]
        return np.stack(small).reshape(len(tiles), 16, 3).astype(float)

    # The map has 11.1 m per pixel, so a tile of this flight is 355 m wide, not flight 03's 210.
    config = flight_config.FlightConfig("03", gsd_m=11.1, tile_m=11.1 * tile)
    monkeypatch.setattr(flight_config, "load", lambda flight: config)
    asked = []

    def frame_tile(frame, gsd, tile_m):
        asked.append((gsd, tile_m))
        return cv2.imread(str(frame.image_path))

    fake = SimpleNamespace(BATCH=96, TILE_PX=tile, load=lambda: embed, frame_tile=frame_tile)
    monkeypatch.setitem(sys.modules, "smartdrone.vision.dinov2", fake)
    monkeypatch.setattr(sys, "argv", ["retrieve_tiles.py", str(tmp_path / "raw"), "03"])
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("retrieve_tiles", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with pytest.raises(FileNotFoundError, match="truth.csv"):
        script.main()

    # Everything up to the scoring ran, and found the place the frame was cut from.
    assert asked == [(11.1, 11.1 * tile)]
    first = pd.read_csv("outputs/phase1/retrieval_03.csv").iloc[0]
    centre = LocalFrame(0.0128 - px * (150 + tile / 2), 119.8 + px * (60 + tile / 2))
    assert np.hypot(*centre.to_en(first.lat, first.lon)) < 75
