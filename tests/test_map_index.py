import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from smartdrone.vision.retrieval import (
    INDEX_DESCRIPTORS,
    INDEX_JSON,
    TileIndex,
    fingerprint,
    load_map_index,
)

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_map_index.py"
SETTINGS = {"model": "stand-in", "stride_m": 75.0}


def _saved(tmp_path):
    rng = np.random.default_rng(0)
    cells = rng.normal(size=(200, 16, 64)).astype(np.float32) + 5
    index = TileIndex(cells, rng.uniform(0, 3000, (200, 2)))
    map_path = tmp_path / "map.tif"
    map_path.write_bytes(b"stands in for a map")
    index.save(tmp_path / INDEX_DESCRIPTORS)
    info = {"fingerprint": fingerprint(map_path, SETTINGS)}
    (tmp_path / INDEX_JSON).write_text(json.dumps(info))
    return index, cells[:20] + rng.normal(0, 1, (20, 16, 64)).astype(np.float32), map_path


def test_search_is_the_same_after_saving_and_loading(tmp_path):
    index, frames, map_path = _saved(tmp_path)
    loaded, _ = load_map_index(tmp_path, map_path, SETTINGS)
    best, scores = index.search(frames, 10, 200)
    best_loaded, scores_loaded = loaded.search(frames, 10, 200)
    np.testing.assert_array_equal(best_loaded, best)
    np.testing.assert_allclose(scores_loaded, scores, atol=1e-4)
    np.testing.assert_array_equal(loaded.positions, index.positions)


def test_an_out_of_date_index_is_refused(tmp_path):
    _, _, map_path = _saved(tmp_path)
    with pytest.raises(ValueError, match="different settings"):
        load_map_index(tmp_path, map_path, SETTINGS | {"stride_m": 50.0})
    map_path.write_bytes(b"a newer map")
    with pytest.raises(ValueError, match="different map"):
        load_map_index(tmp_path, map_path, SETTINGS)


def test_an_index_for_another_tile_width_is_refused(tmp_path, monkeypatch):
    # Stand-ins for the two modules that would load PyTorch.
    names = {"BATCH": 96, "GRID": 4, "TILE_GSD": 210 / 224, "TILE_PX": 224, "WEIGHTS": "net.pth"}
    fake = SimpleNamespace(**names, load=None)
    monkeypatch.setitem(sys.modules, "smartdrone.vision.dinov2", fake)
    monkeypatch.setitem(sys.modules, "smartdrone.vision.fix", SimpleNamespace(GSD=0.625))
    script = runpy.run_path(str(SCRIPT))
    settings_for = script["settings_for"]
    assert settings_for(210.0) == script["SETTINGS"]  # flight 03's saved index stays valid

    _, _, map_path = _saved(tmp_path)
    info = {"fingerprint": fingerprint(map_path, settings_for(210.0))}
    (tmp_path / INDEX_JSON).write_text(json.dumps(info))
    load_map_index(tmp_path, map_path, settings_for(210.0))
    with pytest.raises(ValueError, match="different settings"):
        load_map_index(tmp_path, map_path, settings_for(180.0))
