import hashlib
import importlib.util
import io
import tomllib
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from smartdrone.data.overlap import image_hash, shared_frames
from smartdrone.data.uav_visloc import Frame, load_frames, load_truth, prepare
from smartdrone.data.uav_visloc_extended import convert_table, unpack
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.odometry import on_ground

ROOT = Path(__file__).parents[1]
CSV = """filename,num,date,lat,lon,altitude,roll,pitch,Phi1,Phi2
07_0002.JPG,2,2018-10-21T12:32:31,31.9995,120.0005,775.9,1.5,-1.0,110,130
07_0001.JPG,1,2018-10-21T12:32:14,31.9994,120.0004,774.9,0.5,2.5,-100,-120
"""


def _script():
    path = ROOT / "scripts" / "download_uav_visloc.py"
    spec = importlib.util.spec_from_file_location("download_uav_visloc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_resumes_and_checks_the_file(tmp_path):
    script, data, starts = _script(), bytes(range(256)) * 40, []

    class Response(io.BytesIO):
        status = 206

    def opener(url, start):
        starts.append(start)
        if len(starts) == 2:
            raise ConnectionError("dropped")
        return Response(data[start : start + 6000])  # never more than 6000 bytes at once

    checksum = "md5:" + hashlib.md5(data).hexdigest()
    file = {"key": "07.zip", "size": len(data), "checksum": checksum, "links": {"self": ""}}
    assert script.download(file, tmp_path, opener, wait_s=0).read_bytes() == data
    assert starts == [0, 6000, 6000]
    with pytest.raises(SystemExit, match="damaged"):
        script.download(file | {"key": "08.zip", "checksum": "md5:0"}, tmp_path, opener, 0)
    assert not (tmp_path / "08.zip").exists()


def test_turning_the_images_leaves_the_aircraft_alone():
    raw = pd.read_csv(io.StringIO(CSV))

    camera = convert_table(raw, "none")
    assert camera.filename.tolist() == ["07_0001.JPG", "07_0002.JPG"]  # in order of time
    assert camera.Omega.tolist() == pytest.approx([0.5, 1.5])
    turned = convert_table(raw, "phi1")
    assert turned.drop(columns="Turned").equals(camera.drop(columns="Turned"))
    assert turned.Turned.tolist() == [-100, 110] and camera.Turned.tolist() == [0, 0]

    # The same pixel seen in the camera's frame and in one turned clockwise by 110 degrees.
    a = np.radians(110)
    pixel = np.array([[300.0, -200.0]])  # right of and below the centre
    moved = pixel @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    frame = Frame(0, 0.0, Path(), 400.0, 1.5, -1.0, 110.0, 130.0)
    np.testing.assert_allclose(
        on_ground(moved, replace(frame, turned_deg=110.0), 0.1), on_ground(pixel, frame, 0.1)
    )
    with pytest.raises(ValueError, match="no roll and pitch"):
        convert_table(raw.assign(roll="-"), "phi1")


def test_unpacked_flight_works_like_an_original_one(tmp_path):
    # A 100 x 80 pixel map cut into chips of 40 every 20, with one inner chip left out.
    degrees, west, north = 1e-5, 120.0, 32.0
    image = np.random.default_rng(0).integers(0, 256, (80, 100, 3), np.uint8)
    lines = ["patchname,latitude,longitude"]
    with zipfile.ZipFile(tmp_path / "07.zip", "w") as archive:
        for row in range(0, 41, 20):
            for col in range(0, 61, 20):
                if (row, col) == (20, 20):
                    continue
                chip = cv2.cvtColor(image[row : row + 40, col : col + 40], cv2.COLOR_RGB2BGR)
                data = cv2.imencode(".tif", chip)[1].tobytes()  # stored as .jpg in the set
                archive.writestr(f"07/satellite-tile/satellite07_{row}_{col}.jpg", data)
                lat, lon = north - (row + 20) * degrees, west + (col + 20) * degrees
                lines.append(f"{row}_{col}.jpg,{lat},{lon}")
        archive.writestr("07/07-satellite-tile-coordinates.csv", "\n".join(lines))
        archive.writestr("07/07-UAV-coordinates.csv", "\ufeff" + CSV)
        archive.writestr("07/UAV-image/07_0001.JPG", b"a frame")

    folder = unpack(tmp_path / "07.zip", tmp_path / "out", "phi1")
    prepare(folder / "x07.csv", tmp_path / "prepared")
    frames = load_frames(tmp_path / "prepared", folder / "drone")
    assert frames[0].image_path.read_bytes() == b"a frame" and frames[0].top_deg == 0
    assert [frame.t for frame in frames] == [0, 17]
    assert load_truth(tmp_path / "prepared").lat.tolist() == [31.9994, 31.9995]
    with SatelliteMap(folder / "satellitex07.tif") as sat:
        assert sat.bounds == pytest.approx((west, north - 80 * degrees, west + 1e-3, north))
        np.testing.assert_array_equal(np.moveaxis(sat._ds.read(), 0, -1), image)


def test_finds_a_frame_that_was_turned_and_cropped():
    rng = np.random.default_rng(1)
    noise = [cv2.GaussianBlur(rng.normal(size=(600, 900)), (0, 0), 12) for _ in range(3)]
    images = [cv2.normalize(n, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) for n in noise]
    matrix = cv2.getRotationMatrix2D((449.5, 299.5), 50, 1.0)
    matrix[:, 2] += [212 - 449.5, 212 - 299.5]
    copy = cv2.warpAffine(images[1], matrix, (425, 425))  # 425 = 600 / sqrt(2)
    a = pd.DataFrame({"filename": list("abc"), "lat": [32.0, 32.01, 32.02], "lon": 120.0})
    b = pd.DataFrame({"filename": ["copy"], "lat": [32.01], "lon": 120.0})
    hashes = np.stack([image_hash(image, turned_crop=False) for image in images])
    both = image_hash(copy, turned_crop=True)[None]
    found = shared_frames(a, b, hashes, both)
    assert found[["file_a", "file_b", "found_by"]].values.tolist() == [["b", "copy", "both"]]
    moved = shared_frames(a, b.assign(lat=33.0), hashes, both)
    assert moved.found_by.tolist() == ["image"]


def test_splits_do_not_share_a_flight():
    splits = tomllib.loads((ROOT / "configs" / "splits.toml").read_text(encoding="utf-8"))
    names = [splits["development"], splits["calibration"], splits["test"], splits["excluded"]]
    flights = [{name.removeprefix("x") for name in group} for group in names[:3]]
    assert not (flights[0] & flights[1] or flights[0] & flights[2] or flights[1] & flights[2])
    assert not set(splits["excluded"]) & {name for group in names[:3] for name in group}
    extended = {name for group in names for name in group if name.startswith("x")}
    assert extended == {f"x{number:02d}" for number in range(1, 31)}
