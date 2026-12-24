"""Loader for the extended UAV-VisLoc set (Zenodo record 24442075, flights 01 to 30).

`unpack` converts one flight's zip into the folder layout of the original set, so that
`uav_visloc.prepare`, `load_frames` and every script work on it unchanged:

    x07/x07.csv           positions and attitude, under the original's column names
    x07/drone/            the frames
    x07/satellitex07.tif  the map, put back together from its chips

The x keeps the two sets apart, because their numbers do not always mean the same flight:
the set's own scripts place 07 where flight 18 is now, and its 07 is somewhere else entirely.

What differs from the original set:

* The map comes as overlapping chips (TIFF data, although named .jpg). Their coordinates put
  flight 03's corner and pixel size exactly where the original GeoTIFF has them.
* The attitude columns are called roll and pitch. On flight 03 they hold the original's Omega
  and Kappa, in that order. Flights 18 to 21 have neither and are refused.
* Frames are square crops, 1876 pixels wide for a 2652 pixel tall camera. That is 2652 / sqrt(2),
  the largest square that stays filled when the middle of the frame is turned to any angle, and
  the set's own scripts do turn it "according to metadata". By which angle is NOT stated, so
  it has to be read off the images once (does the frame line up with the map?) and passed in.
  On flight 01 it was Phi1: matched to the map, frames are 2 to 18 degrees off north-up, in
  step with the compass error, where Phi2 would leave about 16 and 20 on opposite legs.
* `altitude` is not height above ground: flight 05 is listed at 2300 m and the set's
  description says no flight was above 850 m. Each flight needs its own metres per pixel.
"""

import io
import re
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from smartdrone.data import held_out

TURNED = ("phi1", "phi2", "none")
COLUMNS = {"altitude": "height", "roll": "Omega", "pitch": "Kappa"}


def convert_table(raw: pd.DataFrame, turned: str) -> pd.DataFrame:
    """The flight's table in the original's columns, plus how far each image was turned.

    turned says which angle the released images were turned clockwise by to put north at the
    top. Heading and tilt stay those of the aircraft, because the filter and the monitor need
    to see it turn. Code that reads pixels uses Frame.turned_deg to get back to its axes.
    """
    if turned not in TURNED:
        raise ValueError(f"turned must be one of {TURNED}, not {turned!r}")
    table = raw.rename(columns=COLUMNS)
    angles = ["Omega", "Kappa", "Phi1", "Phi2"]
    table[angles] = table[angles].apply(pd.to_numeric, errors="coerce")  # "-" means missing
    if table[angles].isna().any(axis=None):
        raise ValueError("this flight has no roll and pitch, so its tilt cannot be corrected")

    table["Turned"] = {"phi1": table.Phi1, "phi2": table.Phi2, "none": 0.0}[turned]

    # Flight 06 is stored with a later stretch first. Navigation must see frames in time order.
    order = pd.to_datetime(table["date"], format="ISO8601").argsort(kind="stable")
    table = table.iloc[order].reset_index(drop=True)
    return table[["num", "filename", "date", "lat", "lon", "height", *angles, "Turned"]]


def _map_grid(chips: pd.DataFrame, side: int) -> tuple[Affine, int, int]:
    """(geotransform, width, height) of the map, from the centre of each chip."""
    transform = []
    for offset, centre in ((chips.col, chips.longitude), (chips.row, chips.latitude)):
        low, high = offset.idxmin(), offset.idxmax()
        if low == high:
            raise ValueError("need at least two chips in each direction")
        degrees = (centre[high] - centre[low]) / (offset[high] - offset[low])
        transform.append((degrees, centre[low] - degrees * (offset[low] + side / 2)))
    (dx, left), (dy, top) = transform
    return Affine(dx, 0, left, 0, dy, top), chips.col.max() + side, chips.row.max() + side


def rebuild_map(archive: zipfile.ZipFile, chips: pd.DataFrame, out: Path) -> None:
    """Write the chips as one GeoTIFF. Ground that no chip covers is black.

    chips has columns name (inside the archive), row, col, latitude and longitude. Only one
    chip's height of the map is in memory at a time: a strip that slides down the map.
    """

    def read(name: str) -> np.ndarray:
        image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    side = read(chips.name.iloc[0]).shape[0]
    transform, width, height = _map_grid(chips, side)
    rows = np.sort(chips.row.unique())
    if np.diff(rows).max() > side:
        raise ValueError("a whole band of the map is missing")
    profile = {"driver": "GTiff", "dtype": "uint8", "count": 3, "crs": "EPSG:4326"}
    profile |= {"width": width, "height": height, "transform": transform, "photometric": "RGB"}
    profile |= {"tiled": True, "compress": "deflate", "zlevel": 1, "bigtiff": "IF_SAFER"}
    strip = np.zeros((side, width, 3), np.uint8)
    with (
        rasterio.Env(GDAL_CACHEMAX=256, GDAL_NUM_THREADS="4"),
        rasterio.open(out, "w", **profile) as ds,
    ):
        for row, following in zip(rows, [*rows[1:], height], strict=True):
            for chip in chips[chips.row == row].itertuples():
                strip[:, chip.col : chip.col + side] = read(chip.name)
            done = following - row
            window = Window(0, row, width, done)
            ds.write(np.moveaxis(strip[:done], -1, 0), window=window)
            strip[: side - done] = strip[done:].copy()
            strip[side - done :] = 0


def unpack(zip_path: str | Path, out_root: str | Path, turned: str) -> Path:
    """Convert one downloaded flight and return its new folder. See TURNED for `turned`."""
    zip_path = Path(zip_path)
    number = zip_path.stem
    flight = f"x{number}"
    held_out.check(flight)  # a test flight stays closed until the settings are frozen
    out = Path(out_root) / flight
    with zipfile.ZipFile(zip_path) as archive:

        def table(kind: str) -> pd.DataFrame:
            # One of the files starts with a byte-order mark, which utf-8-sig removes.
            text = archive.read(f"{number}/{number}-{kind}-coordinates.csv").decode("utf-8-sig")
            return pd.read_csv(io.StringIO(text))

        converted = convert_table(table("UAV"), turned)  # first, because it may refuse
        chips = table("satellite-tile")
        # Listed as 0_300.jpg, stored as satellite07_0_300.jpg: row, then column.
        corner = chips.patchname.map(lambda name: re.search(r"(\d+)_(\d+)\.\w+$", name).groups())
        chips["row"], chips["col"] = np.array(corner.tolist(), int).T
        chips["name"] = f"{number}/satellite-tile/satellite{number}_" + chips.patchname

        (out / "drone").mkdir(parents=True, exist_ok=True)
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.parent.name == "UAV-image" and path.name in set(converted.filename):
                (out / "drone" / path.name).write_bytes(archive.read(name))
        rebuild_map(archive, chips, out / f"satellite{flight}.tif")
        converted.to_csv(out / f"{flight}.csv", index=False)
    return out
