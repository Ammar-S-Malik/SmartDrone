"""Loader for VPAIR, one 107 km flight between Bonn and the Eifel mountains.

`prepare` writes the same frames.csv (sensors) and truth.csv (positions) as UAV-VisLoc. The
images in queries/ are already numbered, so their names give nothing away.

Published: positions are GPS coordinates, angles follow the north-east-down convention, and
images were taken once a second at 300 to 400 m above ground. NOT published: the columns of
poses_query.txt, their units, or how the image is turned relative to the aircraft. These have
to be read from the downloaded files and passed in as `Confirmed`; nothing is assumed.

Never search the dataset's reference_views: each was rendered at a query's true position, so
the set of images is itself the answer. A fair map has to come from the public orthophotos.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from smartdrone.data.uav_visloc import FRAME_COLUMNS, TRUTH_COLUMNS, Frame, load_frames

# (west, south, east, north) in degrees: a generous box around Bonn and the Eifel.
AREA = (6.0, 50.0, 8.0, 51.5)
NEEDED = ("filename", "time", "lat", "lon", "roll", "pitch", "yaw")


@dataclass(frozen=True)
class Confirmed:
    """Facts VPAIR does not publish. Each must be checked against the files, then filled in."""

    columns: dict[str, str] | None = None  # each name in NEEDED -> its heading in the file
    time_units_per_second: float | None = None  # 1 for seconds, 1e9 for nanoseconds
    angle_unit: str | None = None  # "deg" or "rad"
    top_minus_yaw_deg: float | None = None  # bearing of the image's top edge, minus yaw


def _read_poses(path: Path, columns: dict[str, str]) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=None, engine="python")  # works out the separator itself
    absent = [name for name in NEEDED if columns.get(name) not in raw.columns]
    if absent:
        raise ValueError(f"{path.name} has columns {list(raw.columns)}; none given for {absent}")
    return pd.DataFrame({name: raw[columns[name]] for name in NEEDED})


def prepare(
    dataset_dir: str | Path,
    out_dir: str | Path,
    confirmed: Confirmed,
    height_agl_m: float | Sequence[float] | None = None,
) -> None:
    """Split the flight. height_agl_m is height above GROUND, one value or one per frame.

    The poses' altitude cannot be used directly: its zero level is not published, and the
    ground below this flight rises by hundreds of metres.
    """
    missing = [f.name for f in fields(confirmed) if getattr(confirmed, f.name) is None]
    if height_agl_m is None:
        missing.append("height_agl_m")
    if missing:
        raise ValueError(f"VPAIR does not publish these, so they must be given: {missing}")
    if confirmed.angle_unit not in ("deg", "rad"):
        raise ValueError(f"angle_unit must be 'deg' or 'rad', not {confirmed.angle_unit!r}")

    poses = _read_poses(Path(dataset_dir) / "poses_query.txt", confirmed.columns)
    west, south, east, north = AREA
    if not (poses.lat.between(south, north) & poses.lon.between(west, east)).all():
        raise ValueError("positions are not degrees near Bonn; check units and lat/lon order")
    angles = poses[["roll", "pitch", "yaw"]]
    if confirmed.angle_unit == "rad":
        angles = np.degrees(angles)
    bearing = (angles.yaw + confirmed.top_minus_yaw_deg) % 360
    # Nose up looks ahead and right wing down looks left. That is how this project uses kappa
    # and omega (see geo/camera.py), but only if the image's top edge faces forward.
    if confirmed.top_minus_yaw_deg % 360 != 0:
        raise NotImplementedError("tilt for a camera turned in its mount is not worked out yet")
    table = pd.DataFrame(
        {
            "frame": range(len(poses)),
            "t": (poses.time - poses.time[0]) / confirmed.time_units_per_second,
            "filename": [Path(str(name)).name for name in poses.filename],
            "height_m": height_agl_m,
            "omega": angles.roll,
            "kappa": angles.pitch,
            "phi1": bearing,
            "phi2": bearing,
            "lat": poses.lat,
            "lon": poses.lon,
        }
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table[FRAME_COLUMNS].to_csv(out_dir / "frames.csv", index=False)
    table[TRUTH_COLUMNS].to_csv(out_dir / "truth.csv", index=False)


def load(prepared_dir: str | Path, dataset_dir: str | Path) -> list[Frame]:
    return load_frames(prepared_dir, Path(dataset_dir) / "queries")
