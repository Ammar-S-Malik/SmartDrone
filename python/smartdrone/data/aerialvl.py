"""Loader for AerialVL's flight sequences (the VAL part of the dataset).

Every image is named `@UTCTimeStamp@Longitude@Latitude@.png`, so the true position is in the
file name. `prepare` gives the images neutral names and keeps the originals in truth.csv.
Navigation code is only ever pointed at the prepared folder:

    images/000000.png ...  hard links to the original images, so they use no extra space
    frames.csv             what the aircraft would know, in the same columns as UAV-VisLoc
    truth.csv              true positions and original names, for evaluation only

The dataset gives no height and no camera tilt, so both have to be supplied. It does say the
frames are "heading east", which its maps' "heading north" shows to mean the top of the image.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from smartdrone.data.uav_visloc import FRAME_COLUMNS, TRUTH_COLUMNS, Frame, load_frames

HEADING_DEG = 90.0
# (west, south, east, north) of the published large map, which covers every sequence.
AREA = (120.42114, 36.57362, 120.48432, 36.60451)
MARGIN_DEG = 0.05
UNITS_PER_SECOND = {"seconds": 1, "milliseconds": 1e3, "microseconds": 1e6, "nanoseconds": 1e9}
DAY_S = 86400


def _parse(name: str) -> tuple[float, float, float]:
    """(time stamp, longitude, latitude) from an image name."""
    parts = name.split("@")
    try:
        if len(parts) != 5 or parts[0]:
            raise ValueError
        stamp, lon, lat = (float(part) for part in parts[1:4])
    except ValueError:
        raise ValueError(f"expected @UTCTimeStamp@Longitude@Latitude@.png, got {name!r}") from None
    west, south, east, north = AREA
    inside_lon = west - MARGIN_DEG <= lon <= east + MARGIN_DEG
    if not (inside_lon and south - MARGIN_DEG <= lat <= north + MARGIN_DEG):
        raise ValueError(f"{name!r} is not near the AerialVL map; are the coordinates swapped?")
    return stamp, lon, lat


def _units_per_second(stamp: float, sequence: str) -> float:
    """The unit of the time stamps, which the dataset does not state.

    The folder is named after the date of the flight, and only one unit can put the first
    stamp within a day of it.
    """
    flown = datetime.strptime(sequence, "%Y-%m-%d-%H-%M-%S").replace(tzinfo=UTC).timestamp()
    for per_second in UNITS_PER_SECOND.values():
        if abs(stamp / per_second - flown) < DAY_S:
            return per_second
    raise ValueError(f"time stamp {stamp} does not fit flight {sequence} in any known unit")


def prepare(
    sequence_dir: str | Path,
    out_dir: str | Path,
    height_m: float | None = None,
    camera_is_level: bool = False,
) -> None:
    """Split one sequence. out_dir must be new and on the same drive as the images.

    height_m is metres above the ground. camera_is_level states the assumption that the
    gimbal held the camera straight down.
    """
    if height_m is None:
        raise ValueError("AerialVL does not publish flying height; pass height_m above ground")
    if not camera_is_level:
        raise ValueError("AerialVL does not publish camera tilt; pass camera_is_level=True")
    sequence_dir, out_dir = Path(sequence_dir), Path(out_dir)
    images = sorted((*_parse(path.name), path) for path in sequence_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"no .png images in {sequence_dir}")
    raw = pd.DataFrame(images, columns=["stamp", "lon", "lat", "path"])
    per_second = _units_per_second(raw.stamp[0], sequence_dir.name)
    raw = raw.assign(
        frame=range(len(raw)),
        t=(raw.stamp - raw.stamp[0]) / per_second,
        filename=[f"{i:06d}.png" for i in range(len(raw))],
        height_m=float(height_m),
        omega=0.0,
        kappa=0.0,
        phi1=HEADING_DEG,
        phi2=HEADING_DEG,
        source=[path.name for path in raw.path],
    )
    (out_dir / "images").mkdir(parents=True)
    for path, name in zip(raw.path, raw.filename, strict=True):
        os.link(path, out_dir / "images" / name)
    raw[FRAME_COLUMNS].to_csv(out_dir / "frames.csv", index=False)
    raw[[*TRUTH_COLUMNS, "source"]].to_csv(out_dir / "truth.csv", index=False)


def load(prepared_dir: str | Path) -> list[Frame]:
    return load_frames(prepared_dir, Path(prepared_dir) / "images")
