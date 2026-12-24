"""Loader for UAV-VisLoc.

The dataset's CSV holds true positions next to the sensor values. `prepare` splits it into
two files so that navigation code can be run, and tested, without the truth file existing:

    frames.csv  what the aircraft would know: time, image, height, attitude
    truth.csv   true positions, for evaluation only

Height and heading in this dataset may themselves have been derived with GPS help.

Nothing here opens a test flight unless held_out.py allows it.
"""

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smartdrone.data import held_out

FRAME_COLUMNS = ["frame", "t", "filename", "height_m", "omega", "kappa", "phi1", "phi2"]
TRUTH_COLUMNS = ["frame", "lat", "lon"]


@dataclass(frozen=True)
class Frame:
    index: int
    t: float  # seconds since the first frame
    image_path: Path
    height_m: float
    omega_deg: float  # README says pitch; on flight 03 it acts as roll (positive looks left)
    kappa_deg: float  # README says roll; on flight 03 it acts as pitch (positive looks ahead)
    phi1_deg: float  # yaw, the dataset's preferred estimate
    phi2_deg: float  # yaw, second estimate
    turned_deg: float = 0.0  # how far the stored image was already turned clockwise

    @property
    def top_deg(self) -> float:
        """The bearing the top of the stored image points to."""
        return self.phi1_deg - self.turned_deg


def prepare(raw_csv: str | Path, out_dir: str | Path, skip: int = 0) -> None:
    """Split one flight's CSV into frames.csv and truth.csv, as if it began `skip` rows later."""
    held_out.check(Path(raw_csv).stem)
    held_out.check(Path(out_dir).name)
    raw = pd.read_csv(raw_csv)[skip:].reset_index(drop=True)
    time = pd.to_datetime(raw["date"], format="ISO8601")
    raw = raw.assign(frame=range(len(raw)), t=(time - time.iloc[0]).dt.total_seconds()).rename(
        columns={
            "height": "height_m",
            "Omega": "omega",
            "Kappa": "kappa",
            "Phi1": "phi1",
            "Phi2": "phi2",
            "Turned": "turned",  # only in the extended set, see uav_visloc_extended.py
        }
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = FRAME_COLUMNS + [name for name in ("turned",) if name in raw]
    raw[columns].to_csv(out_dir / "frames.csv", index=False)
    raw[TRUTH_COLUMNS].to_csv(out_dir / "truth.csv", index=False)


def load_frames(prepared_dir: str | Path, image_dir: str | Path) -> list[Frame]:
    held_out.check(Path(prepared_dir).name)
    held_out.check(Path(image_dir).parent.name)
    table = pd.read_csv(Path(prepared_dir) / "frames.csv")
    return [
        Frame(
            index=int(row.frame),
            t=float(row.t),
            image_path=Path(image_dir) / row.filename,
            height_m=float(row.height_m),
            omega_deg=float(row.omega),
            kappa_deg=float(row.kappa),
            phi1_deg=float(row.phi1),
            phi2_deg=float(row.phi2),
            turned_deg=float(getattr(row, "turned", 0.0)),
        )
        for row in table.itertuples()
    ]


def load_truth(prepared_dir: str | Path) -> pd.DataFrame:
    """True positions. Only evaluation code may call this."""
    held_out.check(Path(prepared_dir).name)
    return pd.read_csv(Path(prepared_dir) / "truth.csv")


def bad_reference(flight: str, filenames: Iterable[str]) -> np.ndarray:
    """True for the frames whose recorded position is wrong, by configs/splits.toml.

    The file names hold the frame's number in the dataset: 93 for 06_0093.JPG.
    """
    path = held_out.ROOT / "configs" / "splits.toml"
    stretches = tomllib.loads(path.read_text(encoding="utf-8"))["bad_reference"]
    numbers = np.array([int(re.search(r"(\d+)\.\w+$", name)[1]) for name in filenames], int)
    first, last = stretches.get(flight, (1, 0))  # an empty stretch
    return (first <= numbers) & (numbers <= last)
