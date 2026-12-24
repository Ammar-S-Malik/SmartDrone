"""Camera and scale settings of each flight, from configs/flights.toml.

Metres per pixel depend on the camera and on the height above the ground, so a value measured
on one flight is wrong for the next. An unknown flight is therefore an error: quietly using
another flight's scale would give frames that look fine and match nothing, or the wrong place.
"""

import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from smartdrone.data.uav_visloc import Frame

PATH = Path(__file__).parents[3] / "configs" / "flights.toml"


def crop_width(width_px: int, height_px: int, gsd_m: float) -> float:
    """The crop_m that suits a flight, from the size of its frames and metres per pixel.

    The matcher always gets pictures of the same size, so their width in metres decides how much
    detail they keep. It also finds a fixed number of points per picture, so a crop much wider
    than the frame spends most of them on ground the frame does not show. Both ask for a crop
    that fits the frame. The search asks for some room around it, because the estimate the crop
    is centred on is wrong by an unknown amount.

    Flight 03 settled that trade before any other flight was seen: 600 m for frames of 454 x
    303 m, which is 1.6 times the square root of the frame's area, rounded up to 10 m. Keeping
    that proportion gives every flight the same share of the picture filled by the frame, and
    the same room around it compared to the frame's own size (see search.crop_reach).

    Never under 300 m, for two reasons. The maps have 0.3 m per pixel, so 960 px over less than
    288 m would show nothing new. And a crop reaches a third of its width: from 100 m, seven
    places still cover the largest alert limit we report, 200 m.
    """
    frame_m = gsd_m * math.sqrt(width_px * height_px)
    return max(300.0, 10.0 * math.ceil(1.6 * frame_m / 10))


@dataclass(frozen=True)
class FlightConfig:
    flight: str
    gsd_m: float | None = None  # metres per full-size frame pixel, fixed for the flight
    gsd_per_m: float | None = None  # the same for each metre above the ground
    ground_m: float = 0.0  # ground level, in the units of the recorded height
    tile_m: float = 210.0  # width of the ground that retrieval compares
    crop_m: float = 600.0  # width of the ground that matching compares, see crop_width

    def __post_init__(self) -> None:
        if (self.gsd_m is None) == (self.gsd_per_m is None):
            raise ValueError(f"flight {self.flight}: give exactly one of gsd_m and gsd_per_m")
        if (self.gsd_m or self.gsd_per_m) <= 0:
            raise ValueError(f"flight {self.flight}: the scale must be positive")

    def above_ground(self, frames: list[Frame]) -> list[Frame]:
        """The same frames with height_m counted from the ground.

        Call it once, straight after load_frames. Tilt and odometry use the height too, so they
        need it above the ground just as much as the scale does.
        """
        lowest = min((frame.height_m for frame in frames), default=float("inf"))
        if lowest <= self.ground_m:
            raise ValueError(
                f"flight {self.flight}: a frame at {lowest:g} m is not above ground_m "
                f"({self.ground_m:g} m)"
            )
        return [replace(frame, height_m=frame.height_m - self.ground_m) for frame in frames]

    def gsd(self, frame: Frame) -> float:
        """Metres of ground per full-size pixel of a frame that above_ground has returned."""
        return self.gsd_m if self.gsd_per_m is None else self.gsd_per_m * frame.height_m


def load(flight: str, path: str | Path = PATH) -> FlightConfig:
    table = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if flight not in table:
        raise LookupError(
            f"flight {flight!r} has no scale in {Path(path).name} (known: {', '.join(table)}). "
            "Measure it with scripts/calibrate_scale.py. Another flight's scale would be wrong."
        )
    return FlightConfig(flight, **table[flight])
