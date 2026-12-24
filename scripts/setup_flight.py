"""Set up a flight of the extended set without being told anything about it but its number.

    uv run python scripts/setup_flight.py x01

It unpacks the flight, splits sensors from truth, and measures the camera's scale. Only frames
flown with GPS are used for that, which is the stretch before the first sharp turn, so a real
aircraft could do the same. The result is the flight's table in configs/flights.toml. For a
test flight nobody may choose anything, so each number comes from a rule:

    scale    XFeat matches the frames to the map at their GPS positions (geo/scale.py)
    ground   the level at which that scale is the one of the dataset's camera, whose metres per
             pixel for each metre of height are known from flight 03; to a whole metre
    tile     the width of the stored frame on the ground, rounded down to 10 m. The set has
             already cropped each frame to the largest square that fits at any heading
    crop     flight_config.crop_width, from the size of the frame on the ground

It stops, and says why, when there is no first leg or when too few frames match. Such a flight
cannot be navigated and counts as one that never gives a position. What was measured is in
results/setup_FLIGHT.json, also after a stop.

The height is estimated a second time, from how far tilt moves the image, and a warning says so
if the two disagree. That is no reason to stop. On x01 and x02, which can both be navigated, this
estimate came out 14 and 15% low, probably because errors in the recorded tilt flatten the slope
it is read from. A height that is 15% wrong moves a fix by 1 m for each degree of tilt, and the
metres per pixel do not depend on it, because those are measured.
"""

import argparse
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from calibrate_scale import measure_flight
from download_uav_visloc import CONVERTED, RAW, check_space
from smartdrone.data import flight_config, held_out
from smartdrone.data.uav_visloc import Frame, bad_reference, load_frames, prepare
from smartdrone.data.uav_visloc_extended import unpack
from smartdrone.eval.manifest import save
from smartdrone.fusion.calibration import MIN_FIXES, first_leg
from smartdrone.geo.scale import FrameScale, agreed, ground_level, height_from_tilt

# Which recorded angle the released images were turned by. The set does not say. On flight 01
# it was Phi1. If it is another one here, the frames will not match and set-up stops.
TURNED_BY = "phi1"
SAMPLE = 100  # GPS frames to match at most, spread evenly
TILT_ERRORS = 3.0  # standard errors between the two heights that give a warning


class CannotMeasure(Exception):
    """The flight's scale could not be measured, so it cannot be navigated."""


def unpack_and_prepare(flight: str) -> tuple[Path, Path, int]:
    """(folder with images and map, folder with sensors and truth, frames left out)."""
    folder, prepared = CONVERTED / flight, Path("data/processed") / flight
    table = folder / f"{flight}.csv"
    if not table.exists():  # it is written last, so with it the rest is there too
        archive = RAW / f"{flight.removeprefix('x')}.zip"
        if not archive.exists():
            raise SystemExit(f"{archive} does not exist: see scripts/download_uav_visloc.py")
        CONVERTED.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as content:
            check_space(CONVERTED, sum(item.file_size for item in content.infolist()))
        unpack(archive, CONVERTED, TURNED_BY)
    prepare(table, prepared)
    frames = load_frames(prepared, folder / "drone")
    bad = bad_reference(flight, [frame.image_path.name for frame in frames])
    if not bad[: gps_frames(frames)].any():
        return folder, prepared, 0
    # These positions stand for GPS, so they have to be right. The flight then starts later.
    skip = int(np.flatnonzero(bad)[-1]) + 1
    prepare(table, prepared, skip)
    return folder, prepared, skip


def gps_frames(frames: list[Frame]) -> int:
    """Frames flown with GPS. 0 without a sharp turn: then nothing says where that would end."""
    try:
        return first_leg(frame.phi1_deg for frame in frames)
    except ValueError:
        return 0


def solve(
    frames: list[Frame], found: list[FrameScale], size_px: tuple[int, int], result: dict
) -> None:
    """Put the flight's table and what it rests on in result.

    frames have their height as recorded; size_px is the (height, width) of their images.
    """
    matched = result["matched"] = sum(bool(np.isfinite(scale.gsd_m)) for scale in found)
    if matched < MIN_FIXES:
        raise CannotMeasure(f"only {matched} of {len(found)} frames match; {MIN_FIXES} are needed")
    ground_m = float(round(ground_level(frames, found)))
    above = [replace(frame, height_m=frame.height_m - ground_m) for frame in frames]
    pairs = zip(found, above, strict=True)
    gsd_per_m = agreed([replace(s, gsd_per_m=s.gsd_m / f.height_m) for s, f in pairs])
    if gsd_per_m is None:
        raise CannotMeasure("the frames disagree about the scale")
    height_m = float(np.median([frame.height_m for frame in above]))
    tilt_m, error_m = height_from_tilt(above, found)
    height_px, width_px = size_px
    footprint_m = min(size_px) * gsd_per_m * height_m
    result |= {
        "height_m": round(height_m, 1),
        "height_from_tilt_m": round(tilt_m, 1),
        "its_standard_error_m": round(error_m, 1),
        "rotation_deg": round(float(np.nanmedian([scale.rotation_deg for scale in found])), 1),
        "footprint_m": round(footprint_m, 1),
    }
    if not abs(tilt_m - height_m) <= TILT_ERRORS * error_m:
        result["warning"] = (
            f"the scale puts the ground {height_m:.0f} m below, but the tilt says {tilt_m:.0f} m, "
            f"give or take {error_m:.0f}"
        )
    tile_m = 10.0 * (footprint_m // 10)
    result["table"] = {
        "gsd_per_m": float(f"{gsd_per_m:.6g}"),
        "ground_m": ground_m,
        "tile_m": float(tile_m),
        "crop_m": flight_config.crop_width(width_px, height_px, gsd_per_m * height_m),
    }


def add_table(flight: str, table: dict, frames: list[Frame], path: Path) -> None:
    """Put the table in flights.toml. One that is there already stays, except on a test flight."""
    text = path.read_text(encoding="utf-8")
    if f"[{flight}]" in text.splitlines():
        old = flight_config.load(flight, path)
        now = {name: getattr(old, name) for name in table}
        if now != table and held_out.is_test(flight):
            raise SystemExit(f"{path.name} has {now} for {flight}, but {table} was measured")
        print(f"{path.name} already has {flight}, which is kept: {now}")
        return
    lines = [
        f"\n[{flight}]",
        f"# Measured by scripts/setup_flight.py on frames {frames[0].index} to "
        f"{frames[-1].index}, while GPS worked.",
        f"# What it rests on is in results/setup_{flight}.json.",
        *(f"{name} = {value!r}" for name, value in table.items()),
    ]
    path.write_text(text + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    flight_config.load(flight, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flight", help="with the x of the extended set, e.g. x01")
    flight = parser.parse_args().flight
    if not flight.startswith("x"):
        parser.error("only for the extended set; see scripts/calibrate_scale.py for the original")
    held_out.check(flight)
    cv2.setNumThreads(2)

    folder, prepared, skipped = unpack_and_prepare(flight)
    frames = load_frames(prepared, folder / "drone")
    gps = gps_frames(frames)
    result = {"flight": flight, "frames": len(frames), "gps_frames": gps}
    result |= {"left_out_at_the_start": skipped, "turned_by": TURNED_BY}
    size_px = cv2.imread(str(frames[0].image_path)).shape[:2]
    stopped = None
    try:
        if not gps:
            raise CannotMeasure("there is no sharp turn, so no first leg to fly with GPS")
        try:
            used, _, found = measure_flight(folder, prepared, gps, min(gps, SAMPLE), "xfeat")
        except ValueError as problem:  # it lists every frame after the colon
            raise CannotMeasure(str(problem).split(":")[0]) from None
        solve(used, found, size_px, result)
        add_table(flight, result["table"], used, flight_config.PATH)
    except CannotMeasure as problem:
        stopped = result["stopped"] = str(problem)
    for name, value in result.items():
        print(f"{name:22s} {value}")
    save(result, Path("results") / f"setup_{flight}.json")
    if stopped:
        raise SystemExit(f"\n{flight} cannot be navigated: {stopped}")


if __name__ == "__main__":
    main()
