"""Phase 4: locate frames that were made worse on purpose, and count the fixes lost and gone false.

Blur, darkness and haze are applied to the full camera image, which is then stored as a JPEG, as
a camera would. From there everything is as in retrieve_tiles.py and locate_frames.py: the whole
map is searched, XFeat tries the ten best places, and the same checks accept or refuse.

Bad images should give FEWER fixes, not more false ones: a missing fix is only a gap, but a false
one misleads the filter. So false fixes are counted per frame flown, not per accepted fix.
Otherwise losing good fixes alone would make the false share rise.

The fixes are saved first; ground truth is opened only afterwards, to score them.

    uv run python scripts/match_degraded.py data/raw/uav_visloc_sample 03
"""

import argparse
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from locate_frames import ELSEWHERE_M, FALSE_FIX_M, attempt, choose
from matplotlib.figure import Figure
from retrieve_tiles import HIT_M, SEPARATION_M, STRIDE_M, embed_map
from smartdrone.data import flight_config
from smartdrone.data.flight_config import FlightConfig
from smartdrone.data.uav_visloc import Frame, load_frames, load_truth
from smartdrone.eval.plots import GRID, HAZARD, INK, MUTED, SERIES, SURFACE
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision import dinov2, matchers
from smartdrone.vision.degrade import DEGRADATIONS
from smartdrone.vision.fix import SIZE_PX, prepare_frame
from smartdrone.vision.retrieval import TileIndex, tile_corners

EVERY = 8
# From "barely matters" to "hardly anything matches". In between, where matches are few but not
# gone, is where false fixes would show up.
STRENGTHS = {"blur": (0.1, 0.2, 0.4), "darkness": (0.75, 0.9, 1.0), "haze": (0.25, 0.5, 0.75)}
UNDEGRADED = ("none", 0.0)
CONDITIONS = [UNDEGRADED] + [(kind, s) for kind, levels in STRENGTHS.items() for s in levels]
PLACES = 10  # candidates per frame, as in locate_frames.py
JPEG_QUALITY = 95
SHEET_PX = 330  # width of one picture on the contact sheet


def describe_map(embed, sat: SatelliteMap, tile_m: float):
    """(searchable tiles, their latitudes, their longitudes), made as in retrieve_tiles.py."""
    tile_gsd = tile_m / dinov2.TILE_PX
    mosaic = sat.mosaic(tile_gsd)
    height, width = mosaic.image.shape[:2]
    corners = tile_corners(width, height, dinov2.TILE_PX, STRIDE_M / tile_gsd)
    lat, lon = mosaic.latlon(*(corners + dinov2.TILE_PX / 2).T)
    local = LocalFrame(*mosaic.latlon(width / 2, height / 2))
    cells = embed_map(embed, mosaic.image, corners)
    return TileIndex(cells, np.c_[local.to_en(lat, lon)]), lat, lon


def worsen(frame: Frame, image: np.ndarray, kind: str, strength: float, folder: Path) -> Frame:
    """The same frame, but pointing at a degraded copy of its image."""
    if (kind, strength) == UNDEGRADED:
        return frame
    # The noise differs from frame to frame, but is the same every time this is run.
    settings = {"seed": frame.index} if kind == "darkness" else {}
    worse = DEGRADATIONS[kind](image, strength, **settings)
    path = folder / f"{frame.index}.jpg"
    if not cv2.imwrite(str(path), worse, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"could not write {path}")
    return replace(frame, image_path=path)


def prepare(frame: Frame, config: FlightConfig, folder: Path) -> list[tuple]:
    """(tile for the search, input for the matcher) of one frame, for every condition."""
    image, gsd = cv2.imread(str(frame.image_path)), config.gsd(frame)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    inputs = []
    for condition in CONDITIONS:
        worse = worsen(frame, image, *condition, folder)
        view = prepare_frame(worse, gsd, config.crop_m)
        inputs.append((dinov2.frame_tile(worse, gsd, config.tile_m), view))
    return inputs


def contact_sheet(frame: Frame, config: FlightConfig, out: Path) -> None:
    """The middle of one frame under every condition, at the scale the matcher works at."""
    image = cv2.imread(str(frame.image_path))
    shrink = config.gsd(frame) * SIZE_PX / config.crop_m
    lines = []
    with tempfile.TemporaryDirectory() as folder:
        for kind, levels in STRENGTHS.items():
            pictures = []
            for condition in [UNDEGRADED] + [(kind, strength) for strength in levels]:
                worse = cv2.imread(str(worsen(frame, image, *condition, Path(folder)).image_path))
                small = cv2.resize(worse, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
                y, x = (side // 2 - SHEET_PX // 2 for side in small.shape[:2])
                picture = small[y : y + SHEET_PX, x : x + SHEET_PX]
                picture = cv2.copyMakeBorder(picture, 30, 6, 6, 6, cv2.BORDER_CONSTANT)
                name = "as recorded" if condition == UNDEGRADED else "{} {:g}".format(*condition)
                white, font = (255, 255, 255), cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(picture, name, (8, 21), font, 0.6, white, 1, cv2.LINE_AA)
                pictures.append(picture)
            lines.append(np.hstack(pictures))
    cv2.imwrite(str(out), np.vstack(lines))


def error_m(lat: pd.Series, lon: pd.Series, truth: pd.DataFrame) -> np.ndarray:
    """Distance from the true position; nan where there is no position."""
    local = LocalFrame(truth.lat.iloc[0], truth.lon.iloc[0])
    east, north = local.to_en(lat.to_numpy(), lon.to_numpy())
    true_east, true_north = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    return np.hypot(east - true_east, north - true_north)


def summarise(fixes: pd.DataFrame, attempts: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per condition. truth is indexed by frame."""
    fixes = fixes.assign(error=error_m(fixes.lat, fixes.lon, truth.loc[fixes.frame]))
    distance = error_m(attempts.place_lat, attempts.place_lon, truth.loc[attempts.frame])
    attempts = attempts.assign(hit=distance <= HIT_M)
    plain = fixes[fixes.kind == "none"]
    false_anyway = set(plain.frame[plain.error > FALSE_FIX_M])
    rows = []
    for kind, strength in CONDITIONS:
        part = fixes[(fixes.kind == kind) & (fixes.strength == strength)]
        tried = attempts[(attempts.kind == kind) & (attempts.strength == strength)]
        false = part.error > FALSE_FIX_M
        rows.append(
            {
                "kind": kind,
                "strength": strength,
                "frames": len(part),
                "right_place_in_top_10_pct": 100 * tried.groupby("frame").hit.any().mean(),
                "fixes": int(part.accepted.sum()),
                "fix_pct": 100 * part.accepted.mean(),
                "false_fixes": int(false.sum()),
                "false_per_100_frames": 100 * false.mean(),
                # A false fix can be the right place, badly measured, or another place entirely.
                "over_100m": int((part.error > ELSEWHERE_M).sum()),
                # The same frames are compared, so this cannot come from harder ground.
                "newly_false": int((false & ~part.frame.isin(false_anyway)).sum()),
                "median_good_m": part.error[part.error <= FALSE_FIX_M].median(),
                "largest_error_m": part.error.max(),
            }
        )
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame, flight: str, out: Path) -> None:
    """Fixes per 100 frames at each strength, split into good and false."""
    figure = Figure(figsize=(9, 4), facecolor=SURFACE, layout="constrained")
    title = f"Worse images, flight {flight}: which fixes are lost, and which are false"
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    panels = figure.subplots(1, len(STRENGTHS), sharey=True)
    for axes, kind in zip(panels, STRENGTHS, strict=True):
        part = table[table.kind.isin(["none", kind])]
        place = np.arange(len(part))
        good = part.fix_pct - part.false_per_100_frames
        axes.bar(place, good, 0.62, color=SERIES[0], label=f"within {FALSE_FIX_M:g} m")
        axes.bar(
            place,
            part.false_per_100_frames,
            0.62,
            bottom=good,
            color=HAZARD,
            edgecolor=SURFACE,
            label=f"false: over {FALSE_FIX_M:g} m",
        )
        for x, top, count in zip(place, part.fix_pct, part.false_fixes, strict=True):
            axes.text(x, top + 1.5, f"{count} false", ha="center", color=INK, fontsize=9)
        names = ["as recorded"] + [f"{strength:g}" for strength in part.strength[1:]]
        axes.set_xticks(place, names)
        axes.set_xlabel(f"{kind} strength", color=MUTED)
        axes.set_ylim(0, 108)
        axes.set_yticks(range(0, 101, 25))
        axes.set_axisbelow(True)
        axes.grid(axis="y", color=GRID)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.spines["bottom"].set_color(GRID)
        axes.tick_params(colors=MUTED, length=0)
    panels[0].set_ylabel("Fixes per 100 frames flown", color=MUTED)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower left", ncols=2, frameon=False)
    figure.savefig(out, dpi=160, facecolor=SURFACE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--every", type=int, default=EVERY, help="use every Nth frame")
    parser.add_argument("--resume", action="store_true", help="carry on after an interrupted run")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone")[:: args.every])
    by_index = {frame.index: frame for frame in frames}
    out_dir = Path("outputs/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.flight + ("" if args.every == EVERY else "_trial")
    contact_sheet(frames[len(frames) // 2], config, out_dir / f"degraded_sheet_{name}.jpg")

    per_attempt = out_dir / f"degraded_attempts_{name}.csv"
    rows, done = [], set()
    if args.resume and per_attempt.exists():
        saved = pd.read_csv(per_attempt)
        # Only frames with exactly today's conditions count as done.
        done = {
            frame
            for frame, part in saved.groupby("frame")
            if frame in by_index
            and set(zip(part.kind, part.strength, strict=True)) == set(CONDITIONS)
        }
        rows = saved[saved.frame.isin(done)].to_dict("records")
        print(f"resuming with {len(done)} frames already done")
    todo = [frame for frame in frames if frame.index not in done]

    if todo:
        embed, match = dinov2.load(), matchers.load("xfeat")
        with (
            rasterio.Env(GDAL_CACHEMAX=128),
            SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
            tempfile.TemporaryDirectory() as folder,
            ThreadPoolExecutor(1) as pool,
        ):
            index, lat, lon = describe_map(embed, sat, config.tile_m)
            print("map described", flush=True)
            start = time.perf_counter()
            ahead = pool.submit(prepare, todo[0], config, Path(folder))
            for count, frame in enumerate(todo, start=1):
                inputs = ahead.result()
                # The next frame's images are made while the GPU works on this one.
                if count < len(todo):
                    ahead = pool.submit(prepare, todo[count], config, Path(folder))
                found, scores = index.search(
                    embed([tile for tile, _ in inputs]), PLACES, SEPARATION_M
                )
                # Different conditions often lead to the same places, so crops are read once.
                crops = {
                    tile: cv2.cvtColor(
                        sat.crop(lat[tile], lon[tile], config.crop_m, config.crop_m / SIZE_PX),
                        cv2.COLOR_RGB2GRAY,
                    )
                    for tile in np.unique(found[found >= 0])
                }
                for (kind, strength), (_, view), tiles, similar in zip(
                    CONDITIONS, inputs, found, scores, strict=True
                ):
                    # On a small map there may be fewer distinct places than asked for.
                    tiles, similar = tiles[tiles >= 0], similar[tiles >= 0]
                    places = pd.DataFrame(
                        {
                            "rank": np.arange(1, len(tiles) + 1),
                            "lat": lat[tiles],
                            "lon": lon[tiles],
                            "similarity": similar,
                        }
                    )
                    inputs_here = (view, [crops[t] for t in tiles])
                    tried = attempt(match, frame, inputs_here, places, config.crop_m)
                    rows += [
                        {"kind": kind, "strength": strength, **row}
                        | {"place_lat": lat[tile], "place_lon": lon[tile]}
                        for row, tile in zip(tried, tiles, strict=True)
                    ]
                # Saved only with all its conditions, so a frame is finished or not started.
                pd.DataFrame(rows).to_csv(per_attempt, index=False, float_format="%.10g")
                if count % 8 == 0:
                    left = (time.perf_counter() - start) / count * (len(todo) - count) / 60
                    print(f"frame {frame.index}, about {left:.1f} min left", flush=True)

    # Read back, so that an interrupted run and an uninterrupted one give the same numbers.
    attempts = pd.read_csv(per_attempt)
    fixes = pd.DataFrame(
        {"kind": kind, "strength": strength, **choose(by_index[number], part)}
        for (kind, strength, number), part in attempts.groupby(["kind", "strength", "frame"])
    )
    fixes_csv = out_dir / f"degraded_fixes_{name}.csv"
    fixes.to_csv(fixes_csv, index=False, float_format="%.10g")
    print(f"fixes in {fixes_csv}", flush=True)

    # Scoring. Ground truth is used from here on only.
    table = summarise(fixes, attempts, load_truth(prepared).set_index("frame"))
    folder = Path("results") if args.every == EVERY else out_dir
    out_csv = folder / f"phase4_degraded_{name}.csv"
    table.to_csv(out_csv, index=False, float_format="%.4g")
    draw(table, args.flight, out_dir / f"degraded_{name}.png")

    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    worse = table[1:]
    print(
        f"false fixes: {worse.false_fixes.sum()} in {worse.frames.sum()} degraded images, "
        f"{table.false_fixes[0]} in the same {table.frames[0]} frames as recorded"
    )
    print(f"one flight, and neighbouring frames are not independent. Summary in {out_csv}")


if __name__ == "__main__":
    main()
