"""Navigate a flight one frame at a time, as the aircraft would have to.

For every frame: measure the motion since the last one, carry the estimate forward, choose map
places to try, match them, check the fits, update the particle filter, and let the integrity
monitor judge the result. No step sees a later frame.

GPS works for the first leg and is then lost. While it works, the known positions are used for
one thing only: to measure how far off vertical the camera is mounted. Scoring starts at the
frame where GPS is lost, and the rest of the ground truth is opened only after the path is
saved.

    uv run python scripts/run_navigation.py data/raw/uav_visloc_sample 03 --alert-limit 200
    uv run python scripts/run_navigation.py data/raw/uav_visloc_sample 03 --replay

--replay needs no GPU. It answers from results already saved by run_odometry.py,
retrieve_tiles.py and locate_frames.py. Those tried only the ten retrieval candidates of each
frame, so a request for any other place gets the closest one within 150 m, or nothing. The
count of such requests is printed, because it limits what a replay can show, and no latency is
reported.
"""

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from locate_frames import attempt, choose
from smartdrone.data import flight_config
from smartdrone.data.flight_config import FlightConfig
from smartdrone.data.records import FIX_SIGMA_M, Fix, MotionReader, Odometry, Record, known
from smartdrone.data.uav_visloc import Frame, load_frames, load_truth
from smartdrone.eval.metrics import Run, evaluate
from smartdrone.fusion.calibration import Calibration, Calibrator, first_leg
from smartdrone.fusion.particle import ParticleFilter, ParticleSettings
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.integrity.monitor import Monitor, MonitorSettings, State
from smartdrone.vision.search import Candidates, Place, Search, SearchSettings, crop_reach

SUBSTITUTE_M = 150.0  # a saved crop this close still shows most of the same ground
SEGMENT_M = 5000.0  # stretches resampled for the intervals
STAGES = ("odometry", "retrieve", "search", "match", "filter", "monitor")
QUALITY = ("inliers", "matches", "similarity", "scale", "rotation_deg", "runner_up_inliers")


class Live:
    """Works everything out from the images. Needs the GPU."""

    def __init__(self, config: FlightConfig, sat: SatelliteMap, origin: LocalFrame):
        from retrieve_tiles import STRIDE_M, embed_map
        from smartdrone.vision import dinov2
        from smartdrone.vision.fix import SIZE_PX
        from smartdrone.vision.matchers import load
        from smartdrone.vision.retrieval import TileIndex, tile_corners

        self._sat, self._origin = sat, origin
        self._gsd, self._tile_m, self._crop_m = config.gsd, config.tile_m, config.crop_m
        self._frame_tile = dinov2.frame_tile
        self._matcher, self._embed = load("xfeat"), dinov2.load()
        # Describing the map happens once, before take-off, so it is not part of the latency.
        tile_gsd = config.tile_m / dinov2.TILE_PX
        mosaic = sat.mosaic(tile_gsd)
        height, width = mosaic.image.shape[:2]
        corners = tile_corners(width, height, dinov2.TILE_PX, STRIDE_M / tile_gsd)
        lat, lon = mosaic.latlon(*(corners + dinov2.TILE_PX / 2).T)
        cells = embed_map(self._embed, mosaic.image, corners)
        self._index = TileIndex(cells, np.c_[origin.to_en(lat, lon)])
        # The first call to a network also sets up the GPU; do that on the ground too.
        noise = np.random.default_rng(0).integers(0, 256, (SIZE_PX, SIZE_PX), np.uint8)
        self._matcher(noise, noise)
        self._previous = None

    def odometry(self, frame: Frame) -> Odometry:
        from smartdrone.vision.odometry import find_features, match, motion

        before, features = self._previous, find_features(frame)
        self._previous = (frame, features)
        if before is None:
            return Odometry(0.0, 0.0, (0.0, 0.0, 0.0), True)
        points0, points1 = match(before[1], features)
        gsd0, gsd1 = self._gsd(before[0]), self._gsd(frame)
        step = motion(before[0], points0, frame, points1, gsd0, gsd1=gsd1)
        if not step.ok:
            return Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)
        cov = (step.var_e, 0.0, step.var_n)
        return Odometry(step.de, step.dn, cov, True, known(step, "zoom"))

    def retrieve(self, frame: Frame) -> Candidates:
        cells = self._embed([self._frame_tile(frame, self._gsd(frame), self._tile_m)])
        # Two candidates within one reach would show the matcher the same ground.
        best, scores = self._index.search(cells, 10, crop_reach(self._crop_m))
        real = best[0] >= 0
        return Candidates(self._index.positions[best[0][real]], scores[0][real])

    def match(self, frame: Frame, places: list[Place]) -> list[dict]:
        from smartdrone.vision.fix import SIZE_PX, prepare_frame

        crop_m = self._crop_m
        gsd = crop_m / SIZE_PX
        table = pd.DataFrame([vars(place) for place in places])
        table["lat"], table["lon"] = self._origin.to_latlon(table.e.to_numpy(), table.n.to_numpy())
        crops = [self._sat.crop(row.lat, row.lon, crop_m, gsd) for row in table.itertuples()]
        crops = [cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) for crop in crops]
        prepared = prepare_frame(frame, self._gsd(frame), crop_m)
        rows = attempt(self._matcher, frame, (prepared, crops), table, crop_m)
        return [row | {"kind": place.kind} for row, place in zip(rows, places, strict=True)]


class Replay:
    """Answers from saved results. Only frames whose places have been matched can be replayed."""

    def __init__(self, flight: str, origin: LocalFrame):
        steps = pd.read_csv(f"outputs/phase2/odometry_{flight}.csv").set_index("frame")
        places = pd.read_csv(f"outputs/phase1/retrieval_{flight}.csv")
        tried = pd.read_csv(f"outputs/phase1/fix_attempts_{flight}.csv")
        saved = tried.merge(places[["frame", "rank", "lat", "lon"]], on=["frame", "rank"])
        saved["e"], saved["n"] = origin.to_en(saved.lat.to_numpy(), saved.lon.to_numpy())
        self._steps, self._saved = steps, dict(list(saved.groupby("frame")))
        self.asked = Counter()  # (kind, how it was answered) -> requests

    def __contains__(self, frame: Frame) -> bool:
        return frame.index in self._saved and frame.index in self._steps.index

    def odometry(self, frame: Frame) -> Odometry:
        row = self._steps.loc[frame.index]
        if not row.ok:
            return Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)
        cov = (float(row.var_e), 0.0, float(row.var_n))
        return Odometry(float(row.de), float(row.dn), cov, True, known(row, "zoom"))

    def retrieve(self, frame: Frame) -> Candidates:
        rows = self._saved[frame.index].sort_values("rank")
        return Candidates(rows[["e", "n"]].to_numpy(), rows.similarity.to_numpy())

    def match(self, frame: Frame, places: list[Place]) -> list[dict]:
        rows, answers = self._saved[frame.index], []
        for place in places:
            gap = np.hypot(rows.e - place.e, rows.n - place.n).to_numpy()
            closest = int(gap.argmin())
            if gap[closest] > SUBSTITUTE_M:
                self.asked[place.kind, "never matched"] += 1
                continue
            self.asked[place.kind, "same" if gap[closest] < 1 else "substituted"] += 1
            answers.append(rows.iloc[closest].to_dict() | {"kind": place.kind})
        return answers


def pick_fix(frame: Frame, attempts: list[dict], origin: LocalFrame) -> tuple[Fix | None, str]:
    """(the fix for this frame, the kind of place it came from), or (None, "")."""
    if not attempts:
        return None, ""
    table = pd.DataFrame(attempts)
    best = choose(frame, table)
    if not best["accepted"]:
        return None, ""
    e, n = origin.to_en(best["lat"], best["lon"])
    quality = {name: float(best[name]) for name in QUALITY if np.isfinite(best[name])}
    quality["ratio"] = quality["inliers"] / max(quality.pop("matches"), 1)
    came_from = table.sort_values(["accepted", "inliers"], ascending=False).kind.iloc[0]
    return Fix(float(e), float(n), (FIX_SIGMA_M**2, 0.0, FIX_SIGMA_M**2), quality), came_from


def navigate(
    flight: str,
    frames: list[Frame],
    front,
    origin: LocalFrame,
    area_m2: float,
    settings: MonitorSettings,
    gps_en: list[np.ndarray],
    reach_m: float = SearchSettings.reach_m,
) -> tuple[pd.DataFrame, pd.DataFrame, Calibration | None]:
    """(path, details, camera mounting), the first two with one row per frame.

    front is a Live or a Replay. gps_en holds the known positions of the first frames, up to
    where GPS is lost. With none, the camera is taken to be mounted exactly vertical. reach_m
    must belong to the crops that front uses, see search.crop_reach.
    """
    navigator, calibrator = ParticleFilter(area_m2), Calibrator() if gps_en else None
    search, monitor = Search(SearchSettings(reach_m=reach_m)), Monitor(settings)
    motion = MotionReader(ParticleSettings().missing_sigma_mps)
    position, level, state, found = np.full(2, np.nan), np.inf, State.LOST, False
    path, details = [], []

    for number, frame in enumerate(frames):
        spent = dict.fromkeys(STAGES, 0.0)

        def timed(stage: str, work: Callable, *inputs, spent=spent, **named):
            start = time.perf_counter()
            result = work(*inputs, **named)
            spent[stage] += time.perf_counter() - start
            return result

        step = timed("odometry", front.odometry, frame)
        record = Record(flight, frame.index, frame.t, step, None, frame.height_m, frame.phi1_deg)
        moved, cov, _ = motion.step(record)
        sensed = {"variance": np.diag(cov), "heading_deg": record.heading_deg, "zoom": step.zoom}
        # Where the aircraft should be now, before looking at the map. How far off that may be
        # comes from the monitor, so the search covers all that the monitor would allow.
        ahead, growth = monitor.ahead(moved, step.ok, **sensed)
        expected, reach = position + ahead, level + growth

        def retrieve(frame=frame, timed=timed) -> Candidates:
            return timed("retrieve", front.retrieve, frame)

        places = timed("search", search.places, expected, reach, state, found, retrieve)
        spent["search"] -= spent["retrieve"]  # it was called from inside

        def find(frame=frame, places=places) -> tuple[Fix | None, str]:
            return pick_fix(frame, front.match(frame, places), origin)

        fix, source = timed("match", find)
        found, record = fix is not None, replace(record, fix=fix)
        if calibrator is not None:
            known = gps_en[number] if number < len(gps_en) else None
            record = calibrator.step(record, known)
        position, radius = timed("filter", navigator.step, record)
        report = timed(
            "monitor",
            monitor.step,
            position,
            radius,
            moved,
            step.ok,
            found,
            (record.fix.e, record.fix.n) if found else None,
            **sensed,
            rotation_deg=record.fix.quality.get("rotation_deg") if found else None,
            scale=record.fix.quality.get("scale") if found else None,
        )
        level, state = report.level_m, report.state

        path.append((frame.index, frame.t, *position, level, state, report.reason))
        kinds = Counter(place.kind for place in places)
        row = {"frame": frame.index, "places": len(places), "fix_from": source}
        row |= {kind: kinds[kind] for kind in ("near", "distant", "wide")}
        details.append(row | {f"{stage}_ms": 1000 * spent[stage] for stage in STAGES})

    table = pd.DataFrame(path, columns=["frame", "t", "e", "n", "pl_m", "state", "reason"])
    lat, lon = origin.to_latlon(table.pop("e").to_numpy(), table.pop("n").to_numpy())
    table.insert(2, "lat", lat)
    table.insert(3, "lon", lon)
    mounting = calibrator.calibration if calibrator else None
    return table.replace([np.inf, -np.inf], np.nan), pd.DataFrame(details), mounting


def tally(values: pd.Series) -> str:
    return ", ".join(f"{value} {count}" for value, count in values.value_counts().items())


def score(path: pd.DataFrame, truth: pd.DataFrame, first: int) -> tuple[pd.DataFrame, np.ndarray]:
    """(metrics table, position error per frame), from row `first` on, where GPS was lost.

    truth has the same frames as path.
    """
    local = LocalFrame(truth.lat.iloc[0], truth.lon.iloc[0])
    true_e, true_n = local.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    given = path.lat.notna().to_numpy()
    error = np.full(len(path), np.nan)
    e, n = local.to_en(path.lat[given].to_numpy(), path.lon[given].to_numpy())
    error[given] = np.hypot(e - true_e[given], n - true_n[given])
    flown = np.r_[0.0, np.cumsum(np.hypot(np.diff(true_e), np.diff(true_n)))]
    level = path.pl_m.fillna(np.inf).to_numpy()
    run = Run(*(values[first:] for values in (error, level, path.t.to_numpy(), flown)))
    return evaluate([run], segment_m=SEGMENT_M), run.error_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--frames", type=int, help="stop after this many frames (trial runs)")
    parser.add_argument(
        "--alert-limit", type=float, default=100.0, help="metres; above it the state is LOST"
    )
    parser.add_argument(
        "--growth",
        choices=("flat", "terms", "terms_root", "terms_ground"),
        default="terms_ground",
        help="how the monitor lets odometry error grow (see integrity/monitor.py)",
    )
    parser.add_argument(
        "--gps-frames",
        type=int,
        help="leading frames with GPS, used to calibrate (default: the first leg; 0: none)",
    )
    parser.add_argument("--replay", action="store_true", help="use saved matches, not the GPU")
    args = parser.parse_args()

    flight_dir = args.dataset / args.flight
    prepared = Path("data/processed") / args.flight
    config = flight_config.load(args.flight)
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone"))
    whole = len(frames)
    gps = args.gps_frames
    if gps is None:
        gps = first_leg(frame.phi1_deg for frame in frames)
    out_dir = Path("outputs/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{args.flight}.tif") as sat,
    ):
        west, south, east, north = sat.bounds
        # The middle of the map: a fixed point that says nothing about where the flight was.
        origin = LocalFrame((south + north) / 2, (west + east) / 2)
        low, high = np.array(origin.to_en(south, west)), np.array(origin.to_en(north, east))
        if args.replay:
            cv2.setNumThreads(2)
            front = Replay(args.flight, origin)
            # Up to the first frame that was never matched: a gap would look like a blackout.
            ready = [frame in front for frame in frames] + [False]
            frames = frames[: ready.index(False)]
        else:
            front = Live(config, sat, origin)
        frames = frames[: args.frames]
        # These positions stand for GPS before it is lost. None after that may be used.
        known = load_truth(prepared).set_index("frame").loc[[f.index for f in frames[:gps]]]
        gps_en = list(np.c_[origin.to_en(known.lat.to_numpy(), known.lon.to_numpy())])
        settings = MonitorSettings(alert_limit_m=args.alert_limit, growth=args.growth)
        reach_m = crop_reach(config.crop_m)
        area_m2 = float(np.prod(high - low))
        path, details, mounting = navigate(
            args.flight, frames, front, origin, area_m2, settings, gps_en, reach_m
        )

    name = "navigation_replay" if args.replay else "navigation"
    # Only a run over the whole flight counts as a result. The name says what was not default.
    full = len(frames) == whole
    suffix = "" if len(frames) == whole else "_trial"
    if args.alert_limit != parser.get_default("alert_limit"):
        suffix += f"_al{args.alert_limit:.0f}"
    # The test flights were flown with terms_root, and their files carry no mark for it.
    if args.growth != "terms_root":
        suffix += f"_{args.growth}"
    if args.gps_frames is not None:
        suffix += f"_gps{gps}"
    out = out_dir / f"{name}_{args.flight}{suffix}.csv"
    path.to_csv(out, index=False, float_format="%.9g")
    timings = [f"{stage}_ms" for stage in STAGES]
    if args.replay:
        details = details.drop(columns=timings)
    details_csv = out_dir / f"{name}_details_{args.flight}{suffix}.csv"
    details.to_csv(details_csv, index=False, float_format="%.4g")

    if args.replay:
        print("REPLAY of saved matches: shows the logic working, not a navigation result")
    print(f"{len(frames)} of {whole} frames; states: {tally(path.state)}")
    print(f"places tried per frame: mean {details.places.mean():.1f}, most {details.places.max()}")
    print(f"fixes by kind of place: {tally(details.fix_from[details.fix_from != ''])}")
    if args.replay:
        for (kind, answer), count in sorted(front.asked.items()):
            print(f"  asked for a {kind} place, {answer}: {count}")

    if mounting:
        text = json.dumps({"gps_frames": gps} | asdict(mounting), indent=2)
        (out_dir / f"{name}_calibration_{args.flight}{suffix}.json").write_text(text + "\n")
        print(f"fixes land {mounting.ahead_m:.1f} m ahead and {mounting.right_m:.1f} m right")
    if len(frames) <= gps:
        print(f"nothing to score: GPS is only lost at frame {gps}. Path in {out}")
        return

    # Scoring. The rest of the ground truth is used from here on only.
    truth = load_truth(prepared).set_index("frame").loc[path.frame].reset_index()
    metrics, error = score(path, truth, gps)
    quarters = np.nanquantile(error, [0.5, 0.9]) if np.isfinite(error).any() else [np.nan] * 2
    print(f"scored from frame {gps} on, where GPS is lost")
    print(f"error: median {quarters[0]:.1f} m, 90th percentile {quarters[1]:.1f} m")
    print(metrics.set_index("alert_limit_m").T.to_string(float_format=lambda v: f"{round(v, 2):g}"))
    folder = Path("results") if full and not args.replay else out_dir
    metrics.insert(0, "first_frame", gps)
    metrics.insert(1, "median_error_m", quarters[0])
    metrics.insert(2, "p90_error_m", quarters[1])
    metrics.insert(3, "max_error_m", np.nanmax(error) if np.isfinite(error).any() else np.nan)
    stem = f"phase2_{name}_{args.flight}{suffix}"
    metrics.to_csv(folder / f"{stem}.csv", index=False, float_format="%.4g")

    if not args.replay:
        spent = details[timings].assign(total_ms=details[timings].sum(axis=1))
        # A stage that did not run for a frame says nothing about how long it takes.
        latency = spent.where(spent > 0).quantile([0.5, 0.95, 0.99]).T
        latency.columns = ["p50_ms", "p95_ms", "p99_ms"]
        latency.insert(0, "frames", (spent > 0).sum())
        latency.to_csv(folder / f"{stem}_latency.csv", index_label="stage", float_format="%.4g")
        print(latency.round(1).to_string())
    print(f"path in {out}, metrics in {folder / f'{stem}.csv'}")


if __name__ == "__main__":
    main()
