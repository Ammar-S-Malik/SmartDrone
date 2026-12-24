"""Is the radius both filters claim an honest one, and does modelling a shared fix error help?

The radius that should hold the true position 99% of the time must miss it in 1% of the frames.
Misses in more frames mean the filter is surer than it should be. The suspected cause: fixes
near each other are wrong in the same direction, but the filter takes each as new evidence.

This prints, for one flight,

    1. how alike the errors of fixes are, against the distance flown between them,
    2. how many misses are left if the same errors are dealt out to the frames in random order,
       which removes the likeness and changes nothing else,
    3. error and coverage of both filters with the shared fix offset switched off and on.

It uses the true positions throughout, so it is a check and never part of navigation.
--synthetic does part 3 on invented flights whose fixes share an error by construction. It also
tries the simpler remedy: no offset, but each fix's variance raised by the number of fixes that
it shares its error with.

    uv run python scripts/check_filter_honesty.py --synthetic 12
    uv run python scripts/check_filter_honesty.py data/raw/uav_visloc_sample 03
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from run_fusion import SYNTHETIC_AREA_M2, synthetic_flight
from smartdrone.data.records import MotionReader, Record, read_records, sharp_turns
from smartdrone.data.uav_visloc import load_truth
from smartdrone.fusion.calibration import Calibration, apply
from smartdrone.fusion.kalman import KalmanFilter, KalmanSettings
from smartdrone.fusion.particle import ParticleFilter, ParticleSettings
from smartdrone.fusion.settings import SHARED_OFFSET_M
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap

SHARES = (0.5, 0.9, 0.99)
ALERT_LIMIT_M = 50.0
LAGS = (1, 2, 3, 5, 8, 12, 20, 40)  # frames
FALSE_FIX_M = 60.0  # what run_stress.py counts as false on invented flights
SCATTER_M = 5.0  # invented: error of one fix alone, per axis

Track = tuple[np.ndarray, np.ndarray]  # position error and a radius for each of SHARES


def track(navigator, records: list[Record], truth: np.ndarray) -> Track:
    errors, radii = [], []
    for record, true in zip(records, truth, strict=True):
        position, _ = navigator.step(record)
        errors.append(np.hypot(*(position - true)))
        radii.append([navigator.radius(share) for share in SHARES])
    return np.array(errors), np.array(radii)


def filters(area_m2: float, seed: int, **offset: float) -> dict[str, Callable]:
    return {
        "kalman": lambda: KalmanFilter(KalmanSettings(**offset)),
        "particle": lambda: ParticleFilter(area_m2, seed=seed, settings=ParticleSettings(**offset)),
    }


def score(tracks: list[Track]) -> dict[str, float]:
    error = np.concatenate([error for error, _ in tracks])
    radii = np.concatenate([radii for _, radii in tracks])
    seen = np.isfinite(error)  # no position is claimed before the first fix
    error, radii = error[seen], radii[seen]
    usable = radii[:, -1] <= ALERT_LIMIT_M
    return (
        {"frames": len(error), "median_m": np.median(error), "p90_m": np.quantile(error, 0.9)}
        | {
            f"inside_{100 * share:.0f}_pct": 100 * (error <= radii[:, k]).mean()
            for k, share in enumerate(SHARES)
        }
        | {
            "median_radius_m": np.median(radii[:, -1]),
            "hmi_pct": 100 * ((error > ALERT_LIMIT_M) & usable).mean(),
            "available_pct": 100 * usable.mean(),
        }
    )


def shared_error(truth: np.ndarray, sigma_m: float, distance_m: float, rng) -> np.ndarray:
    """An invented error per frame that fades with distance and is replaced by new error."""
    kept = np.exp(-np.hypot(*np.diff(truth, axis=0).T) / distance_m)
    error = rng.normal(0, sigma_m, truth.shape)
    for k, left in enumerate(kept, start=1):
        error[k] = left * error[k - 1] + np.sqrt(1 - left**2) * error[k]
    return error


def raised(records: list[Record], sigma_m: float, distance_m: float) -> list[Record]:
    """The simpler remedy: records whose fixes have a larger variance and no offset.

    The mean of many equally likened values has the variance of one, times 1 + 2 * (the sum of
    its likeness to all earlier ones), divided by their number. Raising each variance by that
    factor makes a filter that averages them as if independent end up with the right spread.
    """
    motion, likeness, out = MotionReader(0.0), 0.0, []
    for record in records:
        step, _, _ = motion.step(record)
        likeness *= np.exp(-np.hypot(*step) / distance_m)
        if record.fix is not None:
            extra = sigma_m**2 * (1 + 2 * likeness)
            east, both, north = record.fix.cov
            fix = replace(record.fix, cov=(east + extra, both, north + extra))
            record, likeness = replace(record, fix=fix), likeness + 1
        out.append(record)
    return out


def invented(
    number: int, sigma_m: float, distance_m: float, false_fixes: bool
) -> tuple[list[Record], np.ndarray]:
    """A flight of run_fusion.py with new errors for its right fixes, and maybe no false ones."""
    rng = np.random.default_rng([7, number])
    records, truth = synthetic_flight(rng)
    errors = shared_error(truth, sigma_m, distance_m, rng)
    errors = errors + rng.normal(0, SCATTER_M, truth.shape)
    for k, record in enumerate(records):
        if record.fix is None:
            continue
        e, n = record.fix.e, record.fix.n
        if np.hypot(*(truth[k] - (e, n))) <= FALSE_FIX_M:
            e, n = map(float, truth[k] + errors[k])
        elif not false_fixes:
            records[k] = replace(record, fix=None)
            continue
        cov = (SCATTER_M**2, 0.0, SCATTER_M**2)
        records[k] = replace(record, fix=replace(record.fix, e=e, n=n, cov=cov))
    return records, truth


def synthetic(count: int, seed: int) -> pd.DataFrame:
    sigma, distance = SHARED_OFFSET_M, ParticleSettings().offset_distance_m
    worlds = {  # what fixes really share: metres, distance over which it fades; any false fixes?
        "nothing": (0.0, distance, False),
        "as assumed": (sigma, distance, False),
        "fades sooner": (sigma, distance / 3, False),
        "fades later": (sigma, distance * 3, False),
        "twice as large": (2 * sigma, distance, False),
        "as assumed + false fixes": (sigma, distance, True),
    }
    rows = []
    for world, truly in worlds.items():
        flights = [invented(number, *truly) for number in range(count)]
        for remedy in ("off", "offset", "raised variance"):
            offset = {"offset_sigma_m": sigma} if remedy == "offset" else {}
            for name, make in filters(SYNTHETIC_AREA_M2, seed, **offset).items():
                tracks = [
                    track(
                        make(),
                        raised(records, sigma, distance) if "raised" in remedy else records,
                        truth,
                    )
                    for records, truth in flights
                ]
                rows.append(
                    {"fixes_share": world, "filter": name, "remedy": remedy} | score(tracks)
                )
    return pd.DataFrame(rows)


def likeness(errors: np.ndarray, legs: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """Mean product of the errors of two fixes on one leg, as a share of the mean square."""
    size = np.nanmean(errors**2)
    rows = []
    for lag in LAGS:
        product = (errors[lag:] * errors[:-lag]).mean(axis=1)
        pairs = (legs[lag:] == legs[:-lag]) & np.isfinite(product)
        if pairs.sum() < 20:
            continue
        flown = np.median(np.hypot(*(truth[lag:] - truth[:-lag])[pairs].T))
        rows.append(
            {
                "frames_apart": lag,
                "metres_apart": flown,
                "pairs": int(pairs.sum()),
                "likeness": product[pairs].mean() / size,
            }
        )
    return pd.DataFrame(rows)


def shuffled(records: list[Record], errors: np.ndarray, truth: np.ndarray, first: int, rng):
    """The records with the errors of all fixes from frame `first` on in random order."""
    fixed = np.array([k for k, r in enumerate(records) if r.fix is not None and k >= first])
    out = list(records)
    for k, source in zip(fixed, rng.permutation(fixed), strict=True):
        e, n = map(float, truth[k] + errors[source])
        out[k] = replace(out[k], fix=replace(out[k].fix, e=e, n=n))
    return out


def real(dataset: Path, flight: str, seed: int) -> pd.DataFrame:
    folder = Path("outputs/phase2")
    records = read_records(folder / f"records_{flight}.jsonl")
    origin = json.loads((folder / f"origin_{flight}.json").read_text(encoding="utf-8"))
    origin = LocalFrame(origin["lat"], origin["lon"])
    details = json.loads((folder / f"calibration_{flight}.json").read_text(encoding="utf-8"))
    first = details.pop("gps_frames")
    table = load_truth(Path("data/processed") / flight).set_index("frame")
    table = table.loc[[record.frame for record in records]]
    truth = np.c_[origin.to_en(table.lat.to_numpy(), table.lon.to_numpy())]
    with SatelliteMap(dataset / flight / f"satellite{flight}.tif") as sat:
        west, south, east, north = sat.bounds
    area_m2 = float(np.prod(np.subtract(origin.to_en(north, east), origin.to_en(south, west))))

    # Records from the GPS stretch are stored uncorrected, so the correction is applied here.
    calibration = Calibration(**details)
    corrected = [apply(r, calibration) for r in records[:first]] + records[first:]
    errors = np.array([(r.fix.e, r.fix.n) if r.fix else (np.nan, np.nan) for r in corrected])
    errors -= truth
    legs = np.cumsum(sharp_turns(record.heading_deg for record in records))
    judged = np.arange(len(records)) >= first
    for title, part in (("while GPS worked", ~judged), ("after GPS was lost", judged)):
        rms = np.sqrt(np.nanmean(errors[part] ** 2))
        print(f"\n1. errors of fixes {title}: {rms:.1f} m per axis")
        print(
            likeness(errors[part], legs[part], truth[part]).to_string(
                index=False, float_format="%.2f"
            )
        )

    rows = []
    for case, offset in (
        ("as flown", 0.0),
        ("errors shuffled", 0.0),
        ("as flown", SHARED_OFFSET_M),
    ):
        rng = np.random.default_rng(seed)
        used = shuffled(records, errors, truth, first, rng) if "shuffled" in case else records
        for name, make in filters(area_m2, seed, offset_sigma_m=offset).items():
            error, radii = track(make(), used, truth)
            row = {"fixes": case, "filter": name, "remedy": "offset" if offset else "off"}
            rows.append(row | score([(error[first:], radii[first:])]))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("flight", nargs="?")
    parser.add_argument("--synthetic", type=int, metavar="N", help="use N invented flights")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.synthetic:
        print(f"{args.synthetic} INVENTED flights per row: they compare remedies, nothing more")
        table, name = synthetic(args.synthetic, args.seed), "synthetic"
    elif args.dataset and args.flight:
        table, name = real(args.dataset, args.flight, args.seed), args.flight
        print("\n2. and 3. frames after GPS was lost")
    else:
        parser.error("give a dataset and a flight, or --synthetic N")
    print(table.to_string(index=False, float_format="%.1f"))
    print(f"hmi and available are for an alert limit of {ALERT_LIMIT_M:.0f} m")
    out = Path("results") / f"phase2_filter_honesty_{name}.csv"
    table.to_csv(out, index=False, float_format="%.4g")
    print(f"table in {out}")


if __name__ == "__main__":
    main()
