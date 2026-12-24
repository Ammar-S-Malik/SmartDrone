"""Phase 3: train and check the model that says how likely a map fix is to be false.

With separate flights for training and testing:

    uv run python scripts/train_false_fix.py --train x02 03 --test x01

With one flight only, as a development check that splits it into legs. Its numbers say that
the code works, not how the model does on a new flight:

    uv run python scripts/train_false_fix.py --one-flight 03

Ground truth supplies the labels: a fix over 30 m from the true position is false. Every fit
counts, including those the fixed limits in verify.py refuse, because accepted false fits alone
are too rare to learn from.

--one-flight reads the per-frame rows saved by match_true_location.py, match_wrong_location.py
and locate_frames.py, where half the places were chosen to be wrong at random. Those are easy to
tell apart. The mistakes that matter are the ones the search itself offers, so --train and --test
use every place that locate_frames.py tried (see `picks`), with the features measure_fits.py
measured for them, and for ALIKED the comparisons of cross_check_fixes.py. Then the question is
asked twice: over all fits, and over the fixes the navigator would really have been given. Only
the second counts in flight. Each score stands next to that of a constant: always answering with
the share that was false in training.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_truth
from smartdrone.geo.camera import tilt_offset
from smartdrone.geo.frames import LocalFrame
from smartdrone.integrity.calibration import (
    brier_score,
    gain_interval,
    log_loss,
    reliability,
    reliability_plot,
)
from smartdrone.integrity.false_fix import LIMITS, train
from smartdrone.integrity.features import summary_features

FALSE_FIX_M = 30.0
NEAR_M = 100.0  # fits this close are at the right place, and show the fixed camera offset
ELSEWHERE_M = 100.0  # as in locate_frames.py: a fit further away than this is a rival place
BLUNDER_M = 100.0  # a false fix this far off is the wrong place, not the right one measured badly
UNSEEN_M = 450.0  # a crop centred this far from the frame shows none of its ground
MIN_EACH = 20  # true and false fits needed on both sides of the split
TURN_DEG = 45.0  # a heading change that starts a new leg
ROWS = Path("outputs/phase1")
COLUMNS = ["frame", "matcher", "source", "accepted", "matches", "inliers", "scale", "rotation_deg"]
FEATURES = (
    "log_inliers",
    "inlier_ratio",
    "log_scale_error",
    "rotation_error_deg",
    "margin",
    "reprojection_px",
    "coverage",
    "log_sharpness",
    "log_contrast",
)
SENSORS = ["frame", "leg", "lat", "lon", "phi1", "height_m", "omega", "kappa"]


def leg_numbers(heading_deg: np.ndarray) -> np.ndarray:
    turn = np.abs((np.diff(heading_deg) + 180) % 360 - 180)
    return np.r_[0, np.cumsum(turn > TURN_DEG)]


def load_sensors(flight: str) -> pd.DataFrame:
    """Sensor values, true position and leg number of every frame."""
    prepared = Path("data/processed") / flight
    sensors = pd.read_csv(prepared / "frames.csv").merge(load_truth(prepared), on="frame")
    return sensors.assign(leg=leg_numbers(sensors.phi1.to_numpy()))


def seen_from_aircraft(lat, lon, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Metres ahead and to the right of the aircraft at which each fit landed."""
    local = LocalFrame(rows.lat.iloc[0], rows.lon.iloc[0])
    east, north = np.subtract(
        local.to_en(np.asarray(lat, float), np.asarray(lon, float)),
        local.to_en(rows.lat.to_numpy(), rows.lon.to_numpy()),
    )
    heading = np.radians(rows.phi1.to_numpy())
    return (
        east * np.sin(heading) + north * np.cos(heading),
        east * np.cos(heading) - north * np.sin(heading),
    )


# --- One flight, split by leg -------------------------------------------------------------------


def gather(flight: str) -> pd.DataFrame:
    """Every fit saved for one flight, with its tilt-corrected error in metres."""
    sensors = load_sensors(flight)
    right_place = pd.read_csv(ROWS / f"true_location_{flight}.csv").assign(source="true place")
    wrong_place = pd.read_csv(ROWS / f"wrong_location_{flight}.csv").assign(source="random place")
    # These were matched to ground at least 750 m away, so whatever they say is false.
    wrong_place = wrong_place.assign(ahead_m=np.inf, right_m=np.inf)
    parts = [right_place, wrong_place]
    if (ROWS / f"fixes_{flight}.csv").exists():  # written last, so the attempts are complete
        found = pd.read_csv(ROWS / f"fix_attempts_{flight}.csv")
        found = found.merge(sensors[["frame", "lat", "lon", "phi1"]], on="frame")
        ahead, right = seen_from_aircraft(found.image_lat, found.image_lon, found)
        found = found.assign(ahead_m=ahead, right_m=right)
        parts.append(found.assign(source="retrieved place", matcher="xfeat"))

    rows = pd.concat([part[[*COLUMNS, "ahead_m", "right_m"]] for part in parts])
    rows = rows[rows["scale"].notna()]  # without a fit there is no fix to judge
    rows = rows.merge(sensors[["frame", "leg", "height_m", "omega", "kappa"]], on="frame")
    ahead, right = tilt_offset(rows.height_m, rows.omega, rows.kappa)
    return rows.assign(flight=flight, ahead_m=rows.ahead_m - ahead, right_m=rows.right_m - right)


def label(training: pd.DataFrame, testing: pd.DataFrame) -> tuple[float, float]:
    """Mark false fixes in both tables. Returns the camera offset that was removed.

    The camera looks a fixed distance ahead even after the tilt correction. Left in, it pushes
    some right matches past 30 m. It is measured on the training rows only.
    """
    near = training[np.hypot(training.ahead_m, training.right_m) < NEAR_M]
    offset = float(near.ahead_m.median()), float(near.right_m.median())
    for rows in (training, testing):
        error = np.hypot(rows.ahead_m - offset[0], rows.right_m - offset[1])
        rows["is_false"] = error > FALSE_FIX_M
    return offset


def usable_features(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Features measured for every row.

    One that only some sources have would give the answer away: here the source of a row
    nearly decides whether it is false.
    """
    found = summary_features(rows.inliers, rows.matches, rows["scale"], rows.rotation_deg)
    found = {name: np.broadcast_to(value, len(rows)) for name, value in found.items()}
    return {name: value for name, value in found.items() if np.isfinite(value).all()}


def one_flight(flight: str) -> None:
    rows = gather(flight)
    # The first half against the second: alternate legs would share ground at their edges.
    half = (rows.leg.max() + 1) // 2
    if half == 0:
        raise SystemExit(f"flight {flight} has one leg, so it cannot be split")
    training, testing = rows[rows.leg < half].copy(), rows[rows.leg >= half].copy()
    note = f"Development check: one flight ({flight}), split by leg"
    ahead, right = label(training, testing)
    print(note)
    print(f"camera offset removed: {ahead:.1f} m ahead, {right:.1f} m right")
    both = pd.concat([training.assign(part="train"), testing.assign(part="test")])
    counts = both.groupby(["matcher", "source", "part"]).is_false.agg(fits="size", false="sum")
    print(counts.unstack("part", fill_value=0).to_string())

    out_dir = Path("outputs/phase3") / f"false_fix_dev_check_{flight}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, tables = [], {}
    # One model per matcher, because 30 inliers mean different things to different matchers.
    for matcher in both.matcher.unique():
        fit, judge = training[training.matcher == matcher], testing[testing.matcher == matcher]
        fewest = min(
            n for rows in (fit, judge) for n in (rows.is_false.sum(), (~rows.is_false).sum())
        )
        if fewest < MIN_EACH:
            print(f"\n{matcher}: not trained, only {fewest} true or false fits on one side")
            continue
        usable = usable_features(pd.concat([fit, judge]))
        features = {key: value[: len(fit)] for key, value in usable.items()}
        source = f"{matcher}, flight {flight}, legs 1 to {half} only (development check)"
        model = train(features, fit.is_false.to_numpy(), trained_on=source)
        model.save(out_dir / f"{matcher}.json")
        p = model.probability({key: value[len(fit) :] for key, value in usable.items()})
        happened = judge.is_false.to_numpy()
        tables[matcher] = reliability(p, happened)
        guess = np.full(len(judge), fit.is_false.mean())
        slipped = happened & judge.accepted.to_numpy(bool)
        summary.append(
            {
                "matcher": matcher,
                "test_fits": len(judge),
                "test_false": int(happened.sum()),
                "brier": brier_score(p, happened),
                "brier_constant": brier_score(guess, happened),
                "log_loss": log_loss(p, happened),
                "log_loss_constant": log_loss(guess, happened),
                "false_called_true": int((happened & (p < 0.5)).sum()),
                "true_called_false": int((~happened & (p >= 0.5)).sum()),
                # What the fixed limits let through, and what the model says of those.
                "accepted_false": int(slipped.sum()),
                "accepted_false_lowest_p": p[slipped].min() if slipped.any() else np.nan,
            }
        )
        print(f"\n{matcher}: evidence of being false, per standard deviation of the feature")
        for key, weight in zip(model.names, model.weights, strict=True):
            print(f"  {key:20s} {weight:+.2f}")
    if not summary:
        raise SystemExit("no matcher has enough true and false fits to train on")

    table = pd.DataFrame(summary)
    table.to_csv(out_dir / "summary.csv", index=False, float_format="%.4g")
    subtitle = f"{note}. Numbers are fixes per point; the dashed line is perfect calibration."
    reliability_plot(tables, out_dir / "reliability.png", "False-fix probability check", subtitle)
    print("\n" + table.set_index("matcher").T.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"models, summary and picture in {out_dir}")


# --- Separate flights ---------------------------------------------------------------------------


def picks(attempts: pd.DataFrame) -> pd.DataFrame:
    """Every fit of a flight, in the order the navigator would have chosen them.

    attempts has one row per place tried. A frame's first pick is the fix it really got. The
    second is what it would have got had the search not offered that place, and so on. That is
    where the mistakes come from: a search that finds the right place nearly every time makes
    almost none of its own. rival_inliers is the most inliers at any other place still on the
    list, exactly as locate_frames.py records it for a real fix.
    """
    found = []
    for _, tried in attempts.groupby("frame"):
        ranked = tried.sort_values(["accepted", "inliers"], ascending=False, kind="stable")
        for i in range(len(ranked)):
            best, others = ranked.iloc[i], ranked.iloc[i + 1 :]
            if not np.isfinite(best["scale"]):
                continue  # no position, so nothing the filter could be given
            if best.accepted:
                # Neighbouring crops can find the same place; only other places are rivals.
                east, north = LocalFrame(best.image_lat, best.image_lon).to_en(
                    others.image_lat.to_numpy(), others.image_lon.to_numpy()
                )
                others = others[~(np.hypot(east, north) <= ELSEWHERE_M)]
            rival = others.inliers.max() if len(others) else np.nan
            found.append(best.to_dict() | {"order": i + 1, "rival_inliers": rival})
    return pd.DataFrame(found)


def mark(rows: pd.DataFrame, lat: str, lon: str, sensors: pd.DataFrame) -> pd.DataFrame:
    """rows with the leg, and the error of the position in columns lat and lon.

    The camera's fixed offset is measured and removed as the navigator does it, from the fixes
    of the first leg, while GPS still works.
    """
    rows = rows.merge(sensors[SENSORS], on="frame")
    ahead, right = seen_from_aircraft(rows[lat], rows[lon], rows)
    tilt_ahead, tilt_right = tilt_offset(rows.height_m, rows.omega, rows.kappa)
    ahead, right = ahead - tilt_ahead, right - tilt_right
    gps = rows.accepted.astype(bool) & (rows.leg == 0) & (rows.order == 1)
    error = np.hypot(ahead - ahead[gps].median(), right - right[gps].median())
    return rows.assign(error_m=error, is_false=error > FALSE_FIX_M)


def xfeat_fits(flight: str) -> pd.DataFrame:
    """XFeat's fits at every place retrieval offered, with features and labels."""
    sensors = load_sensors(flight)
    sensors["height_m"] -= flight_config.load(flight).ground_m
    rows = picks(pd.read_csv(ROWS / f"fix_attempts_{flight}.csv"))
    measured = pd.read_csv(ROWS / f"fit_features_{flight}.csv").drop(columns="margin")
    rows = rows.merge(measured, on=["frame", "rank"], validate="one_to_one")
    margin = summary_features(
        rows.inliers, rows.matches, rows["scale"], rows.rotation_deg, rows.rival_inliers
    )["margin"]
    return mark(rows.assign(margin=margin), "image_lat", "image_lon", sensors)


def aliked_fits(flight: str) -> pd.DataFrame | None:
    """ALIKED's fits at the place XFeat chose and at the best other one, or None if not run."""
    suffixes = [s for s in ("", "_trial") if (ROWS / f"cross_check_{flight}{s}.csv").exists()]
    if not suffixes:
        return None
    rows = pd.read_csv(ROWS / f"cross_check_{flight}{suffixes[0]}.csv")
    measured = pd.read_csv(ROWS / f"cross_check_features_{flight}{suffixes[0]}.csv")
    rows = rows.merge(measured, on=["frame", "candidate"], validate="one_to_one")
    rows = rows[rows.inlier_ratio.notna()]  # without a fit there is no fix to judge
    rows = rows.assign(order=np.where(rows.candidate == "winner", 1, 2))
    sensors = load_sensors(flight)
    sensors["height_m"] -= flight_config.load(flight).ground_m
    rows = mark(rows, "lat_aliked", "lon_aliked", sensors)
    # The positions of refused fits were not saved. Where the crop showed none of the frame's
    # ground they are false whatever they were; elsewhere we cannot tell, so they are left out.
    crops = pd.read_csv(ROWS / f"retrieval_{flight}.csv")[["frame", "rank", "lat", "lon"]]
    rows = rows.merge(crops, on=["frame", "rank"], suffixes=("", "_crop"))
    away = np.hypot(*seen_from_aircraft(rows.lat_crop, rows.lon_crop, rows))
    unseen = rows.error_m.isna() & (away > UNSEEN_M)
    rows["is_false"] |= unseen
    return rows[rows.error_m.notna() | unseen].reset_index(drop=True)


def groups_of(rows: pd.DataFrame) -> dict[str, pd.Series]:
    """The two questions: over every fit, and over what the filter would really be given."""
    given = rows.accepted.astype(bool) & (rows.order == 1)
    return {"every fit": pd.Series(True, rows.index), "fixes given": given}


def count(rows: pd.DataFrame, matcher: str, part: str) -> list[dict]:
    lines = []
    for flight, own in rows.groupby("flight", sort=False):
        accepted, given = own.accepted.astype(bool), groups_of(own)["fixes given"]
        lines.append(
            {
                "matcher": matcher,
                "part": part,
                "flight": flight,
                "frames": own.frame.nunique(),
                "fits": len(own),
                "false": own.is_false.sum(),
                "accepted": accepted.sum(),
                "accepted_false": (own.is_false & accepted).sum(),
                "fixes_given": given.sum(),
                "fixes_given_false": (own.is_false & given).sum(),
                "fixes_given_blunders": (given & (own.error_m > BLUNDER_M)).sum(),
            }
        )
    return lines


def columns(rows: pd.DataFrame, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {name: rows[name].to_numpy(float) for name in names}


def weights_table(matcher: str, model, training: pd.DataFrame) -> pd.DataFrame:
    """Every weight, next to what it becomes when only one of the training flights is used.

    A weight that changes sign between flights has not been learned; it fitted chance.
    """
    table = pd.DataFrame({"matcher": matcher, "feature": model.names, "weight": model.weights})
    for flight, own in training.groupby("flight", sort=False):
        alone = np.full(len(model.names), np.nan)
        if own.is_false.nunique() == 2 and all(own[name].notna().any() for name in model.names):
            alone = train(columns(own, model.names), own.is_false.to_numpy()).weights
        table[f"weight_{flight}_only"] = alone
    for name, group in (("right", ~training.is_false), ("false", training.is_false)):
        table[f"median_{name}"] = training.loc[group, list(model.names)].median().to_numpy()
    return table.sort_values("weight", key=np.abs, ascending=False)


def separate_flights(train_on: list[str], test_on: list[str]) -> None:
    name = f"train_{'_'.join(train_on)}_test_{'_'.join(test_on)}"
    out_dir = Path("outputs/phase3") / f"false_fix_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, scores, weights, tables = [], [], [], {}
    # One model per matcher, because 30 inliers mean different things to different matchers.
    for matcher, load, names in (
        ("XFeat", xfeat_fits, FEATURES),
        ("ALIKED", aliked_fits, (*FEATURES, "log_matcher_gap")),
    ):
        parts = {flight: load(flight) for flight in (*train_on, *test_on)}
        parts = {f: rows.assign(flight=f) for f, rows in parts.items() if rows is not None}
        if not set(train_on) & set(parts) or not set(test_on) & set(parts):
            print(f"{matcher}: not on both sides, left out")
            continue
        training = pd.concat([parts[f] for f in train_on if f in parts], ignore_index=True)
        testing = pd.concat([parts[f] for f in test_on if f in parts], ignore_index=True)
        # The first leg stands for the stretch with GPS. It set the test flight's scale and
        # camera offset, so scoring on it would flatter the result.
        testing = testing[testing.leg > 0].reset_index(drop=True)
        counts += count(training, matcher, "train") + count(testing, matcher, "test")

        source = f"{matcher}, flights {', '.join(train_on)}"
        model = train(columns(training, names), training.is_false.to_numpy(), trained_on=source)
        model.save(out_dir / f"{matcher.lower()}.json")
        weights.append(weights_table(matcher, model, training))
        p = model.probability(columns(testing, names))
        for group, chosen in groups_of(testing).items():
            rate = training.is_false[groups_of(training)[group]].mean()
            guess = np.full(chosen.sum(), np.clip(rate, *LIMITS))
            mine, happened = p[chosen], testing.is_false[chosen].to_numpy()
            low, high = gain_interval(mine, guess, happened, testing.leg[chosen].to_numpy())
            tables[f"{matcher}, {group}"] = reliability(mine, happened)
            worst = int(testing.error_m[chosen].fillna(0).to_numpy().argmax())
            scores.append(
                {
                    "matcher": matcher,
                    "scored_on": group,
                    "fits": len(happened),
                    "false": happened.sum(),
                    "false_pct": 100 * happened.mean(),
                    "constant": guess[0],
                    "mean_p": mine.mean(),
                    "brier": brier_score(mine, happened),
                    "brier_constant": brier_score(guess, happened),
                    "log_loss": log_loss(mine, happened),
                    "log_loss_constant": log_loss(guess, happened),
                    "log_loss_saved": log_loss(guess, happened) - log_loss(mine, happened),
                    "saved_low": low,
                    "saved_high": high,
                    "largest_error_m": testing.error_m[chosen].iloc[worst],
                    "its_p": mine[worst],
                }
            )

    results = Path("results")
    for what, table in (
        ("counts", pd.DataFrame(counts)),
        ("scores", pd.DataFrame(scores)),
        ("weights", pd.concat(weights)),
    ):
        path = results / f"phase3_false_fix_{what}_{name}.csv"
        table.to_csv(path, index=False, float_format="%.4g")
        print(f"\n{table.to_string(index=False, float_format=lambda v: f'{v:.4f}')}\n-> {path}")
    note = f"Trained on {', '.join(train_on)}; tested on {', '.join(test_on)}"
    subtitle = f"{note}. Numbers are fits per point; the dashed line is perfect calibration."
    reliability_plot(tables, out_dir / "reliability.png", "False-fix probability check", subtitle)
    print(f"models and picture in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", nargs="+", default=[], metavar="FLIGHT")
    parser.add_argument("--test", nargs="+", default=[], metavar="FLIGHT")
    parser.add_argument("--one-flight", metavar="FLIGHT", help="development check, split by leg")
    args = parser.parse_args()
    if args.one_flight:
        if args.train or args.test:
            parser.error("--one-flight cannot be combined with --train or --test")
        one_flight(args.one_flight)
        return
    if not args.train or not args.test:
        parser.error("give --train and --test flights, or --one-flight")
    if shared := set(args.train) & set(args.test):
        parser.error(f"in both training and test: {', '.join(sorted(shared))}")
    separate_flights(args.train, args.test)


if __name__ == "__main__":
    main()
