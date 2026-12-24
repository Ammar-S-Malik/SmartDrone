"""Small invented cases that the Python code and its Rust port must both get right.

    uv run python scripts/make_golden.py

Writes tests/golden/*.json. Every case holds one idea: inputs, the outputs the Python code gave,
and a tolerance. tests/test_golden.py checks that Python still gives them, so rerun this script
only after changing behaviour on purpose, and look at the diff. docs/rust_port.md explains how
the Rust tests use them.

Nothing in here comes from a real flight.
"""

import json
import textwrap
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
from smartdrone.data.records import (
    TURN_DEG,
    TURN_SIGMA_M,
    Fix,
    MotionReader,
    Odometry,
    Record,
    sharp_turns,
)
from smartdrone.eval.metrics import Run, evaluate, events
from smartdrone.fusion.particle import (
    ParticleFilter,
    ParticleSettings,
    default_false_probability,
    normal,
    weighted_median,
)
from smartdrone.geo.camera import ground_sample_distance, tilt_offset
from smartdrone.geo.frames import LocalFrame
from smartdrone.integrity.monitor import Monitor, MonitorSettings

OUT = Path(__file__).parents[1] / "tests" / "golden"
LARGEST_BYTES = 350_000
WIDTH = 110
AREA_M2 = 4000.0**2

# Plus, minus, times, divide and square root give the same bits on every machine. sin, cos, tan
# and exp do not: their last digit may differ between numpy versions, processors and languages.
# That is about 1 part in 10^16, so a few hundred steps on kilometres stay far below this.
CLOSE = 1e-6
LAST_DIGITS = 1e-9  # for results of a few plain operations
MILLIMETRE = 1e-3  # map projections are long series, cut off at different places
MILLIMETRE_DEG = 1e-8  # the same, in degrees

# The settings that the default way of working reads. Those left out belong to options that are
# off, so adding such an option does not change the cases.
FILTER_SETTINGS = (
    *("count", "step_sigma_m", "missing_sigma_mps", "heading_sigma_deg", "heading_walk_deg"),
    *("scale_sigma", "scale_walk", "rotation_sigma_deg", "rotation_limit_deg"),
    *("lost", "inject_share"),
)
MONITOR_SETTINGS = (
    *("alert_limit_m", "windows_m", "check_m", "witness", "witness_m", "growth_share"),
    *("missing_step_m", "floor_m", "recent_fix_m", "confirm_fixes"),
)
# What each option of the monitor reads on top of those.
TERMS = ("growth", "step_sigma_m", "turn_deg", "leg_fixes", "leg_memory", "wide_deg")
TERMS += ("wander_deg", "rotation_sigma_deg", "scale_share", "scale_wander", "scale_sigma")
TERMS += ("scale_limit",)
GROUND = TERMS + ("zoom_memory", "zoom_fewest", "zoom_sigma", "zoom_shared", "zoom_missing")
GROUND += ("zoom_fixes",)
FIT = ("fit_growth", "fit_samples", "fit_least", "fit_quantile", "fit_smallest", "fit_limits")
RUNS = ("model_runs", "run_enter", "run_leave", "run_area_m2", "fix_sigma_m")
EXIT = ("independent_exit", "footprint_m", "independent_m")


# --- Reading a case and running the Python code on it ------------------------------------------


def number(value: float) -> float | None:
    """For JSON, which has neither nan nor inf: both become null. The notes say what null means."""
    return round(float(value), 9) + 0.0 if np.isfinite(value) else None  # + 0.0 turns -0.0 to 0.0


def numbers(values) -> list[float | None]:
    return [number(value) for value in values]


def listed(settings, names: tuple[str, ...]) -> dict:
    """These settings, with lists for tuples, as they will be when read back."""
    values = {name: getattr(settings, name) for name in names}
    return {n: list(value) if isinstance(value, tuple) else value for n, value in values.items()}


def given_or(values: list[float | None], missing: float) -> np.ndarray:
    return np.array([missing if value is None else value for value in values], float)


def to_record(row: dict) -> Record:
    """The same shape as a line of records_<flight>.jsonl."""
    odom, fix = row["odom"], row["fix"]
    return Record(**row | {"odom": Odometry(**odom), "fix": fix and Fix(**fix)})


def to_run(flight: dict) -> Run:
    error, level = given_or(flight["error_m"], np.nan), given_or(flight["protection_m"], np.inf)
    return Run(error, level, flight["t_s"], flight["distance_m"])


def answer_gsd(given: dict):
    return number(ground_sample_distance(**given))


def answer_tilt(given: dict):
    ahead, right = tilt_offset(**given)
    return {"ahead_m": number(ahead), "right_m": number(right)}


def answer_east_north(given: dict):
    east, north = LocalFrame(given["lat0"], given["lon0"]).to_en(given["lat"], given["lon"])
    return {"east_m": number(east), "north_m": number(north)}


def answer_lat_lon(given: dict):
    frame = LocalFrame(given["lat0"], given["lon0"])
    lat, lon = frame.to_latlon(given["east_m"], given["north_m"])
    return {"lat": number(lat), "lon": number(lon)}


def answer_error(given: dict):
    pairs = zip(given["estimate_en"], given["truth_en"], strict=True)
    return [None if e is None else number(np.hypot(e[0] - t[0], e[1] - t[1])) for e, t in pairs]


def answer_rates(given: dict):
    runs = [to_run(flight) for flight in given["flights"]]
    row = evaluate(runs, [given["alert_limit_m"]]).iloc[0]
    return {name: number(row[name]) for name in ("mi_pct", "hmi_pct", "availability_pct")}


def answer_events(given: dict):
    return [asdict(event) for event in events(to_run(given["flight"]), given["alert_limit_m"])]


def answer_alerts(given: dict):
    row = evaluate([to_run(flight) for flight in given["flights"]], [given["alert_limit_m"]])
    counts = {name: int(row[name][0]) for name in ("error_events", "missed_events")}
    times = ("alert_median_s", "longest_silent_s", "longest_silent_m")
    return counts | {name: number(row[name][0]) for name in times}


def answer_sharp_turn(given: dict):
    return bool(sharp_turns([given["before_deg"], given["now_deg"]])[1])


def answer_motion(given: dict):
    reader = MotionReader(given["missing_sigma_mps"], given["turn_sigma_m"])
    rows = []
    for record in map(to_record, given["records"]):
        step, cov, turning = reader.step(record)
        cov = numbers((cov[0, 0], cov[0, 1], cov[1, 1]))
        rows.append({"frame": record.frame, "step": numbers(step), "cov": cov, "turning": turning})
    return rows


def answer_density(given: dict):
    return number(normal(**given))


def answer_median(given: dict):
    return number(weighted_median(np.array(given["values"]), np.array(given["weights"])))


class Replay(np.random.Generator):
    """Stands in for numpy's random generator, and hands out the numbers written in a case.

    Two languages never draw the same random numbers. So a case holds draws from a Gaussian with
    mean 0 and standard deviation 1, and both sides shift and stretch those.
    """

    def __init__(self) -> None:
        super().__init__(np.random.PCG64(0))  # never used
        self._waiting, self._offset, self.resampled = {}, None, False

    def load(self, draws: dict) -> None:
        """The draws of one frame, in the order the filter asks for them."""
        self._waiting = {name: draws[name] for name in draws if name != "resample_offset"}
        self._offset, self.resampled = draws.get("resample_offset"), False

    def _next(self, shape: tuple[int, ...]) -> np.ndarray:
        if not self._waiting:
            raise AssertionError("the filter asked for more random numbers than the case holds")
        name = next(iter(self._waiting))
        values = np.array(self._waiting.pop(name))
        if values.shape != shape:
            raise AssertionError(f"the filter wants {shape} numbers where {name} is next")
        return values

    def all_used(self) -> bool:
        return not self._waiting

    def normal(self, loc, scale, size):
        return loc + scale * self._next((size,))

    def multivariate_normal(self, mean, cov, size):
        return mean + self._next((size, 2)) @ np.linalg.cholesky(cov).T

    def choice(self, a, size, replace):
        return self._next((size,))

    def random(self):
        self.resampled = True
        return self._offset


def answer_particles(given: dict):
    replay, settings = Replay(), ParticleSettings(**given["settings"])
    # numpy's default_rng() returns a generator it is given unchanged, so the filter uses replay.
    particles = ParticleFilter(
        given["area_m2"], lambda record: given["false_probability"], replay, settings
    )
    rows = []
    for frame in given["frames"]:
        replay.load(frame["draws"])
        position, radius = particles.step(to_record(frame["record"]))
        if not replay.all_used():
            raise AssertionError("the filter left some of its random numbers unused")
        found = None if np.isnan(position).any() else numbers(position)
        rows.append(
            {
                "frame": frame["record"]["frame"],
                "position": found,
                "radius_m": number(radius),
                "resampled": replay.resampled,
            }
        )
    x, bias, scale, weights = particles._state[:4]
    names = ("east", "north", "heading_bias_rad", "scale", "weight")
    inside = [dict(zip(names, numbers(row), strict=True)) for row in np.c_[x, bias, scale, weights]]
    return {"frames": rows, "particles_after": inside}


def own_random(given: dict, seeds: range) -> np.ndarray:
    """(seeds, checked frames, 3): east, north and radius with numpy's own random numbers."""
    settings = ParticleSettings(**given["settings"])
    records = [to_record(row) for row in given["records"]]
    found = []
    for seed in seeds:
        particles = ParticleFilter(
            given["area_m2"], lambda record: given["false_probability"], seed, settings
        )
        steps = [particles.step(record) for record in records]
        found.append([(*steps[k][0], steps[k][1]) for k in given["checked_frames"]])
    return np.array(found)


def answer_own_random(given: dict, seeds: range = range(1000, 1001)):
    """One run by default, as a port would do it. The case itself holds the mean of many."""
    rows = own_random(given, seeds).mean(axis=0)
    return [
        {"frame": frame, "position": numbers(row[:2]), "radius_m": number(row[2])}
        for frame, row in zip(given["checked_frames"], rows, strict=True)
    ]


def place(given: dict) -> tuple[tuple[float, float], float]:
    """(position, radius) of a filter, which are nan and inf where it had none."""
    if given["position"] is None:
        return (np.nan, np.nan), np.inf
    return given["position"], given["radius_m"]


def answer_monitor(given: dict):
    settings = {n: tuple(v) if isinstance(v, list) else v for n, v in given["settings"].items()}
    monitor, rows = Monitor(MonitorSettings(**settings)), []
    optional = ("fix", "variance", "heading_deg", "rotation_deg", "scale", "zoom")
    for frame in given["frames"]:
        report = monitor.step(
            *place(frame),
            frame["motion"],
            frame["motion_ok"],
            frame["fixed"],
            others=[place(other) for other in frame.get("others", [])],
            **{name: frame.get(name) for name in optional},
        )
        level, state = number(report.level_m), report.state.value
        rows.append(
            {"frame": frame["frame"], "level_m": level, "state": state, "reason": report.reason}
        )
    return rows


ANSWERS: dict[str, Callable] = {
    "ground_sample_distance": answer_gsd,
    "tilt_offset": answer_tilt,
    "to_east_north": answer_east_north,
    "to_lat_lon": answer_lat_lon,
    "position_error": answer_error,
    "rates": answer_rates,
    "events": answer_events,
    "alerts": answer_alerts,
    "sharp_turn": answer_sharp_turn,
    "motion": answer_motion,
    "gaussian_density": answer_density,
    "weighted_median": answer_median,
    "particles": answer_particles,
    "particles_own_random": answer_own_random,
    "monitor": answer_monitor,
}


def differences(expected, got, tolerance: float, where: str = "") -> list[str]:
    """Where two answers differ. Numbers may differ by the tolerance, all else must be equal."""
    if isinstance(expected, dict) and isinstance(got, dict) and expected.keys() == got.keys():
        found = [differences(expected[k], got[k], tolerance, f"{where}.{k}") for k in expected]
        return sum(found, [])
    if isinstance(expected, list) and isinstance(got, list) and len(expected) == len(got):
        pairs = enumerate(zip(expected, got, strict=True))
        return sum([differences(e, g, tolerance, f"{where}[{i}]") for i, (e, g) in pairs], [])
    if isinstance(expected, float) and isinstance(got, float):
        same = abs(expected - got) <= tolerance
    else:
        same = type(expected) is type(got) and expected == got
    return [] if same else [f"{where}: expected {expected}, got {got}"]


# --- The cases -----------------------------------------------------------------------------------


def case(name: str, why: str, given: dict, tolerance: float = CLOSE) -> dict:
    return {"name": name, "why": why, "input": given, "tolerance": tolerance}


def refused(name: str, why: str, given: dict) -> dict:
    return {"name": name, "why": why, "input": given, "refused": True}


def geometry() -> dict:
    def camera(height, pitch=4e-6, focal=8e-3):
        return {"height_agl_m": height, "pixel_pitch_m": pitch, "focal_length_m": focal}

    def tilt(height, omega, kappa):
        return {"height_m": height, "omega_deg": omega, "kappa_deg": kappa}

    def place(**where):
        return {"lat0": 32.0, "lon0": 119.0} | where

    return {
        "notes": [
            "Heights are above the ground. Angles are in degrees.",
            "The projection is azimuthal equidistant on the WGS84 ellipsoid: the distance and the "
            "bearing from (lat0, lon0) are exact.",
        ],
        "ground_sample_distance": [
            case(
                "worked_by_hand",
                "400 * 0.000004 / 0.008 = 0.2 metres per pixel.",
                camera(400.0),
                LAST_DIGITS,
            ),
            case(
                "twice_as_high", "Twice the height, twice the ground.", camera(800.0), LAST_DIGITS
            ),
            refused("on_the_ground", "At height 0 no ground is seen.", camera(0.0)),
            refused("below_the_ground", "Usually a height above the wrong level.", camera(-12.0)),
            refused("no_pixel_size", "All three must be positive.", camera(400.0, pitch=0.0)),
            refused("no_lens", "This would divide by zero.", camera(400.0, focal=0.0)),
        ],
        "tilt_offset": [
            case("level", "No tilt, no offset.", tilt(466.0, 0.0, 0.0)),
            case("one_degree", "466 * tan(1 degree) is about 8.1 m.", tilt(466.0, 0.0, 1.0)),
            case("omega_moves_left", "A positive omega moves it left.", tilt(466.0, 3.0, 0.0)),
            case("both_angles", "The two angles do not mix.", tilt(120.0, -2.5, 4.0)),
        ],
        "to_east_north": [
            case("the_origin", "The origin is (0, 0).", place(lat=32.0, lon=119.0), MILLIMETRE),
            case("north_only", "East must stay 0.", place(lat=32.01, lon=119.0), MILLIMETRE),
            case(
                "east_only",
                "0.01 degrees east is shorter than 0.01 degrees north.",
                place(lat=32.0, lon=119.01),
                MILLIMETRE,
            ),
            case(
                "five_kilometres_out",
                "Far enough that treating the Earth as flat is metres off, not millimetres.",
                place(lat=31.96, lon=119.05),
                MILLIMETRE,
            ),
        ],
        "to_lat_lon": [
            case(
                "and_back",
                "The way back from a point 3 km west and 4 km north.",
                place(east_m=-3000.0, north_m=4000.0),
                MILLIMETRE_DEG,
            ),
        ],
    }


def metrics() -> dict:
    def flight(error, level, seconds=5.0, metres=80.0):
        count = len(error)
        return {
            "error_m": error,
            "protection_m": level,
            "t_s": [seconds * k for k in range(count)],
            "distance_m": [metres * k for k in range(count)],
        }

    def scored(*flights):
        return {"alert_limit_m": 100.0, "flights": list(flights)}

    def judged(error, level):
        return {"alert_limit_m": 100.0, "flight": flight(error, level)}

    # One frame every 5 s and 80 m. The alert limit is 100 m.
    error = [20.0, 60.0, 100.0, 120.0, 150.0, 30.0, 140.0, 130.0, 40.0, 110.0]
    level = [50.0, 50.0, 100.0, 80.0, 160.0, 160.0, 90.0, 90.0, 90.0, 150.0]
    clean = [10.0] * 5, [50.0] * 5
    gap = [10.0, 150.0, None, 150.0, 10.0], [50.0, 50.0, None, 50.0, 50.0]
    return {
        "notes": [
            "error_m is the distance to the truth, protection_m the radius the system claims.",
            "null in protection_m: nothing was promised. Python uses inf, so it is an alarm.",
            "null in error_m: there was no position to judge. It is never an error by itself.",
            "null in an answer: there is nothing to take a median or a maximum of.",
        ],
        "position_error": [
            case(
                "three_four_five",
                "Triangles with whole-number sides, and a frame without a position.",
                {
                    "estimate_en": [[30.0, 40.0], None, [-5.0, 100.0]],
                    "truth_en": [[0.0, 0.0], [90.0, 0.0], [0.0, 88.0]],
                },
                LAST_DIGITS,
            )
        ],
        "rates": [
            case(
                "ten_frames_by_hand",
                "Usable: all but frames 4, 5 and 9. Misleading: 1, 3, 6, 7. Hazardous: 3, 6, 7. "
                "Frame 2 sits exactly on both limits, which counts as inside.",
                scored(flight(error, level)),
                LAST_DIGITS,
            ),
            case(
                "no_position_is_honest",
                "Frame 2 offers nothing: not available, but not misleading either.",
                scored(flight(*gap)),
                LAST_DIGITS,
            ),
            case(
                "two_flights_are_pooled",
                "Every frame counts once: 15 frames, not the average of two percentages.",
                scored(flight(error, level), flight(*clean)),
                LAST_DIGITS,
            ),
            refused("no_frames", "0 of 0 frames is not a rate.", scored(flight([], []))),
            refused(
                "not_equally_long",
                "Somebody dropped a frame, probably a hard one.",
                scored(flight([10.0, 10.0], [50.0, 50.0]) | {"error_m": [10.0]}),
            ),
            refused(
                "a_promise_that_cannot_be_judged",
                "Frame 1 claims 50 m, but has no position.",
                scored(flight([10.0, None], [50.0, 50.0])),
            ),
            refused(
                "time_runs_backwards",
                "The frames are out of order.",
                scored(flight([10.0, 10.0], [50.0, 50.0], seconds=-5.0)),
            ),
        ],
        "events": [
            case(
                "ten_frames_by_hand",
                "Frame 3: the alarm comes one frame late. Frame 6: it never comes. "
                "Frame 9: it was already on, and the flight ends.",
                judged(error, level),
                LAST_DIGITS,
            ),
            case("a_clean_flight", "No event at all.", judged(*clean), LAST_DIGITS),
            case(
                "a_gap_does_not_end_an_event",
                "Frame 2 has no position. That is an alarm, but the danger is not over.",
                judged(*gap),
                LAST_DIGITS,
            ),
            case(
                "the_flight_ends_in_danger",
                "No alarm by the last frame, so the wait lasted at least that long.",
                judged([10.0, 150.0, 150.0], [50.0, 50.0, 50.0]),
                LAST_DIGITS,
            ),
        ],
        "alerts": [
            case(
                "ten_frames_by_hand",
                "The median covers the two alerted events, 5 s and 0 s. The missed one has no "
                "time to alert, so it shows up in the count and in the longest silence.",
                scored(flight(error, level)),
                LAST_DIGITS,
            ),
            case("a_clean_flight", "Nothing to time.", scored(flight(*clean)), LAST_DIGITS),
        ],
    }


def row(
    frame: int,
    fix: tuple[float, float] | None = None,
    step: tuple[float, float] | None = (90.0, 0.0),
    heading: float | None = 90.0,
    rotation: float | None = None,
    cov: tuple[float, float, float] = (225.0, 0.0, 225.0),
) -> dict:
    """One record as it stands in a records file. No step means that odometry failed."""
    failed = Odometry(0.0, 0.0, (0.0, 0.0, 0.0), False)
    odom = Odometry(*step, (4.0, 0.0, 4.0), True) if step else failed
    quality = {} if rotation is None else {"rotation_deg": rotation}
    found = fix and Fix(*fix, cov, quality)
    record = asdict(Record("invented", frame, 7.0 * frame, odom, found, None, heading))
    return json.loads(json.dumps(record))  # tuples become lists, as they will be when read back


def motion() -> dict:
    def turn(before, now):
        return {"before_deg": before, "now_deg": now}

    def read(*rows):
        sigma = ParticleSettings().missing_sigma_mps
        return {"missing_sigma_mps": sigma, "turn_sigma_m": TURN_SIGMA_M, "records": list(rows)}

    return {
        "notes": [
            f"A turn is sharp when the heading changes by more than {TURN_DEG:g} degrees.",
            "null for a heading: it was not recorded.",
            "cov is [east variance, east-north covariance, north variance] in square metres.",
        ],
        "sharp_turn": [
            case("same_heading", "Straight on.", turn(90.0, 90.0)),
            case("exactly_on_the_limit", "30 is not more than 30.", turn(0.0, 30.0)),
            case("just_over_the_limit", "30.5 is.", turn(0.0, 30.5)),
            case("across_north", "350 to 10 is 20 degrees, not 340.", turn(350.0, 10.0)),
            case("across_north_the_other_way", "Before wrapping it is -340.", turn(10.0, 350.0)),
            case("half_a_turn", "180 degrees, whichever way round.", turn(90.0, 270.0)),
            case("unknown_heading", "Without both headings no turn is claimed.", turn(90.0, None)),
        ],
        "motion": [
            case(
                "steps_and_a_failure",
                "Nothing comes before frame 0. At frame 2 odometry fails: the aircraft is taken "
                "to fly on at the speed of frame 1, with a wide doubt.",
                read(row(0), row(1, step=(88.0, 3.0)), row(2, step=None), row(3)),
            ),
            case(
                "failure_before_any_step",
                "No speed is known yet, so a high one along the heading is taken.",
                read(row(0), row(1, step=None), row(2)),
            ),
            case(
                "failures_with_no_heading",
                "Without a direction the best guess is no motion, with doubt to match.",
                read(row(0), row(1, step=None, heading=None)),
            ),
            case(
                "over_open_water",
                "The speed is the mean over the last five steps, so frame 1 no longer counts. "
                "The doubt grows with the time between frames, 7 s here.",
                read(
                    row(0),
                    *(row(k, step=(60.0 + 5.0 * k, 2.0 * k)) for k in range(1, 7)),
                    *(row(k, step=None) for k in range(7, 10)),
                    row(10),
                ),
            ),
            case(
                "blind_after_a_turn",
                "The speed on the new course is unknown until odometry works again, so the old "
                "one along the new heading is taken, and all of it may be wrong.",
                read(
                    row(0),
                    row(1),
                    row(2, step=(20.0, 60.0), heading=0.0),
                    row(3, step=None, heading=0.0),
                    row(4, step=(0.0, 80.0), heading=0.0),
                    row(5, step=None, heading=0.0),
                ),
            ),
            case(
                "a_turn",
                "The step across the turn gets extra doubt, the next one does not.",
                read(row(0), row(1), row(2, step=(20.0, 60.0), heading=0.0), row(3, heading=0.0)),
            ),
            case(
                "a_turn_while_odometry_fails",
                "A turn may end close to where it began, so no motion is taken. Both doubts are "
                "added.",
                read(row(0), row(1), row(2, step=None, heading=0.0)),
            ),
        ],
    }


def with_draws(rows: list[dict], settings: ParticleSettings, seed: int) -> list[dict]:
    """The records with the random numbers each needs, in the order the filter asks for them."""
    rng, count = np.random.default_rng(seed), settings.count
    picks = int(settings.inject_share * count)

    def gaussians(*shape):
        return rng.normal(size=shape).round(3).tolist()

    frames, started, before = [], False, None
    for record in rows:
        fix, heading, now = record["fix"], record["heading_deg"], {}
        if started:
            now["heading_walk"] = gaussians(count)
            if sharp_turns([before, heading])[1]:
                now["turn_bias"] = gaussians(count)
            now["scale_walk"] = gaussians(count)
            now["step_noise"] = gaussians(count, 2)
            if fix:
                now["inject_pick"] = rng.choice(count, picks, replace=False).tolist()
                now["inject_position"] = gaussians(picks, 2)
                if "rotation_deg" in fix["quality"]:
                    now["inject_bias"] = gaussians(picks)
        elif fix:
            now["start_position"] = gaussians(count, 2)
            now["start_bias"] = gaussians(count)
            now["start_scale"] = gaussians(count)
        if started or fix:
            now["resample_offset"] = round(rng.random(), 3)
        started, before = started or bool(fix), heading
        frames.append({"record": record, "draws": now})
    return frames


def particle() -> dict:
    # Odd counts, because with equal weights an even one has its middle between two particles.
    few = ParticleSettings(count=7, inject_share=0.3)
    more = ParticleSettings(count=31, inject_share=0.1)
    doubt = default_false_probability(None)

    def fly(rows, settings=few, seed=1):
        return {
            "area_m2": AREA_M2,
            "false_probability": doubt,
            "settings": listed(settings, FILTER_SETTINGS),
            "frames": with_draws(rows, settings, seed),
        }

    rng = np.random.default_rng(5)

    def near(k, east=0.0, north=0.0):
        """A fix with invented noise, for a flight straight east."""
        e, n = rng.normal(0, 12, 2)
        return round(90.0 * k + east + e, 1), round(north + n, 1)

    wrong = {"east": -200.0, "north": 400.0}
    everything = [
        row(0),
        *(row(k, near(k), rotation=2.0) for k in range(1, 5)),
        row(5),
        row(6, near(6), step=None),
        row(7, near(7, **wrong), rotation=-9.0),
        row(8, near(8), step=(89.0, -4.0)),
        *(row(k, near(k, **wrong), rotation=11.0) for k in range(9, 12)),
        row(12, near(12), rotation=2.5),
        row(13, (1105.0, -70.0), step=(25.0, -75.0), heading=180.0),
        row(14, None, step=(0.0, -90.0), heading=180.0),
        row(15, (1108.0, -245.0), step=(0.0, -90.0), heading=180.0, rotation=-3.0),
    ]
    alone = {
        "area_m2": AREA_M2,
        "false_probability": doubt,
        "settings": listed(ParticleSettings(), FILTER_SETTINGS),
        "records": [row(k, near(k) if k < 20 else None, rotation=2.0) for k in range(30)],
        "checked_frames": [1, 5, 12, 19, 24, 29],
    }
    return {
        "notes": [
            "record has the shape of one line of a records file.",
            f"A turn is sharp above {TURN_DEG:g} degrees and adds {TURN_SIGMA_M:g} m per axis to "
            "the doubt about that step, as in 3_motion.json.",
            "null for a position and its radius: there has been no fix to start from yet.",
            "All draws except inject_pick and resample_offset come from a Gaussian with mean 0 and "
            "standard deviation 1. A draw d becomes mean + sigma * d. The filter works in radians, "
            "so sigmas given in degrees are converted first.",
            "A pair (a, b) becomes a point with covariance [ee, en, nn] like this: "
            "east = l1 * a, north = l2 * a + l3 * b, with l1 = sqrt(ee), l2 = en / l1 and "
            "l3 = sqrt(nn - l2 * l2). Then the mean is added.",
            "Draws are listed in the order they are used. inject_pick holds the indices of the "
            "particles that are moved to the fix. resample_offset is always given, but only a "
            "frame that resamples uses it.",
            "A frame without draws needs none, because the filter has not started.",
            "particles_after is the filter's inside after the last frame, to help find a mistake.",
        ],
        "gaussian_density": [
            case("at_the_middle", "1 / sqrt(2 pi).", {"x": 0.0, "mean": 0.0, "sigma": 1.0}),
            case("two_sigmas_out", "e^-2 of it.", {"x": 13.0, "mean": 10.0, "sigma": 1.5}),
        ],
        "weighted_median": [
            case(
                "one_heavy_value",
                "The value that carries the middle of the weight, not the middle value.",
                {"values": [5.0, 1.0, 9.0], "weights": [0.1, 0.8, 0.1]},
            ),
            case(
                "weights_need_not_sum_to_one",
                "Half of the total weight, whatever that is.",
                {"values": [4.0, 2.0, 3.0, 1.0, 5.0], "weights": [2.0, 2.0, 2.0, 2.0, 2.0]},
            ),
        ],
        "particles": [
            case(
                "the_first_fix_starts_it",
                "Frame 0 has no fix, so there is no answer. Frame 1 has one, without a rotation.",
                fly([row(0), row(1, (92.0, -4.0))]),
            ),
            case(
                "a_rotation_sets_the_first_bias",
                "The heading biases start around 3 degrees instead of 0.",
                fly([row(0, (2.0, 5.0), rotation=3.0)]),
            ),
            case(
                "no_fix_for_three_frames",
                "Predict only: the particles fan out. Nothing is weighted, so nothing resamples.",
                fly([row(0, (0.0, 0.0)), row(1), row(2), row(3)]),
            ),
            case(
                "odometry_fails",
                "The aircraft flies on at its last speed, with 42 m of doubt per axis.",
                fly([row(0, (0.0, 0.0)), row(1), row(2, step=None)]),
            ),
            case(
                "a_turn",
                "What was learned about the heading bias no longer holds, so it spreads out again.",
                fly([row(0, (0.0, 0.0)), row(1), row(2, step=(0.0, -90.0), heading=180.0)]),
            ),
            case(
                "a_good_fix",
                "Weights change, and two particles are moved to the fix.",
                fly([row(0, (0.0, 0.0)), row(1, (95.0, 6.0))]),
            ),
            case(
                "a_good_fix_with_rotation",
                "The rotation weighs the heading biases as well.",
                fly([row(0, (0.0, 0.0)), row(1, (95.0, 6.0), rotation=1.5)]),
            ),
            case(
                "a_fix_with_a_slanted_doubt",
                "East and north errors that go together, so the cross term matters.",
                fly([row(0, (0.0, 0.0)), row(1, (95.0, 6.0), cov=(400.0, 150.0, 225.0))]),
            ),
            case(
                "one_false_fix_far_away",
                "2 km off. The chance of a false fix explains it, so it changes little.",
                fly([row(0, (0.0, 0.0)), row(1, (92.0, 3.0)), row(2, (180.0, 2000.0))]),
            ),
            case(
                "a_flight_with_everything",
                "No fix at first, a gap, failed odometry, one false fix, three that agree, a turn.",
                fly(everything, more, seed=2),
            ),
        ],
        "particles_own_random": [
            case(
                "default_settings",
                "4000 particles and your own random numbers. The expected values are the mean of "
                "40 runs in Python, and the tolerance is wide enough for any single run.",
                alone,
            )
        ],
    }


NOTHING = {"position": None, "radius_m": None, "fixed": False}


def frames(count: int, radius=25.0, noise=0.0, seed=3) -> list[dict]:
    """A flight straight east with a fix at every frame, as the monitor gets to see it."""
    rng = np.random.default_rng(seed)
    off, slip = rng.normal(0, 1, (2, count, 2)) * noise
    return [
        {
            "frame": k,
            "position": [round(90.0 * k + off[k, 0], 1), round(off[k, 1], 1)],
            "radius_m": radius,
            "motion": [round(90.0 + slip[k, 0], 1), round(slip[k, 1], 1)],
            "motion_ok": True,
            "fixed": True,
        }
        for k in range(count)
    ]


def changed(rows: list[dict], where, **values) -> list[dict]:
    for k in where:
        rows[k] |= values
    return rows


def shifted(rows: list[dict], where, north: float) -> list[dict]:
    """A false run: the filter followed fixes that were all wrong by the same amount."""
    for k in where:
        rows[k]["position"][1] = round(rows[k]["position"][1] + north, 1)
    return rows


def monitor() -> dict:
    def given(rows, **settings):
        return {"settings": listed(MonitorSettings(**settings), MONITOR_SETTINGS), "frames": rows}

    wobble = changed(frames(16), range(5, 16), fixed=False)
    for k in range(5, 16):
        wobble[k]["radius_m"] = [40.0, 30.0, 55.0, 20.0][k % 4]
    unsure = changed(frames(10), (4, 5), radius_m=250.0)
    around = frames(14)
    for k in range(8, 14):  # back the way it came
        around[k] |= {"motion": [-90.0, 0.0], "position": [90.0 * (14 - k), 0.0]}
    run = shifted(frames(40, 28.0, noise=3.0), range(28, 40), 300.0)
    changed(run, (9, 10, 21), fixed=False)
    short = shifted(frames(50, 28.0, noise=3.0, seed=4), range(30, 35), -260.0)
    long = shifted(frames(40, 28.0, noise=3.0, seed=5), range(14, 34), 300.0)
    outlasted = shifted(frames(37, 28.0, noise=3.0, seed=6), range(14, 37), 300.0)
    guessed = changed(frames(12), (6, 7), motion_ok=False, fixed=False, variance=[1764.0, 1764.0])
    return {
        "notes": [
            "motion is the odometry since the previous frame. When motion_ok is false it is a "
            "guess, and variance, [east, north] in square metres, says how far off that may be. "
            "Without a variance nothing is known of the step, and motion means nothing.",
            "null for a position and its radius: the filter had none.",
            "null for level_m: nothing can be promised. Python uses inf.",
            "When two bounds are equal, the reason that comes last in the alphabet is given.",
            "Settings that are not listed belong to options that are off by default. The way "
            "odometry error grows is the flat one: a share of the distance.",
        ],
        "monitor": [
            refused("no_windows", "Then nothing is compared.", given([], windows_m=())),
            refused("a_window_of_zero", "It would compare with now.", given([], windows_m=(0.0,))),
            case(
                "start_up",
                "A first fix can be false, so three fixes are needed before anything is promised.",
                given(frames(6)),
            ),
            case(
                "no_position",
                "Without a position there is an alarm at once, and three fixes are needed again.",
                given(changed(changed(frames(12), (0, 1), **NOTHING), (6, 7), **NOTHING)),
            ),
            case(
                "without_fixes_it_never_shrinks",
                "From frame 5 on there is no fix. The filter's radius goes up and down, the level "
                "only up. After 300 m the state is COASTING.",
                given(wobble),
            ),
            case(
                "odometry_fails",
                "Nothing is known of the step at frame 5. It may hide 300 m, so the level passes "
                "the limit.",
                given(changed(frames(9), (5,), motion_ok=False, motion=[0.0, 0.0])),
            ),
            case(
                "odometry_fails_with_a_good_guess",
                "At frames 6 and 7 the steps are guesses, 42 m off per axis. That counts as "
                "noise, which costs far less.",
                given(guessed, alert_limit_m=200.0),
            ),
            case(
                "a_recovery_needs_three_fixes",
                "The filter is unsure at frames 4 and 5. Frame 7 has no fix, which neither "
                "confirms the recovery nor speaks against it.",
                given(changed(unsure, (7,), fixed=False)),
            ),
            case(
                "back_the_way_it_came",
                "Odometry error grows with the distance flown, not with how far away that ended.",
                given(around),
            ),
            case(
                "a_run_of_agreeing_false_fixes",
                "From frame 28 on every fix is 300 m too far north. The filter follows and still "
                "claims 28 m. Odometry saw no jump, so the level passes the limit. Frame 22 is "
                "the witness.",
                given(run, alert_limit_m=200.0),
            ),
            case(
                "a_short_run_and_the_way_back",
                "Frames 30 to 34 are wrong. At frame 35 the position agrees with the witness "
                "again, so the wrong ones are dropped and three fixes end the alarm.",
                given(short, alert_limit_m=200.0),
            ),
            case(
                "without_a_witness",
                "The same flight. The alarm comes back each time the far end of a window passes "
                "over the wrong frames, 500 and 1000 m later.",
                given(short, alert_limit_m=200.0, witness=False),
            ),
            case(
                "a_run_longer_than_the_windows",
                "Frames 14 to 33 are wrong, 1.8 km. Both ends of each window are then wrong alike, "
                "but the witness is from before the run, so the alarm stays on to its end.",
                given(long, alert_limit_m=200.0),
            ),
            case(
                "a_run_that_outlasts_the_witness",
                "What the monitor cannot do. Once the witness is dropped, here after 1.5 km "
                "instead of the usual 6, the wrong position is trusted.",
                given(outlasted, alert_limit_m=200.0, witness_m=1500.0),
            ),
        ],
    }


def survey() -> list[dict]:
    """East, a short leg north, then back west, with all that the growth by terms reads.

    The compass is 3 degrees off on the way out and -2 on the way back. True headings are the
    recorded ones plus that, and odometry is turned by it as well.
    """
    rng = np.random.default_rng(6)
    course = np.array([90.0] * 20 + [0.0] * 3 + [270.0] * 22)
    bias = np.where(course == 90, 3.0, -2.0)
    a, b = np.radians(course), np.radians(course - bias)
    steps, seen = 90 * np.c_[np.sin(a), np.cos(a)], 88 * np.c_[np.sin(b), np.cos(b)]
    truth, count = np.cumsum(steps, axis=0), len(course)
    noise, slip = rng.normal(0, 4, (count, 2)), rng.normal(0, 3, (count, 2))
    turns, scales = rng.normal(0, 1, count), rng.normal(90 / 88, 0.01, count)
    rows = [
        {
            "frame": k,
            "position": (truth[k] + noise[k]).round(1).tolist(),
            "radius_m": 26.0,
            "motion": (seen[k] + slip[k]).round(1).tolist(),
            "motion_ok": True,
            "fixed": True,
            "variance": [9.0, 12.0],
            "heading_deg": float(course[k] - bias[k]),
            "rotation_deg": round(bias[k] + turns[k], 1),
            "scale": round(scales[k], 3),
        }
        for k in range(count)
    ]
    unseen = {"fixed": False, "rotation_deg": None, "scale": None}
    changed(rows, (0, 27), **NOTHING | unseen)
    changed(rows, (6, 13, 14, 25, 36), **unseen)
    changed(rows, (9,), motion_ok=False, motion=[0.0, 0.0])
    changed(rows, range(38, 42), rotation_deg=8.5, scale=0.97)
    return shifted(rows, range(38, 42), 280.0)


def climb() -> list[dict]:
    """East over flat ground, then up a hill where nothing matches, and on along its top.

    The camera is a little tilted, so level ground already shows a change of scale of 0.8% per
    step. The hill takes away a quarter of the height in 12 steps. Every step is then measured too
    long, and the position follows it, until the map matches again.
    """
    rng = np.random.default_rng(12)
    near = np.interp(np.arange(50), [24, 36], [1.0, 0.75])  # height above ground, 1 at the start
    slip, noise = rng.normal(0, 3, (50, 2)), rng.normal(0, 4, (50, 2))
    zoom = 0.992 * near / np.r_[1.0, near[:-1]] + rng.normal(0, 0.002, 50)
    turns, scales = rng.normal(0, 1, 50), near * rng.normal(1, 0.01, 50)
    motion = np.c_[90 / near, np.zeros(50)] + slip
    truth, rows = np.c_[90.0 * np.arange(1, 51), np.zeros(50)], []
    position = truth[0]
    for k in range(50):
        fixed = not 24 < k < 40
        position = truth[k] + noise[k] if fixed else position + motion[k]
        rows.append(
            {
                "frame": k,
                "position": position.round(1).tolist(),
                "radius_m": 26.0,
                "motion": motion[k].round(1).tolist(),
                "motion_ok": True,
                "fixed": fixed,
                "variance": [9.0, 12.0],
                "heading_deg": 90.0,
                "rotation_deg": round(turns[k], 1) if fixed else None,
                "scale": round(scales[k], 3) if fixed else None,
                "zoom": round(zoom[k], 4),
            }
        )
    changed(rows, (0, 11, 30), zoom=None)
    changed(rows, (20,), motion_ok=False, motion=[0.0, 0.0], zoom=None)
    changed(rows, range(46, 50), heading_deg=180.0)  # only the compass, to test a turn's step
    return rows


def monitor_options() -> dict:
    def given(rows, reads, **settings):
        chosen = MonitorSettings(alert_limit_m=200.0, **settings)
        return {"settings": listed(chosen, MONITOR_SETTINGS + reads), "frames": rows}

    def with_fixes(rows):
        for one in rows:
            one["fix"] = one["position"] if one["fixed"] else None
        return rows

    drifting = frames(48, 28.0, noise=2.0, seed=7)
    for one in drifting:  # odometry reads 3% short and turns a little to the left
        one["motion"] = [round(0.97 * one["motion"][0], 1), round(one["motion"][1] + 1.5, 1)]
    jump = with_fixes(shifted(frames(42, 28.0, noise=2.0, seed=8), range(28, 33), 300.0))
    blind = frames(30, 28.0, noise=2.0, seed=9)
    changed(changed(blind, (8,), motion_ok=False, motion=[0.0, 0.0]), (15,), fixed=False)
    groups = shifted(frames(14, 28.0, 2.0, 10), range(7, 11), 300.0)
    for k, one in enumerate(groups):
        # The first filter ignored the false fixes, the second took them, the third starts late.
        right = [round(90.0 * k - 3.0, 1), 4.0]
        late = NOTHING if k < 3 else {"position": right, "radius_m": 45.0}
        one["others"] = [
            {"position": right, "radius_m": 40.0},
            {"position": one["position"], "radius_m": 30.0},
            {"position": late["position"], "radius_m": late["radius_m"]},
        ]
    lost_compass = changed(survey()[:4], (3,), heading_deg=None)
    return {
        "notes": [
            "All of these are options that are off by default and may still change.",
            "Frames look as in 5_monitor.json, with more fields where the option needs them. fix, "
            "rotation_deg and scale are null in a frame without a fix.",
            "variance is that of this odometry step, [east, north], in square metres.",
            "others holds what the parallel filters say, each of which ignored some of the fixes.",
        ],
        "monitor": [
            case(
                "growth_terms",
                "Three legs, failed odometry at frame 9, no position at 0 and 27, a false run from "
                "38 to 41. Odometry error is built from noise, heading and scale.",
                given(survey(), TERMS, growth="terms"),
            ),
            case(
                "growth_terms_root",
                "The same flight, with independent terms and those at right angles joined as the "
                "root of squares.",
                given(survey(), TERMS, growth="terms_root"),
            ),
            case(
                "growth_terms_ground",
                "A hill from frame 25 to 36, no matches from 25 to 39, and every step up there "
                "measured too long. zoom is the change of scale since the last frame, null where "
                "odometry saw none.",
                given(climb(), GROUND, growth="terms_ground"),
            ),
            refused(
                "terms_need_a_heading",
                "Without a heading it is unknown which leg this is.",
                given(lost_compass, TERMS, growth="terms"),
            ),
            case(
                "fit_growth",
                "Odometry reads 3% short and slightly turned, which 15 comparisons over 2 km show.",
                given(drifting, FIT, fit_growth=True),
            ),
            case(
                "model_runs",
                "A false run from frame 28 to 32. Positions inside it are not compared with later.",
                given(jump, RUNS, model_runs=True),
            ),
            refused(
                "model_runs_need_the_fix",
                "The position of the fix itself is missing.",
                given(frames(2), RUNS, model_runs=True),
            ),
            case(
                "independent_exit",
                "Odometry fails at frame 8. Once fixes over 1500 m of separate ground agree, older "
                "positions are dropped, so the alarm ends before the longest window has passed.",
                given(blind, EXIT, independent_exit=True),
            ),
            case(
                "parallel_filters",
                "The filter that ignored the false fixes gives them away. One without a position "
                "promises nothing.",
                given(groups, ("parallel_filters",), parallel_filters=True),
            ),
        ],
    }


FILES = {
    "1_geometry": geometry,
    "2_metrics": metrics,
    "3_motion": motion,
    "4_particle": particle,
    "5_monitor": monitor,
    "6_monitor_options": monitor_options,
}


# --- Writing ------------------------------------------------------------------------------------


def nudged(value, rng: np.random.Generator):
    """The same input with every decimal number moved up or down in about its tenth digit."""
    if isinstance(value, dict):
        return {name: nudged(inner, rng) for name, inner in value.items()}
    if isinstance(value, list):
        return [nudged(inner, rng) for inner in value]
    return value * (1 + rng.uniform(-1e-10, 1e-10)) if isinstance(value, float) else value


def complete(kind: str, one: dict) -> dict:
    """The case with the answer of the Python code put in."""
    if one.get("refused"):
        try:
            ANSWERS[kind](one["input"])
        except ValueError:
            return one
        raise SystemExit(f"{kind} {one['name']}: Python did not refuse this")
    given = one["input"]
    if kind == "particles_own_random":
        # Six standard deviations of single runs around their mean: a right port never fails.
        spread = own_random(given, range(40)).std(axis=0).max()
        expected, tolerance = answer_own_random(given, range(40)), float(np.ceil(6 * spread))
        return one | {"expected": expected, "tolerance": tolerance}
    expected = ANSWERS[kind](given)
    if "frames" in given:
        # Where the answer hangs on the last digit, a correct port could fail. Such a case is bad.
        frames = nudged(given["frames"], np.random.default_rng(0))
        moved = ANSWERS[kind](given | {"frames": frames})
        if wrong := differences(expected, moved, one["tolerance"]):
            raise SystemExit(f"{kind} {one['name']} sits on an edge: {wrong[:3]}")
    return one | {"expected": expected}


def text(value, depth: int = 0) -> str:
    """JSON with everything that fits on one line kept on one line, to be read by people."""
    line, pad = json.dumps(value, allow_nan=False), "  " * depth
    if len(line) + len(pad) <= WIDTH or not isinstance(value, (dict, list)):
        return line
    inner = pad + "  "
    if isinstance(value, dict):
        parts = [f"{inner}{json.dumps(name)}: {text(v, depth + 1)}" for name, v in value.items()]
        return "{\n" + ",\n".join(parts) + f"\n{pad}}}"
    if all(isinstance(v, (int, float)) or v is None for v in value):
        filled = textwrap.fill(line[1:-1], WIDTH, initial_indent=inner, subsequent_indent=inner)
        return f"[\n{filled}\n{pad}]"
    return "[\n" + ",\n".join(inner + text(v, depth + 1) for v in value) + f"\n{pad}]"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, build in FILES.items():
        content, count = build(), 0
        for kind in content:
            if kind != "notes":
                content[kind] = [complete(kind, one) for one in content[kind]]
                count += len(content[kind])
        written = text(content) + "\n"
        (OUT / f"{name}.json").write_text(written, encoding="utf-8", newline="\n")
        total += len(written)
        print(f"{name}.json: {count} cases, {len(written) / 1000:.1f} KB")
    print(f"{total / 1000:.0f} KB in {OUT}")
    if total > LARGEST_BYTES:
        raise SystemExit(f"more than {LARGEST_BYTES / 1000:.0f} KB: make the cases smaller")


if __name__ == "__main__":
    main()
