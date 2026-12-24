"""Demo video: the camera on the left, the map with every path on the right.

    uv run python scripts/run_fusion.py data/raw/uav_visloc_sample 03
    uv run python scripts/make_demo.py data/raw/uav_visloc_sample 03 --storyboard
    uv run python scripts/make_demo.py data/raw/uav_visloc_sample 03

The second command writes one picture per caption, to check before the slow rendering. The third
writes the whole video, a 20 second cut and a still picture, all in outputs/demo/.

What is real: the photos, the map, the motion, the map fixes and the true path of a recorded
flight. What is not: after GPS is lost this flight has no error above the limit, so a fault is
put in. A run of map fixes is moved to one wrong place, as repetitive ground would do
(wrong_fixes in eval/stress.py), and the picture says so from the first second to the last. The
place of the fault is chosen by where it falls in the clip, not by what comes of it.

There is ONE filter. It is shown with the radius it claims itself ("no monitor") and with the
monitor's ("with monitor"), so nothing but the monitor differs. Everything is computed by the
functions of run_stress.py, from the records of run_fusion.py, whose fixes are already corrected
for how the camera is mounted, as measured while GPS worked. The numbers on the last cards come
from the same functions, over many places of the same fault and not only the one shown.

Before publishing any of it (checked December 2026; not legal advice):

* Photos. The dataset's GitHub page, where the sample comes from, states no licence. The same
  flight is in the extended set, https://doi.org/10.5281/zenodo.24442075, under CC BY 4.0, with
  each photo cropped. Section 3(a) of that licence asks for the creators, a link to the work, the
  name of the licence with a link, and a note of what was changed. That would be:

      Photos: "A sequential UAV image dataset paired with georeferenced satellite tiles for
      visual geo-localization", W. Xu, X. Chen, J. Cao, J. Wang, Z. Wei, C. Liu, D. Wang,
      F. Meng, M. Peng, 2026, https://doi.org/10.5281/zenodo.24442075, licensed under CC BY 4.0,
      https://creativecommons.org/licenses/by/4.0/. Changed: scaled down, drawn over, made
      into a video.

* Satellite map. The GitHub page says it was "downloaded from Google Maps". Zenodo's page names
  no source for the map tiles and no separate terms. A licence covers only what its giver has the
  right to license, so CC BY cannot be taken to cover the map: Google's own terms may apply.
  Until that is settled, use --plain-map, which draws the same paths on an empty grid.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import matplotlib.font_manager as fonts
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont
from run_stress import Case, load_flight, navigate, run_case, seeds, tabulate
from smartdrone.data import flight_config
from smartdrone.data.records import Record, sharp_turns
from smartdrone.data.uav_visloc import Frame, load_frames
from smartdrone.eval.stress import TESTS, WRONG_FIX_SHIFT_M, wrong_fixes
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap

GROWTH = "terms_root"  # how the monitor lets odometry error grow; run_navigation.py's default
MONITORED = f"monitor {GROWTH}"  # its name in run_stress.py
LIMIT_M, STRICT_M = 200.0, 100.0
FAULT_FRAMES = 20
MAP_GSD = 2.0  # metres per pixel of the map kept in memory

# Sizes for a picture of 1280 x 720; everything is scaled from there.
SIDE, STRIP = 520, 636  # the map starts right of SIDE and ends above STRIP
CORNER = 176  # width of the small map of the whole area
BAR_M = 600.0  # what the full width of a bar stands for

# Colours that also differ in brightness, because red, orange and green look alike to many
# people. Nothing depends on colour alone: each path has a name, and motion only is dashed.
BACK, PANEL, INK, DIM = (13, 17, 23), (26, 33, 43), (244, 247, 250), (176, 187, 200)
TRUE, MOTION, ALONE, MONITOR = (255, 255, 255), (240, 60, 70), (255, 226, 60), (70, 190, 255)
TROUBLE = (255, 150, 50)
STATES = {
    "NOMINAL": ("position trusted", MONITOR),
    "COASTING": ("trusted, no recent match", MONITOR),
    "LOST": ("ALARM: do not trust", TROUBLE),
    "RECOVERING": ("ALARM: checking", TROUBLE),
}


@dataclass(frozen=True)
class Shown:
    """The run on screen. Every array has one entry per frame of the whole flight."""

    frames: list[Frame]
    records: list[Record]  # with the fault in them
    config: flight_config.FlightConfig
    true: np.ndarray  # (frames, 2), metres east and north
    estimate: np.ndarray  # the filter's position, the same with and without the monitor
    motion: np.ndarray  # steps added up from the last position GPS gave, nan before
    alone_m: np.ndarray  # the filter's own radius
    level_m: np.ndarray  # the monitor's radius
    states: list[str]
    gps: int  # frames flown with GPS
    fault: tuple[int, int]  # first and last frame with a wrong fix
    start: int
    end: int

    @property
    def error_m(self) -> np.ndarray:
        return np.linalg.norm(self.estimate - self.true, axis=1)

    @property
    def motion_error_m(self) -> np.ndarray:
        return np.linalg.norm(self.motion - self.true, axis=1)


@dataclass(frozen=True)
class Beat:
    """One caption, and the stretch of flight that is played while it can be read."""

    caption: str
    first: float
    last: float
    seconds: float


def place_fault(records: list[Record], earliest: int, latest: int) -> int:
    """The first seed that puts the whole fault between these frames."""
    for seed in range(10_000):
        _, (first, last) = wrong_fixes(records, FAULT_FRAMES, seed)
        if earliest <= first and last <= latest:
            return seed
    raise SystemExit(f"no fault of {FAULT_FRAMES} frames fits between {earliest} and {latest}")


def make_run(dataset: Path, name: str, seed: int | None) -> Shown:
    flight = load_flight(dataset, name, 0)
    records, gps = flight.records, flight.first
    # The clip is the second leg: from just before GPS is lost until just before the next turn.
    turns = np.flatnonzero(sharp_turns(record.heading_deg for record in records))
    start, end = gps - 8, int(turns[turns > gps][0]) - 1
    if seed is None:
        # Late enough to see the normal state first, early enough to see the recovery, which
        # needs as much flight as the monitor's longest look-back, and new agreement after it.
        seed = place_fault(records, gps + 40, end - 30)
    broken, fault = wrong_fixes(records, FAULT_FRAMES, seed)
    tracks = navigate(broken, flight.area_m2, seed, (), (GROWTH,))
    estimate, level, states = tracks[MONITORED, LIMIT_M]
    _, alone, _ = tracks["particles", LIMIT_M]

    motion = np.full(flight.truth.shape, np.nan)
    steps = np.array([(record.odom.de, record.odom.dn) for record in records[gps:]])
    motion[gps - 1] = flight.truth[gps - 1]
    motion[gps:] = flight.truth[gps - 1] + np.cumsum(steps, axis=0)
    config = flight_config.load(name)
    frames = load_frames(Path("data/processed") / name, dataset / name / "drone")
    print(f"fault in frames {fault[0]} to {fault[1]}, seed {seed}; clip {start} to {end}")
    return Shown(
        config.above_ground(frames),
        broken,
        config,
        flight.truth,
        estimate,
        motion,
        alone,
        level,
        [str(state) for state in states],
        gps,
        fault,
        start,
        end,
    )


def tell(run: Shown, short: bool) -> list[Beat]:
    """The story. Whatever a caption says about this run is looked up here, not assumed."""
    (first, last), gps, end = run.fault, run.gps, run.end
    trusted = run.level_m <= LIMIT_M
    wrong = run.error_m > LIMIT_M
    during = np.arange(first, last + 1)
    fooled = during[wrong[during] & (run.alone_m[during] <= LIMIT_M)]
    if not len(fooled):
        raise SystemExit("this fault does not fool the filter, so there is nothing to show")
    missed = int((wrong & trusted)[gps : end + 1].sum())
    later = np.flatnonzero(trusted[last + 1 : end + 1])
    back = last + 1 + int(later[0]) if len(later) else end
    ready = gps + int(np.flatnonzero(trusted[gps:first])[0])
    off, claim = np.median(run.error_m[fooled]), np.median(run.alone_m[fooled])

    broken = (
        f"Now a fault is put in on purpose: {FAULT_FRAMES} photos in a row are matched to a place "
        f"{WRONG_FIX_SHIFT_M:.0f} m away."
    )
    alone = (
        f"NO MONITOR: about {off:.0f} m wrong, and still sure to be within {claim:.0f} m. No alarm."
    )
    alarm = (
        "WITH MONITOR: this jump does not fit the measured motion. The circle grows, and the "
        "alarm is on."
    )
    if missed:
        alarm = f"WITH MONITOR: the alarm comes too, but not for {missed} of the wrong photos."
    halfway = first + (last - first) // 2
    if short:
        return [
            Beat(
                "No GPS: photos are matched to a map to find the position.",
                max(ready, first - 8),
                first - 1,
                3.5,
            ),
            Beat(broken, first - 1, first + 2, 4.0),
            Beat(alone, first + 2, halfway, 3.5),
            Beat(alarm, halfway, last, 4.0),
        ]
    story = [
        Beat("GPS is on. The drone knows where it is.", run.start, gps, 3.5),
        Beat(
            "GPS OFF. What is left: a camera, a compass, the height and a satellite map.",
            gps,
            gps + 5,
            5.0,
        ),
        Beat(
            "Adding up its own motion is not enough: the dashed red path drifts away from the "
            "true one (white).",
            gps + 5,
            gps + 16,
            6.0,
        ),
        Beat(
            "So every photo is matched to the map. That keeps the blue estimate on the true path.",
            gps + 16,
            gps + 25,
            6.0,
        ),
        Beat(
            "The blue circle is where the monitor says the drone should be. If it grows past "
            f"{LIMIT_M:.0f} m, the alarm is on.",
            gps + 25,
            gps + 33,
            6.5,
        ),
        Beat(broken, first - 2, first + 2, 6.5),
        Beat(alone, first + 2, halfway, 6.0),
        Beat(alarm, halfway, last, 6.5),
    ]
    if len(later):
        story += [
            Beat(
                "The right matches are back. The alarm stays on until they agree with the motion "
                "since a position from before the jump.",
                last,
                back - 1,
                6.0,
            ),
            Beat("The circle is below the limit: trusted again.", back - 1, end, 4.0),
        ]
    else:
        story.append(Beat("The right matches are back, but the alarm stays on.", last, end, 6.0))
    if any(after.first < before.first for before, after in zip(story, story[1:], strict=False)):
        raise SystemExit("the captions run backwards in time: try another --fault-seed")
    return story


def test_verdict() -> str:
    """What the test flights said about the monitor, from the report of test_report.py."""
    table = pd.read_csv("results/test_matched.csv")
    table = table[(table.case == "as flown") & (table.alert_limit_m == LIMIT_M)]
    if (table.verdict == "better than the baseline").all():
        return "On test flights it had not seen, the monitor beat all three simpler methods."
    missed = pd.read_csv("results/test_silent_errors.csv").largest_error_m.max()
    return (
        "On test flights it had not seen, the monitor did NOT beat simpler methods, and it "
        f"missed a real error of {missed:.0f} m."
    )


class Screen:
    """Draws the pictures. Positions and sizes are given for 1280 x 720 and scaled."""

    def __init__(self, width: int, image: np.ndarray, corners: np.ndarray) -> None:
        self.scale = width / 1280
        self.size = (width, round(width * 9 / 16) // 2 * 2)
        self.map, self.corners = image, corners  # corners: (low, high) in east-north metres
        self.metres = (corners[1] - corners[0]) / np.array(image.shape[1::-1])
        small = self.px(CORNER), round(self.px(CORNER) * image.shape[0] / image.shape[1])
        self.overview = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
        self.sides = {}  # where each name was last written, so that names do not jump about
        self.last_side = None, None  # (photo number, picture of the left side)

    def px(self, value: float) -> int:
        return round(value * self.scale)

    def font(self, size: float, bold: bool) -> ImageFont.FreeTypeFont:
        return load_font(self.px(size), bold)

    def text(self, draw, x, y, words, size=20, colour=INK, bold=False, anchor="lm", halo=0):
        draw.text(
            (self.px(x), self.px(y)),
            words,
            font=self.font(size, bold),
            fill=colour,
            anchor=anchor,
            stroke_width=self.px(halo),
            stroke_fill=(0, 0, 0),
        )

    def length(self, words: str, size: float, bold: bool = False) -> float:
        return self.font(size, bold).getlength(words) / self.scale

    def paragraph(self, draw, x, y, words, size, width, colour=INK, bold=False) -> float:
        """Text broken into lines, the first one centred on y. Returns y for what comes next."""
        lines = [""]
        for word in words.split():
            longer = f"{lines[-1]} {word}".strip()
            if self.length(longer, size, bold) > width:
                lines.append(word)
            else:
                lines[-1] = longer
        for line in lines:
            self.text(draw, x, y, line, size, colour, bold)
            y += 1.35 * size
        return y

    # The map

    def map_part(self, run: Shown, at: float, centre: np.ndarray, zoom: float) -> np.ndarray:
        """The map around centre, at zoom screen pixels per metre, with the paths up to `at`."""
        width, height = self.size[0] - self.px(SIDE), self.px(STRIP)
        corner = centre + np.array([-width, height]) / 2 / zoom
        top_left = np.array([self.corners[0, 0], self.corners[1, 1]])
        (left, top), step = (corner - top_left) * (1, -1) / self.metres, 1 / zoom / self.metres
        matrix = np.array([[step[0], 0, left], [0, step[1], top]])
        view = cv2.warpAffine(
            self.map,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderValue=BACK,
        )

        def screen(points) -> np.ndarray:
            return (np.asarray(points) - corner) * (zoom, -zoom)

        thin, names = self.px(3), []
        true = screen(path_until(run.true, run.start, at))
        draw_line(view, true, TRUE, self.px(7))
        if at >= run.gps:
            estimate = screen(path_until(run.estimate, run.gps - 1, at))
            motion = screen(path_until(run.motion, run.gps - 1, at))
            spot, level = estimate[-1], value_at(run.level_m, at) * zoom
            tint = view.copy()
            cv2.circle(tint, whole(spot), round(min(level, 9e3)), MONITOR, -1, cv2.LINE_AA)
            cv2.addWeighted(tint, 0.2, view, 0.8, 0, dst=view)
            patch = footprint(run, int(at))
            if patch is not None:
                wrong = run.fault[0] <= int(at) <= run.fault[1]
                draw_line(view, screen(patch), TROUBLE if wrong else DIM, self.px(2.5))
                if wrong:
                    lowest = screen(patch)[:4][screen(patch)[:4, 1].argmax()]
                    names.append(("photo matched here", lowest, TROUBLE))
            draw_line(view, motion, MOTION, self.px(4), dash=self.px(13))
            draw_line(view, estimate, MONITOR, thin)
            draw_circle(view, spot, level, MONITOR, self.px(4))
            cv2.circle(view, whole(spot), self.px(4), (0, 0, 0), -1, cv2.LINE_AA)
            draw_circle(view, spot, value_at(run.alone_m, at) * zoom, ALONE, thin)
            now = int(at)
            names = [
                (f"No monitor: within {run.alone_m[now]:.0f} m", spot, ALONE),
                (f"Motion only: {metres(run.motion_error_m[now])} off", motion[-1], MOTION),
                *names,
            ]
            top = spot - (0, level)
            words = f"With monitor: within {metres(run.level_m[now])}"
            names.append((words, top, MONITOR))
        cv2.circle(view, whole(true[-1]), self.px(9), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(view, whole(true[-1]), self.px(7), TRUE, -1, cv2.LINE_AA)
        names.insert(0, ("True position", true[-1], TRUE))
        self.inset(view, run, at, centre, zoom)
        return self.name_them(view, names, zoom)

    def inset(self, view, run: Shown, at: float, centre, zoom: float) -> None:
        """The whole map in the corner, where the drift of motion only stays visible."""
        small = self.overview.copy()
        height, width = small.shape[:2]
        scale = np.array([width, height]) / (self.corners[1] - self.corners[0])

        def screen(points) -> np.ndarray:
            return (points - self.corners[0]) * scale * (1, -1) + (0, height)

        draw_line(small, screen(path_until(run.true, run.start, at)), TRUE, self.px(4))
        if at >= run.gps:
            for points, colour in ((run.motion, MOTION), (run.estimate, MONITOR)):
                line = screen(path_until(points, run.gps - 1, at))
                draw_line(small, line, colour, self.px(2), outline=False)
        half = np.array([view.shape[1], -view.shape[0]]) / 2 / zoom
        box = [whole(screen(centre + sign * half)) for sign in (-1, 1)]
        cv2.rectangle(small, *box, INK, self.px(1.5))
        x, y = view.shape[1] - width - self.px(12), self.px(12)
        view[y : y + height, x : x + width] = small
        cv2.rectangle(view, (x, y), (x + width, y + height), INK, self.px(1.5))

    def name_them(self, view: np.ndarray, names: list, zoom: float) -> np.ndarray:
        """Write each name beside its point, where it covers no other name, and a scale bar."""
        image = Image.fromarray(view)
        draw = ImageDraw.Draw(image)
        wide, high = view.shape[1] / self.scale, view.shape[0] / self.scale
        # Kept free: the banner, the small map and the scale bar.
        taken = [(0, 0, wide, 52), (wide - CORNER - 24, 0, wide, 190), (wide - 260, 590, wide, 640)]
        taken += [(x - 8, y - 8, x + 8, y + 8) for x, y in (n[1] / self.scale for n in names)]
        for words, spot, colour in names:
            x, y = np.clip(spot / self.scale, (0, 0), (wide, high))
            length, kind = self.length(words, 20, True), words.split(":")[0]
            places = {
                "right": (x + 14, y),
                "left": (x - 14 - length, y),
                "below": (x - length / 2, y + 28),
                "above": (x - length / 2, y - 28),
                "right below": (x + 14, y + 28),
                "right above": (x + 14, y - 28),
                "left below": (x - 14 - length, y + 28),
                "left above": (x - 14 - length, y - 28),
            }
            order = sorted(places, key=lambda side: side != self.sides.get(kind))
            for side in order:
                a, b = places[side]
                a = min(max(a, 8), wide - length - 8)
                box = (a - 4, b - 13, a + length + 4, b + 13)
                if box[3] < high - 4 and not any(overlap(box, other) for other in taken):
                    taken.append(box)
                    self.sides[kind] = side
                    self.text(draw, a, b, words, 20, colour, True, halo=3)
                    break
        bar = 200 if zoom / self.scale * 500 > 240 else 500
        end, start = wide - 16, wide - 16 - bar * zoom / self.scale
        for shade, thick in (((0, 0, 0), 8), (INK, 4)):
            ends = [self.px(v) for v in (start, high - 16, end, high - 16)]
            draw.line(ends, shade, self.px(thick))
        self.text(draw, (start + end) / 2, high - 36, f"{bar} m", 18, INK, True, "mm", 3)
        return np.asarray(image)

    # The left side

    def side(self, run: Shown, now: int) -> np.ndarray:
        image = Image.new("RGB", (self.px(SIDE), self.px(STRIP)), BACK)
        draw = ImageDraw.Draw(image)
        gps = now < run.gps
        self.text(draw, 20, 22, "What the drone sees", 20, INK, True)
        minutes, seconds = divmod(int(run.frames[now].t), 60)
        self.text(draw, 500, 22, f"flight time {minutes}:{seconds:02d}", 18, DIM, anchor="rm")
        image.paste(camera_picture(run.frames[now], (self.px(480), self.px(320))), self.at(20, 42))
        # The same colour as its outline on the map.
        wrong = run.fault[0] <= now <= run.fault[1]
        colour = BACK if gps else TROUBLE if wrong else DIM
        draw.rectangle([*self.at(20, 42), *self.at(500, 362)], outline=colour, width=self.px(3))
        self.chip(draw, 400, 62, "GPS ON" if gps else "GPS OFF", INK if gps else TROUBLE, 20)
        if gps:
            self.text(draw, 260, 480, "Position comes from GPS", 24, INK, True, "mm")
            return np.asarray(image)

        state = run.states[now]
        words, colour = STATES[state]
        box = [*self.at(20, 374), *self.at(500, 420)]
        draw.rounded_rectangle(box, self.px(8), PANEL, colour, self.px(2))
        self.text(draw, 34, 397, state, 23, colour, True)
        self.text(draw, 486, 397, words, 20, colour, True, "rm")

        limit = 20 + 480 * LIMIT_M / BAR_M
        self.text(draw, limit, 438, f"limit {LIMIT_M:.0f} m", 18, INK, True, "mm")
        silent = run.error_m[now] > LIMIT_M
        rows = (
            ("Really off by", run.error_m[now], TRUE, ""),
            ("No monitor: within", run.alone_m[now], ALONE, "WRONG, NO ALARM"),
            ("With monitor: within", run.level_m[now], MONITOR, "WRONG, NO ALARM"),
        )
        for number, (name, value, colour, warning) in enumerate(rows):
            y = 466 + 58 * number
            self.text(draw, 20, y, name, 20, INK)
            self.text(draw, 20 + self.length(name + " ", 20), y, metres(value), 22, colour, True)
            if silent and warning and value <= LIMIT_M:
                self.text(draw, 500, y, warning, 18, TROUBLE, True, "rm")
            draw.rectangle([*self.at(20, y + 15), *self.at(500, y + 29)], fill=PANEL)
            end = 20 + 480 * min(value, BAR_M) / BAR_M
            draw.rectangle([*self.at(20, y + 15), *self.at(end, y + 29)], fill=colour)
            draw.line([*self.at(limit, y + 11), *self.at(limit, y + 33)], (0, 0, 0), self.px(6))
            draw.line([*self.at(limit, y + 11), *self.at(limit, y + 33)], INK, self.px(3))
        return np.asarray(image)

    def at(self, x: float, y: float) -> tuple[int, int]:
        return self.px(x), self.px(y)

    def chip(self, draw, x, y, words, colour, size) -> None:
        """Dark words on a solid label that starts at x."""
        right = x + self.length(words, size, True) + 20
        box = [*self.at(x, y - 0.85 * size), *self.at(right, y + 0.85 * size)]
        draw.rounded_rectangle(box, self.px(5), colour)
        self.text(draw, x + 10, y, words, size, (0, 0, 0), True)

    # Whole pictures

    def picture(self, run: Shown, beat: Beat, at: float, centre, zoom: float) -> np.ndarray:
        now = int(at)
        view = self.map_part(run, at, centre, zoom)
        image = Image.new("RGB", self.size, PANEL)
        image.paste(Image.fromarray(np.hstack([self.cached_side(run, now), view])), (0, 0))
        draw = ImageDraw.Draw(image)
        # From the first picture to the last: this error did not happen in the real flight.
        if now < run.fault[0]:
            self.chip(draw, SIDE + 12, 28, "Real flight, a fault is INJECTED later", INK, 19)
        elif now <= run.fault[1]:
            self.chip(draw, SIDE + 12, 28, "INJECTED FAULT: false map matches", TROUBLE, 22)
        else:
            self.chip(draw, SIDE + 12, 28, "After the INJECTED FAULT", INK, 19)
        lines = 1 if self.length(beat.caption, 27, True) < 1232 else 2
        self.paragraph(draw, 24, 678 if lines == 1 else 660, beat.caption, 27, 1232, INK, True)
        return np.asarray(image)

    def cached_side(self, run: Shown, now: int) -> np.ndarray:
        """The left side only changes with the photo, which stays for many video frames."""
        if self.last_side[0] != now:
            self.last_side = now, self.side(run, now)
        return self.last_side[1]

    def card(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        image = Image.new("RGB", self.size, BACK)
        return image, ImageDraw.Draw(image)

    def title_card(self) -> np.ndarray:
        image, draw = self.card()
        self.text(draw, 100, 190, "A drone loses GPS.", 46, INK, True)
        y = self.paragraph(
            draw, 100, 280, "It finds its place by matching photos to a satellite map.", 32, 1080
        )
        y = self.paragraph(draw, 100, y + 30, "Some matches are wrong and look fine.", 32, 1080)
        self.paragraph(draw, 100, y + 30, "Can it tell when it is lost?", 38, 1080, MONITOR, True)
        words = "Replay of a real recorded flight. The fault in it is INJECTED."
        self.text(draw, 100, 620, words, 24, TROUBLE, True)
        return np.asarray(image)

    def score_card(self, scores: dict, places: int, flight: str) -> np.ndarray:
        image, draw = self.card()
        self.text(draw, 60, 60, "Measured by the project's scorer", 36, INK, True)
        self.text(draw, 830, 128, "No monitor", 26, ALONE, True, "mm")
        self.text(draw, 1090, 128, "With monitor", 26, MONITOR, True, "mm")
        groups = {
            f"INJECTED: {FAULT_FRAMES} false matches in a row, at {places} places": (
                ("Dangerously wrong, no alarm (HMI)", "hmi"),
                ("Position usable (availability)", "usable"),
                ("Time from danger to alarm", "alert"),
            ),
            "Nothing injected: position usable": (
                (f"with a limit of {LIMIT_M:.0f} m, as in this video", "clean"),
                (f"with a stricter limit of {STRICT_M:.0f} m", "strict"),
            ),
        }
        y = 178
        for title, rows in groups.items():
            self.text(draw, 60, y, title, 23, TROUBLE if "INJ" in title else INK, True)
            y += 50
            for name, key in rows:
                self.text(draw, 84, y, name, 25)
                for x, method in ((830, "particles"), (1090, MONITORED)):
                    self.text(draw, x, y, scores[method][key], 31, INK, True, "mm")
                y += 54
            y += 14
        words = (
            f"Shares of photos, limit {LIMIT_M:.0f} m unless stated; each fault is scored until 5 "
            f"km after it. One flight ({flight}), which was also used to build the system."
        )
        self.paragraph(draw, 60, 582, words, 21, 1160, DIM)
        self.paragraph(draw, 60, 650, test_verdict(), 23, 1160, TROUBLE, True)
        return np.asarray(image)

    def source_card(self, flight: str, plain: bool) -> np.ndarray:
        image, draw = self.card()
        self.text(draw, 60, 70, "What was real, and what was not", 36, INK, True)
        lines = [
            ("Real", "the photos, the motion, the map matches and the true path."),
            ("Injected", f"{FAULT_FRAMES} matches, moved {WRONG_FIX_SHIFT_M:.0f} m on purpose."),
            ("Not shown", "a natural failure. This flight has none above the limit."),
            ("Blind spot", "a map that is wrong everywhere. This monitor cannot notice it."),
        ]
        for number, (name, words) in enumerate(lines):
            colour = TROUBLE if name == "Injected" else MONITOR
            self.text(draw, 60, 160 + 62 * number, name, 27, colour, True)
            self.text(draw, 250, 160 + 62 * number, words, 27)
        credit = (
            f"Photos: UAV-VisLoc flight {flight}, W. Xu et al., doi.org/10.5281/zenodo.24442075, "
            "CC BY 4.0, scaled down and drawn over."
        )
        y = self.paragraph(draw, 60, 480, credit, 21, 1160, DIM)
        if not plain:
            words = "Map: from Google Maps, according to the dataset's page."
            self.paragraph(draw, 60, y + 10, words, 21, 1160, DIM)
        return np.asarray(image)


@cache
def load_font(pixels: int, bold: bool) -> ImageFont.FreeTypeFont:
    weight = "bold" if bold else "normal"
    path = fonts.findfont(fonts.FontProperties(family="DejaVu Sans", weight=weight))
    return ImageFont.truetype(path, pixels)


def path_until(points: np.ndarray, first: int, at: float) -> np.ndarray:
    """The path from frame `first` to the fractional frame `at`, ending exactly there."""
    whole_frames = points[first : int(at) + 1]
    return np.vstack([whole_frames, [value_at(points, at)]])


def value_at(values: np.ndarray, at: float):
    before = int(at)
    after = min(before + 1, len(values) - 1)
    return values[before] + (at - before) * (values[after] - values[before])


def whole(point) -> tuple[int, int]:
    return tuple(int(v) for v in np.clip(point, -9999, 9999))


def overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def metres(value: float) -> str:
    return f"{value:.0f} m" if value < 9999 else "no limit"


def draw_line(image, line: np.ndarray, colour, width: int, outline=True, dash: float = 0) -> None:
    """A path in screen pixels, with a dark edge, solid or cut into dashes of that length."""
    pieces = [line]
    if dash:
        along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        starts = np.arange(0, along[-1], 1.8 * dash)
        ends = np.minimum(starts + dash, along[-1])
        pieces = [
            np.c_[[np.interp((start, end), along, axis) for axis in line.T]].T
            for start, end in zip(starts, ends, strict=True)
        ]
    shapes = [np.round(np.clip(piece, -1e6, 1e6) * 16).astype(np.int32) for piece in pieces]
    for shade, thick in (((0, 0, 0), width + 2), (colour, width))[0 if outline else 1 :]:
        cv2.polylines(image, shapes, False, shade, max(1, thick), cv2.LINE_AA, 4)


def draw_circle(image, spot, radius: float, colour, width: int) -> None:
    for shade, thick in (((0, 0, 0), width + 2), (colour, width)):
        cv2.circle(image, whole(spot), round(min(radius, 9e3)), shade, thick, cv2.LINE_AA)


def camera_picture(frame: Frame, size: tuple[int, int]) -> Image.Image:
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise FileNotFoundError(frame.image_path)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def footprint(run: Shown, now: int) -> np.ndarray | None:
    """Outline of the ground this photo was matched to, or None without a match.

    Drawn around the fix as if the camera looked straight down. Its tilt, left out here, moves
    the real outline by some tens of metres.
    """
    frame, fix = run.frames[now], run.records[now].fix
    if fix is None:
        return None
    with Image.open(frame.image_path) as photo:
        half = np.array(photo.size) * run.config.gsd(frame) * fix.quality.get("scale", 1) / 2
    top = np.radians(frame.top_deg + fix.quality.get("rotation_deg", 0))
    right, up = np.array([np.cos(top), -np.sin(top)]), np.array([np.sin(top), np.cos(top)])
    corners = ((-1, 1), (1, 1), (1, -1), (-1, -1), (-1, 1))
    return np.array([(fix.e, fix.n) + a * half[0] * right + b * half[1] * up for a, b in corners])


def aim(run: Shown, times: np.ndarray, fps: float, screen: Screen) -> list:
    """(centre, zoom) of the map for every video frame, so that nothing important leaves it."""
    boxes = []
    for now in range(run.start, run.end + 1):
        points = [run.true[now] - 250, run.true[now] + 250]
        if now >= run.gps:
            points += [run.estimate[now] + sign * min(run.level_m[now], 900) for sign in (-1, 1)]
            patch = footprint(run, now)
            points += [] if patch is None else list(patch)
        # Low edges are negated, so that "larger" always means "further out".
        boxes.append(np.r_[-np.min(points, axis=0), np.max(points, axis=0)])
    index = np.arange(run.start, run.end + 1)
    edges = np.array([np.interp(times, index, edge) for edge in np.array(boxes).T])
    # The furthest edge within a second either way, then the average over the same time. An
    # average of numbers that all cover this moment covers it too, so the view moves smoothly
    # and still never cuts anything off.
    reach = max(1, round(fps))
    for smooth in (np.max, np.mean):
        padded = np.pad(edges, ((0, 0), (reach, reach)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=1)
        edges = smooth(windows, axis=2)
    low, high = -edges[:2].T, edges[2:].T
    size = np.array([screen.size[0] - screen.px(SIDE), screen.px(STRIP)])
    zoom = (size / (1.3 * (high - low))).min(axis=1)
    half = size / 2 / zoom[:, None]
    # Stay on the map as long as the view is smaller than the map.
    centre = np.clip((low + high) / 2, screen.corners[0] + half, screen.corners[1] - half)
    return list(zip(centre, zoom, strict=True))


def measure(dataset: Path, name: str, places: int, workers: int) -> dict[str, dict[str, str]]:
    """The numbers on the last card, by run_stress.py's own scoring: method -> what -> text."""
    test = next(i for i, test in enumerate(TESTS) if test.name == "wrong fixes")
    clean = Case(dataset, name, (), (GROWTH,), 0)
    chosen = seeds(load_flight(dataset, name, 0), test, FAULT_FRAMES, places)
    jobs = [clean] + [replace(clean, seed=k, test=test, strength=FAULT_FRAMES) for k in chosen]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, as in run_stress.py
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(run_case, jobs, chunksize=2))
    table = tabulate(cases, MONITORED).set_index(["test", "method", "alert_limit_m"]).sort_index()
    shown = ["frames", "runs", "hmi_pct", "availability_pct", "error_events", "missed_events"]
    shown += ["alert_median_s", "longest_silent_s"]
    print(table.loc[(slice(None), ["particles", MONITORED], [STRICT_M, LIMIT_M]), shown])
    scores = {}
    for method in ("particles", MONITORED):
        broken = table.loc[("wrong fixes", method, LIMIT_M)]
        clean = {m: table.loc[("nothing broken", method, m)] for m in (LIMIT_M, STRICT_M)}
        dangers, missed = int(broken.error_events), int(broken.missed_events)
        alert = f"never in {missed} of {dangers}" if missed else f"{broken.alert_median_s:.0f} s"
        scores[method] = {
            "hmi": f"{broken.hmi_pct:.1f}%",
            "usable": f"{broken.availability_pct:.0f}%",
            "alert": alert,
            "clean": f"{clean[LIMIT_M].availability_pct:.0f}%",
            "strict": f"{clean[STRICT_M].availability_pct:.0f}%",
        }
    return scores


def load_map(dataset: Path, name: str, plain: bool) -> tuple[np.ndarray, np.ndarray]:
    """(picture, its corners in east-north metres), with the origin that the records use."""
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(dataset / name / f"satellite{name}.tif") as sat,
    ):
        west, south, east, north = sat.bounds
        image = None if plain else sat.mosaic(MAP_GSD).image
    local = LocalFrame((south + north) / 2, (west + east) / 2)
    corners = np.array([local.to_en(south, west), local.to_en(north, east)])
    if image is not None:
        # Dimmed, so that the paths stand out.
        return cv2.convertScaleAbs(image, alpha=0.7), corners
    width, height = np.round((corners[1] - corners[0]) / MAP_GSD).astype(int)
    grid = np.full((height, width, 3), (34, 42, 54), np.uint8)
    every = round(500 / MAP_GSD)
    grid[::every], grid[:, ::every] = (70, 82, 98), (70, 82, 98)
    return np.ascontiguousarray(grid), corners


def write(out: Path, parts: list, fps: float, mbps: float, size: tuple[int, int]) -> None:
    """Encode the pictures. parts holds (pictures, how many frames each one stays)."""
    # VP8 comes with OpenCV and plays in browsers. Without a limit on the bit rate the file
    # would be about 20 Mbit/s, too heavy for a web page.
    rate = [cv2.VIDEOWRITER_PROP_BITRATE, round(mbps * 1e6)]
    code = cv2.VideoWriter_fourcc(*"VP80")
    video = cv2.VideoWriter(str(out), cv2.CAP_FFMPEG, code, fps, size, rate)
    if not video.isOpened():
        raise SystemExit(f"OpenCV cannot write {out}")
    count = 0
    for pictures, stay in parts:
        for picture in pictures:
            for _ in range(stay):
                video.write(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
                count += 1
    video.release()
    print(f"{out}: {count / fps:.1f} s, {out.stat().st_size / 1e6:.1f} MB, VP8 in WebM")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--fault-seed", type=int, help="place and direction of the fault")
    parser.add_argument("--places", type=int, default=10, help="faults scored for the last card")
    parser.add_argument("--workers", type=int, default=2, help="processes for that scoring")
    parser.add_argument("--storyboard", action="store_true", help="one picture per caption only")
    parser.add_argument("--plain-map", action="store_true", help="a grid, no satellite image")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--width", type=int, default=1280, help="the height follows, 16:9")
    parser.add_argument("--mbps", type=float, default=1.1, help="megabits per second of video")
    args = parser.parse_args()
    cv2.setNumThreads(2)

    run = make_run(args.dataset, args.flight, args.fault_seed)
    screen = Screen(args.width, *load_map(args.dataset, args.flight, args.plain_map))
    scores = measure(args.dataset, args.flight, args.places, args.workers)
    opening = screen.title_card()
    results = screen.score_card(scores, args.places, args.flight)
    sources = screen.source_card(args.flight, args.plain_map)
    out = Path("outputs/demo")
    out.mkdir(parents=True, exist_ok=True)
    name = f"demo_{args.flight}_injected" + ("_plain" if args.plain_map else "")

    for short in (False, True):
        story = tell(run, short)
        stem = name + ("_20s" if short else "")
        # Every video frame: which caption, and which moment of the flight.
        moments = [
            (beat, at)
            for beat in story
            for at in np.linspace(
                beat.first, beat.last, round(beat.seconds * args.fps), endpoint=beat is story[-1]
            )
        ]
        views = aim(run, np.array([at for _, at in moments]), args.fps, screen)
        shots = [(*moment, *view) for moment, view in zip(moments, views, strict=True)]

        def draw(shots=shots):
            return (screen.picture(run, *shot) for shot in shots)

        # The middle of each caption, and for the still the filter fooled without an alarm.
        ends = np.cumsum([round(beat.seconds * args.fps) for beat in story])
        middles = [shots[(a + b) // 2] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]
        if args.storyboard:
            pictures = [screen.picture(run, *shot) for shot in middles]
            pictures += [] if short else [opening, results, sources]
            for number, picture in enumerate(pictures):
                path = out / "storyboard" / f"{stem}_{number:02d}.png"
                path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(path), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
            print(f"{len(pictures)} pictures in {out / 'storyboard'}")
            continue
        seconds = {"title": 0 if short else 5, "scores": 5 if short else 11, "sources": 8}
        frames = {key: round(value * args.fps) for key, value in seconds.items()}
        parts = [([opening], frames["title"]), (draw(), 1), ([results], frames["scores"])]
        if not short:
            parts.append(([sources], frames["sources"]))
            still = next(shot for shot in middles if shot[0].caption.startswith("NO MONITOR"))
            picture = cv2.cvtColor(screen.picture(run, *still), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / f"{name}.png"), picture)
        write(out / f"{stem}.webm", parts, args.fps, args.mbps, screen.size)
    print(
        "Not for publishing yet: see the terms of the photos and the map in this file's docstring."
    )


if __name__ == "__main__":
    main()
