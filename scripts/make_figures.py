"""The four figures of the README and the write-up, as PNG and SVG in docs/figures/.

    uv run python scripts/make_figures.py 03            draw from saved results only
    uv run python scripts/make_figures.py 03 --tables   remake the main tables first
    uv run python scripts/make_figures.py x05 --saved   error and radius of a test flight, from
                                                        the scores its one planned run saved

path_<flight>      where the aircraft was, and where two methods thought it was
radius_<flight>    error and claimed radius along the flight, with the alarms
stanford_invented  error against radius on invented flights, with each region named
tradeoff_invented  how often each method offers a position, against how often it is hazardous

The first two show the live loop on a real flight. The last two use invented flights with
planted wrong fixes, and say so, because the real flight has no dangerous error to catch. No
figure holds camera or map imagery. Method colours are in smartdrone/eval/plots.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_run import read_run
from main_table import (
    INVENTED_CURVES,
    INVENTED_FRAMES,
    LIVE_LIMIT_M,
    invented_table,
    live_first,
    live_path,
    real_table,
)
from matplotlib.lines import Line2D
from smartdrone.eval.metrics import Run
from smartdrone.eval.plots import (
    COLOURS,
    CONSTANT,
    GRID,
    INK,
    KALMAN,
    LIVE,
    MONITOR_FLAT,
    MONITOR_ROOT,
    MUTED,
    ODOMETRY,
    OWN,
    SURFACE,
    count_bar,
    draw_stanford,
    draw_tradeoff,
    new_figure,
    save,
    style,
)
from smartdrone.geo.frames import LocalFrame

OUT = Path("docs/figures")
WIDTH_IN = 8.3  # about what a README shows at 100 pixels per inch, so 10 pt stays readable
ALARM = "#fbb315"
LEGEND = {"loc": "outside lower left", "ncols": 3, "frameon": False, "labelcolor": INK}
NAMES = {  # shorter than in the tables
    MONITOR_ROOT: "Filter + monitor (terms_root)",
    MONITOR_FLAT: "Filter + monitor (flat)",
    KALMAN: "Kalman filter, 3 sigma",
    OWN: "Filter, own 99% radius",
    CONSTANT: "Filter, constant 50 m",
}


def write(figure, name: str) -> None:
    for kind in ("png", "svg"):
        save(figure, OUT / f"{name}.{kind}")
    print(f"{OUT.as_posix()}/{name}.png and .svg")


# --- The path -----------------------------------------------------------------------------


def draw_path(flight: str, truth_csv: Path) -> None:
    truth = pd.read_csv(truth_csv)
    local = LocalFrame(truth.lat[0], truth.lon[0])

    def kilometres(path_csv: Path) -> np.ndarray:
        table = pd.read_csv(path_csv)
        return np.c_[local.to_en(table.lat.to_numpy(), table.lon.to_numpy())] / 1000

    odometry_csv, first = Path(f"outputs/phase2/path_odometry_{flight}.csv"), live_first(flight)
    true, estimate = kilometres(truth_csv), kilometres(live_path(flight))
    drifted = kilometres(odometry_csv)
    worst_m = {
        name: np.nanmax(read_run(path, truth_csv, first).error_m)
        for name, path in ((ODOMETRY, odometry_csv), (LIVE, live_path(flight)))
    }
    figure = new_figure(
        f"Largest error: {worst_m[ODOMETRY] / 1000:.1f} km by motion alone, "
        f"{worst_m[LIVE]:.0f} m with map fixes",
        (WIDTH_IN, 6.2),
        f"Flight {flight}, real images. GPS gives positions on the first leg only.",
    )
    axes = style(figure.add_subplot())
    axes.plot(*true.T, color="#c2c2c2", linewidth=6, solid_capstyle="round", label="True path")
    axes.plot(*drifted.T, color=COLOURS[ODOMETRY], linewidth=1.6, label="Motion only (odometry)")
    axes.plot(*estimate.T, color=COLOURS[LIVE], linewidth=1.6, label="Estimate with map fixes")
    marks = [(true[0], INK, "start"), (true[first], INK, "GPS lost"), (true[-1], INK, "end")]
    marks.append((drifted[-1], COLOURS[ODOMETRY], "end by motion alone"))
    middle = np.nanmean(true, axis=0)
    for point, colour, words in marks:
        axes.plot(*point, "o", color=colour, markersize=7, markeredgecolor=SURFACE, zorder=4)
        side = 1 if point[0] > middle[0] else -1  # away from the path
        axes.annotate(
            words,
            point,
            (9 * side, -3),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            color=INK,
            fontsize=10,
        )
    axes.set_aspect("equal")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.set_xlabel("East (km)", color=INK)
    axes.set_ylabel("North (km)", color=INK)
    figure.legend(**LEGEND)
    write(figure, f"path_{flight}")


# --- Error and radius ---------------------------------------------------------------------


def spans(mask: np.ndarray, at: np.ndarray) -> list[tuple[float, float]]:
    """(from, to) of each unbroken stretch where the mask holds. It lasts until the next frame."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    last = len(at) - 1
    return [(at[start], at[min(stop, last)]) for start, stop in edges.reshape(-1, 2)]


def saved_live(flight: str) -> Run:
    """The live loop from where GPS is lost, as test_report.py saved it."""
    table = pd.read_csv(f"outputs/evaluation/scored_{flight}.csv")
    table = table[(table.method == LIVE) & (table.alert_limit_m == LIVE_LIMIT_M)]
    return Run(table.error_m, table.protection_m, table.t_s, table.distance_m)


def draw_radius(
    flight: str, run: Run, first: int, limit: float = LIVE_LIMIT_M, top_m: float | None = None
) -> None:
    """run[first] is the first frame without GPS. Nothing above top_m is drawn."""
    flown, scored = run.distance_m / 1000, slice(first, None)
    alarm = run.protection_m > limit
    outside = run.error_m[scored] > run.protection_m[scored]
    figure = new_figure(
        f"Error outside the claimed radius: {100 * outside.mean():.0f}% of frames. "
        f"Alarm on: {100 * alarm[scored].mean():.0f}%.",
        (WIDTH_IN, 4.4),
        f"Flight {flight}, live loop, counted from where GPS is lost. "
        "The radius should stay above the error.",
    )
    axes = style(figure.add_subplot())
    for start, stop in spans(alarm & (np.arange(len(run)) >= first), flown):
        axes.axvspan(start, stop, color=ALARM, alpha=0.28, linewidth=0)
    axes.axvspan(0, flown[first], color="#f1f1f1", linewidth=0)
    top = axes.get_xaxis_transform()  # x in km, y as a share of the height
    axes.text(flown[first] / 2, 0.97, "GPS on", transform=top, ha="center", va="top", color=MUTED)
    claimed = np.where(np.isfinite(run.protection_m), run.protection_m, np.nan)
    axes.plot(flown, claimed, color=COLOURS[LIVE], linewidth=1.8, label="Radius the monitor claims")
    axes.plot(flown, run.error_m, color=INK, linewidth=1.2, label="True error")
    worst = first + int(np.nanargmax(run.error_m[scored]))
    late = flown[worst] > 0.7 * flown[-1]  # then the label goes to the left, or it would not fit
    axes.annotate(
        f"largest error {run.error_m[worst]:.0f} m,\nalarm {'on' if alarm[worst] else 'OFF'}",
        (flown[worst], run.error_m[worst]),
        (-30 if late else 30, 85 if top_m is None else 12),  # clear of both curves
        textcoords="offset points",
        va="center",
        ha="right" if late else "left",
        color=INK,
        fontsize=9.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
        bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
    axes.axhline(limit, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
    axes.text(0.4, limit, f"alert limit\n{limit:.0f} m", va="bottom", color=INK, fontsize=10)
    axes.set(xlim=(0, flown[-1]), ylim=(0, top_m))
    axes.set_xlabel("Distance flown (km)", color=INK)
    axes.set_ylabel("Metres" if top_m is None else f"Metres, cut off at {top_m:.0f}", color=INK)
    axes.bar(0, 0, color=ALARM, alpha=0.45, label="Alarm on: radius over the limit")
    figure.legend(**LEGEND)
    write(figure, f"radius_{flight}")


# --- Invented flights ---------------------------------------------------------------------


def draw_invented_stanford(limit: float = LIVE_LIMIT_M) -> None:
    table = pd.read_csv(INVENTED_FRAMES)
    # An empty radius was infinite: nothing was promised on that frame.
    table = table[table.alert_limit_m == limit].fillna({"pl_m": np.inf})
    alarm = table.pl_m > limit
    hazardous = 100 * ((table.error_m > limit) & ~alarm).groupby(table.method).mean()
    alarm = 100 * alarm.groupby(table.method).mean()
    figure = new_figure(
        f"Hazardous frames go from {hazardous[OWN]:.1f}% to {hazardous[MONITOR_ROOT]:.1f}%, "
        f"alarms from {alarm[OWN]:.1f}% to {alarm[MONITOR_ROOT]:.0f}%",
        (WIDTH_IN, 4.5),
        f"INVENTED flights with planted wrong fixes: {table.flight.nunique()} flights, "
        f"alert limit {limit:.0f} m (dashed). Not a real result.",
    )
    panels, top = figure.subplots(1, 2, sharey=True), 2 * limit
    for axes, name in zip(panels, (OWN, MONITOR_ROOT), strict=True):
        part = table[table.method == name]
        # The diagram uses only errors and levels, so all flights can go in as one run.
        steps = np.arange(len(part))
        run = Run(part.error_m, part.pl_m, steps, steps)
        cells = draw_stanford(style(axes, NAMES[name]), [run], limit, top)
        axes.set_xlabel(f"Position error (m), {top:.0f} means {top:.0f} or more", color=INK)
    panels[0].set_ylabel("Claimed radius (m)", color=INK)
    panels[1].set_ylabel("")
    count_bar(figure, cells, panels)
    write(figure, "stanford_invented")


def draw_invented_tradeoff() -> None:
    table = pd.read_csv(INVENTED_CURVES)
    limits = (100.0, LIVE_LIMIT_M)
    highest = table[table.alert_limit_m.isin(limits)].hmi_pct.max()
    flights = pd.read_csv(INVENTED_FRAMES, usecols=["flight"]).flight.nunique()
    figure = new_figure(
        "How often each method is dangerously wrong without saying so",
        (WIDTH_IN, 4.6),
        f"INVENTED flights with planted wrong fixes: {flights} flights. Not a real result. "
        "Lower right is best.",
    )
    for axes, limit in zip(figure.subplots(1, len(limits), sharey=True), limits, strict=True):
        part = table[table.alert_limit_m == limit]
        curves = {short: part[part.method == name] for name, short in NAMES.items()}
        style(axes, f"Alert limit {limit:.0f} m")
        draw_tradeoff(axes, curves, [COLOURS[name] for name in NAMES], highest)
        axes.set_xlabel("Frames where a position is offered (%)", color=INK)
        axes.set_ylabel("Hazardous frames (%)" if limit == limits[0] else "", color=INK)
    handles, names = axes.get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, marker="o", markersize=8, markeredgecolor=SURFACE))
    names.append("dot: as it stands, line: radius scaled")
    figure.legend(handles, names, **LEGEND)
    write(figure, "tradeoff_invented")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flight", nargs="?", default="03")
    parser.add_argument("--tables", action="store_true", help="first remake the main tables")
    parser.add_argument("--saved", action="store_true", help="only the radius, from saved scores")
    parser.add_argument("--invented", type=int, default=60, metavar="N", help="with --tables")
    args = parser.parse_args()
    if args.saved:
        draw_radius(args.flight, saved_live(args.flight), 0, top_m=3 * LIVE_LIMIT_M)
        return
    if args.tables:
        real_table(args.flight)
        invented_table(args.invented, 1000)
    truth_csv = Path("data/processed") / args.flight / "truth.csv"
    draw_path(args.flight, truth_csv)
    run = read_run(live_path(args.flight), truth_csv)
    draw_radius(args.flight, run, live_first(args.flight))
    draw_invented_stanford()
    draw_invented_tradeoff()


if __name__ == "__main__":
    main()
