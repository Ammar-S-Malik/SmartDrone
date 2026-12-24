"""Pictures of a scored run, saved to files."""

import itertools
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from smartdrone.eval.metrics import Run

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
HAZARD = "#dc3c3d"
# One hue, light to dark, for counts.
COUNTS = LinearSegmentedColormap.from_list("counts", ["#9dc8f7", "#338ced", "#0e3d7e"])
# Fixed order, chosen to stay distinguishable with colour-blind vision.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

# The methods as every table and figure names them.
ODOMETRY = "Odometry only"
KALMAN = "Kalman filter, 3 sigma"
CONSTANT = "Particle filter, constant 50 m"
OWN = "Particle filter, own 99% radius"
MONITOR_FLAT = "Particle filter + monitor, flat"
MONITOR_ROOT = "Particle filter + monitor, terms_root"
LIVE = "Live loop, terms_root monitor"
# One colour per method, everywhere. The live loop is the terms_root system flown from images,
# so it shares that colour. Any two of the five compared in one chart stay apart by at least 10
# (OKLab, x100) for red-blind and green-blind readers. Odometry is only drawn beside the true
# path and the estimate.
COLOURS = {
    ODOMETRY: "#ec4647",
    KALMAN: "#666666",
    CONSTANT: "#191919",
    OWN: "#ee7fac",
    MONITOR_FLAT: "#008a17",
    MONITOR_ROOT: "#257de0",
    LIVE: "#257de0",
}


def new_figure(title: str, size: tuple[float, float], subtitle: str = "") -> Figure:
    figure = Figure(figsize=size, facecolor=SURFACE, layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    if subtitle:  # drawn as a second title line, so that the layout leaves room for it
        figure.suptitle(f"{title}\n", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
        figure.text(0.01, 1 - 0.42 / size[1], subtitle, ha="left", color=MUTED, fontsize=10)
    return figure


def style(axes: Axes, title: str = "") -> Axes:
    axes.set_facecolor(SURFACE)
    axes.set_title(title, loc="left", color=MUTED, fontsize=9.5)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0)
    return axes


def save(figure: Figure, path: str | Path) -> None:
    """The format follows the file name. The same picture always gives the same file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"svg.hashsalt": "smartdrone"}):
        no_date = {"Date": None} if Path(path).suffix == ".svg" else None
        figure.savefig(path, dpi=200, facecolor=SURFACE, metadata=no_date)


def draw_stanford(axes: Axes, runs: Sequence[Run], alert_limit_m: float, top_m: float):
    """Error against protection level, one count per frame. Returns the coloured cells.

    Above the diagonal the claim was true. Below it, it was false. The red box is where that is
    dangerous: the error is past the alert limit and the system still says all is well.
    """
    error = np.concatenate([run.error_m for run in runs])
    level = np.concatenate([run.protection_m for run in runs])
    limit, top = alert_limit_m, top_m
    available = level <= limit
    hazardous = available & (error > limit)
    misleading = available & (error > level) & ~hazardous
    normal = available & ~hazardous & ~misleading

    box = Rectangle((limit, 0), top - limit, limit, facecolor=HAZARD, alpha=0.13, linewidth=0)
    axes.add_patch(box)
    axes.add_patch(
        Polygon([(0, 0), (limit, limit), (limit, 0)], facecolor=MUTED, alpha=0.10, linewidth=0)
    )
    known = np.isfinite(error)  # frames without a position have no error to plot
    # Just inside the last bin, so that clipped values are drawn.
    edge = np.nextafter(top, 0)
    *_, cells = axes.hist2d(
        np.minimum(error[known], edge),
        np.minimum(level[known], edge),
        bins=np.linspace(0, top, 76),
        cmap=COUNTS,
        norm=LogNorm(vmin=1),
        cmin=1,
        rasterized=True,  # thousands of small squares would make an SVG of several MB
    )
    axes.plot([0, top], [0, top], color=MUTED, linewidth=1)
    axes.axhline(limit, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
    axes.axvline(limit, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
    backing = {"facecolor": SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 2}

    def label(x, y, name, meaning, share, **style):
        text = f"{name}: {100 * share.mean():.1f}%\n{meaning}"
        style = {"color": INK, "fontsize": 9.5, "bbox": backing} | style
        axes.text(x, y, text, **style)

    # Errors are mostly small, so the labels leave the left edge free for the counts.
    gap, left = 0.015 * top, 0.28 * limit
    label(left, top - 2 * gap, "ALARM", "position withheld", ~available, va="top")
    label(left, limit - gap, "Normal", "inside the radius", normal, va="top")
    label(limit - gap, 0.3 * limit, "Misleading", "outside the radius", misleading, ha="right")
    label(
        top - gap,
        limit - gap,
        "HAZARDOUS",
        "too far off, no alarm",
        hazardous,
        ha="right",
        va="top",
        fontweight="bold",
    )
    axes.set(xlim=(0, top), ylim=(0, top), aspect="equal")
    axes.set_xlabel("Position error (m)", color=INK)
    axes.set_ylabel("Protection level (m)", color=INK)
    return cells


def count_bar(figure: Figure, cells, axes) -> None:
    bar = figure.colorbar(cells, ax=axes, shrink=0.55, pad=0.02)
    bar.set_label("Frames per cell (log scale)", color=MUTED)
    bar.ax.tick_params(which="both", colors=MUTED, length=0)
    bar.outline.set_visible(False)


def stanford_diagram(
    runs: Sequence[Run], alert_limit_m: float, path: str | Path, title: str
) -> None:
    frames = sum(len(run) for run in runs)
    figure = new_figure(title, (7.6, 6.6))
    axes = style(
        figure.add_subplot(),
        f"{frames:,} frames, alert limit {alert_limit_m:g} m. "
        f"Values past {2.5 * alert_limit_m:g} m sit on the edge.",
    )
    cells = draw_stanford(axes, runs, alert_limit_m, 2.5 * alert_limit_m)
    count_bar(figure, cells, axes)
    save(figure, path)


def draw_tradeoff(
    axes: Axes, curves: dict[str, pd.DataFrame], colours: Sequence[str], highest_pct: float
) -> None:
    """HMI against availability for several methods, from metrics.tradeoff. Lower right is best.

    Each line scales one method's protection levels. The dot is the method as it stands. A
    method with the same radius on every frame is offered always or never, so it has no line.
    """
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    dashes = ("-", (0, (5, 1.5)), (0, (2, 1.2)), "-")  # so that colour is not the only sign
    looks = zip(curves.items(), colours, itertools.cycle(dashes), strict=False)
    for (name, curve), colour, dash in looks:
        constant = curve.availability_pct.nunique() <= 2
        axes.plot(
            curve.availability_pct,
            curve.hmi_pct,
            color=colour,
            linewidth=0 if constant else 2,
            linestyle=dash,
            solid_joinstyle="round",
            solid_capstyle="round",
            label="_nolegend_" if constant else name,
        )
        now = curve.iloc[(np.log(curve.factor)).abs().argmin()]
        axes.plot(
            now.availability_pct,
            now.hmi_pct,
            "o",
            color=colour,
            markersize=9,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            linestyle="none",
            zorder=3,
            clip_on=False,
            label=name if constant else "_nolegend_",
        )
    # A little room on every side, for the dots at zero and at the top.
    axes.set(xlim=(-2, 102), ylim=(-0.04 * highest_pct, 1.05 * highest_pct))
    axes.set_xlabel("Availability (% of frames)", color=INK)
    axes.set_ylabel("HMI (% of frames)", color=INK)


def tradeoff_curve(
    curves: dict[str, pd.DataFrame], alert_limit_m: float, path: str | Path, title: str
) -> None:
    if len(curves) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} methods fit on one chart")
    figure = new_figure(title, (7.6, 4.8))
    axes = style(
        figure.add_subplot(),
        f"Alert limit {alert_limit_m:g} m. Each line scales one method's protection levels; "
        "the dot is the method as it stands.",
    )
    draw_tradeoff(axes, curves, SERIES, max(curve.hmi_pct.max() for curve in curves.values()))
    if len(curves) > 1:
        axes.legend(frameon=False, labelcolor=INK, loc="upper left")
    save(figure, path)
