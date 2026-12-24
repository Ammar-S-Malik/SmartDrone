"""Are predicted probabilities honest? Of the fixes given 20%, one in five should be false."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from smartdrone.eval.plots import GRID, INK, MUTED, SERIES, SURFACE


def brier_score(probability: np.ndarray, happened: np.ndarray) -> float:
    """Mean squared gap between prediction and outcome. 0 is perfect; always saying 0.5
    scores 0.25. Easy to interpret, but it hardly notices rare, confident mistakes."""
    return float(np.mean((np.asarray(probability, float) - np.asarray(happened, float)) ** 2))


def _surprise(probability: np.ndarray, happened: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, float), 1e-12, 1 - 1e-12)
    y = np.asarray(happened, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(probability: np.ndarray, happened: np.ndarray) -> float:
    """Mean surprise, -log(probability given to what happened). 0 is perfect.

    Unlike the Brier score it punishes confident mistakes hard, which is what matters here: a
    false fix called 99.9% safe costs 6.9, one called 50% costs 0.7.
    """
    return float(np.mean(_surprise(probability, happened)))


def gain_interval(
    probability: np.ndarray,
    guess: np.ndarray,
    happened: np.ndarray,
    legs: np.ndarray,
    draws: int = 2000,
) -> tuple[float, float]:
    """95% interval for the log loss that `probability` saves over `guess`.

    Fixes of one leg share light, ground and errors, so whole legs are drawn at random, with
    repeats, instead of single fixes. If the interval holds 0, these data do not show which of
    the two is better. With few legs, or false fixes in few of them, it comes out too narrow.
    """
    saved = _surprise(guess, happened) - _surprise(probability, happened)
    parts = [saved[legs == leg] for leg in np.unique(legs)]
    rng = np.random.default_rng(0)
    means = [
        np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))]).mean()
        for _ in range(draws)
    ]
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def reliability(probability: np.ndarray, happened: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed share, for fixes grouped by predicted probability."""
    p, y = np.asarray(probability, float), np.asarray(happened, float)
    group = np.minimum((p * bins).astype(int), bins - 1)
    table = pd.DataFrame({"bin": group, "predicted": p, "observed": y})
    return table.groupby("bin").agg(
        count=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean")
    )


def reliability_plot(
    tables: dict[str, pd.DataFrame], path: str | Path, title: str, subtitle: str
) -> None:
    """One panel per model. Points above the diagonal: false more often than predicted.

    Each point carries its number of fixes, because a point made of three says very little.
    No error bars are drawn: neighbouring frames are not independent, so bars computed from
    these counts would look far too certain.
    """
    figure = Figure(figsize=(max(4.2 * len(tables), 6), 5), facecolor=SURFACE, layout="constrained")
    figure.suptitle(f"{title}\n", x=0.02, ha="left", color=INK, fontsize=13, fontweight="bold")
    figure.text(0.02, 0.925, subtitle, color=MUTED, fontsize=9.5, va="top")
    panels = figure.subplots(1, len(tables), squeeze=False)[0]
    for axes, (name, table) in zip(panels, tables.items(), strict=True):
        axes.set_facecolor(SURFACE)
        axes.set_title(name, loc="left", color=INK, fontsize=11, pad=10)
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color(GRID)
        axes.tick_params(colors=MUTED, length=0, pad=7)
        axes.grid(color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.plot([0, 100], [0, 100], color=MUTED, linewidth=1.2, linestyle=(0, (4, 2.7)))
        axes.plot(
            100 * table.predicted,
            100 * table.observed,
            "o",
            color=SERIES[0],
            markersize=9,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            clip_on=False,
            zorder=3,
        )
        for row in table.itertuples():
            above = row.observed <= 0.5
            axes.annotate(
                f"{row.count:,}",
                (100 * row.predicted, 100 * row.observed),
                xytext=(0, 9 if above else -9),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                color=INK,
                fontsize=9,
            )
        axes.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
        axes.set_xlabel("Predicted chance of being false (%)", color=INK)
    panels[0].set_ylabel("Actually false (%)", color=INK)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor=SURFACE)
