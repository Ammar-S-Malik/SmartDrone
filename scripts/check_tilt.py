"""Phase 1: which recorded angles say where the tilted camera is really looking?

A camera tilted by some angle sees the ground height * tan(angle) away from the point below the
aircraft. If that is what moves the position error at the true location, the error plotted
against tan(angle) must be a line whose slope is the flying height. The dataset's README calls
omega pitch and kappa roll; this compares that reading with the opposite one.

After each correction one constant offset remains, for the way the camera is mounted. It is
measured on one half of the flight and judged on the other, both ways round. This uses ground
truth throughout, so it is a check on the data and never part of navigation.

    uv run python scripts/check_tilt.py 03
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from smartdrone.geo.camera import tilt_offset


def held_out(ahead: np.ndarray, right: np.ndarray, first_half: np.ndarray) -> np.ndarray:
    """Error of each frame after removing the offset measured on the other half."""
    error = np.empty(len(ahead))
    for judged in (first_half, ~first_half):
        error[judged] = np.hypot(
            ahead[judged] - np.median(ahead[~judged]), right[judged] - np.median(right[~judged])
        )
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flight")
    args = parser.parse_args()

    rows = pd.read_csv(f"outputs/phase1/true_location_{args.flight}.csv")
    frames = pd.read_csv(Path("data/processed") / args.flight / "frames.csv")
    summary = []
    for name, group in rows[rows.accepted].groupby("matcher", sort=False):
        table = group.merge(frames, on="frame")
        ahead, right = table.ahead_m.to_numpy(), table.right_m.to_numpy()
        height, omega, kappa = (table[c].to_numpy() for c in ("height_m", "omega", "kappa"))
        first_half = (table.frame <= frames.frame.max() / 2).to_numpy()
        corrections = {
            "none": (0.0, 0.0),
            "as labelled": (
                height * np.tan(np.radians(omega)),
                height * np.tan(np.radians(kappa)),
            ),
            "swapped": tilt_offset(height, omega, kappa),
        }
        for label, (moved_ahead, moved_right) in corrections.items():
            error = held_out(ahead - moved_ahead, right - moved_right, first_half)
            summary.append(
                {
                    "matcher": name,
                    "correction": label,
                    "fits": len(table),
                    "median_m": np.median(error),
                    "p90_m": np.quantile(error, 0.9),
                    "over_30m_pct": 100 * (error > 30).mean(),
                    "height_m": np.median(height),
                    "slope_ahead_on_kappa_m": np.polyfit(np.tan(np.radians(kappa)), ahead, 1)[0],
                    "slope_right_on_omega_m": np.polyfit(np.tan(np.radians(omega)), right, 1)[0],
                }
            )
    table = pd.DataFrame(summary)
    out = Path("results") / f"phase1_tilt_{args.flight}.csv"
    table.to_csv(out, index=False, float_format="%.4g")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"summary in {out}")


if __name__ == "__main__":
    main()
