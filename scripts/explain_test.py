"""Why the test came out as it did. Made after the result was known, so it only explains.

    uv run python scripts/explain_test.py x05 x06

Reads only what the planned runs saved, so no test flight is opened again. It writes:

    results/test_silent_errors.csv   each stretch where the live loop was over the limit and said
                                     nothing, with the claimed radius and the motion measured there
    results/test_motion_scale.csv    how often a frame got a map fix, by how much too long or too
                                     short the motion around it was measured

The scale of a flight is measured on its first leg and assumes flat ground. Where the ground is
higher, the aircraft is closer to it, each pixel covers less, and measured steps come out too long.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from main_table import LIVE_LIMIT_M
from smartdrone.eval.plots import LIVE

BANDS = (0, 0.9, 1.1, 1.25, np.inf)  # measured step over true step


def live(flight: str) -> pd.DataFrame:
    """The live loop per frame: error, level, whether it had a fix, and measured over true step."""
    table = pd.read_csv(f"outputs/evaluation/scored_{flight}.csv")
    table = table[(table.method == LIVE) & (table.alert_limit_m == LIVE_LIMIT_M)].set_index("frame")
    steps = pd.read_csv(f"outputs/phase2/odometry_{flight}.csv").set_index("frame")
    details = pd.read_csv(f"outputs/phase2/navigation_details_{flight}_al200.csv")
    table["fixed"] = details.set_index("frame").fix_from.notna()
    measured = np.hypot(steps.de, steps.dn).where(steps.ok)
    table["ratio"] = measured / table.distance_m.diff()
    return table


def silent(flight: str, table: pd.DataFrame) -> list[dict]:
    bad = (table.error_m > LIVE_LIMIT_M) & (table.protection_m <= LIVE_LIMIT_M)
    rows = []
    for _, part in table[bad].groupby((~bad).cumsum()[bad]):
        first, last = part.index[0], part.index[-1]
        # Back to the last fix before it, which is where the error started to grow.
        before = table.index[(table.index < first) & table.fixed]
        since = table.loc[(before[-1] if len(before) else table.index[0]) + 1 : last]
        # Nobody is told before the next frame, so the silence lasts until then.
        after = table.t_s[table.index > last]
        rows.append(
            {
                "flight": flight,
                "first_frame": first,
                "last_frame": last,
                "silent_s": (after if len(after) else part.t_s).iloc[0] - part.t_s.iloc[0],
                "largest_error_m": part.error_m.max(),
                "largest_level_m": part.protection_m.max(),
                "frames_since_last_fix": len(since),
                "level_at_last_fix_m": table.protection_m.get(since.index[0] - 1),
                "measured_over_true_step": since.ratio.median(),
            }
        )
    return rows


def by_scale(flight: str, table: pd.DataFrame) -> pd.DataFrame:
    # One step is noisy, and the ground changes slowly.
    around = table.ratio.rolling(5, center=True, min_periods=2).median().dropna()
    band = pd.cut(around, BANDS)
    fixed = table.fixed[around.index].groupby(band, observed=True).agg(["size", "mean"])
    fixed = fixed.rename(columns={"size": "frames", "mean": "with_fix_pct"})
    fixed.with_fix_pct *= 100
    return fixed.rename_axis("measured_over_true_step").reset_index().assign(flight=flight)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flights", nargs="+")
    flights = {name: live(name) for name in parser.parse_args().flights}
    errors = pd.DataFrame([row for name, table in flights.items() for row in silent(name, table)])
    scale = pd.concat([by_scale(name, table) for name, table in flights.items()])
    for name, table in (("silent_errors", errors), ("motion_scale", scale)):
        out = Path("results") / f"test_{name}.csv"
        table.to_csv(out, index=False, float_format="%.4g")
        print(f"{out.as_posix()}\n{table.round(2).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
