"""Split a UAV-VisLoc flight's CSV into separate sensor and truth files.

uv run python scripts/prepare_uav_visloc.py data/raw/uav_visloc_sample 03
"""

import argparse
from pathlib import Path

from smartdrone.data.uav_visloc import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="folder holding the flight folders")
    parser.add_argument("flight", help="flight number, e.g. 03")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    out = args.out / args.flight
    prepare(args.dataset / args.flight / f"{args.flight}.csv", out)
    print(f"wrote {out / 'frames.csv'} and {out / 'truth.csv'}")


if __name__ == "__main__":
    main()
