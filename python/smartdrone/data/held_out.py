"""The test flights stay closed until the settings are frozen, and every run on one is logged.

A test flight tells us something only if nothing could be adjusted after seeing it. So the
loaders in uav_visloc.py call `check` with the flight's name before they read anything. Every
flight passes that configs/splits.toml does not list under `test`. For one that is listed:

    1. configs/frozen_settings.json must exist, and settings, code and weights must match it
    2. scripts/reproduce.py must have started a run on it, which writes the run in the log

The first run needs nothing more. Any later one needs a written reason, and the log,
results/test_runs/log.json, keeps every run whatever came out of it.

This stops mistakes and good intentions. It cannot stop somebody who edits this file.
"""

import json
import os
import tomllib
from datetime import datetime
from pathlib import Path

from smartdrone.eval.manifest import check_frozen, git_state, save, toml_settings

ROOT = Path(__file__).parents[3]
RUN = "SMARTDRONE_TEST_RUN"  # the number of the open run, passed on to the scripts it starts


class Closed(Exception):
    """This test flight may not be opened now."""


def is_test(flight: str) -> bool:
    splits = tomllib.loads((ROOT / "configs" / "splits.toml").read_text(encoding="utf-8"))
    return flight.lower() in splits["test"]


def _log_path() -> Path:
    return ROOT / "results" / "test_runs" / "log.json"


def _log() -> list[dict]:
    path = _log_path()
    return json.loads(path.read_text(encoding="utf-8"))["runs"] if path.exists() else []


def _write(runs: list[dict]) -> None:
    _log_path().parent.mkdir(parents=True, exist_ok=True)
    save({"runs": runs}, _log_path())


def _measured() -> set[str]:
    """What may be new in flights.toml: tables of test flights, exactly as measured.

    A test flight's scale can only be measured once it may be opened, which is after the
    freeze. setup_flight.py does that without a choice and keeps a copy of what it wrote, so a
    table that was changed by hand afterwards is still refused.
    """
    lines = set()
    for path in (ROOT / "results").glob("setup_*.json"):
        flight = path.stem.removeprefix("setup_")
        table = json.loads(path.read_text(encoding="utf-8")).get("table")
        if table and is_test(flight):
            for key, value in toml_settings({flight: table}).items():
                lines.add(f"configs/flights.toml: {key} was absent, now {value}")
    return lines


def still_frozen() -> None:
    """Raise ChangedSinceFreeze unless everything is as it was when the settings were frozen."""
    check_frozen(ROOT / "configs" / "frozen_settings.json", ROOT, allowed=_measured())


def check(flight: str) -> None:
    """Raise unless this flight may be opened now. Call it before reading anything of it."""
    if not is_test(flight):
        return
    still_frozen()
    number = int(os.environ.get(RUN, 0))
    opened = [run["flight"] for run in _log() if run["run"] == number and "ended" not in run]
    if opened != [flight.lower()]:
        raise Closed(
            f"{flight} is a test flight. Only scripts/reproduce.py may open it, because that "
            "logs the run. See docs/test_protocol.md."
        )


def start(name: str, again: str | None, command: list[str]) -> int:
    """Log a new run on a held-out flight, or a held-out dataset, and return its number."""
    still_frozen()
    name, runs, reason = name.lower(), _log(), (again or "").strip()
    earlier = [run for run in runs if run["flight"] == name]
    if earlier and not reason:
        last = earlier[-1]
        raise Closed(
            f"{name} was already run on {last['started'][:10]} (run {last['run']}: "
            f"{last.get('outcome', 'never ended')}). A second look at a test flight weakens the "
            'result, so it needs a written reason, which is logged: --again "why"'
        )
    entry = {
        "run": len(runs) + 1,
        "flight": name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "commit": git_state(ROOT)["commit"],
        "command": command,
        "reason": reason or "the planned run",
    }
    _write([*runs, entry])
    os.environ[RUN] = str(entry["run"])
    return entry["run"]


def finish(number: int, outcome: str) -> None:
    """Close a run: from here on its flight is shut again."""
    runs = _log()
    for run in runs:
        if run["run"] == number:
            run |= {"ended": datetime.now().isoformat(timespec="seconds"), "outcome": outcome}
    _write(runs)
    os.environ.pop(RUN, None)
