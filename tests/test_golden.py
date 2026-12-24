"""The Python code must still give the answers in tests/golden, which the Rust port is held to.

A failure means behaviour changed. If that was the intention, run scripts/make_golden.py again and
change the port to match. The tolerance of a case allows for another processor or numpy version,
where the last digit of sin, cos and exp may differ, and for nothing more.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from smartdrone.fusion.particle import ParticleSettings, default_false_probability
from smartdrone.integrity.monitor import MonitorSettings

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from make_golden import ANSWERS, FILES, FILTER_SETTINGS, MONITOR_SETTINGS, differences, listed  # noqa: E402, I001

GOLDEN = {
    name: json.loads((Path(__file__).parent / "golden" / f"{name}.json").read_text("utf-8"))
    for name in FILES
}
CASES = [
    pytest.param(kind, case, id=f"{kind}-{case['name']}")
    for content in GOLDEN.values()
    for kind, cases in content.items()
    if kind != "notes"
    for case in cases
]


@pytest.mark.parametrize(("kind", "case"), CASES)
def test_python_still_gives_the_golden_answer(kind, case):
    if case.get("refused"):
        with pytest.raises(ValueError):
            ANSWERS[kind](case["input"])
        return
    wrong = differences(case["expected"], ANSWERS[kind](case["input"]), case["tolerance"])
    assert not wrong, "\n".join(wrong[:5])


def test_the_cases_use_the_default_settings():
    # The settings are written in the cases, so without this a new default would go unnoticed.
    for case in GOLDEN["5_monitor"]["monitor"]:
        varied = ("alert_limit_m", "windows_m", "witness", "witness_m")
        chosen = {name: case["input"]["settings"][name] for name in varied}
        if not case.get("refused"):
            assert chosen.pop("windows_m") == list(MonitorSettings().windows_m)
        default = listed(replace(MonitorSettings(), **chosen), MONITOR_SETTINGS)
        assert case["input"]["settings"] == default
    filters = GOLDEN["4_particle"]
    for case in filters["particles"] + filters["particles_own_random"]:
        chosen = {name: case["input"]["settings"][name] for name in ("count", "inject_share")}
        default = listed(replace(ParticleSettings(), **chosen), FILTER_SETTINGS)
        assert case["input"]["settings"] == default
        assert case["input"]["false_probability"] == default_false_probability(None)
    (alone,) = filters["particles_own_random"]
    assert alone["input"]["settings"] == listed(ParticleSettings(), FILTER_SETTINGS)
