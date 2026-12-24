import getpass
import json
import platform
import subprocess
from pathlib import Path

import pytest
from smartdrone.eval.manifest import (
    ChangedSinceFreeze,
    check_frozen,
    code_files,
    describe,
    describe_code,
    differences,
    freeze,
    hash_weights,
    save,
)

ROOT = Path(__file__).parents[1]

MODULE = '''"""Docs."""
from dataclasses import dataclass
TILE_M = 210.0  # metres

@dataclass(frozen=True)
class Limits:
    min_inliers: int = 15

def spread(values, block_m: float = 1500.0):
    return values * 3
'''


def test_a_changed_setting_is_detected(tmp_path):
    path = tmp_path / "module.py"
    path.write_text(MODULE)
    frozen = describe_code([path], tmp_path)

    path.write_text(MODULE.replace("Docs", "Other words").replace("# metres", "# m"))
    assert differences(frozen, tmp_path) == []

    for old, new, expected in (
        ("210.0", "250.0", "TILE_M was 210.0, now 250.0"),
        ("= 15\n", "= 12\n", "Limits.min_inliers was 15, now 12"),
        ("1500.0", "900.0", "spread(block_m) was 1500.0, now 900.0"),
        ("* 3", "* 4", "the code changed"),  # a number inside a function has no name
    ):
        path.write_text(MODULE.replace(old, new))
        assert differences(frozen, tmp_path) == [f"module.py: {expected}"]


def test_a_manifest_does_not_say_whose_computer_made_it(tmp_path):
    script = "scripts/run_monitor.py"
    manifest = describe(script, ["data/raw", "03"], ["pyproject.toml"], ROOT)
    save(manifest, tmp_path / "result.manifest.json")
    text = (tmp_path / "result.manifest.json").read_text()
    assert ROOT.as_posix() not in text and json.dumps(str(ROOT))[1:-1] not in text
    assert ROOT / "python/smartdrone/integrity/monitor.py" in code_files(script, ROOT)

    for private in (str(tmp_path / "a.csv"), getpass.getuser(), platform.node()):
        with pytest.raises(ValueError):
            save({"command": [private]}, tmp_path / "private.json")
        assert not (tmp_path / "private.json").exists()


def test_the_freeze_covers_code_and_network_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    network = tmp_path / "torch" / "hub" / "checkpoints" / "net.pth"
    network.parent.mkdir(parents=True)
    root, frozen = tmp_path / "project", tmp_path / "project" / "configs" / "frozen.json"
    frozen.parent.mkdir(parents=True)
    module = root / "python" / "module.py"
    module.parent.mkdir()
    module.write_text(MODULE)

    def git(*args):
        who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        command = ["git", *who, "-c", "commit.gpgsign=false", *args]
        subprocess.run(command, cwd=root, check=True, capture_output=True)

    git("init")
    with pytest.raises(ChangedSinceFreeze, match="commit the code first"):
        freeze([module], ["net.pth"], root, frozen)
    git("add", ".")
    git("commit", "-m", "test")
    assert hash_weights(["net.pth"]) == {"net.pth": None}
    with pytest.raises(ChangedSinceFreeze, match="not downloaded yet: net.pth"):
        freeze([module], ["net.pth"], root, frozen)

    network.write_bytes(b"weights")
    freeze([module], ["net.pth"], root, frozen)
    assert str(tmp_path.name) not in frozen.read_text()
    check_frozen(frozen, root)
    network.write_bytes(b"other weights")
    with pytest.raises(ChangedSinceFreeze, match="net.pth: other weights"):
        check_frozen(frozen, root)
    network.write_bytes(b"weights")
    module.write_text(MODULE.replace("= 15", "= 12"))
    with pytest.raises(ChangedSinceFreeze, match="min_inliers was 15, now 12"):
        check_frozen(frozen, root)
