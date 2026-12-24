"""What produced a result: settings, code, inputs, network weights, versions and commit.

A number is only worth quoting if it can be traced to the exact settings behind it. Settings
are read from the source text, so nothing has to be imported (or a GPU present) to list them:

    settings  module constants in CAPITALS, defaults of dataclass fields and of functions
    code      a fingerprint of each file that ignores comments, docstrings and layout, so it
              also catches a number changed in the middle of a function

The values in configs/*.toml are settings too and are read the same way.

`freeze` saves these and the network weights before the test flights and the external test are
run. `check_frozen` then refuses to go on if any of them has changed, because a setting
adjusted after seeing the test data makes the test worthless.
"""

import ast
import getpass
import hashlib
import json
import os
import platform
import re
import subprocess
import tomllib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE = "smartdrone"
# A drive letter (not the end of "https://"), or a folder that starts at the root.
ABSOLUTE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![\w./:])/(?:home|Users|root|mnt|tmp)/")


class ChangedSinceFreeze(Exception):
    """The settings are not the frozen ones."""


# --- settings and code --------------------------------------------------------------------


def _find_module(name: str, root: Path) -> Path | None:
    parts = name.split(".")
    if parts[0] == PACKAGE:
        base = root.joinpath("python", *parts)
        found = [base.with_suffix(".py"), base / "__init__.py"]
    else:
        found = [root / "scripts" / f"{name}.py"]  # scripts may import each other
    return next((path for path in found if path.is_file()), None)


def code_files(script: str | Path, root: Path) -> list[Path]:
    """The script and every file of ours that it imports, directly or not."""
    waiting, seen = [root / script], set()
    while waiting:
        path = waiting.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                # "from package import module" and "from module import name" look the same.
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            waiting += [found for name in names if (found := _find_module(name, root))]
    return sorted(seen)


def _defaults(function: ast.FunctionDef) -> dict[str, str]:
    spec = function.args
    positional = [*spec.posonlyargs, *spec.args]
    pairs = list(
        zip(positional[len(positional) - len(spec.defaults) :], spec.defaults, strict=True)
    )
    pairs += [pair for pair in zip(spec.kwonlyargs, spec.kw_defaults, strict=True) if pair[1]]
    return {f"{function.name}({name.arg})": ast.unparse(value) for name, value in pairs}


def settings_in(source: str) -> dict[str, str]:
    """Every setting in one file, by name, as it is written there."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                name = ast.unparse(target).strip("()")
                if name.isupper():
                    found[name] = ast.unparse(node.value)
        elif isinstance(node, ast.ClassDef):
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and field.value is not None:
                    found[f"{node.name}.{ast.unparse(field.target)}"] = ast.unparse(field.value)
                elif isinstance(field, ast.FunctionDef):
                    inner = _defaults(field).items()
                    found |= {f"{node.name}.{name}": value for name, value in inner}
        elif isinstance(node, ast.FunctionDef):
            found |= _defaults(node)
    return found


def toml_settings(content: dict) -> dict[str, str]:
    """Every value of a parsed TOML file by its full name, such as "x01.tile_m".

    Tables in a list go by their name if they have one, as the stages of a flight do.
    """
    found = {}

    def walk(value, name: str) -> None:
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            value = {str(item.get("name", number)): item for number, item in enumerate(value)}
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{name}.{key}" if name else key)
        else:
            found[name] = repr(value)

    walk(content, "")
    return found


def fingerprint(source: str) -> str:
    """Changes when the code does, but not for comments, docstrings or formatting."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            if isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                del body[0]
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()[:16]


def describe_code(files: Iterable[Path], root: Path) -> dict[str, dict]:
    """The settings and the fingerprint of each file, by its path inside the project.

    Other files than .py and .toml have no settings to name, only a fingerprint of their text.
    """
    settings, code = {}, {}
    for path in files:
        source = path.read_text(encoding="utf-8")
        name = path.relative_to(root).as_posix()
        if path.suffix == ".py":
            found, code[name] = settings_in(source), fingerprint(source)
        else:
            found = toml_settings(tomllib.loads(source)) if path.suffix == ".toml" else {}
            text = json.dumps(found, sort_keys=True) if found else source
            code[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
        if found:
            settings[name] = found
    return {"settings": settings, "code": code}


# --- inputs, versions and commit ----------------------------------------------------------


def _read_cache(path: Path | None) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}


def _write_cache(path: Path | None, cache: dict) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")


def _digest(path: Path, name: str, cache: dict) -> str:
    stat = path.stat()
    known = cache.get(name)
    if known and known[:2] == [stat.st_size, stat.st_mtime_ns]:
        return known[2]
    with path.open("rb") as file:
        value = hashlib.file_digest(file, "sha256").hexdigest()
    cache[name] = [stat.st_size, stat.st_mtime_ns, value]
    return value


def hash_inputs(patterns: Iterable[str], root: Path, cache_path: Path | None = None) -> dict:
    """SHA-256 of each input. A pattern with * is hashed as one set of files.

    "flights.toml#x01" is only the table x01 of that file, so that a new flight in it does not
    make the results of all others look out of date.

    File names inside a set are not saved, as some datasets put the true position in them.
    Hashes are cached by size and time of change, because the maps are gigabytes.
    """
    cache, result = _read_cache(cache_path), {}

    def digest(path: Path) -> str:
        return _digest(path, path.relative_to(root).as_posix(), cache)

    with ThreadPoolExecutor(2) as pool:
        for pattern in patterns:
            name, _, table = pattern.partition("#")
            if table:
                content = tomllib.loads((root / name).read_text(encoding="utf-8")).get(table)
                text = json.dumps(content, sort_keys=True)
                result[pattern] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
                continue
            files = sorted(root.glob(pattern))
            if not files:
                raise FileNotFoundError(pattern)
            hashes = list(pool.map(digest, files))
            if "*" in pattern:
                together = hashlib.sha256("".join(hashes).encode()).hexdigest()
                result[pattern] = {"files": len(files), "sha256": together}
            else:
                result[pattern] = {"sha256": hashes[0]}
    _write_cache(cache_path, cache)
    return result


def weights_folder() -> Path:
    """Where PyTorch keeps downloaded weights, by its own rules, without importing it."""
    cache = os.environ.get("XDG_CACHE_HOME", "~/.cache")
    home = os.environ.get("TORCH_HOME", os.path.join(cache, "torch"))
    return Path(home).expanduser() / "hub" / "checkpoints"


def hash_weights(names: Iterable[str], cache_path: Path | None = None) -> dict[str, str | None]:
    """SHA-256 of network weights, by file name only. None for a file that is not there.

    The code names a network, but the file behind that name is downloaded from somebody else
    and could be replaced. Only its content shows that two runs used the same one.
    """
    cache, folder = _read_cache(cache_path), weights_folder()
    result = {
        name: _digest(folder / name, f"weights/{name}", cache)
        if (folder / name).is_file()
        else None
        for name in names
    }
    _write_cache(cache_path, cache)
    return result


def package_versions(root: Path) -> dict[str, str | None]:
    """Installed versions of the packages pyproject.toml asks for. None if not installed."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    wanted = [*project["project"]["dependencies"], *project["dependency-groups"]["vision"]]
    versions = {"python": platform.python_version()}
    for requirement in wanted:
        name = re.match(r"[\w.-]+", requirement)[0]
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(root: Path) -> dict:
    """The commit, and whether code or configs differ from it. New files count as different."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    try:
        changed = git("status", "--porcelain", "--", "python", "scripts", "configs", "uv.lock")
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


# --- saving and freezing ------------------------------------------------------------------


def describe(
    script: str, args: list[str], inputs: Iterable[str], root: Path, cache_path: Path | None = None
) -> dict:
    """Everything that decides what `script args` will produce."""
    return {
        "command": [script, *args],
        **git_state(root),
        "versions": package_versions(root),
        "inputs": hash_inputs(inputs, root, cache_path),
        **describe_code(code_files(script, root), root),
    }


def save(content: dict, path: Path) -> None:
    """Write JSON, refusing anything that says whose computer it came from."""
    text = json.dumps(content, indent=1)
    plain = text.replace("\\\\", "\\")  # JSON doubles every backslash
    if found := ABSOLUTE.search(plain):
        raise ValueError(f"absolute path in {path.name}: ...{plain[found.start() :][:40]}")
    for what, name in (("user", getpass.getuser()), ("machine", platform.node())):
        if name and re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", plain, re.I):
            raise ValueError(f"the {what} name appears in {path.name}")
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def freeze(files: Iterable[Path], weights: Iterable[str], root: Path, path: Path) -> None:
    """Save the settings, code and weights to be used on data held out so far, once."""
    if path.exists():
        raise ChangedSinceFreeze(f"{path.name} exists: the settings are already frozen")
    state = git_state(root)
    if state["commit"] is None or state["uncommitted_changes"]:
        raise ChangedSinceFreeze("commit the code first, so that the frozen version can be found")
    hashes = hash_weights(weights)
    if missing := [name for name, value in hashes.items() if value is None]:
        raise ChangedSinceFreeze(f"weights not downloaded yet: {', '.join(missing)}")
    about = {"frozen_on": date.today().isoformat(), "commit": state["commit"]}
    about |= {"python": platform.python_version(), "weights": hashes}
    save(about | describe_code(files, root), path)


def differences(frozen: dict, root: Path) -> list[str]:
    """What has changed in the frozen files since, one line per change."""
    present = [name for name in frozen["code"] if (root / name).is_file()]
    now = describe_code([root / name for name in present], root)
    changes = [f"{name}: the file is gone" for name in frozen["code"] if name not in present]
    for name in present:
        old, new = frozen["settings"].get(name, {}), now["settings"].get(name, {})
        lines = [
            f"{name}: {key} was {old.get(key, 'absent')}, now {new.get(key, 'absent')}"
            for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)
        ]
        if not lines and frozen["code"][name] != now["code"][name]:
            lines = [f"{name}: the code changed"]
        changes += lines
    return changes


def check_frozen(path: Path, root: Path, allowed: Iterable[str] = ()) -> None:
    """Raise unless settings, code and network weights are exactly the frozen ones.

    allowed holds changes that are not a choice of anybody's, as `differences` words them.
    """
    if not path.exists():
        raise ChangedSinceFreeze(f"{path.name} does not exist: freeze the settings first")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["python"].rsplit(".", 1)[0] != platform.python_version().rsplit(".", 1)[0]:
        raise ChangedSinceFreeze(f"frozen with Python {frozen['python']}, which reads code apart")
    changes = [change for change in differences(frozen, root) if change not in set(allowed)]
    for name, value in hash_weights(frozen["weights"]).items():
        if value != frozen["weights"][name]:
            changes.append(f"{name}: {'other weights' if value else 'the weights are gone'}")
    if changes:
        raise ChangedSinceFreeze("changed since the freeze:\n  " + "\n  ".join(changes))
