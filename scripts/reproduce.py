"""Remake every result of one flight, in order, with one command.

    uv run python scripts/reproduce.py configs/flight_03.toml --list
    uv run python scripts/reproduce.py configs/flight_03.toml

A stage is skipped when its outputs are newer than its inputs and than all the code it uses.
Beside its first output, each stage that runs leaves a .manifest.json saying what made it. If
something is newer but the manifest shows the same content, as after editing a comment, the
stage is skipped too.

A config may name a `template` with the stages and give only what differs, such as the flight.

--freeze saves the settings, the code and the network weights. The test flights, and a config
with `external = true`, are refused before that and if anything has changed since. They are run
once: each run is logged, and another one has to be given a reason with --again. See
docs/test_protocol.md.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from smartdrone.data import held_out
from smartdrone.eval.manifest import (
    ChangedSinceFreeze,
    code_files,
    describe,
    describe_code,
    freeze,
    hash_inputs,
    hash_weights,
    save,
    weights_folder,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "frozen_settings.json"
HASHES = ROOT / "outputs" / "input_hashes.json"


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    args: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    weights: tuple[str, ...] = ()
    gpu_gb: float = 0.0
    checks_itself: bool = False
    not_on_test: bool = False
    pending: str = ""


def load_config(path: Path) -> tuple[dict, list[Stage]]:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    if "template" in config:
        template = (ROOT / config["template"]).read_text(encoding="utf-8")
        config = tomllib.loads(template) | config
    names = {"dataset": config["dataset"], "flight": config["flight"]}
    names["number"] = config["flight"].removeprefix("x")
    stages, made = [], set()
    for entry in config["stage"]:
        for key in ("args", "inputs", "outputs", "weights"):
            entry[key] = tuple(text.format(**names) for text in entry.get(key, ()))
        stage = Stage(**entry)
        for text in (stage.script, *stage.args, *stage.inputs, *stage.outputs):
            if Path(text).is_absolute() or ".." in Path(text).parts:
                raise SystemExit(f"{stage.name}: {text} is not inside the project folder")
        if not stage.pending and not stage.outputs:
            raise SystemExit(f"{stage.name}: a stage needs at least one output")
        if stage.name in [other.name for other in stages] or made & set(stage.outputs):
            raise SystemExit(f"{stage.name}: the name or an output is used twice")
        made |= set(stage.outputs)
        stages.append(stage)
    return config, stages


def files_of(pattern: str) -> list[Path]:
    """The files an input stands for. "flights.toml#x01" is only the table x01 of that file."""
    return list(ROOT.glob(pattern.partition("#")[0]))


def manifest_path(stage: Stage) -> Path:
    return (ROOT / stage.outputs[0]).with_suffix(".manifest.json")


def same_content(stage: Stage) -> bool:
    """Whether the saved manifest has the same command, inputs and code as now."""
    path = manifest_path(stage)
    if not path.exists() or not all(files_of(pattern) for pattern in stage.inputs):
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    code = describe_code(code_files(stage.script, ROOT), ROOT)["code"]
    if [saved["command"], saved["code"]] != [[stage.script, *stage.args], code]:
        return False
    weights = hash_weights(stage.weights, HASHES)
    if None in weights.values() or saved["weights"] != weights:
        return False
    return saved["inputs"] == hash_inputs(stage.inputs, ROOT, HASHES)


def why_run(stage: Stage, remade: set[str]) -> str | None:
    """Why this stage has to run, or None if its outputs are up to date.

    remade holds outputs of earlier stages that are only planned, so not there to compare.
    """
    missing = [name for name in stage.outputs if not (ROOT / name).exists()]
    if missing:
        return f"{missing[0]} does not exist"
    if changed := [name for name in stage.inputs if name in remade]:
        return f"{changed[0]} is remade"
    newer = newer_than_outputs(stage)
    return None if newer is None or same_content(stage) else f"{newer} is newer"


def newer_than_outputs(stage: Stage) -> str | None:
    oldest = min((ROOT / name).stat().st_mtime for name in stage.outputs)
    for path in code_files(stage.script, ROOT):
        if path.stat().st_mtime > oldest:
            return path.relative_to(ROOT).as_posix()
    for pattern in stage.inputs:
        if any(path.stat().st_mtime > oldest for path in files_of(pattern)):
            return pattern
    for name in stage.weights:
        path = weights_folder() / name
        if path.is_file() and path.stat().st_mtime > oldest:
            return name
    return None


def free_gpu_gb() -> float:
    """Free memory of the first GPU, the one PyTorch uses. 0 if there is none."""
    command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
        return float(done.stdout.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


def run(stage: Stage) -> None:
    if stage.gpu_gb and (free := free_gpu_gb()) < stage.gpu_gb:
        raise SystemExit(
            f"{stage.name} needs {stage.gpu_gb:.1f} GB of free GPU memory and {free:.1f} GB is "
            "free. Close whatever is using the GPU, or leave these stages out with --no-gpu."
        )
    # Taken before the run, so that it describes the code that was actually started.
    manifest = describe(stage.script, list(stage.args), stage.inputs, ROOT, HASHES)
    start = time.time()
    done = subprocess.run([sys.executable, stage.script, *stage.args], cwd=ROOT)
    if done.returncode:
        raise SystemExit(
            f"\n{stage.name} FAILED (exit code {done.returncode}). Nothing after it was run. "
            f"Once it is fixed, carry on with --from {stage.name}"
        )
    for name in stage.outputs:
        path = ROOT / name
        # The clocks of some disks are coarse, so allow two seconds.
        old = path.exists() and path.stat().st_mtime < start - 2 and not stage.checks_itself
        if old or not path.exists():
            raise SystemExit(f"\n{stage.name} finished but did not write {name}")
    if describe_code(code_files(stage.script, ROOT), ROOT)["code"] != manifest["code"]:
        raise SystemExit(f"\nthe code changed while {stage.name} was running: run it again")
    # After the run, because the first run is what downloads them.
    manifest["weights"] = hash_weights(stage.weights, HASHES)
    if missing := [name for name, value in manifest["weights"].items() if value is None]:
        print(f"WARNING: no weights called {', '.join(missing)}, so the manifest cannot name them")
    save(manifest, manifest_path(stage))
    print(f"--- {stage.name} done in {time.time() - start:.0f} s\n", flush=True)


def choose(stages: list[Stage], first: str | None, last: str | None) -> list[Stage]:
    names = [stage.name for stage in stages]
    for name in (first, last):
        if name is not None and name not in names:
            raise SystemExit(f"no stage {name!r}; choose from {', '.join(names)}")
    begin = names.index(first) if first else 0
    end = names.index(last) + 1 if last else len(names)
    if begin >= end:
        raise SystemExit(f"{first} comes after {last}")
    return stages[begin:end]


def freeze_all(config: dict, stages: list[Stage]) -> None:
    if "freeze_stages" not in config:
        raise SystemExit("this config has no freeze_stages: freeze with configs/flight_x01.toml")
    wanted = [stage for stage in stages if stage.name in config["freeze_stages"]]
    files = {path for stage in wanted for path in code_files(stage.script, ROOT)}
    files |= {ROOT / name for name in config["freeze_files"]}
    weights = sorted({name for stage in wanted for name in stage.weights})
    freeze(sorted(files), weights, ROOT, FROZEN)
    print(f"settings of {len(files)} files saved in {FROZEN.relative_to(ROOT).as_posix()}")


def run_all(chosen: list[Stage], only_list: bool, no_gpu: bool, held: bool) -> None:
    remade: set[str] = set()  # with --list, outputs that would be made again
    stale: set[str] = set()  # outputs that should be made again but were left out
    for stage in chosen:
        needs = f"GPU {stage.gpu_gb:.1f} GB" if stage.gpu_gb else "CPU"
        skipped = "not for test flights" if held and stage.not_on_test else stage.pending
        reason = None if skipped else why_run(stage, remade)
        if skipped:
            state, note = "left out" if held and stage.not_on_test else "pending", skipped
        elif reason is None:
            state, note = "up to date", ""
        elif stage.gpu_gb and no_gpu:
            state, note = "left out", reason
            stale |= set(stage.outputs)
        elif lacking := [p for p in stage.inputs if p not in remade and not files_of(p)]:
            state, note = "BLOCKED", f"no {lacking[0]}"
        else:
            state, note = "run", reason
            if only_list:
                remade |= set(stage.outputs)
        if old := [name for name in stage.inputs if name in stale and state == "run"]:
            note += f"; uses an out-of-date {old[0]}"
        print(f"{stage.name:21s} {needs:10s} {state:10s} {note}", flush=True)
        if only_list:
            continue
        if state == "BLOCKED":
            raise SystemExit(f"\n{stage.name} cannot run: {note}. Make it with an earlier stage.")
        if state == "run":
            run(stage)


def run_held_out(chosen: list[Stage], name: str, again: str | None, no_gpu: bool) -> None:
    """The same for data that is held out: log the run, and keep its results apart."""
    number = held_out.start(name, again, sys.argv[1:])
    outcome, begun = "stopped", time.time() - 2  # some disks have coarse clocks
    try:
        run_all(chosen, False, no_gpu, True)
        outcome = "finished"
    except SystemExit as stop:
        outcome = f"stopped: {str(stop).strip().splitlines()[0]}"
        raise
    finally:
        held_out.finish(number, outcome)
        # A later run writes over these files, but both results have to stay.
        kept = ROOT / "results" / "test_runs" / f"run_{number}_{name}"
        for path in [ROOT / output for stage in chosen for output in stage.outputs]:
            new = path.exists() and path.stat().st_mtime >= begun
            if new and path.parent == ROOT / "results":
                kept.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, kept)
        print(f"run {number} on {name} {outcome}; logged in results/test_runs/log.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--list", action="store_true", help="show the plan and run nothing")
    parser.add_argument("--from", dest="first", metavar="STAGE", help="start at this stage")
    parser.add_argument("--until", dest="last", metavar="STAGE", help="stop after this stage")
    parser.add_argument("--no-gpu", action="store_true", help="leave out stages that need the GPU")
    parser.add_argument("--freeze", action="store_true", help="save the settings, run nothing")
    parser.add_argument("--again", metavar="WHY", help="why held-out data is run another time")
    args = parser.parse_args()
    config, stages = load_config(args.config)

    chosen = choose(stages, args.first, args.last)
    held = bool(config.get("external")) or held_out.is_test(config["flight"])
    try:
        if args.freeze:
            freeze_all(config, stages)
        elif not held:
            run_all(chosen, args.list, args.no_gpu, False)
        elif args.list:
            held_out.still_frozen()
            run_all(chosen, True, args.no_gpu, True)
        else:
            run_held_out(chosen, config["flight"], args.again, args.no_gpu)
    except (ChangedSinceFreeze, held_out.Closed) as problem:
        raise SystemExit(f"refused: {problem}") from None


if __name__ == "__main__":
    main()
