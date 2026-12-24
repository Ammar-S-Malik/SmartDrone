"""List, download and convert flights of the extended UAV-VisLoc set (Zenodo 24442075).

Without options this only lists the flights. A download needs both the flights and --yes,
because they are large. An interrupted download carries on where it stopped.

    uv run python scripts/download_uav_visloc.py
    uv run python scripts/download_uav_visloc.py --flights 05 10 --yes
    uv run python scripts/download_uav_visloc.py --flights 05 10 --unpack phi1

--unpack says which recorded angle the released images were turned by. The set does not state
it: see smartdrone/data/uav_visloc_extended.py. The converted flights are named x05 and so on,
in data/processed/uav_visloc_extended, and work as the dataset folder of the other scripts.
"""

import argparse
import hashlib
import json
import re
import shutil
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from smartdrone.data.uav_visloc_extended import TURNED, unpack

RECORD = "https://zenodo.org/api/records/24442075"
LICENCE = "cc-by-4.0"
LICENCE_TEXT = "https://creativecommons.org/licenses/by/4.0/legalcode.txt"
RAW = Path("data/raw/uav_visloc_extended")
CONVERTED = Path("data/processed/uav_visloc_extended")
KEEP_FREE = 10e9  # bytes always left on the disk
CHUNK = 1 << 20
ATTEMPTS = 5


def open_url(url: str, start: int = 0):
    """An open response, from byte `start` on if the server allows it."""
    headers = {"User-Agent": "dataset-downloader/1.0"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def flights_in(record: dict) -> dict[str, dict]:
    """Flight number -> its file entry (key, size, checksum, links)."""
    files = {file["key"]: file for file in record["files"]}
    return {key[:2]: files[key] for key in sorted(files) if re.fullmatch(r"\d\d\.zip", key)}


def check_space(folder: Path, needed: float) -> None:
    free = shutil.disk_usage(folder).free
    if free - needed < KEEP_FREE:
        raise SystemExit(
            f"not enough disk space: {needed / 1e9:.1f} GB needed and {KEEP_FREE / 1e9:.0f} GB "
            f"kept free, but only {free / 1e9:.1f} GB is free"
        )


def download(file: dict, folder: Path, opener: Callable = open_url, wait_s: float = 5) -> Path:
    """Fetch one file into folder, resuming a partial one, and check its MD5."""
    target = folder / file["key"]
    if target.exists():
        return target  # it only gets this name after passing the check
    partial = folder / (file["key"] + ".part")
    for attempt in range(ATTEMPTS):
        have = partial.stat().st_size if partial.exists() else 0
        if have >= file["size"]:
            break
        try:
            with opener(file["links"]["self"], have) as response:
                # 206 means "here is the rest"; anything else is the whole file again.
                with partial.open("ab" if response.status == 206 else "wb") as out:
                    while chunk := response.read(CHUNK):
                        out.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            print(f"  interrupted ({error}), attempt {attempt + 1} of {ATTEMPTS}", flush=True)
            time.sleep(wait_s)
    have = partial.stat().st_size if partial.exists() else 0
    if have < file["size"]:
        raise SystemExit(f"{target.name} is incomplete; run the same command again to go on")
    with partial.open("rb") as data:
        found = hashlib.file_digest(data, "md5").hexdigest()
    if f"md5:{found}" != file["checksum"]:
        raise SystemExit(f"{partial} is damaged (wrong checksum); delete it and try again")
    return partial.rename(target)


def roles() -> dict[str, str]:
    with open("configs/splits.toml", "rb") as file:
        splits = tomllib.load(file)
    found = {name: role for role in ("development", "calibration", "test") for name in splits[role]}
    return found | {name: f"excluded: {why}" for name, why in splits["excluded"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flights", nargs="+", default=[], help="flight numbers, e.g. 05 10")
    parser.add_argument("--yes", action="store_true", help="really download the chosen flights")
    parser.add_argument("--unpack", choices=TURNED, help="convert flights already downloaded")
    args = parser.parse_args()

    if args.unpack:
        CONVERTED.mkdir(parents=True, exist_ok=True)
        for flight in args.flights:
            with zipfile.ZipFile(RAW / f"{flight}.zip") as archive:
                # Everything unpacked is more than the result: the chips overlap.
                check_space(CONVERTED, sum(item.file_size for item in archive.infolist()))
            print(f"{flight} converted to {unpack(RAW / f'{flight}.zip', CONVERTED, args.unpack)}")
        return

    with open_url(RECORD) as response:
        record = json.load(response)
    licence = record["metadata"]["license"]["id"]
    if licence != LICENCE:
        raise SystemExit(f"the record's licence is now {licence!r}; read it before downloading")
    flights, role = flights_in(record), roles()
    unknown = sorted(set(args.flights) - set(flights))
    if unknown:
        raise SystemExit(f"no such flights: {', '.join(unknown)}")
    chosen = {name: flights[name] for name in args.flights or flights}
    print(f"{record['metadata']['title']}, licence {licence}")
    for name, file in chosen.items():
        have = "on disk" if (RAW / file["key"]).exists() else ""
        size = f"{file['size'] / 1e9:6.2f} GB"
        print(f"{name} {size}  {file['checksum']}  {role.get(f'x{name}', ''):12s} {have}")
    total = sum(file["size"] for file in chosen.values())
    print(f"total {total / 1e9:.2f} GB, disk has {shutil.disk_usage('.').free / 1e9:.1f} GB free")
    if not (args.flights and args.yes):
        print("nothing downloaded; that takes --flights and --yes")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    left = [RAW / file["key"] for file in chosen.values() if not (RAW / file["key"]).exists()]
    partial = sum(p.stat().st_size for p in RAW.glob("*.part") if p.with_suffix("") in left)
    check_space(RAW, sum(flights[path.stem]["size"] for path in left) - partial)
    # The licence asks for credit, so the authors and title are kept with the data.
    (RAW / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    with open_url(LICENCE_TEXT) as response:
        (RAW / "LICENSE-CC-BY-4.0.txt").write_bytes(response.read())
    for file in chosen.values():
        print(f"downloading {file['key']}", flush=True)
        download(file, RAW)


if __name__ == "__main__":
    main()
