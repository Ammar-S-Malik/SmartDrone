"""Download the matcher weights and check that each matcher runs correctly.

Uses a generated pattern shifted by a known amount, so the right answer is known exactly.
This checks the installation only; it says nothing about matching drone frames to a map.

    uv run python scripts/check_matchers.py
"""

import time

import cv2
import numpy as np
import torch
from smartdrone.vision.matchers import NAMES, load

SHIFT = (40, 24)  # pixels in x and y


def test_pair(size: int = 640) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    canvas = np.full((size + 100, size + 100), 128, np.uint8)
    for _ in range(600):
        x, y = (int(v) for v in rng.integers(0, size + 100, 2))
        w, h = (int(v) for v in rng.integers(8, 60, 2))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), int(rng.integers(0, 256)), -1)
    dx, dy = SHIFT
    first = canvas[50 : 50 + size, 50 : 50 + size]
    second = canvas[50 - dy : 50 - dy + size, 50 - dx : 50 - dx + size]
    return first.copy(), second.copy()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} on {device}")
    first, second = test_pair()
    failed = []
    for name in NAMES:
        match = load(name, device)
        match(first, second)  # the first call also sets up the GPU, so it is not timed
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        points0, points1 = match(first, second)
        if device == "cuda":
            torch.cuda.synchronize()
        millis = 1000 * (time.perf_counter() - start)
        error = np.linalg.norm(points1 - points0 - SHIFT, axis=1)
        good = float((error < 3).mean()) if len(error) else 0.0
        memory = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0
        print(
            f"{name:7s} {len(error):5d} matches, {100 * good:5.1f}% within 3 px, "
            f"{millis:6.0f} ms, peak {memory:5.0f} MB"
        )
        if len(error) < 50 or good < 0.9:
            failed.append(name)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
