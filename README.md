# SmartDrone

A drone with no GPS can track its motion with a downward camera and correct the drift by
matching what it sees to a satellite map. That matching is usually accurate and sometimes
badly wrong with high confidence. This project builds an **integrity monitor** for it: at
every frame it reports a radius the true position should be inside, and it aims to raise an
alarm before the position becomes dangerously wrong.

**Status:** the whole loop runs on recorded flights, and has been tried on two development flights.
Scored from the frame where GPS is lost, with an alert limit of 200 m:

| | Flight 03 | Flight 01, harder ground |
|---|---|---|
| Median position error | 6.5 m | 20.0 m |
| Frames where the monitor allows the position to be used | 78.7% | 0.9% |
| Frames over the limit without an alarm | 0% | 0% |

These are not test results. The system was tuned on flight 03, and that flight's image scale was
measured with true positions from all of it. At a limit of 100 m the monitor allows no frame on
either flight. The test flights have not been run, so whether the monitor helps on new flights is
still open. The [write-up](docs/writeup.md) has the details and the weaknesses, and the
[design document](docs/design.md) explains each part.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
uv run ruff check .
```

`uv sync` also installs PyTorch built for NVIDIA GPUs (several GB). To check the image
matchers, which downloads their weights (about 120 MB) the first time:

```
uv run python scripts/check_matchers.py
```

## Data

Download the sample `UAV_VisLoc_example.zip` from the
[UAV-VisLoc repository](https://github.com/IntelliSensing/UAV-VisLoc) and unzip it to
`data/raw/uav_visloc_sample/`. Then:

```
uv run python scripts/prepare_uav_visloc.py data/raw/uav_visloc_sample 03
uv run python scripts/check_alignment.py data/raw/uav_visloc_sample 03 --every 8
```

The first command puts sensor values and true positions in separate files. The second is a
data check that uses the true positions: it registers sampled frames against the map and
reports the error in assumed heading, scale and position.

## Matcher test at the true location

```
uv run python scripts/match_true_location.py data/raw/uav_visloc_sample 03
```

Matches every frame to the map around its true position, so it tests the matchers only and is
not a navigation result. The summary is written to `results/`. Add `--gentle --resume` on a
shared PC or after an interrupted run.

```
uv run python scripts/match_wrong_location.py data/raw/uav_visloc_sample 03
```

The opposite test: each frame is matched to places it cannot be, and every accepted fit counts
as a false accept.

## Licence

Apache-2.0. See [LICENSE](LICENSE). Datasets and map imagery are not included and keep their
own terms.
