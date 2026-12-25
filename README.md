# SmartDrone

A drone with no GPS can track its motion with a downward camera and correct the drift by
matching what it sees to a satellite map. That matching is usually accurate and sometimes
badly wrong with high confidence. This project builds an **integrity monitor** for it: at
every frame it reports a radius the true position should be inside, and it aims to raise an
alarm before the position becomes dangerously wrong.

## Result

**The navigation works on some new flights. The main claim, that the monitor beats simpler ways of
claiming a radius, did not hold.** The settings and the rule for success were
[fixed beforehand](docs/test_protocol.md), and each test flight was run once.

The whole loop on recorded flights, scored from the frame where GPS is lost, with an alert limit of
200 m:

| | 03, built on | 01, built on | 05, test | 06, test | 08 and 10, test |
|---|---|---|---|---|---|
| Median position error | 6.6 m | 18.7 m | 16.1 m | 9.5 m | could not start |
| Frames where the monitor allows the position to be used | 96.6% | 34.0% | 40.0% | 46.0% | 0% |
| Frames over the limit without an alarm | 0% | 0% | **2.1%** | 0% | – |

- **No better than a simpler rule.** The particle filter also claims a radius of its own. Widened until it
  is available as often as the monitor, it had no dangerous frame on the test flights. The monitor had one.
  Here both work on the same recorded filter output. The live run in the table filters anew and had nine.
- **A real error was missed.** On flight 05 the position was up to 482 m off, and the alarm came 55 s late.
  The likely cause is rising ground, which spoils map matching and motion tracking at the same time.
- **Against wrong map matches put in on purpose** the monitor had about a quarter of the dangerous frames
  that the filters' own radii had at the same availability. With two flights that is not certain.
- **Two of the four test flights could not be flown**, because too few images matched the map at the start.

**Changed since the test:** the monitor now also watches how the size of the ground changes from image to image,
so that rising ground no longer goes unseen. It catches hills put into the two development flights. With a limit
of 100 m this costs usable frames on flight 01, 17% instead of 23%. **No new flight has tested it**, and
everything above is the version from before the change.

![Error and claimed radius on test flight 05](docs/figures/radius_x05.png)

The [write-up](docs/writeup.md) has the details and the weaknesses, and the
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
