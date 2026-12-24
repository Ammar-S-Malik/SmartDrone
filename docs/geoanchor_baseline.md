# GeoAnchor as a baseline

[GeoAnchor](https://github.com/YusufGUNEL/GeoAnchor) (Yusuf Günel, MIT licence) is the closest
published system to this one. It also joins odometry, satellite matching and a particle filter. This
page says how it was run and scored next to ours, so that the comparison can be checked.

Script: [`run_geoanchor.py`](../scripts/run_geoanchor.py). Commit used: `a4fa4d0`.

## How it is run

- **Unchanged.** Its code sits in `data/raw/external/geoanchor`, which git ignores, with its own
  Python environment beside it. Our script starts its own program for whole flights and gives it only
  the flight and a name for the result. Every setting is its author's.
- **Same input.** It reads the same images, map and sensor table. The images are linked, not copied.
- **Not installed by this project.** Clone it at the commit above, make an environment beside it in
  `data/raw/external/geoanchor-env`, and install its `requirements.txt` there.

## How the two differ

| | GeoAnchor | This project |
|---|---|---|
| Finding the place | DINOv2, small | DINOv2, base |
| Matcher | LoFTR | XFeat with LighterGlue |
| Stretch with true positions | the first 20% of the frames | up to the first sharp turn |
| Image scale | from true positions, on flight 03 up to frame 245 | from the stretch with GPS |
| What it says about its error | a standard deviation, and an "unreliable" flag | a protection level: a radius at every frame |

**Its image scale uses later true positions.** Its calibration stretch on flight 03 ends at frame 153,
but the function that measures the scale opened frames up to number 245. That is fine for its author's
purpose, but a drone could not do it. Our script records which frames were opened and what the same
function gives when it only sees the calibration stretch: 0.1124 m per pixel instead of 0.1148, which
is 2% smaller. We left it as it is, so its scale holds a little information from the first 92 scored
frames. The record is in `outputs/phase2/geoanchor/truth_use_03.json`.

## How it is scored

It gives no radius, so a rule has to turn its output into one. **These rules were fixed before the
first run,** so the result could not choose them:

| Rule | Radius | Why |
|---|---|---|
| **3 sigma** (the main row) | 3 × its standard deviation, and none while its flag is on | the same factor as our Kalman baseline |
| 2 sigma | the same with 2 | its author calibrated the standard deviation to hold at 2 |
| Flag only | usable at every limit unless its flag is on | takes the flag at its word |

Its program saves the error and not the position. Adding the true position back gives exactly the
position it had estimated. Nothing else is taken from the truth.

Both systems are scored on the same frames, twice:

1. **After both calibrations.** Neither system is judged on frames it was fitted to. This is the fair
   comparison.
2. **As in the main table,** from the frame where our system loses GPS. GeoAnchor was still being
   fitted at the start of this one, which helps it.

A third row covers every frame, only to check that our run repeats its author's published result.

## Results on flight 03

A development flight for this project, and one that GeoAnchor's author has published results on.
Everything is in `results/phase2_geoanchor_03.csv`.

**Our run repeats the published one.** Over all 768 frames the median is 8.35 m (published: 8.35 m), 90%
of frames are within 19.5 m (20.0 m) and the largest error is 331 m (332 m). So this is GeoAnchor as its
author runs it.

**The fair window:** 615 frames after both calibrations. Intervals are 95%, from 11 stretches of 5 km.

| | GeoAnchor | This project, live loop |
|---|---|---|
| Median error | 8.1 m (7.6 to 9.2) | 6.2 m (5.5 to 7.4) |
| 90% of frames within | 18.0 m | 12.6 m |
| Largest error | 314 m | 40 m |
| Frames with an error over 200 m and no alarm | 0% | 0% |

**Hazardous / available**, in percent of the same frames:

| | 50 m | 100 m | 200 m |
|---|---|---|---|
| GeoAnchor, 3 sigma (main row) | 0 / 0 | 0 / 91.7 | 0 / 92.4 |
| GeoAnchor, 2 sigma | 0 / 83.9 | 0 / 92.4 | 0 / 92.4 |
| GeoAnchor, flag only | 0 / 92.4 | 0 / 92.4 | 0 / 92.4 |
| This project, filter's own radius | 0 / 99.2 | 0 / 99.7 | 0 / 99.7 |
| This project, live loop with the monitor | 0 / 0 | 0 / 86.8 | 0 / 96.3 |

In the second window, from the frame where our system loses GPS, the picture is the same: 8.3 m against
6.6 m, and at 100 m 88.8% available against 85.7%.

## What this says, and what it does not

- **Our positions are somewhat better on this flight.** We also tuned on it, so part of that is
  expected. It says nothing yet about other flights.
- **On trust, GeoAnchor does as well here.** It was over 100 m off three times, and its flag was on each
  time. It also offers a position at a limit of 50 m, where our monitor never does.
- **So this flight does not show that our monitor is needed.** No method here had a hazardous frame except
  a constant 50 m radius.
- **What was not tested:** wrong fixes that agree with each other. We inject them into our own records,
  which GeoAnchor cannot read, so it has not been put through that test.
- **Speed is not compared.** Both ran on a PC that was busy with other work.
