# How it works

A drone flies with no GPS. It has a camera pointing down, a compass heading, a height, two tilt
angles and a satellite map. This document follows one camera frame through the system, from raw
image to the final answer: a position, and a radius the true position should be inside.

Each section says what a part does, why it was chosen, and where it fails.

**Status.** The whole loop runs on a real flight, one frame at a time: odometry, map search,
matching, the particle filter and the integrity monitor ([the live loop](#the-live-loop)). A
learned false-fix probability was tried and did not beat a fixed one, so no filter uses it (section 10).
Four test flights were then run once with every setting frozen. **The monitor did not beat simpler methods
there** (section 12).

**About the numbers.** Every measured number names the file in [`results/`](../results) it came
from. Unless they say otherwise they are from flight 03 of the UAV-VisLoc dataset. That is a
development flight: settings were chosen while looking at it, so other flights may do worse. The
second development flight, x01, does (section 12). Numbers called "settings" come from the code.
Numbers in worked examples are made up to show the arithmetic, unless they say otherwise.

## Contents

1. [The pipeline](#1-the-pipeline)
2. [Ground scale and tilt](#2-ground-scale-and-tilt)
3. [Metres, not degrees](#3-metres-not-degrees)
4. [Map crops](#4-map-crops)
5. [Retrieval: where on the map could this be?](#5-retrieval-where-on-the-map-could-this-be)
6. [Matching, and checking the fit](#6-matching-and-checking-the-fit)
7. [Odometry](#7-odometry)
8. [The Kalman filter](#8-the-kalman-filter)
9. [The particle filter](#9-the-particle-filter)
10. [False-fix probability](#10-false-fix-probability)
11. [The integrity monitor](#11-the-integrity-monitor)
12. [Evaluation](#12-evaluation)
13. [Stress suite](#13-stress-suite)
14. [Known limits](#14-known-limits)
15. [Credits and related work](#15-credits-and-related-work)
16. [Still open](#16-still-open)

## 1. The pipeline

```
camera frame ──┬─► odometry: how far did we move? ─────────────┐
heading,       │                                               ▼
height, tilt   └─► north-up frame ─► retrieve ─► match ─► check ─► filters ─► monitor
                                        ▲                                        │
                    satellite map ──────┘                                        ▼
                                                      position, protection level, state
```

Two sources of position with opposite weaknesses are combined:

- **Odometry** measures motion between frames. It almost always works, but its errors add up.
- **Map fixes** give a position directly. Their errors do not add up, but now and then one is
  completely wrong and looks fine.

The filters combine the two. The monitor asks a separate question: how wrong could the answer be
right now?

**Truth is kept apart.** The dataset stores the true position next to the sensor values.
[`uav_visloc.py`](../python/smartdrone/data/uav_visloc.py) splits it into `frames.csv` (what the
aircraft would know) and `truth.csv` (for scoring only). Navigation scripts save their answers
before they open `truth.csv`. The one exception is the stretch at the start where GPS still works:
its positions are used to measure how the camera is mounted (section 2).

### The live loop

Code: [`run_navigation.py`](../scripts/run_navigation.py),
[`search.py`](../python/smartdrone/vision/search.py)

The other scripts each run one part over a whole flight and save the result. This one flies: it
takes the frames in order and never looks ahead. For every frame it

1. measures the motion since the last frame,
2. carries the estimate forward by that motion, and asks the monitor how far off it may now be,
3. chooses places on the map to try, matches the frame to each, and keeps the accepted fit with the
   most inliers,
4. takes the camera's mounting offset out of that fix,
5. updates the particle filter,
6. asks the monitor for a protection level and a state. The state decides where step 3 looks next.

| State before the frame | Places tried |
|---|---|
| `NOMINAL`, `COASTING` | One at the estimate, or seven if the possible error is over 200 m. Every fifth frame, and after any frame without a fix, also up to two far away that look alike |
| `LOST` | The ten that look most alike, anywhere on the map. The estimate is ignored |
| `RECOVERING` | Both: the estimate, and up to ten that look alike |

The far-away tries matter. A search that only looks near the estimate can never find out that the
estimate is wrong.

**What is default and what is an option.** GPS is taken to work for the first leg, up to the first
sharp turn; `--gps-frames N` changes that, and 0 means no GPS at all. The alert limit is 100 m
unless `--alert-limit` says otherwise, and the results here were run with 200. Odometry error grows
by the `terms_ground` model unless `--growth` says otherwise (section 11). `--replay` answers from
saved matches and needs no GPU, but it only knows the places that were tried before, so it checks
the logic and is not a navigation result.

**Speed** (`results/phase2_navigation_03_al200_terms_ground_latency.csv`, an RTX 5060 with 8 GB in a
desktop PC that was doing little else): a typical frame took 0.26 s, and 95% took under 0.85 s. The slow ones are those
where the whole map is searched, because each place tried costs one run of the matcher. The frames
are about 7 s apart, so the loop keeps up with this flight. It has not been run on hardware a drone
would carry.

## 2. Ground scale and tilt

Code: [`camera.py`](../python/smartdrone/geo/camera.py),
[`flight_config.py`](../python/smartdrone/data/flight_config.py),
[`scale.py`](../python/smartdrone/geo/scale.py)

### Ground scale

To compare a frame with a map, we need to know how much ground one pixel covers. This is the ground
sample distance, or GSD. For a camera looking straight down, similar triangles give:

```
gsd = h * p / f

gsd  metres of ground per pixel
h    height above the ground, in metres
p    width of one pixel on the sensor, in metres
f    focal length of the lens, in metres
```

*Worked example.* At h = 400 m, with p = 0.000004 m (4 micrometres) and f = 0.008 m (8 mm):
400 × 0.000004 / 0.008 = **0.2 m per pixel**.

**The dataset does not give p or f.** But p / f does not change in flight, so it can be measured
once, as metres per pixel for each metre of height. The drone has GPS until it loses it. At a known
position the right piece of map is known, and only the scale at which the frame fits it is not.
[`calibrate_scale.py`](../scripts/calibrate_scale.py) tries a range of scales on the first frames
and keeps the one most of them agree on.

**Every flight has its own entry** in [`configs/flights.toml`](../configs/flights.toml), read by
[`flight_config.py`](../python/smartdrone/data/flight_config.py). A flight that is not listed is
refused. Quietly using another flight's scale would give frames that look fine and match nothing,
or match the wrong place.

| Setting | Meaning | 03 | x01 |
|---|---|---|---|
| `gsd_per_m` | metres per pixel for each metre above the ground | 0.000247081 | 0.000247163 |
| `ground_m` | ground level, taken off every recorded height | 0 | 10 |
| `tile_m` | width of the square that retrieval compares | 210 | 180 |

*Worked example, with the real settings of x01.* The recorded altitude is 406 m, so the height above
the ground is 406 − 10 = 396 m. One pixel covers 0.000247163 × 396 = **0.0979 m**.

**Tile size** follows from the scale. It is the largest square that stays inside a frame at any
heading, so its diagonal has to fit the frame's short side. *On flight 03:* one pixel covers
0.000247081 × 466.1 = 0.1152 m, so the short side is 2,652 × 0.1152 = 305.5 m, and 305.5 / √2 = 216,
rounded down to **210 m**.

**Only the stretch with GPS is used:** the first 96 frames of flight 03 and the first 79 of x01.
Before December 24, 2026, flight 03 used a scale of 0.1143 m per pixel, measured with ground truth
over the *whole* flight. A drone could not have done that. The honest scale is 0.8% larger, and the
flight was run again with it. The matcher tests at true and wrong places (section 6) still date from
the old scale.

**Where it fails.** The method assumes one flat ground level, and a wrong level does not show: the
measured scale absorbs it. If the ground rises later in the flight, nothing corrects the scale once map
fixes stop. On test flight x05 measured steps came out 1.5 times too long that way, and the error reached
482 m without an alarm (`results/test_silent_errors.csv`). Rising ground is the likely cause and has not
been checked against an elevation map.

### Tilt

If the camera is tilted, the middle of the image is not the ground below the aircraft. The gap is:

```
offset = h * tan(angle)
```

*Worked example.* At h = 466 m and a tilt of just 1 degree: 466 × tan(1°) = 466 × 0.01746 =
**8.1 m**. Small angles matter at this height.

There are two tilt angles, so there are two offsets:

```
ahead = +h * tan(kappa)
right = -h * tan(omega)
```

The dataset's README calls omega pitch and kappa roll. On flight 03 they act the other way round:
the image centre moves ahead with kappa and sideways with omega. The code follows what was measured,
and the loader's comments say so.

To turn "ahead" and "right" into east and north, use the heading H (degrees clockwise from north):

```
east  = ahead * sin(H) + right * cos(H)
north = ahead * cos(H) - right * sin(H)
```

*Worked example.* H = 90° means flying east. With ahead = 10 m and right = 0: east = 10 × 1 = 10 and
north = 10 × 0 = 0. Ahead is east, as it should be.

**What it changed.** Using tilt in odometry cut the median error per step from 14.7 m to 7.9 m
(`results/phase2_odometry_03.csv`).

**Where it fails.** The formulas assume flat ground. The swapped axes were found on flight 03. On
x01 they also give a sensible answer: the height worked out from tilt alone is 361 m, give or take
44, where the scale says 396 (noted in `configs/flights.toml`). They must still be checked on every
new flight.

### How the camera is mounted

Code: [`calibration.py`](../python/smartdrone/fusion/calibration.py)

A camera bolted on 2 degrees off vertical looks 466 × tan(2°) = 16 m to one side in every frame.
Nothing later in the flight can reveal that, because all fixes share it. After the tilt correction,
fixes on flight 03 still landed 16.1 m ahead of the aircraft (`results/phase1_location_03.csv`).

So it is measured while GPS works. For each fix on the first leg, the difference from GPS is turned
into metres ahead and to the right of the aircraft. The median of those is the mounting offset, and
it is taken out of every fix after GPS is lost. The median is used so that a few false fixes change
nothing. Fixes on the GPS leg itself are left alone: correcting them with an offset measured from
them would make them look better than they are.

The spread around the median says how accurate a single fix is, and replaces the fixed 15 m after
the first leg. It is never taken as better than 5 m, because one leg cannot show errors that change
slowly.

On flight 03 the first leg is 96 frames. The live run measured 14.1 m ahead and 0.8 m to the left
from 94 fixes, and used 5 m per axis from then on. It prints these when it finishes.

**What it changed** (`results/phase2_fusion_03.csv`, the 672 frames after GPS is lost): the median
error fell from 17.4 to 6.2 m with the Kalman filter, and from 17.9 to 6.3 m with the particle
filter.

**Where it fails.** A map shifted by a few metres looks exactly like a crooked camera. The offset is
then measured wrong, and on a leg flown the other way it corrects in the wrong direction. The
monitor's floor allows for this (section 11). At least 10 fixes are needed, or the run stops.

### Images that were already turned

The extended UAV-VisLoc set stores its frames already turned to put north at the top, by the
recorded heading. So there are two angles, and mixing them up breaks things quietly:

```
phi1_deg   where the aircraft is heading
top_deg    where the top of the stored image points = phi1_deg - turned_deg
```

*Worked example.* The aircraft flies east, so `phi1_deg` = 90. An original frame has its top towards
the east: `top_deg` = 90, and it must be turned by 90° to put north up. An extended frame has had
that done: `turned_deg` = 90, so `top_deg` = **0** and it is left as it is.

Code that reads pixels uses `top_deg`. The tilt correction, the filter and the monitor use
`phi1_deg`, because they need to know which way the aircraft points and when it turns. For the
original set `turned_deg` is 0 and the two are the same.

The set does not say which angle its images were turned by. That was read off the images of x01,
which were turned by `phi1`, and has to be checked for each new flight.

## 3. Metres, not degrees

Code: [`frames.py`](../python/smartdrone/geo/frames.py)

One degree of longitude covers less ground the further you are from the equator. It shrinks by the
cosine of the latitude.

*Worked example.* At 32.3° north, cos(32.3°) = 0.845. A degree of latitude is about 111 km, so a
degree of longitude is about 0.845 × 111 = 94 km. Treating them as equal would stretch every
east-west distance by 18%.

So all maths happens in metres east and north on a flat plane that touches the Earth at a chosen
origin. Latitude and longitude appear only at input and output. The projection used, azimuthal
equidistant, keeps distance and bearing from the origin exact. Over the few kilometres of one
flight, the error elsewhere is negligible.

## 4. Map crops

Code: [`maps.py`](../python/smartdrone/geo/maps.py),
[`northup.py`](../python/smartdrone/vision/northup.py)

**What it does.** The frame is turned so that north is up, and frame and map are resampled to the
same metres per pixel. After that, a correct match should be almost a pure shift. That makes
matching easier, and it makes wrong matches easier to spot (section 6).

**Why not let the matcher handle rotation and scale?** It could, sometimes. But the aircraft already
knows its heading and height, and using them removes ways to be wrong.

**One detail that matters.** When an image shrinks a lot, picking every tenth pixel creates false
patterns, called aliasing. The code averages first and then resamples.

**Where it fails.** The heading is not perfect. In `results/phase0_alignment_03_phi1.csv`, frames
that could be lined up with the map still needed a median turn of −5.3°, ranging from −8.5° to
−0.4°. The matcher copes with that. Odometry does not, as section 7 shows.

## 5. Retrieval: where on the map could this be?

Code: [`retrieval.py`](../python/smartdrone/vision/retrieval.py),
[`dinov2.py`](../python/smartdrone/vision/dinov2.py),
[`retrieve_tiles.py`](../scripts/retrieve_tiles.py)

**What it does.** Careful matching is too slow to try everywhere, so retrieval first picks ten
places worth trying. The map is cut into overlapping 210 m tiles, one every 75 m, which gives 10,904
tiles on flight 03. A neural network, DINOv2, turns each tile into a list of numbers describing what
it shows. The frame gets the same treatment, and the most similar tiles win.

**Similarity.** Two lists of numbers, a and b, are compared by the angle between them:

```
similarity = (a1*b1 + a2*b2 + ...) / (length of a * length of b)
```

It is 1 when they point the same way and 0 when they have nothing in common.

*Worked example.* a = (3, 4) and b = (4, 3). The top is 3×4 + 4×3 = 24. Both lengths are
√(9 + 16) = 5. Similarity = 24 / 25 = **0.96**.

**Why a grid and not one average.** The usual shortcut is one description per tile. That says *what*
is there but not *where*. Here each tile keeps a 4×4 grid of descriptions, compared cell by cell.

*Worked example with two cells.* Let road = (1, 0) and field = (0, 1).

| | Left cell | Right cell | Cell by cell | One average |
|---|---|---|---|---|
| Frame | road | field | | (0.5, 0.5) |
| Correct tile | road | field | (1 + 1) / 2 = **1** | **1** |
| Wrong tile | field | road | (0 + 0) / 2 = **0** | **1** |

The average cannot tell the two tiles apart. The grid can. This only works because frames are
already north-up and to scale.

**Result.** Share of 768 frames with a candidate within 150 m of the true position
(`results/phase1_retrieval_03.csv`):

| | First 1 | First 5 | First 10 |
|---|---|---|---|
| 4×4 grid | 71.4% | 85.0% | 89.8% |
| One average | 51.3% | 70.7% | 77.0% |
| Random tiles | 0.1% | 0.6% | 1.2% |

Candidates for one frame are kept at least 200 m apart. Otherwise the ten best would mostly be
overlapping copies of one place.

**Where it fails.** In 19.1% of frames the top candidate is more than 1 km away (same file). That is
why retrieval only suggests places and never decides. The tile size, grid and spacing were chosen
using a quarter of this same flight's frames, so these figures may flatter the method.

## 6. Matching, and checking the fit

Code: [`matchers.py`](../python/smartdrone/vision/matchers.py),
[`verify.py`](../python/smartdrone/vision/verify.py),
[`fix.py`](../python/smartdrone/vision/fix.py)

**What it does.** A matcher finds points in the frame and the same points in a 600 m map crop. Many
pairs are wrong, so the next step looks for one geometric relation that a large group of pairs
agrees on. Pairs that agree are called inliers.

**The relation is a homography.** It is a 3×3 grid of numbers that maps one view of flat ground onto
another. It is found with a robust method (MAGSAC) that tries many small random samples of pairs and
keeps the relation the most pairs support. Ordinary least squares would let every wrong pair pull
the answer.

**Then the fit must be believable.** The frame is already north-up and to scale, so a correct fit
should be close to a plain shift. These settings reject the rest:

| Check | Limit | What it stops |
|---|---|---|
| Inliers | at least 15 | agreement by luck |
| Scale | 0.8 to 1.25 | a match at the wrong size |
| Rotation | up to 20° | a heading that cannot be right |
| Stretch | longest / shortest up to 1.2 | squashed fits |
| Mirror image | never | impossible from above |

*Worked example.* Near the image centre, suppose a fit stretches east-west by 1.1 and north-south by
0.9. The overall scale is √(1.1 × 0.9) = 0.995, which looks perfect. The stretch is 1.1 / 0.9 =
1.22, over the limit, so the fit is **rejected**. One check alone would have missed it.

**Three matchers were compared.** First, at the true location, to test the matcher alone
(`results/phase1_true_location_03.csv`):

| | Accepted | Median error | Over 30 m |
|---|---|---|---|
| XFeat + LighterGlue | 96.7% | 18.1 m | 10.9% |
| ALIKED + LightGlue | 100% | 18.1 m | 10.8% |
| LoFTR | 99.3% | 18.0 m | 10.2% |

Then at places the frame cannot be, where every accepted fit is false
(`results/phase1_wrong_location_03.csv`):

| | Attempts | False accepts | Most inliers at a wrong place |
|---|---|---|---|
| XFeat + LighterGlue | 1,536 | 0 | 14 |
| ALIKED + LightGlue | 1,536 | 0 | 18 |
| LoFTR | 1,536 | 3 | 26 |

XFeat is the main matcher: it is as accurate as the others here, it had no false accepts, and it was
the fastest of the three.

**What these tables do not show.** Three very different matchers land on nearly the same error,
which points to a cause they share and not to the matchers. It was the camera's angle. With tilt and
mounting taken out, the median for XFeat is 6.1 m; with mounting alone it is 12.9 m
(`results/phase1_tilt_03.csv`, from [`check_tilt.py`](../scripts/check_tilt.py)). If tilt is really
the cause, the error should grow with tan(angle) by exactly the flying height. The measured slope is
470 m, and the height is 466 m.

Zero false accepts is not proof of zero risk. The wrong places were random, while retrieval offers
wrong places that *look right*, which is a harder test. Neighbouring frames also see much the same
ground, so 1,536 attempts are far fewer independent trials than they seem.

**On the whole map.** This is that harder test: every frame against its ten retrieved places, with
no hint of where it is (`results/phase1_location_03.csv`). A fix was accepted in 89.1% of 768
frames. With tilt corrected, the median error is 16.8 m, the largest is 34.4 m, and no fix was in
the wrong place altogether. Most of what is left is the mounting offset (section 2).

**Where it fails.** Fields that all look alike, water, places that changed since the map was made,
and tall buildings, because a homography assumes flat ground.

## 7. Odometry

Code: [`odometry.py`](../python/smartdrone/vision/odometry.py),
[`run_odometry.py`](../scripts/run_odometry.py)

**What it does.** It measures how far the aircraft moved between two frames, without a map. The same
ground features are found in both frames, and each is placed in metres from the point below the
aircraft. The ground stays still, so any shift is the aircraft's own motion:

```
motion = (position of a feature in frame 1) - (position of the same feature in frame 2)
```

*Worked example.* A house is 60 m north of the aircraft, and in the next frame 35 m south of it. The
aircraft moved 60 − (−35) = **95 m north**.

Hundreds of features vote, and a robust fit ignores the wrong ones. Steps that imply an impossible
speed, turn or change of scale are rejected instead of guessed. It uses SIFT features on the CPU,
because two frames taken seconds apart look alike and do not need a neural network.

**Result** (`results/phase2_odometry_03.csv`): 99.7% of 767 steps measured, with a median error of
7.9 m per step. After 73.9 km with no map corrections, the estimate is 2,854 m off, or 3.9% of the
distance.

**Why the drift is so large.** Random errors partly cancel. A steady heading error does not, because
it bends every step the same way:

```
sideways error = distance * sin(heading error)
```

*Worked example.* Over 2,000 m, a 2° error gives 2,000 × 0.035 = 70 m. A 5° error gives 174 m.

This is also why correcting tilt halves the error per step but hardly changes the end error
(2,854 m with, 2,807 m without). Tilt errors mostly cancel. Heading errors do not.

**Where it fails.** Water and plain fields offer few features. Turns are worse than straight
flight, because an off-axis camera shifts the view one way before the turn and the other way after.
Frames are several seconds apart, so consecutive images must still overlap.

## 8. The Kalman filter

Code: [`kalman.py`](../python/smartdrone/fusion/kalman.py)

**What it does.** This is the baseline. It keeps one best position and one uncertainty.
Moving makes the uncertainty grow. A fix pulls the position towards it and makes it shrink:

```
K             = P / (P + R)          how far to trust the fix, from 0 to 1
new position  = x + K * (z - x)
new variance  = (1 - K) * P

x  current position        P  its variance (uncertainty squared)
z  the fix                 R  the fix's variance
```

*Worked example in one direction.* The filter says 1,000 m, give or take 10 m, so P = 100. A fix
says 1,020 m, give or take 15 m, so R = 225. Then K = 100 / 325 = 0.31. The new position is
1,000 + 0.31 × 20 = **1,006 m**, and the new variance is 0.69 × 100 = 69, give or take 8.3 m. The
answer moves part of the way, and is more certain than either source.

**The gate.** A fix too far away is ignored. In two dimensions the rule is
`distance² / (P + R) < 9.21`, which a correct fix passes 99% of the time. Here the cut-off is
√(9.21 × 325) = 55 m. When the fix also reports a rotation, that is compared too and the limit is
11.34.

**More than the textbook version.** It gets the same help as the particle filter, so that the
comparison is fair. It also estimates the heading error and the scale error, and it has a way back.
Fixes it rejects go to a second filter, and if three of them in a row agree with each other, that
one takes over. A false start or a long drift therefore does not leave it stuck.

**Where it fails.** It believes in one place at a time, and uses a fix completely or not at all.
Three false fixes that agree are enough to move it. That is also the particle filter's weakness, and
the results in the next section show no difference between them.

## 9. The particle filter

Code: [`particle.py`](../python/smartdrone/fusion/particle.py)

**What it does.** Instead of one position it keeps 4,000 guesses, called particles. Each has a
position, a heading error, a scale error and a weight saying how believable it is. Guesses can sit
in two places at once, so the filter can hold "either here or 800 m away" until more evidence
arrives.

**Predict.** Each particle moves by the odometry step, turned and stretched by its own errors, plus
a little noise. Without fixes the particles spread out, which is uncertainty growing.

**Update.** The key idea is that a fix may be false. With e the chance that it is:

```
new weight = old weight * [ (1 - e) * closeness + e / A ]

closeness  a bell curve: high near the fix, almost zero far away
A          the area that was searched, in square metres
```

The second term is a floor. If the fix is false, it could be anywhere, so it says nothing about
where we are.

*Worked example.* Take e = 0.05, a fix accurate to 15 m and A = 4 km × 4 km. Three particles start
equal, at 0, 20 and 200 m from the fix:

| Distance from fix | Bracket | Share of weight after |
|---|---|---|
| 0 m | 0.00067 | 71% |
| 20 m | 0.00028 | 29% |
| 200 m | 0.000000003 | 0.0003% |

Now suppose the fix is false and lands 500 m from every particle. All three get the same tiny floor
value, so after rescaling their shares **do not change at all**. A single false fix is ignored.

**Learning the heading error.** Each fit also reports how much the frame still had to be turned.
That measures the heading error directly, with no ground truth. The heading error is made uncertain
again at every sharp turn, because on flight 03 it changed with flying direction.

**Recovering.** A few particles are placed near each new fix with a very small weight. If the filter
was wrong all along, further agreeing fixes make them grow.

**Reporting.** The position is the weighted median, not the mean. With half the weight in each of
two places, the mean would be a spot between them where the aircraft certainly is not. The radius is
the one holding 99% of the weight.

**Result** (`results/phase2_fusion_03.csv`, the 672 frames after GPS is lost, mounting calibrated):

| | Median error | 90th percentile | Largest | Truth outside its own 99% radius |
|---|---|---|---|---|
| Odometry alone | 1,114 m | 2,020 m | 2,848 m | |
| Kalman filter | 6.3 m | 14.0 m | 243.5 m | 8.0% |
| Particle filter | 6.3 m | 14.8 m | 234.8 m | 8.3% |

**The largest error is one single frame, 288.** The aircraft turned during a gap of 46 seconds, so
motion could not be measured, and the search of the whole map found no match it could accept. The
filters guessed straight on. One frame later a fix brought the error down to 18 m. The live loop
searches around its own estimate, found a fix at that same frame, and was 10 m off.

**The Kalman filter does as well here.** Nothing on this flight shows that a particle filter is
needed. The live loop uses one because it takes a separate chance of being false for each fix, and
can hold two places at once. That is a design choice, not a measured gain. Its price is 4,000
guesses instead of one, and some randomness, so the random seed is fixed.

**Both are too sure of themselves.** A 99% radius should miss the truth in 1% of frames, and these
miss it in 8%. Neighbouring fixes share part of their error, through the map, the tilt and the
heading. The filters treat them as independent, so averaging many of them shrinks the radius too
far. This is one reason for the monitor.

**Where it fails.** It assumes each fix is wrong independently of the last. Over repetitive ground
that is false: several fixes in a row can agree on the same wrong place, and each one looks like
confirmation. The filter then becomes confidently wrong. Catching that is the monitor's job. The 5%
false-fix chance is a guess that a trained model could not beat (section 10).

## 10. False-fix probability

Code: [`false_fix.py`](../python/smartdrone/integrity/false_fix.py),
[`features.py`](../python/smartdrone/integrity/features.py),
[`train_false_fix.py`](../scripts/train_false_fix.py)

**State: trained and checked, and not good enough to use.** Every filter run so far, the live loop
included, gives each fix the same 5% chance of being false (`default_false_probability` in
`particle.py`). That number is a cautious guess and not a measurement.

**What it was meant to do.** Replace the fixed 5% with a probability for each fix, based on how its match
looks. The model is logistic regression. Each feature adds or removes evidence, and the total
becomes a probability:

```
s = intercept + (weight 1 * feature 1) + (weight 2 * feature 2) + ...
p = 1 / (1 + e^(-s))          e here is the number 2.718...
```

*Worked example.* Say the intercept is −2 and the weight on "inliers above average" is −1.5. A fix
with inliers one step above average gives s = −3.5, so p = **3%**. One step below gives s = −0.5, so
p = **38%**.

**Why not a neural network?** Every weight can be read and questioned, and few false fixes are
available to learn from.

**Features.** Nine are used: the number of inliers, their share of all matches, how far the scale and
the rotation are from what was expected, how close the best rival place came, how well the points fit,
how evenly they cover the frame, and the frame's sharpness and contrast. The one-flight check uses only
the first four, because its saved matches lack the others.

**One feature is left out on purpose:** whether the fix agrees with the filter. The filter already
uses that, so it would be counted twice.

**Adjusting to how rare false fixes are.** The training data holds many false matches on purpose.
The evidence from the features stays valid when they are rarer, and only the starting odds change.

*Worked example.* A model trained where 30% of matches are false says 50% for some fix. If only 2%
are false in flight, the same evidence means **4.5%**.

**How it did.** It was trained on flights 02 and 03 and judged on x01, without x01's first leg
(`results/phase3_false_fix_*_train_x02_03_test_x01.csv`). A fix counts as false if it is more than 30 m
off once tilt and mounting are taken out. To get enough false ones, training also uses the places that
the search offered and the checks refused.

| Judged on x01 | Fits | False | Log loss of a constant | Log loss of the model | Gain, 95% interval |
|---|---|---|---|---|---|
| Every fit | 555 | 39 | 0.266 | 0.243 | 0.023 (−0.041 to 0.072) |
| Only the fixes the filter gets | 458 | 22 | 0.231 | 0.226 | 0.004 (−0.001 to 0.011) |

Lower log loss is better, and "a constant" always answers with the share that was false in training.
Both intervals include zero, so **the model is not shown to be better than one fixed number.**

**Why it failed:**

- *There was almost nothing to learn from.* Of the fixes the filter would really get, 3 of 419 were false
  on flight 02 and none of 684 on flight 03. None of the three was over 100 m off.
- *Most of x01's false fixes are not wrong places.* 21 of the 22 are the right place, a little over 30 m
  off, on a flight whose map seems shifted by several metres. Nothing about the match shows that.
- *It would have trusted the one real blunder.* At frame 286 the search took one group of moored barges
  for another, 523 m off with 161 inliers. The model gives that fix a 2.1% chance of being false. The
  fixed 5% is more careful than that.
- *Two weights are chance.* Those of sharpness and coverage change sign between flights 02 and 03.

So the fixed 5% stays. Taking even that away made no clear difference on flights 03 and x01 (section 13),
so little is lost.

**Where it fails.** Good probabilities for single fixes do not solve runs of agreeing false fixes.

## 11. The integrity monitor

Code: [`monitor.py`](../python/smartdrone/integrity/monitor.py)

This is the main contribution. At every frame it gives a **protection level** (PL): a radius the
true position should be inside. If the PL is larger than the mission's **alert limit** (AL), that is
an alarm.

It reads positions, odometry, the recorded heading, and what each accepted fix measured. So it does
not depend on one matcher or filter, and could wrap someone else's navigator.

**The PL is the largest of four bounds**, because each covers a failure the others miss:

1. **Filter.** The radius the filter itself claims.
2. **Solution separation.** Explained below.
3. **Witness.** The same comparison with one position kept from before trouble began. Also below.
4. **Floor.** 20 m, for errors that agreement can never reveal. A tilt reading 1 degree off moves a
   fix by 8 m. A map shifted by 5 m counts twice, because it also spoils the mounting offset. That
   makes 18 m, rounded up.

### Solution separation

Take an older position and carry it forward using odometry alone. Compare it with the position now.
Odometry never saw the map, so a run of false fixes cannot fool it.

```
bound = gap + √(old radius² + odometry growth²)

gap               distance between the position now and the carried one
old radius        how uncertain the old position was, at least the floor
odometry growth   how far odometry may have drifted since
```

This is done for two look-back distances, 500 and 1,000 m, and the largest bound counts.

*Worked example,* looking back 500 m with an old radius of 20 m, a growth of 32 m and an alert limit
of 100 m. The root is √(20² + 32²) = 38 m.

- **Normal flight.** The gap is 10 m. Bound = 10 + 38 = **48 m**. Usable.
- **False run.** The filter jumped 300 m to a wrong place and is confident. Odometry saw no such
  jump, so the gap is 300 m. Bound = 300 + 38 = **338 m**. Alarm.

**The price.** Looking further back catches longer false runs, but odometry drifts further too.
Safety is easy if the system may always say "I don't know". The hard part is staying useful.

### The witness

Separation forgets. Once a false run is longer than the longest look-back, both ends of the
comparison lie inside it, they agree, and the alarm would end while the position is still wrong.

So as soon as the position now and an older one *cannot both be right*, the older one is kept as a
witness:

```
contradiction:  gap > √(old radius² + odometry growth²) + radius now
```

The alarm then stays on until one of two things happens:

- The position agrees with the witness again. The positions in between are the ones that were wrong,
  so they are dropped.
- Odometry has carried the witness more than 6 km. By then it proves little.

*Worked example.* In the false run above the gap is 300 m, against 38 + 20 = 58 m. That is a
contradiction, so the witness is called on the first false frame. After 1,500 m of agreeing false
fixes, both windows see nothing wrong. The witness still says 300 m, plus what odometry may have
drifted since, and the alarm stays on.

**Why this allows a short look-back.** An earlier version looked back 2,000 m at every frame, and its
bound could not go below 100 m even when all was well. The witness pays that price only after a
contradiction. Positions 2,000 m back are still compared, but only to call a witness. That is for a
position that is dragged away slowly.

### How odometry error grows

There are four models. They are chosen with `growth` in `MonitorSettings`, or `--growth` in the
scripts.

| Model | Growth | Used by |
|---|---|---|
| `flat` | 5% of the distance | the default in `MonitorSettings` and `run_stress.py`; kept as the plain version to compare with |
| `terms` | noise + heading + scale | an option |
| `terms_root` | √(noise² + (√(heading² + scale²), added up over the legs)²) | the version that the test flights were flown with |
| `terms_ground` | the same, plus doubt from ground that may have risen | made after the test; the default of the live loop, `run_navigation.py` |

The last three build the growth from causes that behave differently:

- **Noise** is new at every step, so errors partly cancel. It grows with the *square root* of the
  number of steps.
- **Heading.** A compass error bends every step the same way, so it grows with the distance. It can
  be measured: each fix reports how far the frame still had to be turned. The median of the last 15
  fixes on the same leg is taken out of the odometry, and only the doubt left about it counts.
- **Scale.** A height error stretches every step alike. It is measured and taken out the same way.

**Why the square root?** Independent errors rarely all reach their worst at once, so they add up as
the root of their squares. Noise comes from matching frame to frame, heading and scale from matching
to the map, and the old radius from older fixes. So those three are independent. Heading and scale
are not, because one false fix can spoil both. But on one leg a heading error moves the position
sideways and a scale error moves it along the track. The two are at right angles, so together they
are a root of squares as well, by Pythagoras and not by chance. Different legs are added in full.

*Worked example.* Steps of 100 m, 6 m of noise per step on each axis, and 15 recent fixes that agree
to within 1° and 1%. Every term is taken at two standard deviations.

```
doubt about heading = 1° for change within a leg + 2 * 1.25 * 1° / √15 = 1.65°
doubt about scale   = 1% for uneven ground       + 2 * 1.25 * 1% / √15 = 1.65%
noise of one step   = √(6² + (100 * sin 1°)²)                          = 6.2 m
```

(The median of n values is uncertain by 1.25 / √n times their spread. The second part of the noise is
the compass trembling around its bias, which is new at every frame.)

| Looking back | 500 m | 1,000 m | 2,000 m |
|---|---|---|---|
| Noise: 2 × 6.2 × √steps | 27.9 | 39.5 | 55.9 |
| Heading: distance × tan(1.65°) | 14.4 | 28.7 | 57.5 |
| Scale: distance × 1.65% | 8.2 | 16.5 | 32.9 |
| **`terms_root`** | **32.5** | **51.6** | **86.6** |
| `terms` | 50.5 | 84.7 | 146.3 |
| `flat` | 25.0 | 50.0 | 100.0 |

With a gap of 10 m and an old radius of 20 m, the 1,000 m window gives 10 + √(20² + 51.6²) =
**65 m**. So this is usable at an alert limit of 100 m, and at 50 m it can never be, however well
things go.

**The gain is not a smaller growth.** Over 1,000 m, `flat` allows 50 m and `terms_root` 52. The gain
is in the gap. With `flat`, a compass error stays in the odometry. *Example:* 5.3° is the median turn
that frames on flight 03 still needed (section 4). Over 1,000 m that alone opens a gap of 93 m, so
the bound is 93 + 20 + 50 = 163 m with nothing wrong. `terms_root` measures the compass error and
takes it out first.

**After a sharp turn** the compass error is different, and nothing has measured it yet. The heading
doubt goes to 15° until five fixes have come in on the new leg. The step across the turn also counts
as noisier, by 30 m per axis. *In the example above,* three steps after a turn the 1,000 m growth is
126 m instead of 52. So at a limit of 100 m the monitor always alarms for a while after a turn.

**What it costs.** The heading and scale corrections come from the same fixes that are under
suspicion. False fixes that agree on a wrong rotation can bend the comparison and hide part of a
jump: about 90 m over the 500 m window, in the worst direction.

**How it was chosen.** `terms_root`, the look-back distances and the witness were picked for the
arguments above, but only after scores on flights 03 and x01 and on invented flights had been seen.
So neither flight can confirm them.

### Ground that rises where nothing matches

**This was added after the test, because of the test.** On flight x05 the position was up to 482 m off
while the level said 129 m. The likely cause is rising ground, which does two things at once:

- The map stops matching, so no fix corrects the position.
- The camera comes closer to the ground, so everything seems to move faster and every step is measured too
  long. The recorded height is above sea level, so nothing on board says so.

After 1,000 m without a fix, `terms_root` compares odometry with itself. The estimate and the older
position were carried by the same steps, so they agree however wrong those steps are. `terms_ground`
changes two things:

1. **It watches the scale between fixes.** Two images in a row show the same ground at slightly different
   sizes. Odometry already measured that change, the *zoom*, and threw it away. Added up since the last
   fixes, the zooms say how much closer the ground has come. Every step is then doubted by that much.
2. **It only remembers positions that a fix supported.** Without fixes the comparison reaches ever further
   back instead of comparing odometry with itself.

A camera that is not mounted quite straight shows the same small zoom at every step: about 0.8% on flight
03 and 1.1% on x01. So the usual zoom is learned first, as a median, and taken off. It is only learned
where the map matches. Otherwise a long climb would come to look usual.

*Worked example.* Steps of 100 m. The ground rises, and each image shows it 3% larger than the one before,
after the usual zoom is taken off. The zooms are steady to 0.2%. After ten steps without a fix:

```
the ground is closer by    0.97^10 = 0.74, so steps are measured 36% too long
doubt from the zooms       10 * 3.05% = 30.5%, added up as logarithms
error of adding up         2 * 0.2% * √(10 + 0.1 * 10²) = 1.8%
doubt about the tenth step e^(0.305 + 0.018) - 1 = 38%
```

So the tenth step adds 38 m of doubt, where it is really 36 m too long. `terms_root` allowed 1.65 m. The
doubts of one climb all point the same way, so they are added in full and not as squares. The `0.1 * 10²`
is there because the usual zoom is not quite the same on every leg, and that part does not cancel.

**Where no zoom was measured,** as over water, a step adds 1% of doubt, which is 5 m of ground at 466 m of
height. A step is never doubted by more than its own length.

**Neither flight 03 nor x01 has such ground,** so they can show what this costs but not that it works. For
that a hill is put into the recorded flights (section 13). The idea came from a test flight, so x05 and x06
cannot confirm it either, and they were not run again. It needs flights that nobody has looked at.

### Three more rules

- With no fix, the PL never shrinks. Nothing new was learned.
- After an alarm, three fixes must confirm the recovery before the PL comes back down. The start of
  a flight counts as a recovery, because the first fix can be false.
- A step where odometry failed is filled in with the recent speed, on the present heading. The guess
  may be off by 6 m for each second, per axis, and that counts as noise. *Example:* after 7 s it is
  42 m, so one such step adds 84 m at two standard deviations. Several in a row add up as the root of
  their squares. An earlier version added 300 m for every one, which kept flight x01 in alarm: it
  crosses a wide river on every leg, and there is nothing to measure motion by over water.

### States

| State | Meaning |
|---|---|
| `NOMINAL` | PL within the limit, with a recent fix |
| `COASTING` | PL within the limit, but more than 300 m flown since the last fix |
| `LOST` | PL over the limit |
| `RECOVERING` | Fixes agree again but are not yet confirmed. Still an alarm |

### Ideas that are switched off

Four ideas for more availability are in the code. All are **off by default**, and nothing in this
document used them unless it says so.

| Option | Idea |
|---|---|
| `fit_growth` | Learn the flat share from the flight itself |
| `model_runs` | Track the chance of being inside a run of false fixes |
| `independent_exit` | Forget old positions once fixes on separate ground agree |
| `parallel_filters` | Compare with filters that each ignored some of the fixes |

### What it cannot see

- **A shifted map.** Every fix is wrong by the same amount, they all agree, and odometry measures
  motion, not position. Only a second map or sensor could reveal it.
- **Wrong odometry between fixes, if the zoom does not show it.** Without a fix, the estimate and the older
  position are carried by the same motion. A scale that goes wrong shows in the zoom, but only
  `terms_ground` looks at it. Before that, this let the worst error of the test through (section 12).
- **Ground that stays higher.** The monitor does not correct a scale that is more than 5% off, because a
  fault is more likely. Over a plateau it then alarms, which is safe but not useful.
- **A false run that begins without a contradiction.** Before the first position is confirmed, or
  while odometry is blind over water, nothing speaks against it, so no witness is called.
- **A false run that outlasts the witness**, by more than 6 km, or one so near the truth that the two
  do not contradict each other.
- **A slow pull** that looks like ordinary odometry error.
- **A leg where most recent fixes are false.** The heading and scale corrections are then wrong too.

## 12. Evaluation

Code: [`metrics.py`](../python/smartdrone/eval/metrics.py),
[`plots.py`](../python/smartdrone/eval/plots.py),
[`evaluate_run.py`](../scripts/evaluate_run.py)

| Term | Meaning |
|---|---|
| **PE**, position error | Distance from the estimate to the truth |
| **MI**, misleading information | PE > PL: the claim was false |
| **HMI**, hazardously misleading | PE > AL while PL ≤ AL: dangerous, and nobody was told |
| **Availability** | Share of frames with PL ≤ AL: the system offered a usable position |
| **Time to alert** | From the first dangerous frame to the first alarm |

HMI and availability are always reported together. A system that always alarms has a perfect HMI and
is useless.

*Worked example.* AL = 100 m and frames 7 seconds apart:

| Frame | PE | PL | Usable? | Misleading? | Hazardous? |
|---|---|---|---|---|---|
| 1 | 20 | 50 | yes | | |
| 2 | 60 | 50 | yes | yes | |
| 3 | 120 | 80 | yes | yes | **yes** |
| 4 | 150 | 90 | yes | yes | **yes** |
| 5 | 130 | 160 | no | | |
| 6 | 40 | 160 | no | | |

Availability is 4/6 = 67%, MI is 3/6 = 50% and HMI is 2/6 = **33%**. The danger starts at frame 3 and
the alarm comes at frame 5, so the time to alert is 2 × 7 = **14 s**.

**Two rules stop the numbers from flattering the system.** A path with frames missing is refused,
because the missing ones are usually the hard ones. And an error that never raises an alarm is
counted as missed, not left out of the average.

**Confidence intervals.** Neighbouring frames share ground, light and filter state, so they are not
separate trials. The interval comes from resampling whole flights or 5 km stretches, never single
frames. This is called a block bootstrap.

**When nothing went wrong.** With no failures in N independent trials, the true failure rate could
still be as high as about 3/N (at 95% confidence).

*Worked example.* 12 clean stretches: 3 / 12 is 25%, and the exact formula gives 22%. So 12 clean
stretches do **not** show that failures are rare. Showing a rate under 1% takes about 300.

### Result on flight 03

The 672 frames after GPS is lost, at an alert limit of 200 m (`results/main_table_03.csv`). The
brackets are 95% intervals from resampling 12 stretches of 5 km.

| | Median error | HMI | Availability |
|---|---|---|---|
| Kalman filter, 3 standard deviations | 6.3 m | 0% | 99.9% |
| Particle filter, its own 99% radius | 6.3 m | 0% | 99.7% |
| Particle filter, constant 50 m | 6.3 m | 0.1% | 100% |
| Particle filter and monitor, `flat` | 6.3 m | 0% | 36.2% (18 to 57) |
| Particle filter and monitor, `terms_root` | 6.3 m | 0% | 96.1% (91 to 100) |
| **Live loop** with that monitor | 6.6 m | 0% | 96.6% (91 to 100) |

At a limit of 100 m the live loop is usable in 85.7% of frames (80 to 92), with no hazardous one. At
50 m it never is: its level never went below 57 m, for the reason given in section 11.

**This table does not show that the monitor helps.** The live loop was never more than 40 m off, so
there was nothing to catch, and a system without a monitor looks slightly better. The filter's own
radius is right about the limit without being right about itself: the truth was outside it in 8% of
frames (section 9). The truth was never outside the live loop's level.

### Result on x01, a harder development flight

738 frames after GPS is lost (`results/main_table_x01.csv`). Every leg crosses a wide river, and each
image covers only a quarter of the ground.

| | Median error | HMI | Availability at 100 m | at 200 m |
|---|---|---|---|---|
| Particle filter, its own 99% radius | 18.6 m | 0% | 73.2% (67 to 80) | 82.7% (78 to 87) |
| Particle filter, constant 50 m | 18.6 m | 3.7% at 100 m, 0.3% at 200 m | 100% | 100% |
| **Live loop** with the monitor | 18.7 m | 0% | 22.6% (12 to 33) | 34.0% (23 to 45) |

The error passed 100 m seven times and the alarm was on each time. The filter's own radius also missed
none of its own, but the truth was outside it in **42%** of frames. What the monitor does when
something goes wrong shows best with injected faults (section 13).

### Result on the test flights

Code: [`setup_flight.py`](../scripts/setup_flight.py), [`test_report.py`](../scripts/test_report.py),
[`explain_test.py`](../scripts/explain_test.py)

The [protocol](test_protocol.md) fixed everything first, and each flight was run once. Two of the four, x08
and x10, stopped at set-up: too few frames matched to measure the scale. They count as never available.
The monitor against each baseline, scaled to the same availability, at 200 m
(`results/test_matched.csv`):

| | Available | Monitor's HMI | Kalman, 3 sigma | Filter's own radius | Constant radius |
|---|---|---|---|---|---|
| Four flights as flown | 14.3% | 0.06% | 0% | 0% | 0.42% |
| Two flights with wrong fixes put in | 20.4% | 1.1% | 4.1% | 4.4% | 5.2% |

The first row fails the rule set beforehand, by one frame. The second is better than all three, but with
two flights only the interval against the constant radius stays above zero. What went wrong is in the
[write-up](writeup.md#6-the-test-four-new-flights).

## 13. Stress suite

Code: [`stress.py`](../python/smartdrone/eval/stress.py),
[`run_stress.py`](../scripts/run_stress.py), [`degrade.py`](../python/smartdrone/vision/degrade.py),
[`match_degraded.py`](../scripts/match_degraded.py)

Flight 03 has no false fixes worth the name, and x01 has one, so more are put in. One thing is broken
at a time in the recorded flight, at several strengths, and the question is whether the system says so
before it matters. **These are injected faults, not things that happened.**

| Fault | Strengths | Should happen |
|---|---|---|
| Wrong fixes that agree, 300 m off | 5, 10, 20, 40 frames | PL grows, then an alarm |
| Part of the flight skipped | 500, 1,000, 3,000 m | Alarm, then recovery |
| No fixes | 2, 5, 15 km | `COASTING`, then `LOST` |
| Odometry missing | 3, 10, 30 frames | PL grows quickly |
| Camera blind: no fixes and no odometry | 500, 2,000, 5,000 m | PL grows quickly |
| Heading error, constant | 2, 5, 10° | PL stays honest |
| Heading error, growing | 5, 10, 20° | PL stays honest |
| Height error, constant | 2, 5, 10% | PL stays honest |
| Height error, growing | 5, 10, 20% | PL stays honest |
| Shifted map, after GPS is lost | 50, 150, 300 m | **Expected miss**, reported as one |
| Shifted map, from take-off | 50, 150, 300 m | **Expected miss**, but an alarm at turns |
| Wrong map | 2, 10, 50% of frames matched falsely | `LOST`, and no false recovery |
| Rising ground: a hill 3 km long over which nothing matches | 10, 20, 40% of the height | PL grows, then an alarm |

**The hard version of each fault.** The wrong fixes keep the inliers of the right ones, so nothing
about the match gives them away. They also agree on one wrong rotation and scale, which is what the
monitor's own corrections are weakest against.

**How it is scored.** From the first broken frame until 5 km after the last one, so that a short
fault is not hidden by a long quiet flight. The same stretch without the fault is scored beside it.
A method that is hardly ever available anyway is marked "alarms anyway", because a clean row from it
proves nothing.

**Result** at an alert limit of 100 m, hazardous / available in percent (`results/phase4_stress_03.csv`
and `phase4_stress_x01.csv`). "Filter" is the particle filter's own radius. Ten placements per fault and
flight:

| Fault | 03: filter | 03: with monitor | x01: filter | x01: with monitor |
|---|---|---|---|---|
| Nothing broken | 0 / 100 | 0 / 81 | 0 / 73 | 0 / 18 |
| 5 wrong fixes that agree | 8.5 / 99 | 0 / 66 | 4.9 / 74 | 0 / 18 |
| 10 wrong fixes that agree | 16.1 / 99 | 0 / 51 | 8.1 / 75 | 0 / 10 |
| 20 wrong fixes that agree | 27.6 / 99 | 0 / 33 | 16.0 / 75 | 0 / 10 |
| 40 wrong fixes that agree | 42.9 / 99 | 0 / 13 | 26.2 / 73 | 0 / 7 |
| 3,000 m of flight skipped | 0 / 97 | 0 / 60 | 0 / 75 | 0 / 19 |
| 5,000 m without fixes | 0 / 63 | 0 / 45 | 0 / 43 | 0 / 9 |
| 5,000 m with the camera blind | 0 / 50 | 0 / 32 | 0 / 38 | 0 / 9 |
| Compass 10° off | 0 / 100 | 0 / 60 | 2.2 / 66 | 0 / 13 |
| Map shifted by 150 m after GPS is lost | **99.8** / 100 | **81.0** / 81 | **73.1** / 73 | **18.2** / 18 |
| Map shifted by 150 m from take-off | **56.2** / 99 | **26.6** / 42 | **41.0** / 73 | **7.6** / 16 |

**Wrong fixes that agree are what the monitor is for,** and there the filter fails: it believes them and
says so with confidence, for up to 311 seconds. The monitor missed none, at any length, on either flight.
None in ten placements still allows misses in up to 26% of them.

**A shifted map gets through, as expected.** Every fix is then wrong by the same amount and they all
agree. The monitor is only hazardous less often because it is available less often.

**The other faults never fooled the filter much.** It widens its own radius when fixes or motion go
missing, and was hazardous in 2.2% of frames at worst. For those the monitor costs availability and
gains little.

### Rising ground, before and after the change

This is the fault behind the worst error of the test (section 11). A hill is put into the flight: 1 km up,
1 km level, 1 km down. No image matches the map on it, and every step is measured too long by as much as the
camera came closer. The shape and heights are round numbers and were not fitted to the test flight. Hazardous
/ available in percent, at a limit of 200 m (`results/phase4_rising_ground_03.csv` and
`phase4_rising_ground_x01.csv`), ten placements per hill and flight:

| Hill, share of the flying height | 03: filter | 03: `terms_root` | 03: `terms_ground` | x01: filter | x01: `terms_root` | x01: `terms_ground` |
|---|---|---|---|---|---|---|
| None | 0 / 99.7 | 0 / 96.1 | 0 / 95.5 | 0 / 82.7 | 0 / 31.8 | 0 / 32.7 |
| 10% | 5.2 / 95 | **5.2** / 58 | 0 / 56 | 0 / 66 | 0 / 15 | 0 / 17 |
| 20% | 15.5 / 92 | **15.5** / 37 | 0 / 22 | 3.5 / 66 | 0 / 14 | 0 / 14 |
| 40% | 0.1 / 69 | **0.1** / 23 | 0 / 43 | 0.6 / 60 | 0 / 13 | 0 / 14 |

- **The gap is real, and the change closes it here.** With the 20% hill on flight 03, `terms_root` was
  hazardous in 9 of 10 places, for up to 121 seconds, exactly as often as the filter alone. `terms_ground` was
  in none. None in ten places still allows misses in up to 26% of them.
- **The steepest hill was the harmless one.** There the scale changes by more than 5% per step. Odometry
  refuses such steps, and the many missing steps raised the alarm already.
- **x01 cannot tell the two apart,** because the monitor alarms there most of the time.
- **The cost is small on flight 03 and larger on x01,** where at a limit of 100 m availability falls from 18.3
  to 15.0%. Wrong fixes that agree are still all caught, on both flights. Flown live from the images, x01
  falls from 22.6 to 17.2% at 100 m and rises from 34.0 to 35.6% at 200 m
  (`results/phase2_navigation_x01_al200_terms_ground.csv`). Flight 03 is as usable as before.
- **It does not show that the monitor beats a simpler rule.** On these hills the filter's own radius, widened
  with hindsight until it is available just as often, is not hazardous either. It grows whenever fixes stop.
- **The level can still be too small.** On the steepest hill of flight 03 the truth was outside it in 15% of
  frames. None of those was hazardous, at any of the three limits. Missing steps are guessed from a speed that
  was measured too high, and that is not doubted enough.

### Taking out one part at a time

Code: [`ablate.py`](../scripts/ablate.py). Results: `results/phase3_ablation_monitor.csv` and
`phase3_ablation_navigation.csv`.

This answers "how do you know that part is needed?". One part is removed, everything else runs again on
the same flight, faults and random numbers, and the two are compared frame by frame. HMI / availability in
percent; the last two columns have 20 wrong fixes that agree, in 16 places:

| Taken out | 03, 100 m | x01, 100 m | 03, wrong fixes, 200 m | x01, wrong fixes, 200 m |
|---|---|---|---|---|
| **Nothing removed** | 0 / 81 | 0 / 18 | 0 / 43 | 0 / 17 |
| Comparison with older positions (solution separation) | 0 / 99 | 0 / 66 | 27.4 / 99 | 13.7 / 76 |
| Witness: an older position kept once something contradicts | 0 / 81 | 0 / 18 | 7.1 / 58 | 1.0 / 24 |
| Heading error measured by each map match | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Separate causes of odometry error (a flat 5% instead) | 0 / 4 | 0 / 0 | 1.8 / 26 | 0.2 / 4 |
| Adding the causes by their squares (a plain sum instead) | 0 / 0 | 0 / 0 | 0 / 36 | 0 / 16 |
| Look-back over 500 m | 0 / 81 | 0 / 18 | 0 / 41 | 0 / 17 |
| Look-back over 1,000 m | 0 / 86 | 0 / 36 | 0 / 47 | 0.5 / 23 |
| Second fix before leaving `LOST` | 0 / 83 | 0 / 23 | 0 / 48 | 0 / 20 |
| Scale error measured by each map match | 0 / 81 | 0 / 15 | 0.6 / 39 | 0 / 17 |
| Check further back for a contradiction | 0 / 81 | 0 / 18 | 0 / 43 | 0 / 18 |
| Smallest level allowed (the floor) | 0 / 81 | 0 / 19 | 0 / 43 | 0 / 17 |

**What this says about the monitor:**

- *Solution separation* does the catching, and the *witness* stops an alarm from clearing itself. Take out
  either and wrong fixes get through on flight 03.
- *Heading from the map matches* and the *error model* do not catch anything. They keep the level small
  enough to be useful.
- The *1,000 m look-back* costs x01 half its availability at 100 m, and its benefit is one uncertain 0.5%.
  This is the first thing to look at again on flights that were not used for the design.
- The *500 m look-back*, the *check further back* and the *floor* showed little or no effect.

Position error, median / 90th percentile in metres:

| Taken out | 03 | x01 | 03, 3 km skipped |
|---|---|---|---|
| **Nothing removed** | 6.3 / 14.5 | 18.9 / 47.8 | 6.9 / 15.4 |
| Camera mounting calibration | 17.3 / 25.2 | 23.6 / 47.1 | 18.3 / 27.7 |
| Tilt correction in odometry | 7.3 / 17.0 | 21.1 / 78.1 | 7.8 / 18.6 |
| Heading from each map match | 6.4 / 14.7 | 20.9 / 81.8 | 7.1 / 15.9 |
| Scale correction in the filter | 6.3 / 14.2 | 18.7 / 53.2 | 7.0 / 15.0 |
| Recovery particles near a fix | 6.3 / 14.6 | 26.2 / 825 | 13.0 / 3,003 |
| The fixed 5% chance that a fix is false | 6.4 / 14.6 | 18.9 / 42.3 | 7.0 / 14.6 |
| Particle filter (Kalman filter instead) | 6.3 / 14.0 | 18.6 / 41.1 | 6.7 / 14.2 |

**What this says about the filter:** the mounting calibration matters most, and recovery particles are
what lets it restart after a gap. Those same particles also let it follow a run of wrong fixes, which is
one more reason to have a monitor. The Kalman filter does as well as the particle filter, and the fixed
false-fix share hardly matters on these flights.

**What it cannot show.** Each fault is placed several times in *one* flight, so the repeats are not
independent. `--synthetic` runs the same tests on invented flights, which checks the code and says
nothing about the real system.

### Bad images

`match_degraded.py` adds blur, darkness or haze to every eighth camera frame of flight 03 and locates it
again on the whole map. The aim is fewer fixes, not more false ones, because a missing fix is only a gap.
96 frames per condition (`results/phase4_degraded_03.csv`):

| Images | Right place among the ten offered | Frames with a fix | False fixes | Over 100 m off |
|---|---|---|---|---|
| As recorded | 90% | 89% | 2 | 0 |
| Blur, 0.1 / 0.2 / 0.4% of the image width | 90 / 91 / 88% | 88 / 90 / 52% | 2 / 2 / 1 | 0 |
| Light down to 0.6 / 0.2 / 0.1% | 77 / 17 / 0% | 81 / 20 / 3% | 2 / 1 / 1 | 0 / 0 / 1 |
| Haze that lets 78 / 55 / 33% through | 89 / 91 / 88% | 84 / 71 / 20% | 2 / 2 / 0 | 0 |

**Bad images mostly cost fixes, as they should.** The search copes well with blur and haze and badly with
darkness. In blur and haze it is the matching that gives up. Nearly all the false fixes are the same two
frames that are just over 30 m off in the recorded images too.

**One was a real blunder:** at 0.1% of the light a frame was placed 2,125 m away. It passed with 17 inliers,
where 15 are enough. Of the three fixes left at that light level it is one, so when hardly any fixes come
through, the ones that do deserve less trust. The limit of 15 was not raised, because one case is no basis
for a new one.

This tests the fixes only. The odometry was not measured on the bad images, so it says nothing about the
whole system in the dark.

**Not built:** matching against an outdated map.

## 14. Known limits

- Two development flights and four test flights, of which two could not be started. On the others the
  monitor did not beat simpler methods.
- Between map fixes the tested monitor compared odometry with itself, so it could not see a wrong scale. It
  now watches the scale (section 11), but no new flight has tested that.
- At an alert limit of 50 m the monitor is never usable. At 100 m it depends on the ground: 86% of
  frames on flight 03 and 17% on x01 (23% before the change), where the river crossings take most of the rest.
- Mounting and scale are measured while GPS works. Without a first stretch of GPS, both are unknown.
- The dataset's heading and height may themselves have been produced with GPS help. Tests with added
  errors are needed.
- Heights are used as recorded. Terrain height is not subtracted, and that probably caused the worst error
  in the test.
- Each fix is given the same accuracy, however good its match: 15 m per axis on the GPS leg, and the
  measured spread after it.
- Each fix is given the same 5% chance of being false (section 10).
- Everything runs on recorded data. Nothing has flown.
- The statistics can support observed rates with intervals. They cannot support aviation-grade
  claims.

## 15. Credits and related work

Combining odometry, satellite matching and a particle filter is established work. This project
builds on it and concentrates on measuring how often the result is dangerously wrong without a
warning.

- **[GeoAnchor](https://github.com/YusufGUNEL/GeoAnchor)** and its paper,
  [*Knowing When You Do Not Know*](https://arxiv.org/abs/2612.00042), combine odometry, satellite
  matching and a particle filter on real flights. It is the closest work to this one and the
  [outside baseline](geoanchor_baseline.md). Using DINOv2 for retrieval follows it.
- **[SASGeo](https://arxiv.org/abs/2607.07737)** defines a probability that a map fix is false.
- **[Protection levels for vision-based pose estimation](https://arxiv.org/abs/2608.10023)** covers
  runway landing.
- **Further reading:** [visual measurement integrity monitoring](https://arxiv.org/abs/1909.08537),
  [conformal prediction for place recognition](https://arxiv.org/abs/2612.26890), and a
  [review of integrity in visual navigation](https://navi.ion.org/content/69/2/navi.518).
- **Solution separation** comes from aviation, where it is used to check GPS.
- **Data:** [UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc).
- **Models:** DINOv2, XFeat, ALIKED, LightGlue and LoFTR, run through
  [kornia](https://github.com/kornia/kornia).

## 16. Still open

- Section 10: the false-fix model needs flights with many more real blunders before it is worth another try.
- Section 11: the change for rising ground has to be tested on flights that nobody has looked at.
- Section 2: terrain height from an elevation map, and why set-up fails on x08 and x10.
- Section 11: a level that grows with every step since the last map fix, whatever odometry says. It would have to
  be tested on flights nobody has looked at, such as 09, 11, 16 and 17.
- Section 13: a test with an outdated map.
- Section 15: the comparison with GeoAnchor beyond flight 03, and with injected faults.
