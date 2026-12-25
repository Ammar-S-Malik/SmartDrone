# Does a drone without GPS know when it is wrong?

**An integrity monitor for navigation by satellite map, and what it costs**

<!-- Every measured number has a comment beside it that names its file. "setting" marks a value taken from code or configs, not a measurement. -->

> **Status.** The system was built on two flights, 03 and x01, and then tested once on four others with every
> setting frozen. **The main claim did not hold** ([section 6](#6-the-test-four-new-flights)). Anything missing is
> marked **[to be measured: ...]**.

## Abstract

A drone without GPS can follow its own motion with a camera that looks down, and correct the drift by
matching what it sees to a satellite map. This works well most of the time. Now and then a match lands
in the wrong place and looks fine. This project adds a monitor that gives a radius at every frame, the
*protection level*, which the true position should be inside. If the radius is larger than the mission
can tolerate, that is an alarm.

On two development flights the median position error was 6.6 and 18.7 m over the part flown without
GPS. <!-- results/phase2_navigation_03_al200.csv and phase2_navigation_x01_al200.csv: median_error_m -->
The monitor never understated the error. <!-- same files: mi_pct = 0 -->
It paid for that with availability. When errors up to 100 m were allowed it offered a usable position in
86% of frames on the easier flight, and in only **23% on the harder one**.
<!-- same files: availability_pct at 100 m -->
Neither flight held a dangerous error that the filter's own radius missed, so on them the monitor only
costs. With wrong fixes put into the harder flight on purpose, the filter alone was dangerously wrong
without a warning in up to 26% of frames, and with the monitor in none. Only a shifted map got past it.
<!-- results/phase4_stress_x01.csv: wrong fixes, 100 m, particles and monitor terms_root -->

**On four new flights, with every setting frozen, this did not carry over.** Two could not be flown at all,
because the scale could not be measured. On the other two the median error was 16.1 and 9.5 m, but the monitor
was no better than the filter's own radius widened to the same availability. It also missed a real error of
up to 482 m for 55 s, probably over rising ground.
<!-- results/test_matched.csv, test_table.csv and test_silent_errors.csv -->
The monitor was changed afterwards to watch for this. No new flight has tested the change, and unless it says
otherwise this text describes the version that was tested.

## 1. The problem

Odometry measures motion from one frame to the next. It nearly always works, but its errors add up. A
map fix gives a position directly. Its errors do not add up, but it can be completely wrong.

False fixes also come in runs. Over fields that repeat, several frames in a row can agree on the same
wrong place. A filter that treats each fix as new evidence then becomes sure of it. So the question is
not only how accurate the position is, but how often the system is badly wrong without saying so.

Four terms are used throughout. They come from aviation.

| Term | Meaning |
|---|---|
| Position error (PE) | Distance from the estimate to the truth |
| Protection level (PL) | The radius the system claims holds the truth |
| Alert limit (AL) | The largest error the mission tolerates: 50, 100 or 200 m here |
| Hazardous misleading information (HMI) | PE over the limit while PL is inside it: dangerous, and nobody was told |

**Availability** is the share of frames with PL inside the limit. HMI is always shown together with it.
A system that always alarms has a perfect HMI and is useless.

**What was there before.** GeoAnchor (Günel, 2026) already combines odometry, satellite matching and a
particle filter on ten real flights, most of them with a median error under 25 m. The navigation part of
this project follows the same recipe and claims nothing new. The question here is the one after that:
how far can each answer be trusted? See [section 8](#8-related-work).

## 2. Method

The [design document](design.md) explains every step with worked examples. This is the short form.

**Geometry.** Height, pixel size and focal length give the metres of ground per pixel. Each frame is
turned north-up and brought to the scale of the map, so a correct match is almost a plain shift. A
tilted camera does not look at the point below the aircraft: at 466 m, one degree moves the image centre
by 8 m. <!-- worked example: 466 * tan(1 degree) -->
The recorded tilt is used to correct this. A camera mounted slightly crooked adds a constant offset. It
is measured while GPS still works, on the leg before the first sharp turn, and then removed.

**Retrieval.** The map is cut into overlapping tiles. DINOv2, a neural network, describes each tile by a
4 by 4 grid of features. <!-- setting: python/smartdrone/vision/dinov2.py -->
The ten tiles most like the frame are candidates. Retrieval only suggests places and never decides.

**Matching.** XFeat with LighterGlue finds the same points in the frame and in a map crop. A robust
homography is fitted. It is refused unless it has at least 15 agreeing points and is close to a plain
shift: little extra scale, turn or stretch. <!-- setting: python/smartdrone/vision/verify.py -->

**Search.** While the position is trusted, only nearby places are matched, plus a few far ones now and
then. Without those far checks, a filter settled in the wrong place would never see evidence against
itself. While the state is `LOST`, the estimate is ignored and the whole map is searched.

**Odometry.** The same ground features are found in two frames in a row. The ground stands still, so
their shift is the aircraft's motion. A step that implies an impossible speed or turn is refused.

**Filter.** A particle filter holds 4,000 guesses of position, compass error and scale error.
<!-- setting: python/smartdrone/fusion/particle.py -->
Each fix may be false, with a fixed chance of 5%.
<!-- setting: python/smartdrone/fusion/particle.py -->
A model that should have replaced that number did not beat it (section 5). A Kalman filter with an
outlier gate is the baseline.

**Monitor.** The protection level is the largest of four bounds:

1. *Filter*: the radius that holds 99% of the particle weight.
2. *Solution separation*: an older position is carried forward by odometry alone and compared with the
   position now. The bound is the gap between them, plus the old radius and what odometry may have
   got wrong since, joined as the root of their squares. It looks back 500 and 1,000 m.
   <!-- setting: python/smartdrone/integrity/monitor.py -->
3. *Witness*: when the position now and an older one cannot both be right, the older one is kept, and
   the alarm stays on until the two agree again or the older one is more than 6 km back. Without it, a
   false run longer than the look-back would end its own alarm.
   <!-- setting: python/smartdrone/integrity/monitor.py -->
4. *Floor*: 20 m for errors that agreement can never reveal, such as a slightly shifted map.
   <!-- setting: python/smartdrone/integrity/monitor.py -->

Odometry has never seen the map, so a run of false fixes cannot fool it. A jump that odometry did not
feel shows up as a gap. Two rules go on top. Without a fix the level never shrinks. After an alarm,
three fixes must confirm the recovery. <!-- setting: python/smartdrone/integrity/monitor.py -->

How much odometry error to allow is the hard part. Two versions were built. The *flat* one allows 5% of
the distance flown. <!-- setting: python/smartdrone/integrity/monitor.py -->
The *terms* one adds up noise, compass error and scale error separately, and learns the last two from
recent fixes. That gives a tighter bound but costs some independence: false fixes that agree on a wrong
rotation can bend it.

## 3. How it is evaluated

**Flights are split, not frames.** Neighbouring frames show the same ground, so a random split would
leak. Development flights are for building and tuning. Calibration flights are only for fitting. Test
flights are for the final numbers and are run once, with every setting frozen. The split was made from
place, date and published descriptions of the flights, and GeoAnchor's published results on this
dataset had been read by then. <!-- configs/splits.toml -->

**Truth is kept apart.** True positions sit in a separate file. The navigator may use them for the leg
before GPS is lost, and scoring starts after that. The ground scale and the camera's mounting are both
measured on that leg alone. <!-- configs/flights.toml: comments of [03] and [x01] -->

**Intervals.** Frames in a row are not separate trials. The intervals here come from resampling whole
stretches of 5 km. <!-- setting: scripts/main_table.py -->
Flight 03 gives 12 of them after GPS is lost. <!-- results/main_table_03.csv: stretches -->
With no failure in 12 stretches, the true share of stretches with a failure could still be as high as
22%. <!-- results/main_table_03.csv: clean_block_bound_100m -->
**That is what "0% HMI" means in the tables below.**

**Baselines.** The Kalman filter with three sigma, the particle filter's own radius, and a constant
50 m, as a data sheet might promise.

## 4. Results on flight 03 (development)

768 frames over 73.9 km, at about 466 m.
<!-- results/phase2_odometry_03.csv: distance_km; results/phase1_location_03.csv: frames; results/phase1_tilt_03.csv: height_m -->
**These numbers flatter the system.** Many choices were made while looking at this flight: tile size,
the tilt axes, the filter settings and the monitor's defaults.

### 4.1 Finding the place

| Step | Result |
|---|---|
| Retrieval: right place first, in the first 5, in the first 10 | 71.4%, 85.0%, 89.8% |
| Retrieval: best candidate more than 1 km away | 19.1% |
| Frames located on the whole map, with all checks passed | 89.1% |
| Median error of those fixes, before the camera's mounting is calibrated | 16.8 m |
| Largest error of those fixes | 34.4 m |

<!-- rows 1-2: results/phase1_retrieval_03.csv, grid. rows 3-5: results/phase1_location_03.csv, tilt_corrected -->

Retrieval alone is far off in one frame out of five. After the geometry check, no accepted fix was even
100 m off. The check did its work, and so this flight holds **no naturally false fix**.

At the true place, three very different matchers gave nearly the same error, 18.0 to 18.1 m.
<!-- results/phase1_true_location_03.csv: median_m -->
So the error did not come from matching. It came from tilt and mounting. With both corrected, all three
were near 6 m. <!-- results/phase1_tilt_03.csv: swapped, 5.9 to 6.1 -->
At places where the frame could not be, XFeat accepted 0 of 1,536 fits, and LoFTR accepted 3.
<!-- results/phase1_wrong_location_03.csv: near + far -->
Those places were random. Places that *look* right are a harder test. The tests in these last two
paragraphs were made with an earlier image scale, 0.8% smaller, that came from the whole flight.

### 4.2 Odometry and filters

Odometry measured 99.7% of the steps, with a median error of 7.9 m per step. After 73.9 km without a map
it was 2,854 m off, or 3.9% of the distance. <!-- results/phase2_odometry_03.csv: tilt corrected -->

| From the frame where GPS is lost | Median error | 90% of frames within | Largest | Truth outside the 99% radius |
|---|---|---|---|---|
| Kalman filter | 6.3 m | 14.0 m | 243.5 m | 8.0% |
| Particle filter | 6.3 m | 14.8 m | 234.8 m | 8.3% |

<!-- results/phase2_fusion_03.csv: first_frame 96, calibrated True -->

The largest errors are one single frame, at a turn that fell into a 46 second gap: no motion could be
measured and no map match was accepted. The live loop below found a match there and was 10 m off.
<!-- outputs/phase2/path_particle_03.csv and navigation_03_al200.csv against data/processed/03/truth.csv: frame 288 -->

Two things stand out. The particle filter was no better than the simple Kalman filter here, because a
flight without false fixes never uses its strength. And both are too sure of themselves: a 99% radius
should miss the truth in 1% of frames, not 8%. The likely cause is that neighbouring fixes share their
error, while the filters count each one as new evidence. A change that models the shared error is being
tested. **[to be measured: the same column with the shared error modelled, on a real flight]**

![Flight 03: true path, motion only, and the estimate with map fixes](figures/path_03.png)

*Flight 03, development. Real images.*

### 4.3 The monitor

HMI / availability, in percent of 672 frames, with 95% intervals for availability where it moves.
<!-- results/main_table_03.csv: frames -->

| Method | AL 50 m | AL 100 m | AL 200 m |
|---|---|---|---|
| Kalman filter, three sigma | 0 / 99.1 | 0 / 99.9 | 0 / 99.9 |
| Particle filter, constant 50 m | 0.4 / 100 | 0.1 / 100 | 0.1 / 100 |
| Particle filter, own 99% radius | 0 / 98.8 | 0 / 99.7 | 0 / 99.7 |
| With monitor, flat growth | 0 / **0** | 0 / 4.3 (0 to 11) | 0 / 36.2 (18 to 57) |
| With monitor, growth by terms | 0 / **0** | 0 / 81.0 (72 to 89) | 0 / 96.1 (91 to 100) |
| Live loop with that monitor | 0 / **0** | 0 / 85.7 (80 to 92) | 0 / 96.6 (91 to 100) |

<!-- results/main_table_03.csv: hmi_* and availability_* -->

Read plainly, **on this flight the monitor gains nothing over the filter's own radius**. Neither had a
hazardous frame, and the filter's radius was available more often. Only the constant 50 m was caught
out, by the single frame above.
<!-- results/main_table_03.csv: hmi_* -->
The reason is simple. The live loop was never more than 40 m off.
<!-- results/phase2_navigation_03_al200.csv: max_error_m = 39.67 -->
When nothing goes wrong, almost any promise is kept. The table cannot tell a good monitor from a
needless one. It only shows the price, which is small here at 100 and 200 m, and everything at 50 m.

![Flight 03: the radius the monitor claims, and the true error](figures/radius_03.png)

*Flight 03, development. The radius stays above the error, but far above it. The highest peaks are alarms
without a danger over the limit.*

The live loop is the full system. It works from the images, frame by frame, and chooses for itself where
to look. The other rows use saved matches from a search of the whole map at every frame.

### 4.4 Next to GeoAnchor

[GeoAnchor](geoanchor_baseline.md) was run unchanged on the same flight, and its published median of
8.35 m came out again. The rules for turning its output into a radius were fixed before that run. On the
615 frames after both systems had finished calibrating:
<!-- results/phase2_geoanchor_03.csv: window "after both calibrations" -->

| | Median error | 90% within | Largest | HMI / available at 100 m | at 200 m |
|---|---|---|---|---|---|
| GeoAnchor, 3 sigma | 8.1 m (7.6 to 9.2) | 18.0 m | 314 m | 0 / 91.7 | 0 / 92.4 |
| Live loop with the monitor | 6.2 m (5.5 to 7.4) | 12.6 m | 40 m | 0 / 86.8 | 0 / 96.3 |

Our positions are somewhat better, on a flight we tuned on. **On trust GeoAnchor does as well here:** it was
over 100 m off three times and flagged itself each time. At a limit of 50 m its two sigma radius is
usable in 84% of frames with nothing hazardous, where this monitor offers nothing. It has not been put
through the injected faults, because those go into this project's own records.

### 4.5 Speed

On flight 03 one frame took 0.26 s at the median and 0.84 s at the 95th percentile, on a desktop PC with an
NVIDIA RTX 5060 (8 GB) that was doing little else.
<!-- results/phase2_navigation_03_al200_terms_ground_latency.csv: total_ms -->
This is one run. The same loop took twice as long while other programs were using the PC.
<!-- results/phase2_navigation_03_al200_latency.csv: total_ms, 0.55 s -->
Nearly all slow frames are those that search the whole map. Filter and monitor together take 2.5 ms.
<!-- results/phase2_navigation_03_al200_terms_ground_latency.csv: filter_ms + monitor_ms, p50 -->
Nothing has been run on hardware that a drone could carry.

### 4.6 A harder flight: x01 (development)

817 frames over 65.6 km. Each image covers 184 by 184 m, about a quarter of the ground that one on
flight 03 covers, and every leg crosses a wide river.
<!-- results/phase2_odometry_x01.csv: distance_km; results/phase1_location_x01.csv: frames; docs/design.md: footprint -->

| | Flight 03 | Flight x01 |
|---|---|---|
| Retrieval: right place in the first 10 | 89.8% | 75.4% |
| Frames located on the whole map | 89.1% | 62.8% |
| Odometry: steps measured | 99.7% | 71.2% |
| Odometry: median error per step | 7.9 m | 15.6 m |
| Truth outside the particle filter's 99% radius | 8.3% | 41.5% |

<!-- results/phase1_retrieval_*.csv, phase1_location_*.csv, phase2_odometry_*.csv, phase2_fusion_*.csv -->

**Why the first run stayed in alarm.** Open water has nothing on it that stands still, so there is
nothing to measure motion by. Odometry failed on 235 of 816 steps, up to 18 in a row.
<!-- outputs/phase2/odometry_x01.csv: ok -->
The monitor allowed 300 m of error for each of them, so its level grew to kilometres at every crossing.
Its compass correction also gave up beyond 10°, and this compass is 11 to 14° off whenever the aircraft
flies north. Both are fixed: a missed step is now filled in with the recent speed and a doubt that fits
it, and the correction reaches 15°.

With both, the live loop flew it again:

| x01, 738 frames after GPS is lost | First run | Now |
|---|---|---|
| Median error, 90% of frames within | 20.0 m, 101.8 m | 18.7 m, 44.2 m |
| Usable at 200 m | 0.9% | 34.0% (23 to 45) |
| Usable at 100 m | 0% | 22.6% (12 to 33) |
| HMI at any limit, frames where the error left the radius | 0%, 0% | 0%, 0% |

<!-- results/phase2_navigation_x01_al200.csv and results/main_table_x01.csv; first run: the same file at commit aad5055 -->

The error passed 100 m on seven occasions, and the alarm was on each time.
<!-- results/phase2_navigation_x01_al200.csv: error_events, missed_events at 100 m -->
**This still does not show that the monitor is needed.** The particle filter's own radius had no
hazardous frame either and was usable more often, 73% at 100 m. But that radius missed the truth in 42%
of frames where it should miss 1%, so it was right about the limit without being right about itself.
<!-- results/main_table_x01.csv -->

**Why the fixes are less accurate.** With tilt corrected, fixes land about 22 m behind the aircraft on
the legs flown south and about 2 m ahead on those flown north. One constant offset for the camera cannot
describe that. A map that is shifted by several metres can, and the leg with GPS cannot tell the two
apart. So the error is steady along a leg, and averaging more fixes does not remove it. That is also why
the filter is far too sure of itself here.
<!-- outputs/phase1/fixes_x01.csv against data/processed/x01/truth.csv, medians per leg -->

**A real false fix.** At frame 286 the search matched a group of moored barges to a different group of
barges, 519 m from the truth, with 161 agreeing points. Every check passed.
<!-- results/phase1_location_x01.csv: max_m; outputs/phase1/fixes_x01.csv: frame 286, inliers -->
Two things on the map can look alike without the map being wrong, and a count of inliers does not show
it. The filter ignored this one, because it was alone.

## 5. When something is broken on purpose

Neither flight went dangerously wrong by itself, so faults are put in, one at a time. **The flights are
real and the faults are invented.** Each is placed ten times, and scored from its start until 5 km after
its end.

The fault that matters most is a run of wrong fixes that agree: 300 m off, all in the same direction, with
matches that look as good as the right ones. HMI / availability at 100 m, with 95% intervals for HMI from
the placements:
<!-- results/phase4_stress_03.csv and phase4_stress_x01.csv: wrong fixes, particles and monitor terms_root -->

| Wrong fixes in a row | 03: filter's own radius | 03: with monitor | x01: filter's own radius | x01: with monitor |
|---|---|---|---|---|
| 5 | 8.5 (6 to 11) / 99 | 0 / 66 | 4.9 (3 to 7) / 74 | 0 / 18 |
| 10 | 16.1 (14 to 18) / 99 | 0 / 51 | 8.1 (4 to 12) / 75 | 0 / 10 |
| 20 | 27.6 (26 to 29) / 99 | 0 / 33 | 16.0 (10 to 21) / 75 | 0 / 10 |
| 40 | 42.9 (42 to 44) / 99 | 0 / 13 | 26.2 (17 to 34) / 73 | 0 / 7 |

**On these two flights this was the case for the monitor.** The filter believes a run of wrong fixes and stays confident, once
for over five minutes. The monitor missed none, because odometry did not feel the jump. It pays by keeping
its alarm on through the whole run and for a while after.

Three things hold this back:

- **A shifted map gets through.** With the map 150 m off from take-off, the monitor was dangerously wrong
  without a warning in 26.6% of frames on 03 and 7.6% on x01. All fixes are wrong by the same amount
  there, and nothing on board can tell. <!-- same files: shifted map from take-off, 150 -->
- **For the other faults the filter hardly needs help.** When fixes or motion go missing it widens its own
  radius in time. Its worst case among them was a compass 10° off on x01, hazardous in 2.2% of frames.
  The monitor had none there either. <!-- same files: every test but wrong fixes and the shifted maps -->
- **Ten placements in one flight are not ten flights.** None missed in ten still allows misses in up to
  26% of them, and the monitor was designed on these two flights.
  <!-- same files: clean_block_bound_pct -->

### Bad images

Every eighth frame of flight 03 was blurred, darkened or hazed and located again on the whole map. 96 frames
per condition:
<!-- results/phase4_degraded_03.csv -->

| Images | Right place among the ten offered | Frames with a fix | False fixes | Over 100 m off |
|---|---|---|---|---|
| As recorded | 90% | 89% | 2 | 0 |
| Blur, 0.1 / 0.2 / 0.4% of the image width | 90 / 91 / 88% | 88 / 90 / 52% | 2 / 2 / 1 | 0 |
| Light down to 0.6 / 0.2 / 0.1% | 77 / 17 / 0% | 81 / 20 / 3% | 2 / 1 / 1 | 0 / 0 / 1 |
| Haze that lets 78 / 55 / 33% through | 89 / 91 / 88% | 84 / 71 / 20% | 2 / 2 / 0 | 0 |

Bad images cost fixes rather than adding false ones, with one exception: at 0.1% of the light, one of the
three remaining fixes was 2,125 m off. It had 17 inliers, where 15 are enough. The other false fixes are all
just over 30 m, nearly all in the same two frames as in the recorded images. Odometry on bad images was not
tested. <!-- same file: newly_false, over_100m, largest_error_m -->

### What each part contributes

One part is taken out at a time and everything else runs again on the same flight, faults and random
numbers. The first two columns are the unbroken flights. The last two have 20 wrong fixes that agree, in
16 places. HMI / availability, in percent:
<!-- results/phase3_ablation_monitor.csv -->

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

- **The comparison with older positions is the monitor.** Without it, what is left is the filter's own
  radius and the wrong fixes get through.
- **The witness is needed too.** Without it, 7.1% of frames on 03 are hazardous (5.0 to 8.9). An alarm would
  otherwise end once the wrong fixes agree among themselves. On x01 the gain is not certain (1.0%, 0 to 2.1).
- **The heading measured by each match and the error model make it usable.** Without the first the monitor
  is never available.
- **The 1,000 m look-back is a doubtful bargain.** Taking it out would double x01's availability at 100 m,
  from 18% to 36%. The only sign that it prevents anything is 0.5% HMI in one column, and that interval
  reaches 0. It stays in, because changing it after seeing this would be tuning on the result.
- **Three parts showed little or no effect here:** the 500 m look-back, the check further back and the floor.

The same for the position itself, as median / 90th percentile of the error in metres:
<!-- results/phase3_ablation_navigation.csv -->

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

- **The mounting calibration matters most.** Without it the median error on 03 is almost three times as
  large.
- **Recovery particles are what lets the filter restart** after 3 km are skipped. They have a price: with 20
  wrong fixes on 03 they also let the filter follow them, and the 90th percentile is 302 m with them and
  26 m without (16 to 388).
- **The fixed false-fix share makes no clear difference on these flights,** so a better one cannot be
  expected to change much on them. On invented flights with more false fixes, leaving it out raises the
  90th percentile from 20.0 to 23.2 m.
- **The particle filter is no better than the Kalman filter.** <!-- row "particle filter" -->

### A learned false-fix probability did not help

A small logistic model was meant to replace the fixed 5% chance that a fix is false. Trained on flights 02
and 03 and judged on x01, it did not clearly beat one constant number: on the 458 fixes the filter would
get, the log loss fell from 0.231 to 0.226 (gain 0.004, interval −0.001 to 0.011).
<!-- results/phase3_false_fix_scores_train_x02_03_test_x01.csv: fixes given -->

- **Real blunders are too rare to learn from.** Of 1,103 such fixes on the training flights, three were
  false and none of them was over 100 m off. <!-- phase3_false_fix_counts_...csv: fixes_given* -->
- **It would have trusted the worst fix more, not less.** The barges, 523 m off once tilt and
  mounting are removed, get a 2.1% chance of being false. <!-- scores file: largest_error_m, its_p -->

The fixed 5% therefore stays. This also argues for the monitor: a fix that looks right cannot be judged from
its match alone, only against how the aircraft has moved.

### Results still missing

- **Other datasets.** AerialVL and VPAIR, once, with the frozen system.
  **[to be measured: the frozen system on AerialVL and VPAIR]**

## 6. The test: four new flights

Everything above was measured on flights the system was built on. The [test protocol](test_protocol.md) fixed
the settings, the measurements and the rule for success before any test flight was opened. Each flight was
then run once. <!-- configs/frozen_settings.json; results/test_runs/log.json -->

### The main claim did not hold

| Claim, at an alert limit of 200 m | Verdict |
|---|---|
| **A.** The monitor has fewer hazardous frames than each baseline at the same availability, on the flights as flown | **Failed** |
| **B.** The same, with wrong fixes put in | **Not shown.** Only against the constant radius does the interval stay above zero |

<!-- results/test_matched.csv: alert_limit_m = 200 -->

HMI in percent, with every baseline scaled until it is available as often as the monitor:
<!-- same file: monitor_hmi_pct, baseline_hmi_pct, difference_pct, low_pct, high_pct -->

| | Available | Monitor | Kalman, 3 sigma | Filter's own radius | Constant radius |
|---|---|---|---|---|---|
| A, all four flights | 14.3 | 0.06 | 0 | 0 | 0.42 |
| B, the two flights that could be flown | 20.4 | 1.1 | 4.1 | 4.4 | 5.2 |

- **All methods work on the same saved filter output here.** The live loop below filters anew, so its frames
  differ a little.
- **In A the difference is a single frame.** The monitor is not clearly worse than the two filters' own radii, but
  the rule was fixed beforehand, and it did not do better. **Widening the filter's own radius by one factor does
  as well on these flights.** That factor was chosen with hindsight, which favours the baselines.
- **In B the monitor had about a quarter of the hazardous frames**, but one of the two flights points the other
  way against both filters. The intervals for the gain are −0.5 to 6.9 and −0.5 to 7.5.
- At 100 m the monitor was available in 3.6% of frames, too few to compare. At 50 m it never was.

### Two of the four flights could not be flown at all

| Live loop, 200 m | x05 | x06 | x08 | x10 |
|---|---|---|---|---|
| Frames without GPS | 433 | 215 | 918 | 126 |
| Median error | 16.1 m | 9.5 m | never started | never started |
| 90% of frames within | 120.5 m | 33.9 m | – | – |
| Usable | 40.0% (28 to 55) | 46.0% (38 to 51) | 0% | 0% |
| **Over the limit without an alarm** | **2.1% (0 to 6.0)** | 0% | – | – |

<!-- results/test_table.csv: Live loop; results/test_flights.csv -->

On x08 and x10 too few frames of the first leg matched the map to measure the scale, so set-up stopped. They
count as flights where no method ever gave a position. x08 was reported to be hard beforehand. Why these two
fail has not been looked into, so a fault in the set-up cannot be ruled out.

On x06 the first 86 frames were left out, as planned, because their recorded positions are wrong and could not
stand in for GPS. <!-- results/setup_x06.json: left_out_at_the_start; configs/splits.toml: bad_reference -->

### The monitor missed a real dangerous error

![Error and claimed radius on test flight x05](figures/radius_x05.png)

On x05 the error grew to 482 m while the monitor claimed at most 129 m. The alarm came 55 s after the error
passed 200 m. <!-- results/test_silent_errors.csv; results/phase2_navigation_x05_al200.csv: longest_silent_s -->
This is what the monitor exists to prevent, and the first natural case of it in this project. The cause was
looked for afterwards, in the saved results only ([`explain_test.py`](../scripts/explain_test.py)):

1. **Motion was measured 1.5 times too long** over the 17 frames since the last fix.
   <!-- results/test_silent_errors.csv: measured_over_true_step -->
   The likely reason is rising ground. The scale comes from the first leg and assumes flat ground. Closer
   ground makes every step look longer. This has not been checked against an elevation map.
2. **The map fixes stopped for the same reason.** Where steps came out over 25% too long, 6% of the frames had
   a fix. Where the scale was right to within 10%, 76% had one.
   <!-- results/test_motion_scale.csv: x05 -->
3. **Without fixes, the monitor compares odometry with itself.** The estimate and the older position are then
   both carried by the same motion, so they agree however wrong it is. The level stood still at 129 m.

So the monitor's basic assumption, that odometry is wrong by a few percent at most, fails exactly where the
map fixes fail too. The two are not independent.

### Against what was expected

The protocol wrote down three guesses. On the two flights that could be flown, median error and availability at
200 m fell where expected. B was expected to be supported and was not. A was expected to end as "not shown" for
lack of dangerous errors, but there was one, and the monitor missed it.

**The results above are those of the monitor as it was frozen.** It was changed afterwards, as described
next. x05 and x06 have now been seen, so they were not run again. Flights 09, 11, 16 and 17 are still
unopened.

### Changed after the test: watching the scale

If rising ground was the cause, the images hold a warning. Two images in a row show the same ground at
slightly different sizes, and while the ground rises that size keeps changing. Odometry measured this change
and threw it away. Whether it shows on x05 was not looked at, to keep that flight out of the design. The
monitor now adds the change up since the last map matches and doubts every step by that much. It also compares
only with older positions that a match supported, so never odometry with itself. The [design
document](design.md#ground-that-rises-where-nothing-matches) has the details and an example.

Neither development flight has such ground, so a hill was put into both: 3 km long, with nothing matching on
it, at ten places per flight. At a limit of 200 m, frames that were dangerously wrong without an alarm:

| Hill, share of the flying height | 03, tested monitor | 03, changed | x01, tested monitor | x01, changed |
|---|---|---|---|---|
| 10% | 5.2% | 0% | 0% | 0% |
| 20% | 15.5% | 0% | 0% | 0% |
| 40% | 0.1% | 0% | 0% | 0% |
<!-- results/phase4_rising_ground_03.csv and phase4_rising_ground_x01.csv: hmi_pct at 200 m -->

With the 20% hill on flight 03 the tested monitor failed in nine of ten places, for up to 121 s. The changed one
failed in none, which still allows failures in up to 26% of places. With no hill it costs little there: 95.5% of
frames are usable instead of 96.1%. On x01 it costs more at a limit of 100 m, 15.0% instead of 18.3%. x01 does not
show the difference on hills, because the monitor alarms there most of the time.
<!-- same files: runs_with_hmi, longest_silent_s, clean_block_bound_pct, availability_pct -->

Both flights were then flown live again, from the images. Frames where the position may be used:

| | 03, tested monitor | 03, changed | x01, tested monitor | x01, changed |
|---|---|---|---|---|
| Limit of 200 m | 96.6% | 96.6% | 34.0% (23 to 45) | 35.6% (26 to 47) |
| Limit of 100 m | 85.7% | 86.2% | 22.6% (12 to 33) | 17.2% (8 to 29) |
<!-- results/phase2_navigation_{03,x01}_al200.csv and phase2_navigation_{03,x01}_al200_terms_ground.csv: availability_pct -->

No frame was dangerously wrong without an alarm, before or after. On flight 03 the change costs nothing. On x01 it
costs about a quarter of the usable frames at 100 m. The ranges overlap, but the replay above points the same way.

**This repairs a fault. It does not rescue the claim.** On these hills the filter's own radius, widened with
hindsight to the same availability, was never dangerously wrong either. <!-- same files: hmi_matched_pct -->
And the idea came from a test flight, so only flights that nobody has looked at can test it.

## 7. Weaknesses and limits

1. **Availability on hard ground, and at 50 m anywhere.** On x01 the monitor allows 23% of frames at
   100 m, and 17% since the change. On flight 03 it allows 86%, but none at 50 m: the odometry error allowed over the 1,000 m it
   looks back, joined with the radius at both ends, is already more than that. This bound sets the level
   in 98% of frames there. <!-- outputs/phase2/navigation_03_al200.csv: reason, from frame 96 -->
2. **It is not shown to beat a simpler rule.** Widening the filter's own radius did as well on the test
   flights. The evidence for the monitor comes from faults put in on purpose, mostly on the flights it was
   designed on.
3. **Without map fixes the tested monitor was blind to bad odometry.** It then compared odometry with itself.
   This let a real error of 482 m through. The changed one watches the scale (section 6), which no new flight
   has tested. A compass that drifts between fixes is still not seen.
4. **Few flights.** Two development flights and two test flights that could be flown. To support a failure rate
   under 1% takes about 300 independent trials without a failure. <!-- arithmetic: 3 / N at 95% confidence -->
   No aviation-grade rate can come out of a study of this size.
5. **A shifted map cannot be seen.** If the whole map is off, every fix is off by the same amount, all of
   them agree, and odometry sees motion and not position. Only a second map or another sensor could tell.
6. **Runs that begin unseen.** The witness needs a contradiction to start. False fixes that begin before
   the first position is confirmed, or while odometry is blind over water, give none. A slow pull that
   looks like odometry error is not seen either.
7. **The sensor values are not raw.** The recorded heading and height may have been produced with help from
   GPS. A real aircraft without GPS would have worse ones.
8. **Flat ground is assumed**, and terrain height is not modelled. This is the likely cause of the worst
   failure in the test. An elevation map would be the first thing to add.
9. **Everything runs on recordings.** Nothing has flown, and nothing here reacts to its own mistakes the
   way a real aircraft would.

## 8. Related work

The full list, with how far each source was read, is in [related work](related_work.md).

**GeoAnchor** (Günel, 2026, [arXiv 2612.00042](https://arxiv.org/abs/2612.00042)) is the closest work and
came before this one. It showed the combination of odometry, DINOv2 retrieval, matching, a homography
check and a particle filter on ten real flights. It also showed that match rotation reveals the compass
error, and that a matcher which never says no makes navigation worse. This project builds on all of
that. Its paper gives no error bound per frame, and that is the part added here.

**Solution separation** comes from GPS receivers, which compare solutions made with and without some
satellites (Blanch and others, 2012). Using it over a window of time on a map is not new either. AMISS
(Shankar and others, 2026) does it for magnetic maps in simulation. Abdul Hafez and others (2020) did it
for a car that measures its distance to mapped landmarks.

**Visual protection levels** have been checked against truth before, one frame at a time: by Li and
Waslander (2019) in a machine hall, and by Gupta and Gao (2021) for a car in a city.

What was not found is all of this together: how often navigation by satellite map is dangerously wrong
without a warning on real flights, how often it is usable, and how fast it alarms. That is a missing
measurement, not a missing method. This project has not supplied it yet.

## 9. What was learned

- **Check the geometry before the network.** Three matchers agreed on the same 18 m error. A tilt
  correction and one constant offset removed two thirds of it.
  <!-- results/phase1_true_location_03.csv and results/phase1_tilt_03.csv -->
- **Do not trust axis names.** The dataset's pitch and roll act the other way round on flight 03. Using
  them as labelled raised the median error from 12.9 to 17.4 m. Swapping them brought it down to 6.1 m.
  <!-- results/phase1_tilt_03.csv: xfeat, none / as labelled / swapped -->
- **Drift comes from heading, not from noise.** Tilt correction nearly halved the error per step, from
  14.7 to 7.9 m, and the error at the end stayed about the same: 2,807 m without it and 2,854 m with it.
  <!-- results/phase2_odometry_03.csv: step_error_median_m, end_error_m -->
- **Agreement is not proof.** Fixes that share an error agree with each other, and the filter becomes too
  sure. This shows even on a flight where every fix is good.
- **A good flight cannot test a monitor.** The easiest flight was the natural one to start with, and the
  least able to answer the question.
- **Raising an alarm is easy. Staying useful is hard.** Winning back availability at 100 m took more work
  than the alarm itself, and on new flights most of it was gone again.
- **Two checks can fail together.** Map matching and odometry looked independent. Both depend on the same scale,
  so one wrong assumption about the ground broke them at the same moment.
- **Freezing the test first was worth it.** Without the rule for success written down, one missed frame out of
  1,692 would have been easy to explain away.
- **An alarm must not clear itself.** Looking back less far made the monitor usable, and also let a long
  run of wrong fixes look normal again once it filled the window. Keeping an old position as a witness
  closed that gap.

## Reproducing the numbers

`scripts/reproduce.py` with [`configs/flight_03.toml`](../configs/flight_03.toml) lists the stages from
the raw files to the tables. The comments in the source of this page name the file behind each number.
The test flights have their own lists, such as [`flight_x05.toml`](../configs/flight_x05.toml), and every run of
them is logged in [`log.json`](../results/test_runs/log.json).
Datasets and map images are not included.
