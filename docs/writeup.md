# Does a drone without GPS know when it is wrong?

**An integrity monitor for navigation by satellite map, and what it costs**

<!-- Every measured number has a comment beside it that names its file. "setting" marks a value taken from code or configs, not a measurement. -->

> **Status.** The results below are from flight 03, a development flight. A second development flight,
> x01, has had one early run (section 5). The test flights have not been run. Anything missing is marked **[to be measured: ...]**. Nothing here is a claim about new
> flights.

## Abstract

A drone without GPS can follow its own motion with a camera that looks down, and correct the drift by
matching what it sees to a satellite map. This works well most of the time. Now and then a match lands
in the wrong place and looks fine. This project adds a monitor that gives a radius at every frame, the
*protection level*, which the true position should be inside. If the radius is larger than the mission
can tolerate, that is an alarm.

On flight 03 the median position error was 6.5 m over the part flown without GPS.
<!-- results/phase2_navigation_03_al200.csv: median_error_m -->
The monitor never understated the error.
<!-- results/phase2_navigation_03_al200.csv: mi_pct = 0 -->
It paid for that with availability. It offered a usable position in 79% of frames when errors up to
200 m were allowed, and in **0% of frames at 100 m**.
<!-- results/phase2_navigation_03_al200.csv: availability_pct -->
The flight also held no dangerous error to catch, so a radius that never changes did better on it than
the monitor. Whether the monitor earns its price has to be shown on flights where navigation goes
wrong. That has not been done yet.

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
how far can each answer be trusted? See [section 7](#7-related-work).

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
That number is a placeholder. A Kalman filter with an outlier gate is the baseline.

**Monitor.** The protection level is the largest of three bounds:

1. *Filter*: the radius that holds 99% of the particle weight.
2. *Solution separation*: an older position is carried forward by odometry alone and compared with the
   position now. The bound is the gap between them, plus the old radius, plus what odometry may have
   got wrong since. It looks back 500, 1,000 and 2,000 m.
   <!-- setting: python/smartdrone/integrity/monitor.py -->
3. *Floor*: 20 m for errors that agreement can never reveal, such as a slightly shifted map.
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
before GPS is lost, and scoring starts after that. There is one exception on flight 03, and it counts:
its ground scale was measured from true positions over the *whole* flight. The same measurement on the
GPS leg alone gives a scale 0.7% larger. <!-- configs/flights.toml: 0.1143 against 0.000247081 * 466 m -->
So the results on flight 03 are not free of information from after GPS was lost.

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
| Retrieval: right place first, in the first 5, in the first 10 | 71.7%, 85.7%, 89.5% |
| Retrieval: best candidate more than 1 km away | 19.3% |
| Frames located on the whole map, with all checks passed | 89.1% |
| Median error of those fixes, before the camera's mounting is calibrated | 16.8 m |
| Largest error of those fixes | 34.5 m |

<!-- rows 1-2: results/phase1_retrieval_03.csv, grid. rows 3-5: results/phase1_location_03.csv, tilt_corrected -->

Retrieval alone is far off in one frame out of five. After the geometry check, no accepted fix was even
100 m off. The check did its work, and so this flight holds **no naturally false fix**.

At the true place, three very different matchers gave nearly the same error, 18.0 to 18.1 m.
<!-- results/phase1_true_location_03.csv: median_m -->
So the error did not come from matching. It came from tilt and mounting. With both corrected, all three
were near 6 m. <!-- results/phase1_tilt_03.csv: swapped, 5.9 to 6.1 -->
At places where the frame could not be, XFeat accepted 0 of 1,536 fits, and LoFTR accepted 3.
<!-- results/phase1_wrong_location_03.csv: near + far -->
Those places were random. Places that *look* right are a harder test.

### 4.2 Odometry and filters

Odometry measured 99.7% of the steps, with a median error of 7.8 m per step. After 73.9 km without a map
it was 2,820 m off, or 3.8% of the distance. <!-- results/phase2_odometry_03.csv: tilt corrected -->

| From the frame where GPS is lost | Median error | 90% of frames within | Largest | Truth outside the 99% radius |
|---|---|---|---|---|
| Kalman filter | 6.2 m | 14.0 m | 46.4 m | 8.2% |
| Particle filter | 6.3 m | 14.3 m | 46.4 m | 8.0% |

<!-- results/phase2_fusion_03.csv: first_frame 96, calibrated True -->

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
| Kalman filter, three sigma | 0 / 99.1 | 0 / 100 | 0 / 100 |
| Particle filter, constant 50 m | 0 / 100 | 0 / 100 | 0 / 100 |
| Particle filter, own 99% radius | 0 / 99.1 | 0 / 100 | 0 / 100 |
| With monitor, flat growth | 0 / 0 | 0 / **0** | 0 / 31.1 (17 to 47) |
| With monitor, growth by terms | 0 / 0 | 0 / **0** | 0 / 79.0 (70 to 87) |
| Live loop with that monitor | 0 / 0 | 0 / **0** | 0 / 78.7 (71 to 86) |

<!-- results/main_table_03.csv: hmi_* and availability_* -->

Read plainly, **on this flight the monitor loses to every baseline**. All have the same HMI, and the
baselines are available more often. At equal availability there is nothing to choose between them.
<!-- results/main_table_03_matched.csv: hmi_pct = 0 for all at 200 m -->
The reason is simple. The error passed 50 m once and never reached 100 m.
<!-- results/main_table_03.csv, live loop: error_events_50m = 1, error_events_100m = 0 -->
When nothing goes wrong, a promise that never changes is always kept. The table cannot tell a good
monitor from a needless one. It only shows the price.

![Flight 03: the radius the monitor claims, and the true error](figures/radius_03.png)

*Flight 03, development. The radius stays above the error, but far above it. The highest peaks are alarms
without a danger over the limit.*

The live loop is the full system. It works from the images, frame by frame, and chooses for itself where
to look. The other rows use saved matches from a search of the whole map at every frame.

### 4.4 Speed

One frame took 203 ms at the median and 994 ms at the 95th percentile, on a desktop PC with an NVIDIA RTX
5060 (8 GB). <!-- results/phase2_navigation_03_al200_latency.csv: total_ms -->
Nearly all slow frames are those that search the whole map. Filter and monitor together take under 2 ms.
<!-- results/phase2_navigation_03_al200_latency.csv: filter_ms + monitor_ms, p50 -->
Nothing has been run on hardware that a drone could carry.

## 5. Results still missing

- **A second real flight (x01, also development).** One early run went badly. The median error was
  20.0 m, 90% of frames were within 101.8 m, and the error passed 200 m four times. The alarm was on
  each time, but it was on almost always: at 200 m only 0.9% of frames were usable.
  <!-- results/phase2_navigation_x01_al200.csv: median_error_m, p90_error_m, error_events, availability_pct -->
  The map crops were too large for this flight's images then, and have been made smaller since.
  **[to be measured: x01 again with the smaller crops]**
- **Injected faults.** One fault at a time is put into a recorded flight. The faults are invented and the
  flight is real. **[to be measured: HMI, availability and time to alert for each fault]**
- **What each part contributes.** **[to be measured: the ablation]**
- **False-fix probability.** A small logistic model should replace the fixed 5%. It is written but not
  used. **[to be measured: its calibration on a flight it was not trained on]**
- **GeoAnchor on the same frames.** Its paper reports a median of 8.35 m on flight 03. That cannot be set
  beside the 6.5 m above. It covers all frames from the start, and here GPS is used on the leg before
  scoring starts, and the ground scale came from the truth.
  **[to be measured: both systems on the same frames under the same rules]**
- **The test flights.** **[to be measured: the main table on the test flights, run once with every setting
  frozen]**
- **Other datasets.** AerialVL and VPAIR, once, after the freeze.
  **[to be measured: the frozen system on AerialVL and VPAIR]**

## 6. Weaknesses and limits

1. **0% availability at 100 m.** At that limit the monitor is of no use on flight 03. Looking back 2,000 m
   catches long false runs, but the odometry error allowed over that distance uses up most of the limit
   by itself. In most frames it is this bound that sets the level.
   <!-- outputs/phase2/navigation_03_al200.csv: reason -->
2. **No natural dangerous error.** The monitor has caught nothing real yet. Evidence that it works can so
   far come only from faults that were put in on purpose.
3. **The defaults were chosen after seeing flight 03.** The better growth rule was picked after its score
   on that flight was known. There is an argument for it, but it needs a flight nobody has looked at.
4. **Few flights.** One flight gives 12 stretches. To support a failure rate under 1% takes about 300
   independent trials without a failure. <!-- arithmetic: 3 / N at 95% confidence -->
   No aviation-grade rate can come out of a study of this size.
5. **A shifted map cannot be seen.** If the whole map is off, every fix is off by the same amount, all of
   them agree, and odometry sees motion and not position. Only a second map or another sensor could tell.
6. **Runs longer than the look-back.** If false fixes last beyond 2,000 m, both ends of the comparison are
   wrong in the same way. A slow pull that looks like odometry error is not seen either.
7. **The sensor values are not raw.** The recorded heading and height may have been produced with help from
   GPS. A real aircraft without GPS would have worse ones.
8. **Flat ground is assumed**, and terrain height is not modelled. Tall buildings and hills break this.
9. **Everything runs on recordings.** Nothing has flown, and nothing here reacts to its own mistakes the
   way a real aircraft would.

## 7. Related work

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

## 8. What was learned

- **Check the geometry before the network.** Three matchers agreed on the same 18 m error. A tilt
  correction and one constant offset removed two thirds of it.
  <!-- results/phase1_true_location_03.csv and results/phase1_tilt_03.csv -->
- **Do not trust axis names.** The dataset's pitch and roll act the other way round on flight 03. Using
  them as labelled raised the median error from 12.9 to 17.4 m. Swapping them brought it down to 6.1 m.
  <!-- results/phase1_tilt_03.csv: xfeat, none / as labelled / swapped -->
- **Drift comes from heading, not from noise.** Tilt correction nearly halved the error per step, from
  14.6 to 7.8 m, and the error at the end stayed about the same: 2,773 m without it and 2,820 m with it.
  <!-- results/phase2_odometry_03.csv: step_error_median_m, end_error_m -->
- **Agreement is not proof.** Fixes that share an error agree with each other, and the filter becomes too
  sure. This shows even on a flight where every fix is good.
- **A good flight cannot test a monitor.** The easiest flight was the natural one to start with, and the
  least able to answer the question.
- **Raising an alarm is easy. Staying useful is hard.** The work that remains is to win back availability
  at 100 m without missing a danger, and to show it on flights that played no part in the design.

## Reproducing the numbers

`scripts/reproduce.py` with [`configs/flight_03.toml`](../configs/flight_03.toml) lists the stages from
the raw files to the tables. The comments in the source of this page name the file behind each number.
Datasets and map images are not included.
