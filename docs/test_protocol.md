# Test protocol

Written and committed before any test flight was opened. It fixes what is run, what is measured and
what counts as success, so that none of it can be adjusted to the result. The commit that adds
`configs/frozen_settings.json` is the moment from which nothing may change.

## The question

Does the integrity monitor help on flights that nobody looked at while building it?

"Help" means fewer **hazardous** frames than simpler ways of claiming a radius, **at the same
availability**. A frame is hazardous if the error is over the alert limit while the system says it is
not. It is available if the claimed radius is inside the limit. Either one alone can be made perfect, by
always alarming or by never doing so, and that is why they are only compared together.

## The flights

| Flight | Used for |
|---|---|
| 03, x01 | Development. Every setting was chosen with these in view |
| x02 | Calibration only |
| **x05, x06, x08, x10** | **The test. Run once each** |

They come from the extended UAV-VisLoc set (Zenodo 24442075), which stores a square cut out of each
frame. The split was made from place, date and published descriptions, and not from any result of ours
([`splits.toml`](../configs/splits.toml)). Flights 09, 11, 16 and 17 are also reserved for testing. They
have not been downloaded and stay closed.

Known beforehand, from others' descriptions and not from the files:

- In flight 06, the recorded positions of frames 93 to 184 are reported to be about 360 m off. They are not
  scored. A row marked "all frames" shows what they would have changed.
- Flight 08 is reported to be hard for map matching. It stays in.

Beyond that, GeoAnchor's published results for these flights were not looked up. It is not run on them, so
this test says nothing about how the two compare there.

## What is frozen

Every script that a run uses, all code it imports, the settings, the network weights, the flight
configs and this document. [`reproduce.py`](../scripts/reproduce.py) refuses to open a test flight before
the freeze, or if anything has changed since.

One thing can only be measured later: the camera scale of each test flight. A fixed rule does that from the
frames flown with GPS ([`setup_flight.py`](../scripts/setup_flight.py)), and nobody chooses anything.

**The 1,000 m look-back stays.** The ablation left it in doubt: without it flight x01 would be available
twice as often at 100 m, and the only sign that it prevents anything is one uncertain 0.5%. Taking it out
after seeing those scores would be tuning on them. The monitor without it is scored as an extra row,
which takes no part in any verdict.

## One run

```
uv run python scripts/reproduce.py configs/flight_x05.toml
```

1. **Set-up.** Unpack the flight and measure the scale. Everything before the first sharp turn counts as flown
   with GPS. It also measures how the camera is mounted.
2. **Navigation.** From the end of that leg on, no true position is used. The flight is flown twice: by the
   live loop, frame by frame from the images, and by the offline chain, which gives every method the same
   records.
3. **Scoring.** All frames after GPS is lost, except those with a wrong reference.
4. **Wrong fixes.** The saved records are flown again with runs of 5, 10, 20 and 40 wrong fixes that agree on a
   place 300 m away, each length at 10 places drawn by fixed seeds. A run too long for the flight is left out.
   Each is judged from its first wrong frame until 5 km after its last one.

Step 4 was decided in advance for a reason: neither development flight held a dangerous error that only the
monitor caught. If the test flights hold none either, flying them as they are cannot show what a monitor is
for.

## What is measured

The monitor with the `terms_root` error model is compared with three baselines on the same positions or
records:

| Baseline | Claimed radius |
|---|---|
| Kalman filter | Three times its own standard deviation |
| Particle filter, constant | 50 m, always |
| Particle filter, own radius | The radius that holds 99% of its particles |

For each comparison, one factor multiplies all of the baseline's radii until it is available exactly as often
as the monitor. The factor is found with hindsight, which favours the baseline. A constant radius cannot be
scaled to a share of the frames, so it counts as answering on a random share of them.

One known fault in the particle filter could favour the monitor, and is taken out. After a stretch without
odometry a single particle can be left with all the weight, and the filter then claims a radius of 0 m for one
frame. That happened on 1 of 817 frames of x01. In the comparison, a baseline's frame with a claimed radius
under 5 m is never counted as hazardous. The filter itself is left as it is.

Flights are resampled as a whole for the 95% intervals, because frames of one flight fail together. With four
flights, an interval can only leave out zero if at least three of them point the same way.

## What counts as success

The verdict is given at an alert limit of **200 m**, the limit the live loop is told. Results at 100 m are
secondary. At 50 m the monitor was never available on the development flights, so it is expected to fail
there.

| | Claim | Supported if |
|---|---|---|
| **A** | The monitor helps on new flights as they were flown | Against **each** of the three baselines, it has fewer hazardous frames at the same availability, and the interval leaves out zero |
| **B** | The monitor catches wrong fixes that agree, on new flights | The same, on the flights with wrong fixes put in |

- A is the exit gate of the project. B alone does not pass it.
- If no method has a hazardous frame in A, there was nothing to catch. That counts as **not shown**, and not
  as a success.
- If a baseline has fewer hazardous frames than the monitor, the claim **failed**, and the report says so.
- The monitor's own hazard rate and availability, without any scaling, are always shown beside the verdict,
  for each flight.

`scripts/test_report.py pool x05 x06 x08 x10` computes all of this in one way only.

## What is expected

From the development flights, as a guess to be held against the result:

- The median error of the live loop was 6.6 m on 03 and 18.7 m on x01. The test flights have the small
  frames of x01, so they should be nearer to that.
- Availability at 200 m was 97% and 34%. It should fall in that range and vary a lot between flights.
- B is likely to be supported, but not with zero hazardous frames. On the development flights an alarm came
  within every run of wrong fixes. In the rehearsal, though, the monitor began to believe two of the ten runs of
  40 after about 20 fixes, and 1% of the frames in those runs were hazardous. Nothing was changed because of it.
- A may well end as "not shown", because the filter's own radius had no dangerous error on either flight.

## When something goes wrong

- **A flight that cannot be navigated stays in the test.** That happens when there is no sharp turn, or when too
  few frames match while GPS works. It counts as a flight on which no method ever gave a position. It has no
  records, so it is not in part B.
- **An interruption**, such as a power cut or a full memory, may be followed by another run that carries on with
  the stages that are missing. It needs a written reason, and the log keeps both.
- **A bug** that makes a result wrong is fixed in the open: the first result stays, the fix gets a commit and a new
  freeze, and both results are reported. A disappointing result is not a bug.
- Every run is in `results/test_runs/log.json`, whatever came out of it.

## What this test cannot show

- Four flights from one dataset, with one kind of camera, say little about other places or aircraft.
- Hundreds of independent trials would be needed to support a failure rate under 1%. No rate here is of
  aviation grade.
- The wrong fixes are put into the records, not found by the matcher. They show how the monitor reacts, and not
  how often such runs happen.
- A map that is shifted as a whole stays invisible to the monitor. That is known and not tested again here.

## Rehearsal

The whole procedure was rehearsed in a separate copy of the project before the freeze, with development flight
x01 marked as a test flight there: the refusals, the log, the freeze, every stage and the report. No test
flight was opened for it. It found these mistakes, all corrected before the freeze:

- Set-up turned x01 away, a flight that can be navigated, because its height estimated from the tilt was 14%
  lower than the one from the scale. That is now a warning and no longer a reason to stop.
- The report crashed if a flight could not be navigated, and again when a flight had more than one placement of
  wrong fixes.
- The particle filter's collapsed radius, described above, was counted against that baseline.
