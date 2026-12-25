# Reading the Rust code

The Rust code does what the Python filter and monitor do, fast enough and predictably enough to run
on an aircraft. Python stays the reference: when the two disagree, Rust is wrong.

This guide assumes a beginner's Rust tutorial up to slices. Read the files in the order below. Each
section says what the file does, which new Rust it uses, and what you should be able to explain.

| Part | What it is |
|---|---|
| `rust/crates/core` | Filters, monitor and scoring. No files, no clock, no network |
| `rust/crates/replay` | A program that flies a recorded flight again through `core` |

Image matching is not in Rust yet. It still runs in Python.

## Commands

Run these in `rust/`:

```powershell
cargo test
```

```powershell
cargo build --release
```

Then compare both languages on a flight, from the project folder:

```powershell
uv run python scripts/compare_rust.py data/raw/uav_visloc_sample 03
```

## 1. `error.rs` and `stats.rs`: saying no without crashing

Python raises an exception. Rust has no exceptions. A function that can fail returns a
`Result<T, Error>`, which is either `Ok(value)` or `Err(error)`. A value that may be missing is an
`Option<T>`: `Some(value)` or `None`. The compiler makes the caller deal with both cases.

The `?` after a call means "if this is an error (or `None`), return it from here at once; otherwise
give me the value". `median(sorted)?` in `monitor.rs` is an example.

`unwrap()` would crash instead. `rust/Cargo.toml` forbids it outside tests (`unwrap_used = "deny"`),
because a program that stops in the air is worse than one that says it does not know.

`quantile(values: &mut [f64], ...)` takes a mutable slice: it borrows your list and sorts it in
place. The `&mut` at every call shows that the list will be changed.

**Be able to explain:** why `total_cmp` and not `<` for sorting. (`nan < x` and `x < nan` are both
false, so `<` cannot put a list with a nan in order. `total_cmp` gives nan a fixed place.)

## 2. `geometry.rs`: metres and degrees

`LocalFrame` turns latitude and longitude into metres east and north of an origin. Python uses the
PROJ library. Here Vincenty's formulas are written out, to avoid a large C library on the aircraft.

**New Rust:** `struct` holds data, `impl` holds its functions. `LocalFrame::new(...)` makes one, and
`frame.to_en(...)` uses it. `&self` borrows the frame, so using it does not use it up.

**Be able to explain:** why the formula repeats in a loop. (The answer appears on both sides of the
equation, so it guesses, corrects and repeats until the change is under a thousandth of a millimetre.)

## 3. `records.rs`: what one frame says

A `Record` is one line of the records file. `#[derive(Deserialize)]` has the serde library write the
code that reads it from JSON.

`usable_fix()` is the gatekeeper. A fix with nonsense in it counts as no fix, because one nan would
spread to every particle and never leave.

`MotionReader` fills gaps. If odometry fails, over open water say, it flies on at the mean speed of the
last five good steps on this course, for as long as the gap lasted. The doubt grows with the time.

**New Rust:** `match` on two `Option`s at once in `sharp_turn`. `let Some(x) = ... else { ... }`
takes the value out, or leaves the function. `rem_euclid` is Python's `%`: Rust's own `%` gives
`-10 % 360 = -10`, which breaks headings near north.

**Be able to explain:** why `heading_before` is an `Option<Option<f64>>`. ("There was no frame yet"
and "there was a frame, but without a heading" are different situations.)

## 4. `metrics.rs`: scoring

Read the comment at the top first. HMI is the number the project is about: wrong by more than the
limit, and nobody was told.

**New Rust:** the fields of `Run` are private, so the only way to get a `Run` is `Run::new`, which
checks everything. Any function that receives a `Run` can rely on that. `iter().zip()` walks two lists
together, and `map(|x| ...)` applies a small unnamed function, called a closure.

**Be able to explain:** why `rates` returns HMI and availability together. (Always alarming gives
a perfect HMI and a useless system.)

## 5. `random.rs`: testing something random

A particle filter draws random numbers, and two languages never draw the same ones. So how do you
test it against Python?

`trait Draws` is a list of functions that a type promises to have. The filter works with any type that
keeps the promise: `ParticleFilter<D: Draws>`. In flight that is `Noise`, a real generator. In
`tests/golden.rs` it is `Replay`, which hands out numbers that Python wrote to a file. With the same
draws, both filters must give the same answer, to a millionth of a metre.

**Be able to explain:** why the generator has a seed. (The same flight can be flown again exactly,
which is how you find a bug.)

## 6. `particle.rs`: the filter

Follow `step()`. It calls four short functions:

1. `predict` moves every particle by the odometry step, turned and stretched by that particle's own
   guess of the compass and scale error. The cloud spreads.
2. `update` gives more weight to particles that explain the map fix. A fix may also be false, so every
   particle keeps a small floor of weight. Far from the fix all shrink alike, and a false fix changes
   nothing.
3. `estimate` takes the weighted median as the position, and the radius that holds 99% of the weight.
4. `resample` copies heavy particles and drops light ones.

**New Rust:** `for p in &mut self.particles` borrows each particle in turn and may change it.
`Particle { weight: x, ..other }` copies `other` with one field changed. `std::mem::swap` exchanges two
lists without copying them.

**No memory requests.** Every list is made in `new()` and used again. Asking the system for memory
takes a different time on every call. `tests/no_allocation.rs` counts the requests during 600 frames
and expects zero.

**Be able to explain:** why the median and not the mean. (With weight in two places, the mean lies in
neither.) Why several loops in `predict` and not one. (The order of the random draws must be the same
as in Python, or the test in section 5 could not work.)

## 7. `kalman.rs`: the baseline

The fair competitor. It believes in one place at a time, with a covariance `p` that says how sure it is.

The matrices come from the `nalgebra` library, and `slope * self.p * slope.transpose()` reads as in a
textbook. `measure<const N: usize>` works for 2 or 3 measured numbers. `N` is part of the type, so
multiplying matrices of the wrong size is an error while compiling, not in flight.

**Be able to explain:** the `rival`. (Rejected fixes feed a second filter. If three in a row agree with
each other, the main filter is probably the one that is lost, and the rival replaces it.)

## 8. `monitor.rs`: the point of the project

Follow `step()` again:

1. `follow_heading` starts a new leg when the aircraft turns, because the compass error changes then.
2. `add_motion` adds up odometry and its doubt. A guessed step has a large one. With `TermsGround`,
   `Ground::doubt` adds more when the scale has drifted since the last map matches.
3. `largest_bound` works out the protection level. For each window it takes an old position, carries it
   forward by odometry alone, and measures the gap to where the filter says it is. `testimony` does
   the same with the witness: an old position that is kept once the two cannot both be right.
4. `remember` stores this position for later comparisons. With `TermsGround` it only stores positions
   that a map match supported.
5. `decide` turns the level into a state. Without a fix the level never shrinks, and after an alarm
   three fixes are needed before it says NOMINAL again.

**New Rust:** `enum Reason` can carry data: `Separation(500.0)`. `impl fmt::Display` says how to print
it. `VecDeque` is a list that is quick at both ends, for old positions that leave at the front.
`Recent<N>` holds a plain array, so copying it costs no memory request. The `N` is a *const generic*: the
length is part of the type, so one piece of code serves a list of 32 fixes and one of 64 zooms.

**Be able to explain:** why comparing with odometry catches agreeing false fixes when the filter does
not. (The filter sees ten fixes that confirm each other. Odometry never saw the aircraft jump.) Why a
witness is needed. (Once a false run is longer than the look-back, both ends of the comparison are
false and agree.) Why it watches the scale between matches. (Over rising ground nothing matches and every
step is measured too long. Comparing odometry with itself shows nothing, but the images grow from one to
the next.) And what it cannot see: a map that is shifted as a whole.

## 9. `crates/replay`: the program

`main.rs` reads the options with the `clap` library, flies the records and writes the path. With
`--truth` it scores the result, and it opens that file only after the last frame. `--speed 100` waits
between frames as the real flight did, 100 times faster.

`Outcome<T>` is a `Result` that can hold any error, so `?` works for files, numbers and our own errors.

## Where Rust differs on purpose

In normal flight none of these changes a result. They matter when an input is broken.

| Situation | Python | Rust |
|---|---|---|
| Covariance of a fix is impossible | Error, or nan spreads | The fix is ignored |
| Rotation or scale of a fix is nan | nan spreads | That value is ignored |
| Variance of an odometry step is impossible | Used as it is | Counts as a failed step |
| Numbers run out of range | inf or nan spreads | No position, or an infinite level |
| Chance of a false fix | A function given to the filter | A number given to `step()` |
| Growth by terms without a heading | `ValueError` | `Err(NoHeading)` |

Not ported:

- **The monitor's four ideas that are off by default.** They may still change. Settings that ask for one
  are refused, not quietly ignored.
- **`Monitor.ahead()` and `radius(share)`.** Only the image search uses them, and that is in Python.
- **Confidence intervals.** `eval/metrics.py` works them out from the path file.
- **Image matching and retrieval.** These need the neural networks exported to ONNX, and a check that
  they give the same matches.

## What was measured

From `results/phase5_rust_03.json` and `phase5_rust_x01.json`, written by `scripts/compare_rust.py`:

- **Kalman filter and monitor:** 768 frames of flight 03, 817 of x01 and 7,680 of 20 invented flights,
  with each of the four drift models. Every state and reason is the same. Positions and levels differ by
  less than a hundredth of a millimetre, which is the rounding in the files.
- **Particle filter and monitor on flight 03**, after GPS is lost, with a 200 m limit and five seeds.
  The range is from the lowest seed to the highest:

  | | Python | Rust |
  |---|---|---|
  | Median error | 6.29 m (6.20 to 6.33) | 6.31 m (6.22 to 6.43) |
  | 90th percentile | 14.36 m (13.91 to 14.75) | 14.15 m (13.77 to 14.46) |
  | Usable | 95.5% (the same for every seed) | 95.5% (the same for every seed) |
  | Dangerously wrong, no alarm | 0% | 0% |

  On x01 they agree too: usable in 32.6% of frames (32.2 to 32.9) in both, and none dangerously wrong.

- **Time per frame:** see `latency_us` in the same file. It covers the filter and the monitor only. Do
  not quote it as the speed of the whole system, because matching images takes far longer.
- **Not measured:** memory, and any other computer.
