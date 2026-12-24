//! Scoring a navigation run: how often was it dangerously wrong without saying so?
//!
//! Per frame there is a position error PE, the radius the system claims (protection level, PL)
//! and the largest error the mission tolerates (alert limit, AL). An alarm is PL > AL.
//!
//! ```text
//! MI            PE > PL               the claim was false
//! HMI           PE > AL and PL <= AL  the claim was false, it mattered, nobody was told
//! availability  PL <= AL              the system offered a usable position
//! ```
//!
//! Always alarming gives a perfect HMI and a useless system, so no function here returns one
//! without the other. The confidence intervals are left to eval/metrics.py.

use crate::Error;
use crate::stats::median;
use serde::Deserialize;

pub const ALERT_LIMITS_M: [f64; 3] = [50.0, 100.0, 200.0];

/// Distance from the estimate to the truth. nan if there was no position.
pub fn position_error(estimate: Option<[f64; 2]>, truth: [f64; 2]) -> f64 {
    estimate.map_or(f64::NAN, |at| (at[0] - truth[0]).hypot(at[1] - truth[1]))
}

/// One flight, or one stretch of it, with one entry per frame in every list.
///
/// A frame without a position has an infinite protection level and an error of nan. It counts as
/// unavailable and never as an error, because saying "I do not know" is honest. Leaving such
/// frames out would flatter the result, so they must be present.
#[derive(Debug, Clone)]
pub struct Run {
    // Private, so that a Run can only come from new() and has always passed its checks.
    error_m: Vec<f64>,
    protection_m: Vec<f64>,
    t_s: Vec<f64>,
    distance_m: Vec<f64>, // flown since the start, so it never decreases
}

impl Run {
    pub fn new(
        error_m: Vec<f64>,
        protection_m: Vec<f64>,
        t_s: Vec<f64>,
        distance_m: Vec<f64>,
    ) -> Result<Run, Error> {
        let frames = error_m.len();
        if frames == 0 {
            return Err(Error::NoFrames);
        }
        if [&protection_m, &t_s, &distance_m].iter().any(|list| list.len() != frames) {
            return Err(Error::UnequalLengths);
        }
        if protection_m.iter().any(|level| level.is_nan()) {
            return Err(Error::LevelIsNan);
        }
        let mut pairs = error_m.iter().zip(&protection_m);
        if pairs.any(|(error, level)| error.is_nan() && level.is_finite()) {
            return Err(Error::PromiseWithoutError);
        }
        if !t_s.is_sorted() || !distance_m.is_sorted() {
            return Err(Error::GoesBackwards); // also when one of them is nan
        }
        Ok(Run { error_m, protection_m, t_s, distance_m })
    }

    pub fn error_m(&self) -> &[f64] {
        &self.error_m
    }
}

/// Shares of all frames, in percent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    pub mi_pct: f64,
    pub hmi_pct: f64,
    pub availability_pct: f64,
}

/// The rates over every frame of all the runs together.
pub fn rates(runs: &[Run], alert_limit_m: f64) -> Result<Rates, Error> {
    let (mut frames, mut misleading, mut hazardous, mut available) = (0_u32, 0_u32, 0_u32, 0_u32);
    for (&error, &level) in runs.iter().flat_map(|run| run.error_m.iter().zip(&run.protection_m)) {
        let usable = level <= alert_limit_m;
        frames += 1;
        misleading += u32::from(error > level); // false for nan, so for a missing position
        hazardous += u32::from(error > alert_limit_m && usable);
        available += u32::from(usable);
    }
    if frames == 0 {
        return Err(Error::NoFrames);
    }
    let percent = |count: u32| 100.0 * f64::from(count) / f64::from(frames);
    Ok(Rates {
        mi_pct: percent(misleading),
        hmi_pct: percent(hazardous),
        availability_pct: percent(available),
    })
}

/// One stretch of frames with PE > AL, from the first such frame until PE is back inside.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Event {
    pub start: usize,
    /// An alarm was on at some point before the error was back inside the limit.
    pub alerted: bool,
    /// Time and distance from the first bad frame to the first alarm. If alerted is false, how
    /// long the danger went unannounced.
    pub alert_s: f64,
    pub alert_m: f64,
    /// The flight ended first, so an unalerted event lasted at least that long.
    pub cut_short: bool,
}

pub fn events(run: &Run, alert_limit_m: f64) -> Vec<Event> {
    let last = run.error_m.len() - 1; // new() refuses an empty run
    // nan is neither: a frame without a position does not start an event, nor end one.
    let outside = |frame: usize| run.error_m[frame] > alert_limit_m;
    let inside = |frame: usize| run.error_m[frame] <= alert_limit_m;
    let (mut found, mut frame) = (Vec::new(), 0);
    while frame <= last {
        if !outside(frame) {
            frame += 1;
            continue;
        }
        let start = frame;
        while frame <= last && !inside(frame) {
            frame += 1;
        }
        let alarm = (start..frame).find(|&k| run.protection_m[k] > alert_limit_m);
        let until = alarm.unwrap_or(frame.min(last));
        found.push(Event {
            start,
            alerted: alarm.is_some(),
            alert_s: run.t_s[until] - run.t_s[start],
            alert_m: run.distance_m[until] - run.distance_m[start],
            cut_short: frame > last,
        });
    }
    found
}

/// How the events of several flights ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alerts {
    pub error_events: usize,
    pub missed_events: usize,
    /// Over alerted events only: one that never raised an alarm has no time to alert. So read it
    /// next to missed_events and the longest silence, which covers all of them.
    pub alert_median_s: Option<f64>,
    pub longest_silent_s: Option<f64>,
    pub longest_silent_m: Option<f64>,
}

pub fn alerts(flights: &[Run], alert_limit_m: f64) -> Alerts {
    let found: Vec<Event> =
        flights.iter().flat_map(|flight| events(flight, alert_limit_m)).collect();
    let mut waits: Vec<f64> = found.iter().filter(|e| e.alerted).map(|e| e.alert_s).collect();
    Alerts {
        error_events: found.len(),
        missed_events: found.len() - waits.len(),
        alert_median_s: median(&mut waits),
        longest_silent_s: found.iter().map(|e| e.alert_s).reduce(f64::max),
        longest_silent_m: found.iter().map(|e| e.alert_m).reduce(f64::max),
    }
}
