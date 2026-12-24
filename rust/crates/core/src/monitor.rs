//! The integrity monitor: how wrong could the position be right now?
//!
//! At every frame it gives a protection level (a radius the true position should be inside), a
//! state and the reason that set the level. The level is the largest of these bounds, because
//! each covers a failure the others miss:
//!
//! ```text
//! filter      The radius the filter itself claims.
//! separation  An older position carried forward by odometry alone. If the old one was right,
//!             the truth is near there, so our error is at most the gap between the two plus
//!             what the old radius and odometry's own error allow. This is what catches a run
//!             of agreeing false fixes: the filter believes them, but odometry never saw the
//!             jump. GPS receivers use the same idea, called solution separation.
//! witness     Separation forgets once a false run is longer than its look-back. So when the
//!             position and an older one contradict each other, the older one is kept, and the
//!             alarm stays on until the two agree again.
//! floor       Errors that neighbouring fixes share, so that no agreement reveals them.
//! ```
//!
//! integrity/monitor.py explains the odometry error terms, the choice of every setting, and what
//! this cannot see. Its four ideas that are off by default are not ported: they may still change.

use crate::Error;
use crate::particle::Estimate;
use crate::records::turned_by;
use crate::stats::median;
use serde::Deserialize;
use std::collections::VecDeque;
use std::fmt;

/// The most fixes a leg can remember. A fixed size keeps the list out of the heap.
const MOST: usize = 32;
/// The same for the changes of scale between frames, and for the matches they are counted from.
const MOST_ZOOMS: usize = 64;
const MOST_MATCHES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Nominal,    // level within the alert limit, with a recent fix
    Coasting,   // level within the alert limit, on odometry only
    Lost,       // level beyond the alert limit
    Recovering, // fixes agree again but are not yet confirmed; still an alarm
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Nominal => "NOMINAL",
            State::Coasting => "COASTING",
            State::Lost => "LOST",
            State::Recovering => "RECOVERING",
        }
    }
}

/// How odometry error grows with distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Growth {
    /// A flat share of the distance flown.
    Flat,
    /// Step noise, heading bias and scale, all added up.
    Terms,
    /// The same terms, but independent ones, and ones at right angles, as the root of squares.
    TermsRoot,
    /// TermsRoot, plus an eye on ground that rises where the map does not match (see Ground).
    TermsGround,
}

// An unknown name is an error, so a file that asks for an idea that is not here is refused
// instead of quietly flown without it.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MonitorSettings {
    pub alert_limit_m: f64,  // the largest error the mission tolerates
    pub windows_m: Vec<f64>, // look-back distances
    pub check_m: f64,        // a contradiction with a position this far back calls a witness too
    pub witness: bool,
    pub witness_m: f64, // carried further than this, a witness proves little
    pub growth: Growth,
    pub growth_share: f64,   // Flat: error per metre flown
    pub missing_step_m: f64, // possible error of a step where odometry failed
    pub floor_m: f64,
    pub recent_fix_m: f64, // flying further than this without a fix is coasting
    pub confirm_fixes: u32, // accepted fixes needed to end an alarm

    // The terms, each at two standard deviations.
    pub step_sigma_m: f64, // per axis, for odometry that reports no variance of its own
    pub turn_deg: f64,     // a heading this far from the leg's first one starts a new leg
    pub leg_fixes: usize,  // the fewest whose median survives two false ones
    pub leg_memory: usize, // the median looks back this many fixes
    pub wide_deg: f64,     // doubt about the heading before that, and the largest bias corrected
    pub wander_deg: f64,   // how far the bias may stray from the median within a leg
    pub rotation_sigma_deg: f64, // least spread of one measurement, however well they agree
    pub scale_share: f64,  // doubt about the scale before leg_fixes
    pub scale_wander: f64, // the ground rising or falling under the aircraft
    pub scale_sigma: f64,  // least spread of one measurement
    pub scale_limit: f64,  // a larger error is more likely a fault, so it is not corrected

    // TermsGround: the change of scale between two frames in a row.
    pub zoom_memory: usize, // how many changes the usual one is the median of
    pub zoom_fewest: usize,
    pub zoom_sigma: f64,   // least spread of one change
    pub zoom_shared: f64,  // the part of the error that does not cancel from step to step
    pub zoom_missing: f64, // doubt for a step that shows no change
    pub zoom_fixes: usize, // matches whose scale is carried on; the median survives a false one
}

impl Default for MonitorSettings {
    fn default() -> MonitorSettings {
        MonitorSettings {
            alert_limit_m: 100.0,
            windows_m: vec![500.0, 1000.0],
            check_m: 2000.0,
            witness: true,
            witness_m: 6000.0,
            growth: Growth::Flat,
            growth_share: 0.05,
            missing_step_m: 300.0,
            floor_m: 20.0,
            recent_fix_m: 300.0,
            confirm_fixes: 3,
            step_sigma_m: 5.0,
            turn_deg: 30.0,
            leg_fixes: 5,
            leg_memory: 15,
            wide_deg: 15.0,
            wander_deg: 1.0,
            rotation_sigma_deg: 1.0,
            scale_share: 0.02,
            scale_wander: 0.01,
            scale_sigma: 0.01,
            scale_limit: 0.05,
            zoom_memory: 60,
            zoom_fewest: 15,
            zoom_sigma: 0.001,
            zoom_shared: 0.1,
            zoom_missing: 0.01,
            zoom_fixes: 3,
        }
    }
}

/// Which bound or rule set the level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reason {
    NoPosition,
    Filter,
    Floor,
    Separation(f64), // the window in metres
    Witness,
    Unconfirmed,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Reason::NoPosition => f.write_str("no position"),
            Reason::Filter => f.write_str("filter"),
            Reason::Floor => f.write_str("floor"),
            Reason::Separation(window) => write!(f, "separation {window:.0} m"),
            Reason::Witness => f.write_str("witness"),
            Reason::Unconfirmed => f.write_str("unconfirmed recovery"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    pub level_m: f64, // infinite where nothing can be promised
    pub state: State,
    pub reason: Reason,
}

/// What the monitor is told about one frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct Observation {
    pub estimate: Option<Estimate>, // the navigator's position and 99% radius
    pub motion: [f64; 2],           // odometry since the previous frame
    pub motion_ok: bool, // if false, motion is a guess, and variance says how far off it may be
    pub fixed: bool,     // whether a map fix was accepted
    // Growth by terms needs the heading, and uses the rest where it is given.
    pub heading_deg: Option<f64>,
    pub variance: Option<[f64; 2]>, // (east, north) noise of this step, or of the guess
    pub rotation_deg: Option<f64>,  // true heading = heading_deg + rotation_deg
    pub scale: Option<f64>,         // true motion = scale * odometry
    pub zoom: Option<f64>,          // change of scale that odometry saw since the last frame
}

/// A past position, with the odometry totals at that moment.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    position: [f64; 2],
    radius: f64,
    moved: [f64; 2], // sum of odometry steps so far
    flown: f64,      // distance so far
    failures: u32,   // steps so far of which nothing was known
    variance: f64,   // sum of the steps' variances so far, per axis, guessed steps included
    guessed: f64,    // the part of it that comes from guessed steps
    leg: usize,
    strayed: f64, // TermsGround: error so far from ground that rose or fell
}

/// The last few values, in a list of fixed size N. A new one replaces the oldest.
#[derive(Debug, Clone, Copy)]
struct Recent<const N: usize> {
    values: [f64; N],
    seen: usize, // how many were ever added
    memory: usize,
}

impl<const N: usize> Recent<N> {
    fn new(memory: usize) -> Recent<N> {
        Recent { values: [0.0; N], seen: 0, memory }
    }

    fn add(&mut self, value: f64) {
        self.values[self.seen % self.memory] = value;
        self.seen += 1;
    }

    /// (median, standard deviation), or None with fewer than `fewest` values.
    fn typical(&self, fewest: usize, least_spread: f64) -> Option<(f64, f64)> {
        let count = self.seen.min(self.memory);
        if count < fewest {
            return None;
        }
        let mut sorted = self.values; // an array is copied, so the order in self stays
        let sorted = &mut sorted[..count];
        let middle = median(sorted)?;
        for value in sorted.iter_mut() {
            *value = (*value - middle).abs();
        }
        // 1.48 times the median distance from the median is the standard deviation of a Gaussian.
        // Like the median itself it ignores a few wild values.
        Some((middle, (1.48 * median(sorted)?).max(least_spread)))
    }

    /// (median, its error at two standard deviations), or None with fewer than `fewest` values.
    fn steady(&self, fewest: usize, least_spread: f64) -> Option<(f64, f64)> {
        let (middle, spread) = self.typical(fewest, least_spread)?;
        // The median of n values has a standard deviation of 1.25 / sqrt(n) times theirs.
        let count = self.seen.min(self.memory) as f64;
        Some((middle, 2.0 * 1.25 * spread / count.sqrt()))
    }
}

/// A stretch flown in one direction, over which the compass bias is taken as steady.
#[derive(Debug, Clone, Copy)]
struct Leg {
    heading_deg: f64,
    start: [f64; 2], // sum of odometry steps before this leg
    rotations: Recent<MOST>,
}

impl Leg {
    /// (heading bias, doubt about it) in radians, positive clockwise.
    fn bias(&self, s: &MonitorSettings) -> (f64, f64) {
        let Some((bias, error)) = self.rotations.steady(s.leg_fixes, s.rotation_sigma_deg) else {
            return (0.0, s.wide_deg.to_radians());
        };
        let doubt = s.wander_deg + error;
        if bias.abs() <= s.wide_deg {
            return (bias.to_radians(), doubt.min(s.wide_deg).to_radians());
        }
        // More than a compass is believed to be off. It may be true, so it counts as doubt.
        (0.0, (bias.abs() + doubt).to_radians())
    }

    /// Variance of a step from the compass wobbling around its bias, new at every frame.
    fn wobble(&self, step: [f64; 2], s: &MonitorSettings) -> f64 {
        let found = self.rotations.typical(s.leg_fixes, s.rotation_sigma_deg);
        let spread_deg = found.map_or(s.rotation_sigma_deg, |(_, spread)| spread);
        (length(step) * spread_deg.to_radians().sin()).powi(2)
    }
}

/// Changes of scale since the start, as logarithms, so that they add up.
#[derive(Debug, Clone, Copy, Default)]
struct Zooms {
    sum: f64,
    seen: u32,
    unseen: u32, // steps that showed no change
}

impl Zooms {
    /// (with one more step, its own change). Across a turn the camera's own tilt changes sides.
    fn with(self, zoom: Option<f64>, turned: bool) -> (Zooms, Option<f64>) {
        match sound(zoom).filter(|zoom| *zoom > 0.0 && !turned) {
            Some(zoom) => {
                let change = zoom.ln();
                (Zooms { sum: self.sum + change, seen: self.seen + 1, ..self }, Some(change))
            }
            None => (Zooms { unseen: self.unseen + 1, ..self }, None),
        }
    }
}

/// A map match: the logarithm of the scale it measured, and the changes seen up to then.
#[derive(Debug, Clone, Copy, Default)]
struct Match {
    scale: f64,
    at: Zooms,
}

/// How wrong the scale of odometry may have become since the map last measured it.
///
/// Ground that comes closer looks larger, so a frame has to be made smaller to lie on the one
/// before it. Each recent match is carried to the present by those changes, and the median of the
/// answers is the scale now. monitor.py tells why this is needed and what it was made for.
#[derive(Debug, Clone, Copy)]
struct Ground {
    usual: Recent<MOST_ZOOMS>, // a camera that is not mounted straight shows a change at every step
    matches: [Match; MOST_MATCHES], // the last few, oldest first
    count: usize,              // how many of them are filled in
    now: Zooms,
    latest: Option<f64>,
}

impl Ground {
    fn new(memory: usize) -> Ground {
        Ground {
            usual: Recent::new(memory),
            matches: [Match::default(); MOST_MATCHES],
            count: 0,
            now: Zooms::default(),
            latest: None,
        }
    }

    /// Share by which the step that ends here may be off, if odometry is scaled by stretch.
    fn doubt(&self, zoom: Option<f64>, turned: bool, stretch: f64, s: &MonitorSettings) -> f64 {
        if self.count < s.zoom_fixes {
            return s.scale_limit;
        }
        let (now, _) = self.now.with(zoom, turned);
        let matches = &self.matches[..self.count];
        let middle = matches[matches.len() / 2].at;
        let (mut steps, mut blind) = (now.seen - middle.seen, now.unseen - middle.unseen);
        let mut scales = [0.0; MOST_MATCHES];
        let scales = &mut scales[..matches.len()];
        let mut spread = 0.0;
        if let Some((usual, found)) = self.usual.typical(s.zoom_fewest, s.zoom_sigma) {
            spread = found;
            for (scale, old) in scales.iter_mut().zip(matches) {
                let since = f64::from(now.seen - old.at.seen);
                *scale = old.scale + (now.sum - old.at.sum) - usual * since;
            }
        } else {
            (steps, blind) = (0, steps + blind);
            for (scale, old) in scales.iter_mut().zip(matches) {
                *scale = old.scale;
            }
        }
        let Some(present) = median(scales) else { return s.scale_limit };
        let off = (present - stretch.ln()).abs();
        let steps = f64::from(steps);
        let error = 2.0 * spread * (steps + s.zoom_shared * steps.powi(2)).sqrt();
        // A step doubted by its whole length says nothing any more. Without this end, one wild
        // zoom could make the doubt infinite, and no later comparison would be a number.
        (off + error + s.zoom_missing * f64::from(blind)).exp_m1().min(1.0)
    }

    fn add(&mut self, zoom: Option<f64>, turned: bool) {
        (self.now, self.latest) = self.now.with(zoom, turned);
    }

    /// A map match at the present frame, which measured this scale.
    fn matched(&mut self, scale: f64, most: usize) {
        // Only learned where the map matches, or a long climb would come to look usual.
        if let Some(change) = self.latest {
            self.usual.add(change);
        }
        if self.count == most {
            self.matches[..most].rotate_left(1); // the oldest goes to the end and is overwritten
            self.count -= 1;
        }
        self.matches[self.count] = Match { scale: scale.ln(), at: self.now };
        self.count += 1;
    }
}

/// Call step() once per frame, in order.
#[derive(Debug, Clone)]
pub struct Monitor {
    settings: MonitorSettings,
    look_back: Vec<f64>, // where to look for a contradiction: the windows and check_m, nearest first
    longest: f64,        // the last of them
    anchors: VecDeque<Anchor>,
    witness: Option<Anchor>, // the last position before a contradiction
    // Only the legs that the anchors still need. The first of them has the number first_leg.
    legs: VecDeque<Leg>,
    first_leg: usize,
    scales: Recent<MOST>,
    ground: Option<Ground>, // only with TermsGround
    // Odometry totals since the start.
    moved: [f64; 2],
    flown: f64,
    failures: u32,
    variance: f64,
    guessed: f64,
    strayed: f64,
    last_step: [f64; 2],
    // The last report, and how far an alarm is from ending.
    level: f64,
    reason: Reason,
    alarm: bool,
    confirmed: u32,
    fix_flown: f64, // distance flown at the last accepted fix
}

impl Monitor {
    pub fn new(mut settings: MonitorSettings) -> Result<Monitor, Error> {
        let positive = |window: &f64| window.is_finite() && *window > 0.0;
        let mut look_back = settings.windows_m.clone();
        look_back.push(settings.check_m);
        if settings.windows_m.is_empty() || !look_back.iter().all(positive) {
            return Err(Error::NoWindow);
        }
        if !(1..=MOST).contains(&settings.leg_memory) {
            return Err(Error::LegMemory(MOST));
        }
        if !(1..=MOST_ZOOMS).contains(&settings.zoom_memory) {
            return Err(Error::ZoomMemory(MOST_ZOOMS));
        }
        if !(1..=MOST_MATCHES).contains(&settings.zoom_fixes) {
            return Err(Error::ZoomFixes(MOST_MATCHES));
        }
        // Of equal bounds Python names the one that comes last in the alphabet, where 2000 comes
        // before 500. Early in a flight all windows give the same bound, so this is common. In
        // this order, "the last of the largest" is that one.
        settings.windows_m.sort_by_key(|window| format!("{window:.0}"));
        look_back.sort_by(f64::total_cmp);
        Ok(Monitor {
            longest: look_back[look_back.len() - 1],
            look_back,
            // Anchors lie at least a 200th of the longest one apart, so 256 are never reached.
            anchors: VecDeque::with_capacity(256),
            witness: None,
            legs: VecDeque::with_capacity(256),
            first_leg: 0,
            scales: Recent::new(settings.leg_memory),
            ground: (settings.growth == Growth::TermsGround)
                .then(|| Ground::new(settings.zoom_memory)),
            moved: [0.0; 2],
            flown: 0.0,
            failures: 0,
            variance: 0.0,
            guessed: 0.0,
            strayed: 0.0,
            last_step: [0.0; 2],
            level: f64::INFINITY,
            reason: Reason::NoPosition,
            alarm: true, // until the first position is confirmed
            confirmed: 0,
            fix_flown: 0.0,
            settings,
        })
    }

    /// Judge one frame. After an error the monitor has missed a step, so nothing it says later in
    /// this flight can be relied on.
    pub fn step(&mut self, seen: &Observation) -> Result<Report, Error> {
        let turned =
            self.settings.growth != Growth::Flat && self.follow_heading(seen.heading_deg)?;
        self.add_motion(seen, turned);
        let Some(estimate) = seen.estimate.filter(Estimate::is_sound) else {
            (self.level, self.reason) = (f64::INFINITY, Reason::NoPosition);
            (self.alarm, self.confirmed) = (true, 0);
            return Ok(Report { level_m: self.level, state: State::Lost, reason: self.reason });
        };
        if seen.fixed {
            self.fix_flown = self.flown;
            if let (Some(leg), Some(rotation)) = (self.legs.back_mut(), sound(seen.rotation_deg)) {
                leg.rotations.add(rotation);
            }
            let measured = sound(seen.scale).filter(|scale| *scale > 0.0);
            if let Some(scale) = measured {
                self.scales.add(scale);
            }
            // A match that reports no scale still says that the assumed one was good enough.
            let scale = measured.unwrap_or(self.scale().0);
            if let Some(ground) = &mut self.ground {
                ground.matched(scale, self.settings.zoom_fixes);
            }
        }
        let now = Anchor {
            position: estimate.position,
            radius: estimate.radius_m.max(self.settings.floor_m),
            moved: self.moved,
            flown: self.flown,
            failures: self.failures,
            variance: self.variance,
            guessed: self.guessed,
            leg: self.first_leg + self.legs.len().saturating_sub(1), // the present one
            strayed: self.strayed,
        };
        let testimony = if self.settings.witness { self.testimony(&now) } else { None };
        let (level, reason) = self.largest_bound(&estimate, testimony);
        self.remember(now, seen.fixed);
        Ok(self.decide(level, reason, seen.fixed))
    }

    /// Begin a new leg if the aircraft has turned, and say whether it has.
    fn follow_heading(&mut self, heading_deg: Option<f64>) -> Result<bool, Error> {
        let heading_deg = sound(heading_deg).ok_or(Error::NoHeading)?;
        let turned = self.legs.back().is_none_or(|leg| {
            turned_by(leg.heading_deg, heading_deg).abs() > self.settings.turn_deg
        });
        if turned {
            let rotations = Recent::new(self.settings.leg_memory);
            self.legs.push_back(Leg { heading_deg, start: self.moved, rotations });
        }
        Ok(turned)
    }

    fn add_motion(&mut self, seen: &Observation, turned: bool) {
        let usual = self.settings.step_sigma_m.powi(2);
        let [east, north] = seen.variance.unwrap_or([usual; 2]);
        // nan compares as smaller than anything, so it would hide every gap for the rest of the
        // flight. Nothing is known of a step with such a number.
        let finite = [seen.motion[0], seen.motion[1], east, north].iter().all(|x| x.is_finite());
        if finite && (seen.motion_ok || seen.variance.is_some()) {
            self.last_step = seen.motion;
            self.variance += east.max(north);
            if seen.motion_ok {
                self.strayed += self.astray(seen, turned);
            } else {
                self.guessed += east.max(north);
            }
        } else {
            self.failures += 1; // best guess: it carried on as before
        }
        if let Some(ground) = &mut self.ground {
            ground.add(seen.zoom.filter(|_| seen.motion_ok), turned);
        }
        if let Some(leg) = self.legs.back() {
            self.variance += leg.wobble(self.last_step, &self.settings);
        }
        self.moved = add(self.moved, self.last_step);
        self.flown += length(self.last_step);
    }

    /// Metres by which ground that rose or fell may spoil this step, beyond the usual doubt.
    ///
    /// The steps of one climb all err the same way, so these metres are simply added up.
    fn astray(&self, seen: &Observation, turned: bool) -> f64 {
        let Some(ground) = &self.ground else { return 0.0 };
        let (stretch, doubt) = self.scale();
        let beyond = ground.doubt(seen.zoom, turned, stretch, &self.settings) - doubt;
        beyond.max(0.0) * length(seen.motion)
    }

    fn largest_bound(&self, estimate: &Estimate, testimony: Option<f64>) -> (f64, Reason) {
        let mut largest = (estimate.radius_m, Reason::Filter);
        let mut consider = |level: f64, reason: Reason| {
            // Not a number means that something ran out of range, and then nothing is promised.
            let level = if level.is_nan() { f64::INFINITY } else { level };
            if level >= largest.0 {
                largest = (level, reason);
            }
        };
        consider(self.settings.floor_m, Reason::Floor);
        for &window in &self.settings.windows_m {
            // The newest anchor at least this far back, or the oldest there is early on.
            let far = self.anchors.iter().rev().find(|a| self.flown - a.flown >= window);
            if let Some(old) = far.or(self.anchors.front()) {
                // The largest error of this position if the old one was right to within its radius.
                let (gap, allowed) = self.compare(estimate.position, old);
                consider(gap + allowed, Reason::Separation(window));
            }
        }
        if let Some(level) = testimony {
            consider(level, Reason::Witness);
        }
        largest
    }

    /// (gap between a position and the old one carried here, how wrong the carried one may be).
    fn compare(&self, position: [f64; 2], old: &Anchor) -> (f64, f64) {
        let (carried, growth) = self.since(old);
        let gap = length(subtract(position, add(old.position, carried)));
        if matches!(self.settings.growth, Growth::TermsRoot | Growth::TermsGround) {
            (gap, old.radius.hypot(growth))
        } else {
            (gap, old.radius + growth)
        }
    }

    /// The bound from a witness, if there is one. Calls one when positions contradict each other.
    fn testimony(&mut self, now: &Anchor) -> Option<f64> {
        if self.witness.is_none() {
            self.witness = self.look_back.iter().find_map(|&distance| {
                let old = self.anchors.iter().rev().find(|a| self.flown - a.flown >= distance)?;
                let (gap, allowed) = self.compare(now.position, old);
                (gap > allowed + now.radius).then_some(*old) // both cannot be right
            });
        }
        let witness = self.witness?;
        let (gap, allowed) = self.compare(now.position, &witness);
        if gap <= allowed + now.radius {
            // On the old track again. The positions in between are the ones that were wrong, and
            // comparing with them would keep the alarm on for no reason.
            while self.anchors.back().is_some_and(|last| last.flown > witness.flown) {
                self.anchors.pop_back();
            }
            if self.anchors.is_empty() {
                self.anchors.push_back(witness);
            }
            self.witness = None;
            return None;
        }
        if self.flown - witness.flown > self.settings.witness_m {
            self.witness = None;
            return None;
        }
        Some(gap + allowed)
    }

    /// (displacement by odometry since the old position, how wrong that may be).
    fn since(&self, old: &Anchor) -> ([f64; 2], f64) {
        let s = &self.settings;
        let missing = s.missing_step_m * f64::from(self.failures - old.failures);
        if s.growth == Growth::Flat {
            let share = s.growth_share * (self.flown - old.flown);
            let guessed = 2.0 * (self.guessed - old.guessed).max(0.0).sqrt();
            return (subtract(self.moved, old.moved), share + guessed + missing);
        }
        let (stretch, scale_doubt) = self.scale();
        let (mut carried, mut start) = ([0.0; 2], old.moved);
        let mut linked = self.strayed - old.strayed;
        // Leg by leg: each has its own compass bias.
        let mut legs = self.legs.iter().skip(old.leg - self.first_leg).peekable();
        while let Some(leg) = legs.next() {
            let end = legs.peek().map_or(self.moved, |next| next.start);
            let [east, north] = subtract(end, start);
            let (bias, doubt) = leg.bias(s);
            let (sin, cos) = bias.sin_cos();
            carried = add(carried, [cos * east + sin * north, cos * north - sin * east]); // clockwise
            // A wrong heading errs sideways and a wrong scale along the track, at right angles.
            let (sideways, along) = (doubt.tan(), scale_doubt);
            let share =
                if s.growth == Growth::Terms { sideways + along } else { sideways.hypot(along) };
            linked += share * east.hypot(north);
            start = end;
        }
        let noise = 2.0 * (self.variance - old.variance).max(0.0).sqrt();
        let together = if s.growth == Growth::Terms { noise + linked } else { noise.hypot(linked) };
        ([stretch * carried[0], stretch * carried[1]], together + missing)
    }

    /// (what to multiply odometry by, doubt about it).
    fn scale(&self) -> (f64, f64) {
        let s = &self.settings;
        match self.scales.steady(s.leg_fixes, s.scale_sigma) {
            None => (1.0, s.scale_share),
            Some((scale, _)) if (scale - 1.0).abs() > s.scale_limit => (1.0, s.scale_limit),
            Some((scale, error)) => (scale, (s.scale_wander + error).min(s.scale_share)),
        }
    }

    /// Keep this position as an anchor, and forget those that no window reaches any more.
    fn remember(&mut self, now: Anchor, fixed: bool) {
        // A position that odometry alone has carried here cannot be a witness about odometry.
        let supported = fixed || self.settings.growth != Growth::TermsGround;
        // Spacing positions out keeps memory fixed even when hovering.
        let spacing = self.longest / 200.0;
        let spaced = self.anchors.back().is_none_or(|last| self.flown - last.flown >= spacing);
        if supported && spaced {
            self.anchors.push_back(now);
        }
        while self.anchors.get(1).is_some_and(|next| self.flown - next.flown >= self.longest) {
            self.anchors.pop_front();
        }
        let held = self.anchors.front().into_iter().chain(&self.witness);
        let oldest = held.map(|anchor| anchor.leg).min().unwrap_or(now.leg);
        while self.first_leg < oldest {
            self.legs.pop_front();
            self.first_leg += 1;
        }
    }

    fn decide(&mut self, mut level: f64, mut reason: Reason, fixed: bool) -> Report {
        let s = &self.settings;
        let within = level <= s.alert_limit_m;
        if !fixed && level < self.level {
            // Without a fix there is no new information, so the level never shrinks.
            (level, reason) = (self.level, self.reason);
        }
        let state = if !within {
            (self.alarm, self.confirmed) = (true, 0);
            State::Lost
        } else if self.alarm {
            // Usable by the numbers, but not yet to be believed. A frame without a fix neither
            // confirms the recovery nor speaks against it.
            self.confirmed += u32::from(fixed);
            if fixed && self.confirmed >= s.confirm_fixes {
                self.alarm = false;
                State::Nominal
            } else {
                (level, reason) = (self.level, Reason::Unconfirmed);
                if self.confirmed > 0 { State::Recovering } else { State::Lost }
            }
        } else if self.flown - self.fix_flown > s.recent_fix_m {
            State::Coasting
        } else {
            State::Nominal
        };
        (self.level, self.reason) = (level, reason);
        Report { level_m: level, state, reason }
    }
}

fn sound(value: Option<f64>) -> Option<f64> {
    value.filter(|x| x.is_finite())
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn subtract(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn length([east, north]: [f64; 2]) -> f64 {
    east.hypot(north)
}
