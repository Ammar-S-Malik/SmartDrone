//! The one record per frame that the filters and the monitor read, and the motion it holds.

use serde::Deserialize;

/// Change in recorded heading between two frames that counts as a sharp turn.
pub const TURN_DEG: f64 = 30.0;
/// Extra standard deviation per axis for a step across a sharp turn. See records.py for why.
pub const TURN_SIGMA_M: f64 = 30.0;
/// How many good steps the speed is averaged over.
const SPEED_STEPS: usize = 5;
/// The speed taken before any step was measured. Only a flight that starts blind uses it.
const START_SPEED_MPS: f64 = 30.0;

/// East variance, east-north covariance and north variance, in square metres.
pub type Cov = [f64; 3];

/// Motion from the previous frame to this one. If ok is false the numbers mean nothing.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Odometry {
    pub de: f64,
    pub dn: f64,
    pub cov: Cov,
    pub ok: bool,
    #[serde(default)] // records from before the monitor read it do not have it
    pub zoom: Option<f64>, // change of scale between the two frames, see odometry.py
}

/// What the matcher said about a fix. scale and rotation_deg are what the fit still had to do to
/// a frame already turned and scaled by the recorded heading and height.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct Quality {
    pub scale: Option<f64>,
    pub rotation_deg: Option<f64>, // positive clockwise: true heading = heading_deg + this
}

/// A position from matching the frame to the map. It may be wrong.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Fix {
    pub e: f64,
    pub n: f64,
    pub cov: Cov,
    #[serde(default)]
    pub quality: Quality,
}

/// One line of a records file.
#[derive(Debug, Clone, Deserialize)]
pub struct Record {
    pub flight: String,
    pub frame: u64,
    pub t: f64,
    pub odom: Odometry,
    pub fix: Option<Fix>, // None when matching gave nothing
    pub agl: Option<f64>,
    pub heading_deg: Option<f64>,
}

impl Record {
    /// The fix, or None if there is none or its numbers make no sense.
    ///
    /// One nan would otherwise spread to every particle and never leave the filter again.
    pub fn usable_fix(&self) -> Option<Fix> {
        let mut fix = self.fix?;
        let sound = fix.e.is_finite() && fix.n.is_finite() && positive_definite(fix.cov);
        fix.quality.rotation_deg = fix.quality.rotation_deg.filter(|r| r.is_finite());
        fix.quality.scale = fix.quality.scale.filter(|s| s.is_finite());
        sound.then_some(fix)
    }
}

/// Whether these numbers describe a real spread: some width in every direction.
fn positive_definite([ee, en, nn]: Cov) -> bool {
    let determinant = ee * nn - en * en;
    ee > 0.0 && nn > 0.0 && determinant > 0.0 && determinant.is_finite()
}

/// Whether the heading changed by more than TURN_DEG. An unknown heading counts as no turn.
pub fn sharp_turn(before_deg: Option<f64>, now_deg: Option<f64>) -> bool {
    match (before_deg, now_deg) {
        (Some(before), Some(now)) => turned_by(before, now).abs() > TURN_DEG,
        _ => false,
    }
}

/// The change from one heading to another, between -180 and 180 degrees.
pub fn turned_by(before_deg: f64, now_deg: f64) -> f64 {
    // rem_euclid is the remainder that is never negative, like % in Python. Rust's own % keeps
    // the sign: -10 % 360 is -10 here, but 350 in Python.
    (now_deg - before_deg + 180.0).rem_euclid(360.0) - 180.0
}

/// What the filters use of one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub step: [f64; 2],
    pub cov: Cov,
    pub turning: bool,
}

/// Odometry one frame at a time, with gaps filled. Call step() once per record, in order.
///
/// Where odometry failed, the best guess is that the aircraft flew on at the speed it had, for as
/// long as the clock says. records.py gives the reasons for this and for how far off it may be.
#[derive(Debug, Clone)]
pub struct MotionReader {
    missing_sigma_mps: f64,
    turn_sigma_m: f64,
    before: Option<(f64, Option<f64>)>, // time and heading of the last frame
    // The last good steps on this course, oldest first: east, north, seconds.
    recent: [[f64; 3]; SPEED_STEPS],
    count: usize, // how many of them are filled in
    speed_mps: f64,
}

impl MotionReader {
    pub fn new(missing_sigma_mps: f64, turn_sigma_m: f64) -> MotionReader {
        MotionReader {
            missing_sigma_mps,
            turn_sigma_m,
            before: None,
            recent: [[0.0; 3]; SPEED_STEPS],
            count: 0,
            speed_mps: START_SPEED_MPS,
        }
    }

    pub fn step(&mut self, record: &Record) -> Motion {
        let Some((t, heading_deg)) = self.before.replace((record.t, record.heading_deg)) else {
            // Nothing comes before the first frame.
            return Motion { step: [0.0; 2], cov: [0.0; 3], turning: false };
        };
        let turning = sharp_turn(heading_deg, record.heading_deg);
        if turning {
            self.count = 0;
        }
        let seconds = (record.t - t).max(1.0);
        let (step, mut cov) = if record.odom.usable() {
            let step = [record.odom.de, record.odom.dn];
            if !turning {
                // A step across a turn belongs to neither course.
                self.add([step[0], step[1], seconds]);
                let [east, north] = self.velocity();
                self.speed_mps = east.hypot(north);
            }
            (step, record.odom.cov)
        } else {
            let ([east, north], sigma_mps) = self.guess(record.heading_deg, turning);
            let missing = (sigma_mps * seconds).powi(2);
            ([east * seconds, north * seconds], [missing, 0.0, missing])
        };
        if turning {
            cov[0] += self.turn_sigma_m.powi(2);
            cov[2] += self.turn_sigma_m.powi(2);
        }
        Motion { step, cov, turning }
    }

    fn add(&mut self, step: [f64; 3]) {
        if self.count == SPEED_STEPS {
            self.recent.rotate_left(1); // the oldest goes to the end, where it is overwritten
            self.count -= 1;
        }
        self.recent[self.count] = step;
        self.count += 1;
    }

    /// Mean velocity over the recent steps. There must be at least one.
    fn velocity(&self) -> [f64; 2] {
        let mut sum = [0.0; 3];
        for step in &self.recent[..self.count] {
            for (total, value) in sum.iter_mut().zip(step) {
                *total += value;
            }
        }
        [sum[0] / sum[2], sum[1] / sum[2]]
    }

    /// (velocity, its standard deviation per axis) while odometry gives nothing.
    fn guess(&self, heading_deg: Option<f64>, turning: bool) -> ([f64; 2], f64) {
        if self.count > 0 {
            return (self.velocity(), self.missing_sigma_mps);
        }
        match heading_deg.filter(|heading| heading.is_finite() && !turning) {
            Some(heading) => {
                let (sin, cos) = heading.to_radians().sin_cos();
                ([self.speed_mps * sin, self.speed_mps * cos], self.speed_mps)
            }
            None => ([0.0; 2], self.speed_mps),
        }
    }
}

impl Odometry {
    /// Whether the step can be used. Odometry may claim to be perfect (a covariance of zero), but
    /// not to be better than perfect.
    pub fn usable(&self) -> bool {
        let [ee, en, nn] = self.cov;
        let sound = ee >= 0.0 && nn >= 0.0 && ee * nn >= en * en && (ee + nn).is_finite();
        self.ok && self.de.is_finite() && self.dn.is_finite() && sound
    }
}
