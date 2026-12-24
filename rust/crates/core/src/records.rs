//! The one record per frame that the filters and the monitor read, and the motion it holds.

use serde::Deserialize;

/// Change in recorded heading between two frames that counts as a sharp turn.
pub const TURN_DEG: f64 = 30.0;
/// Extra standard deviation per axis for a step across a sharp turn. See records.py for why.
pub const TURN_SIGMA_M: f64 = 30.0;

/// East variance, east-north covariance and north variance, in square metres.
pub type Cov = [f64; 3];

/// Motion from the previous frame to this one. If ok is false the numbers mean nothing.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Odometry {
    pub de: f64,
    pub dn: f64,
    pub cov: Cov,
    pub ok: bool,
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
/// Where odometry failed, the best guess is that the aircraft carried on as before, so the last
/// good step is repeated, with a standard deviation of missing_sigma_m per axis.
#[derive(Debug, Clone)]
pub struct MotionReader {
    missing_sigma_m: f64,
    turn_sigma_m: f64,
    // Two Options, because "no frame yet" and "a frame without a heading" are different things.
    heading_before: Option<Option<f64>>,
    last: [f64; 2],
}

impl MotionReader {
    pub fn new(missing_sigma_m: f64, turn_sigma_m: f64) -> MotionReader {
        MotionReader { missing_sigma_m, turn_sigma_m, heading_before: None, last: [0.0; 2] }
    }

    pub fn step(&mut self, record: &Record) -> Motion {
        let Some(before) = self.heading_before.replace(record.heading_deg) else {
            // Nothing comes before the first frame.
            return Motion { step: [0.0; 2], cov: [0.0; 3], turning: false };
        };
        let mut cov = if record.odom.usable() {
            self.last = [record.odom.de, record.odom.dn];
            record.odom.cov
        } else {
            let missing = self.missing_sigma_m.powi(2);
            [missing, 0.0, missing]
        };
        let turning = sharp_turn(before, record.heading_deg);
        if turning {
            cov[0] += self.turn_sigma_m.powi(2);
            cov[2] += self.turn_sigma_m.powi(2);
        }
        Motion { step: self.last, cov, turning }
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
