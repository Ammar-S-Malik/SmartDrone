//! The baseline: an extended Kalman filter with a gate against bad fixes and a way to restart.
//!
//! It keeps one best state with one covariance, so it believes in one place at a time and each
//! fix is either used in full or rejected. "Extended" means that turning a step by the heading
//! bias, which is not linear, is replaced by its slope at the current estimate.

use crate::particle::Estimate;
use crate::records::{Cov, Fix, Motion, MotionReader, Record, TURN_SIGMA_M};
use crate::settings::MotionSettings;
use nalgebra::{Matrix2, Matrix6, SMatrix, SVector, Vector2, Vector6};
use serde::Deserialize;

// Squared distances, in standard deviations, that 1% of correct measurements exceed. The first is
// for east and north, the second for east, north and rotation (chi-square tables).
const GATE_POSITION: f64 = 9.21;
const GATE_WITH_ROTATION: f64 = 11.34;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct KalmanSettings {
    #[serde(flatten)]
    pub motion: MotionSettings,
    /// Rejected fixes in a row that must agree with each other before the filter starts again
    /// from them. One can be chance; three on the same path rarely are.
    pub confirm: u32,
}

impl Default for KalmanSettings {
    fn default() -> KalmanSettings {
        KalmanSettings { motion: MotionSettings::default(), confirm: 3 }
    }
}

/// x is (east, north, bias, scale, fix offset east, fix offset north), p its covariance.
#[derive(Debug, Clone, Copy)]
struct State {
    x: Vector6<f64>,
    p: Matrix6<f64>,
}

fn matrix([ee, en, nn]: Cov) -> Matrix2<f64> {
    Matrix2::new(ee, en, en, nn)
}

impl State {
    fn start(fix: &Fix, s: &MotionSettings) -> State {
        let (rotation, bias_sigma) = match fix.quality.rotation_deg {
            Some(rotation) => (rotation, s.rotation_sigma_deg),
            None => (0.0, s.heading_sigma_deg),
        };
        let offset = Matrix2::identity() * s.offset_sigma_m.powi(2);
        let mut p = Matrix6::zeros();
        p[(2, 2)] = bias_sigma.to_radians().powi(2);
        p[(3, 3)] = s.scale_sigma.powi(2);
        // fixed_view_mut::<2, 2>(r, c) is the 2 x 2 block whose top left corner is at (r, c).
        p.fixed_view_mut::<2, 2>(0, 0).copy_from(&(matrix(fix.cov) + offset));
        p.fixed_view_mut::<2, 2>(4, 4).copy_from(&offset);
        // If the fix lies too far east, the position taken from it does too. So a positive offset
        // goes with a position that should be further west: linked, with a minus sign.
        p.fixed_view_mut::<2, 2>(0, 4).copy_from(&-offset);
        p.fixed_view_mut::<2, 2>(4, 0).copy_from(&-offset);
        State { x: Vector6::new(fix.e, fix.n, rotation.to_radians(), 1.0, 0.0, 0.0), p }
    }

    /// Move by one odometry step, turned clockwise by the bias and stretched by the scale.
    fn predict(&mut self, motion: &Motion, s: &MotionSettings) {
        self.p[(2, 2)] += s.heading_walk_deg.to_radians().powi(2);
        if motion.turning {
            // What was learned on the last leg no longer holds.
            self.p[(2, 2)] += s.heading_sigma_deg.to_radians().powi(2);
        }
        self.p[(3, 3)] += s.scale_walk.powi(2);
        let ([de, dn], scale) = (motion.step, self.x[3]);
        let (sin, cos) = self.x[2].sin_cos();
        let turned = Vector2::new(cos * de + sin * dn, cos * dn - sin * de);
        // How the new position shifts with each part of the old state. A little more bias pushes
        // the step sideways, which links position to bias, so later fixes can correct both.
        let kept = s.offset_kept(motion.step);
        let mut slope = Matrix6::identity();
        slope[(0, 2)] = scale * turned[1];
        slope[(1, 2)] = -scale * turned[0];
        slope[(0, 3)] = turned[0];
        slope[(1, 3)] = turned[1];
        slope[(4, 4)] = kept;
        slope[(5, 5)] = kept;
        self.x[0] += scale * turned[0];
        self.x[1] += scale * turned[1];
        // The offset fades with distance, and as much new error comes in as has faded.
        self.x[4] *= kept;
        self.x[5] *= kept;
        self.p = slope * self.p * slope.transpose();
        let noise = matrix(motion.cov) + Matrix2::identity() * s.step_sigma_m.powi(2);
        let fresh = (1.0 - kept * kept) * s.offset_sigma_m.powi(2);
        let mut block = self.p.fixed_view_mut::<2, 2>(0, 0);
        block += noise;
        let mut block = self.p.fixed_view_mut::<2, 2>(4, 4);
        block += Matrix2::identity() * fresh;
    }

    /// The state after a fix, or None if the fix is too far away to be believed.
    fn update(&self, fix: &Fix, s: &MotionSettings) -> Option<State> {
        let cov = matrix(fix.cov);
        match fix.quality.rotation_deg {
            None => self.measure(&Vector2::new(fix.e, fix.n), &cov, GATE_POSITION),
            Some(rotation) => {
                let mut noise = SMatrix::<f64, 3, 3>::zeros();
                noise.fixed_view_mut::<2, 2>(0, 0).copy_from(&cov);
                noise[(2, 2)] = s.rotation_sigma_deg.to_radians().powi(2);
                let measured = SVector::<f64, 3>::new(fix.e, fix.n, rotation.to_radians());
                self.measure(&measured, &noise, GATE_WITH_ROTATION)
            }
        }
    }

    /// N is how many numbers were measured: 2 or 3. The compiler makes one version for each, and
    /// refuses a matrix of the wrong size before the program ever runs.
    fn measure<const N: usize>(
        &self,
        measured: &SVector<f64, N>,
        noise: &SMatrix<f64, N, N>,
        gate: f64,
    ) -> Option<State> {
        // A fix sees the first parts of the state directly, and its position with the offset.
        let mut seen = SMatrix::<f64, N, 6>::identity();
        seen[(0, 4)] = 1.0;
        seen[(1, 5)] = 1.0;
        let gap = measured - seen * self.x;
        let total = seen * self.p * seen.transpose() + noise; // how far apart they may well be
        let inverse = total.try_inverse()?;
        let squared = (gap.transpose() * inverse * gap)[(0, 0)];
        if squared > gate || squared.is_nan() {
            return None;
        }
        let gain = self.p * seen.transpose() * inverse; // trust the fix more when p is large
        let p = (Matrix6::identity() - gain * seen) * self.p;
        // Rounding would slowly make p lopsided, so take the mean of it and its mirror image.
        Some(State { x: self.x + gain * gap, p: (p + p.transpose()) / 2.0 })
    }

    /// The largest variance of the position in any direction.
    fn widest(&self) -> f64 {
        let (ee, en, nn) = (self.p[(0, 0)], self.p[(0, 1)], self.p[(1, 1)]);
        (ee + nn) / 2.0 + ((ee - nn) / 2.0).hypot(en)
    }
}

/// Call step() once per frame, in order.
#[derive(Debug, Clone)]
pub struct KalmanFilter {
    settings: KalmanSettings,
    motion: MotionReader,
    state: Option<State>,
    // A second filter fed only by fixes the main one rejected, and how many agreed so far.
    rival: Option<State>,
    votes: u32,
}

impl KalmanFilter {
    pub fn new(settings: KalmanSettings) -> KalmanFilter {
        let motion = MotionReader::new(settings.motion.missing_sigma_mps, TURN_SIGMA_M);
        KalmanFilter { settings, motion, state: None, rival: None, votes: 0 }
    }

    /// The position and the radius holding 99%. None before the first fix.
    pub fn step(&mut self, record: &Record) -> Option<Estimate> {
        let s = self.settings.motion;
        let motion = self.motion.step(record);
        let fix = record.usable_fix();
        if let Some(state) = &mut self.state {
            state.predict(&motion, &s);
            if let Some(rival) = &mut self.rival {
                rival.predict(&motion, &s);
            }
            if let Some(fix) = fix {
                self.take(&fix);
            }
        } else {
            self.state = Some(State::start(&fix?, &s));
        }
        let state = self.state.as_ref()?;
        // The circle round the widest axis, so it holds at least 99%.
        let (position, radius_m) =
            ([state.x[0], state.x[1]], (GATE_POSITION * state.widest()).sqrt());
        Some(Estimate { position, radius_m }).filter(Estimate::is_sound)
    }

    fn take(&mut self, fix: &Fix) {
        let s = &self.settings.motion;
        if let Some(updated) = self.state.and_then(|state| state.update(fix, s)) {
            (self.state, self.rival) = (Some(updated), None);
            return;
        }
        match self.rival.and_then(|rival| rival.update(fix, s)) {
            Some(agreed) => (self.rival, self.votes) = (Some(agreed), self.votes + 1),
            None => (self.rival, self.votes) = (Some(State::start(fix, s)), 1),
        }
        // If enough rejected fixes agree on one path, it is the main filter that is lost.
        if self.votes >= self.settings.confirm {
            self.state = self.rival.take();
        }
    }
}
