//! What both filters assume about the aircraft, kept in one place so neither has an edge.
//! The reasons for the values are in fusion/settings.py.

use serde::Deserialize;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct MotionSettings {
    pub step_sigma_m: f64, // added to every step, in case odometry claims to be perfect
    pub missing_sigma_mps: f64, // when odometry fails: doubt about the speed, per axis
    // Starting guesses for an uncalibrated compass and height, and how fast they may change.
    pub heading_sigma_deg: f64, // also added again at every sharp turn
    pub heading_walk_deg: f64,
    pub scale_sigma: f64,
    pub scale_walk: f64,
    pub rotation_sigma_deg: f64, // spread of a fix's rotation_deg around the bias
    // The error that neighbouring fixes share, per axis. Zero switches it off.
    pub offset_sigma_m: f64,
    pub offset_distance_m: f64,
}

impl Default for MotionSettings {
    fn default() -> MotionSettings {
        MotionSettings {
            step_sigma_m: 2.0,
            missing_sigma_mps: 6.0,
            heading_sigma_deg: 5.0,
            heading_walk_deg: 0.3,
            scale_sigma: 0.03,
            scale_walk: 0.001,
            rotation_sigma_deg: 1.0,
            offset_sigma_m: 0.0,
            offset_distance_m: 600.0,
        }
    }
}

impl MotionSettings {
    /// The share of the fix offset that is left after one step.
    pub fn offset_kept(&self, [de, dn]: [f64; 2]) -> f64 {
        (-de.hypot(dn) / self.offset_distance_m).exp()
    }
}
