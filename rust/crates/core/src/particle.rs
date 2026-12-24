//! A particle filter that can hold several places in mind and expects some fixes to be false.
//!
//! Each particle is one guess of position, heading bias, scale error and the error that
//! neighbouring fixes share, with a weight. fusion/particle.py explains why each is needed.
//!
//! Every list is made in new() and used again on each frame, so step() never asks the system for
//! memory (tests/no_allocation.rs checks it). Asking takes a different time on every call.

use crate::Error;
use crate::random::{Draws, Noise};
use crate::records::{Cov, Fix, MotionReader, Record, TURN_SIGMA_M};
use crate::settings::MotionSettings;
use serde::Deserialize;
use std::f64::consts::TAU;

/// The chance that a fix is false, until a model is trained on fix quality. A placeholder, not a
/// measurement: high enough that one fix cannot overrule a confident filter.
pub const FALSE_PROBABILITY: f64 = 0.05;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct ParticleSettings {
    #[serde(flatten)]
    pub motion: MotionSettings,
    pub count: usize,
    pub rotation_limit_deg: f64, // the matcher accepts no fit turned further than this
    /// Chance per fix that the filter has been wrong all along and is really somewhere else.
    pub lost: f64,
    pub inject_share: f64, // share of particles used to represent that chance
}

impl Default for ParticleSettings {
    fn default() -> ParticleSettings {
        ParticleSettings {
            motion: MotionSettings::default(),
            count: 4000,
            rotation_limit_deg: 20.0,
            lost: 1e-4,
            inject_share: 0.03,
        }
    }
}

/// A position in metres and the radius around it that should hold the truth 99% of the time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub position: [f64; 2],
    pub radius_m: f64,
}

impl Estimate {
    /// Whether all three are real numbers.
    pub fn is_sound(&self) -> bool {
        self.position.iter().all(|x| x.is_finite()) && self.radius_m.is_finite()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Particle {
    pub at: [f64; 2],
    pub bias: f64, // radians, clockwise
    pub scale: f64,
    pub offset: [f64; 2],
    pub weight: f64,
}

/// The height at x of a Gaussian curve.
pub fn normal(x: f64, mean: f64, sigma: f64) -> f64 {
    (-0.5 * ((x - mean) / sigma).powi(2)).exp() / (sigma * TAU.sqrt())
}

/// The value that carries the middle of the weight, from (value, weight) pairs, which it sorts.
pub fn weighted_median(pairs: &mut [(f64, f64)]) -> Option<f64> {
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().map(|(_, weight)| weight).sum();
    first_reaching(pairs, total / 2.0)
}

/// The first value at which the weights so far add up to `wanted`, or the last value.
fn first_reaching(sorted: &[(f64, f64)], wanted: f64) -> Option<f64> {
    let mut held = 0.0;
    for &(value, weight) in sorted {
        held += weight;
        if held >= wanted {
            return Some(value);
        }
    }
    sorted.last().map(|&(value, _)| value)
}

/// Turns pairs of plain Gaussian numbers into points with a given covariance.
struct Spread {
    east: f64,
    north_with_east: f64,
    north_alone: f64,
}

impl Spread {
    /// The Cholesky decomposition of a 2 x 2 covariance, written out.
    fn new([ee, en, nn]: Cov) -> Spread {
        let east = ee.sqrt();
        let north_with_east = en / east;
        Spread {
            east,
            north_with_east,
            north_alone: (nn - north_with_east.powi(2)).max(0.0).sqrt(),
        }
    }

    fn draw(&self, draws: &mut impl Draws) -> [f64; 2] {
        let (a, b) = (draws.gaussian(), draws.gaussian());
        [self.east * a, self.north_with_east * a + self.north_alone * b]
    }
}

/// Call step() once per frame, in order.
pub struct ParticleFilter<D: Draws = Noise> {
    area_m2: f64,
    settings: ParticleSettings,
    draws: D,
    motion: MotionReader,
    started: bool,
    particles: Vec<Particle>,
    // Work space, used again on every frame.
    copies: Vec<Particle>,
    weights: Vec<f64>,
    pairs: Vec<(f64, f64)>, // (value, weight), to be sorted by value
    deck: Vec<usize>,       // the number of every particle, for picking some at random
}

impl<D: Draws> ParticleFilter<D> {
    /// area_m2 is the area that was searched for fixes: a false one could be anywhere in it.
    pub fn new(area_m2: f64, settings: ParticleSettings, draws: D) -> Result<Self, Error> {
        if !(area_m2.is_finite() && area_m2 > 0.0) {
            return Err(Error::NoArea);
        }
        let count = settings.count;
        if count == 0 {
            return Err(Error::NoParticles);
        }
        Ok(ParticleFilter {
            area_m2,
            settings,
            draws,
            motion: MotionReader::new(settings.motion.missing_sigma_mps, TURN_SIGMA_M),
            started: false,
            particles: vec![Particle::default(); count],
            copies: vec![Particle::default(); count],
            weights: vec![0.0; count],
            pairs: vec![(0.0, 0.0); count],
            deck: (0..count).collect(),
        })
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// The generator, so that a test can load the draws of the next frame.
    pub fn draws_mut(&mut self) -> &mut D {
        &mut self.draws
    }

    /// The position and the radius holding 99% of the weight. None before the first fix.
    pub fn step(&mut self, record: &Record, false_probability: f64) -> Option<Estimate> {
        let motion = self.motion.step(record);
        let fix = record.usable_fix();
        if self.started {
            self.predict(motion.step, motion.cov, motion.turning);
            if let Some(fix) = fix {
                self.update(&fix, false_probability);
            }
        } else {
            self.start(&fix?);
            self.started = true;
        }
        let estimate = self.estimate();
        self.resample();
        estimate
    }

    fn start(&mut self, fix: &Fix) {
        let (s, draws) = (&self.settings.motion, &mut self.draws);
        let spread = Spread::new(fix.cov);
        for p in &mut self.particles {
            let [east, north] = spread.draw(draws);
            p.at = [fix.e + east, fix.n + north];
        }
        if s.offset_sigma_m > 0.0 {
            for p in &mut self.particles {
                p.offset =
                    [s.offset_sigma_m * draws.gaussian(), s.offset_sigma_m * draws.gaussian()];
                p.at = [p.at[0] - p.offset[0], p.at[1] - p.offset[1]];
            }
        }
        let (mean, sigma) = match fix.quality.rotation_deg {
            Some(rotation) => (rotation, s.rotation_sigma_deg),
            None => (0.0, s.heading_sigma_deg),
        };
        for p in &mut self.particles {
            p.bias = mean.to_radians() + sigma.to_radians() * draws.gaussian();
        }
        for p in &mut self.particles {
            p.scale = 1.0 + s.scale_sigma * draws.gaussian();
        }
        let equal = 1.0 / self.particles.len() as f64;
        for p in &mut self.particles {
            p.weight = equal;
        }
    }

    /// Each particle turns the step clockwise by its own heading bias and stretches it by its
    /// own scale, so particles fan out as distance grows.
    fn predict(&mut self, [de, dn]: [f64; 2], cov: Cov, turning: bool) {
        let (s, draws) = (&self.settings.motion, &mut self.draws);
        for p in &mut self.particles {
            p.bias += s.heading_walk_deg.to_radians() * draws.gaussian();
        }
        if turning {
            // What was learned on the last leg no longer holds.
            for p in &mut self.particles {
                p.bias += s.heading_sigma_deg.to_radians() * draws.gaussian();
            }
        }
        for p in &mut self.particles {
            p.scale += s.scale_walk * draws.gaussian();
        }
        let least = s.step_sigma_m.powi(2);
        let spread = Spread::new([cov[0] + least, cov[1], cov[2] + least]);
        for p in &mut self.particles {
            let (sin, cos) = p.bias.sin_cos();
            let [east, north] = spread.draw(draws);
            p.at[0] += p.scale * (cos * de + sin * dn) + east;
            p.at[1] += p.scale * (cos * dn - sin * de) + north;
        }
        if s.offset_sigma_m > 0.0 {
            // The offset fades with distance, and as much new error comes in as has faded.
            let kept = s.offset_kept([de, dn]);
            let fresh = (1.0 - kept * kept).sqrt() * s.offset_sigma_m;
            for p in &mut self.particles {
                p.offset[0] = kept * p.offset[0] + fresh * draws.gaussian();
                p.offset[1] = kept * p.offset[1] + fresh * draws.gaussian();
            }
        }
    }

    /// Weigh every particle by how well it explains the fix, then allow for having been lost.
    fn update(&mut self, fix: &Fix, false_probability: f64) {
        let s = &self.settings;
        // Never certain, so no single fix can rule everything else in or out. A model that gives
        // nan says nothing, so then the constant counts.
        let e = if false_probability.is_nan() { FALSE_PROBABILITY } else { false_probability };
        let e = e.clamp(0.01, 0.99);
        let [ee, en, nn] = fix.cov;
        let determinant = ee * nn - en * en;
        let height = 1.0 / (TAU * determinant.sqrt());
        let rotation = fix.quality.rotation_deg.map(f64::to_radians);
        let rotation_sigma = s.motion.rotation_sigma_deg.to_radians();

        // The fix is either right, and Gaussian around the particle, or false, and equally likely
        // anywhere searched. The second is a floor: far from the fix all particles are scaled
        // alike, so a false fix changes nothing.
        let (mut false_density, mut elsewhere) = (1.0 / self.area_m2, 1.0 / self.area_m2);
        if let Some(rotation) = rotation {
            // A false fix could have any rotation that the matcher accepts.
            false_density /= 2.0 * s.rotation_limit_deg.to_radians();
            let any = s.motion.heading_sigma_deg.to_radians().hypot(rotation_sigma);
            elsewhere *= normal(rotation, 0.0, any);
        }
        for (p, weight) in self.particles.iter().zip(&mut self.weights) {
            let east = p.at[0] + p.offset[0] - fix.e;
            let north = p.at[1] + p.offset[1] - fix.n;
            // Squared distance in standard deviations: gap * inverse covariance * gap.
            let squared =
                (nn * east * east - 2.0 * en * east * north + ee * north * north) / determinant;
            let mut right = height * (-squared / 2.0).exp();
            if let Some(rotation) = rotation {
                right *= normal(rotation, p.bias, rotation_sigma);
            }
            *weight = p.weight * ((1.0 - e) * right + e * false_density);
        }
        let evidence: f64 = self.weights.iter().sum();
        if !evidence.is_normal() {
            return; // the numbers ran out of range, so go on as if there were no fix
        }
        for (p, weight) in self.particles.iter_mut().zip(&self.weights) {
            p.weight = weight / evidence;
        }

        // Bayes' rule for "the filter was lost, and this fix is right". Being lost means equally
        // likely anywhere. The share is tiny when the filter explains the fix, and still small
        // when it does not: only further agreeing fixes make it grow. The injected particles must
        // not be weighted by this same fix again, or one false fix would win outright.
        let lost = s.lost * (1.0 - e) * elsewhere;
        let share = lost / ((1.0 - s.lost) * evidence + lost + s.lost * e * false_density);
        let count = (s.inject_share * self.particles.len() as f64) as usize;
        if count == 0 {
            return;
        }
        self.draws.pick(&mut self.deck, count);
        let chosen = &self.deck[..count];
        for &k in chosen {
            self.particles[k].weight = 0.0;
        }
        let rest: f64 = self.particles.iter().map(|p| p.weight).sum();
        let shrink = if rest > 0.0 { (1.0 - share) / rest } else { 0.0 };
        for p in &mut self.particles {
            p.weight *= shrink;
        }
        let sigma = s.motion.offset_sigma_m;
        for &k in chosen {
            let p = &mut self.particles[k];
            p.weight = share / count as f64;
            p.offset = [0.0; 2];
            if sigma > 0.0 {
                p.offset = [sigma * self.draws.gaussian(), sigma * self.draws.gaussian()];
            }
        }
        let spread = Spread::new(fix.cov);
        for &k in chosen {
            let ([east, north], p) = (spread.draw(&mut self.draws), &mut self.particles[k]);
            p.at = [fix.e + east - p.offset[0], fix.n + north - p.offset[1]];
        }
        if let Some(rotation) = rotation {
            for &k in chosen {
                self.particles[k].bias = rotation + rotation_sigma * self.draws.gaussian();
            }
        }
    }

    /// The median, not the mean: with weight in two places the mean lies in neither.
    fn estimate(&mut self) -> Option<Estimate> {
        let mut position = [0.0; 2];
        for (axis, middle) in position.iter_mut().enumerate() {
            for (pair, p) in self.pairs.iter_mut().zip(&self.particles) {
                *pair = (p.at[axis], p.weight);
            }
            *middle = weighted_median(&mut self.pairs)?;
        }
        for (pair, p) in self.pairs.iter_mut().zip(&self.particles) {
            *pair = ((p.at[0] - position[0]).hypot(p.at[1] - position[1]), p.weight);
        }
        self.pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let radius_m = first_reaching(&self.pairs, 0.99)?;
        Some(Estimate { position, radius_m }).filter(Estimate::is_sound)
    }

    /// Once fewer than half the particles carry real weight, copy the heavy ones and drop the
    /// light ones. One random offset for all picks adds the least extra noise.
    fn resample(&mut self) {
        let count = self.particles.len();
        let squares: f64 = self.particles.iter().map(|p| p.weight * p.weight).sum();
        if 1.0 / squares >= count as f64 / 2.0 {
            return;
        }
        // Lay the weights end to end on a line, put `count` evenly spaced ticks on it, and copy
        // the particle under each tick. Both go forward only, so one walk is enough.
        let first = self.draws.uniform();
        let (mut k, mut end) = (0, self.particles[0].weight);
        for (number, copy) in self.copies.iter_mut().enumerate() {
            let tick = (number as f64 + first) / count as f64;
            while end < tick && k + 1 < count {
                k += 1;
                end += self.particles[k].weight;
            }
            *copy = Particle { weight: 1.0 / count as f64, ..self.particles[k] };
        }
        std::mem::swap(&mut self.particles, &mut self.copies);
    }
}
