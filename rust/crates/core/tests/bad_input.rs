//! Whatever a broken sensor sends, nothing may crash, and no nan may pass as a position.

#![allow(clippy::unwrap_used)]

use smartdrone_core::kalman::{KalmanFilter, KalmanSettings};
use smartdrone_core::monitor::{Growth, Monitor, MonitorSettings, Observation, State};
use smartdrone_core::particle::{Estimate, ParticleFilter, ParticleSettings};
use smartdrone_core::random::{Draws, Noise};
use smartdrone_core::records::{Fix, Odometry, Quality, Record};

const NONSENSE: [f64; 9] =
    [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, 1e-300, 1e300, -1e300, 1e12];

/// Usually `good`, now and then nonsense.
fn number(noise: &mut Noise, good: f64) -> f64 {
    let place = (noise.uniform() * 10.0 * NONSENSE.len() as f64) as usize;
    NONSENSE.get(place).copied().unwrap_or(good + noise.gaussian())
}

fn record(noise: &mut Noise, frame: u64) -> Record {
    let east = 90.0 * frame as f64;
    let quality = Quality {
        scale: (noise.uniform() < 0.8).then(|| number(noise, 1.0)),
        rotation_deg: (noise.uniform() < 0.8).then(|| number(noise, 2.0)),
    };
    let fix = Fix {
        e: number(noise, east),
        n: number(noise, 0.0),
        cov: [number(noise, 225.0), number(noise, 0.0), number(noise, 225.0)],
        quality,
    };
    Record {
        flight: String::new(),
        frame,
        t: 7.0 * frame as f64,
        odom: Odometry {
            de: number(noise, 90.0),
            dn: number(noise, 0.0),
            cov: [number(noise, 9.0), number(noise, 0.0), number(noise, 9.0)],
            ok: noise.uniform() < 0.9,
            zoom: (noise.uniform() < 0.8).then(|| number(noise, 1.0)),
        },
        fix: (noise.uniform() < 0.8).then_some(fix),
        agl: None,
        heading_deg: (noise.uniform() < 0.8).then(|| number(noise, 90.0)),
    }
}

#[test]
fn nonsense_never_crashes_and_is_never_a_position() {
    for seed in 0..40 {
        let mut noise = Noise::new(seed);
        let settings = ParticleSettings { count: 50, ..ParticleSettings::default() };
        let mut particle = ParticleFilter::new(1.6e7, settings, Noise::new(seed)).unwrap();
        let mut kalman = KalmanFilter::new(KalmanSettings::default());
        let all = [Growth::Flat, Growth::Terms, Growth::TermsRoot, Growth::TermsGround];
        let mut monitors = all.map(|growth| {
            Monitor::new(MonitorSettings { growth, ..MonitorSettings::default() }).unwrap()
        });
        for frame in 0..300 {
            let seen = record(&mut noise, frame);
            let doubt = number(&mut noise, 0.05);
            let estimates = [particle.step(&seen, doubt), kalman.step(&seen)];
            for estimate in estimates.into_iter().flatten() {
                assert!(estimate.is_sound() && estimate.radius_m >= 0.0, "{estimate:?}");
            }
            for monitor in &mut monitors {
                let report = monitor.step(&Observation {
                    estimate: estimates[0],
                    motion: [seen.odom.de, seen.odom.dn],
                    motion_ok: seen.odom.ok,
                    fixed: seen.fix.is_some(),
                    heading_deg: seen.heading_deg,
                    variance: Some([seen.odom.cov[0], seen.odom.cov[2]]),
                    rotation_deg: seen.fix.and_then(|fix| fix.quality.rotation_deg),
                    scale: seen.fix.and_then(|fix| fix.quality.scale),
                    zoom: seen.odom.zoom,
                });
                // Growth by terms refuses a frame without a heading, and nothing else.
                if let Ok(report) = report {
                    assert!(!report.level_m.is_nan());
                    let usable = matches!(report.state, State::Nominal | State::Coasting);
                    assert!(!usable || report.level_m <= 100.0);
                }
            }
        }
    }
}

#[test]
fn a_step_that_is_not_a_number_counts_as_a_failed_one() {
    // nan compares as smaller than anything, so it would hide every gap that follows.
    let fly = |broken: [f64; 2], ok: bool, variance: Option<[f64; 2]>| -> Vec<f64> {
        let mut monitor =
            Monitor::new(MonitorSettings { alert_limit_m: 200.0, ..MonitorSettings::default() })
                .unwrap();
        let level = |number: u32| {
            let wrong = if number >= 40 { 300.0 } else { 0.0 }; // the fixes jump to a wrong place
            let position = [100.0 * f64::from(number), wrong];
            let this = number == 20;
            let seen = Observation {
                estimate: Some(Estimate { position, radius_m: 10.0 }),
                motion: if this { broken } else { [100.0, 0.0] },
                motion_ok: ok || !this,
                fixed: true,
                variance: variance.filter(|_| this),
                ..Observation::default()
            };
            monitor.step(&seen).unwrap().level_m
        };
        (0..60).map(level).collect()
    };
    let levels = fly([f64::NAN; 2], true, None);
    assert_eq!(levels, fly([0.0; 2], false, None));
    assert_eq!(levels, fly([100.0, 0.0], true, Some([4.0, f64::NAN])));
    assert!(levels[40] > 300.0);
}
