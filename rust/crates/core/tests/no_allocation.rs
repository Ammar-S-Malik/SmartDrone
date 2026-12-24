//! After start-up, a frame must not ask the system for memory: that can take a different time on
//! every call. This file has one test only, because it counts the requests of the whole program.

#![allow(clippy::unwrap_used)]

use smartdrone_core::kalman::{KalmanFilter, KalmanSettings};
use smartdrone_core::monitor::{Growth, Monitor, MonitorSettings, Observation};
use smartdrone_core::particle::{ParticleFilter, ParticleSettings};
use smartdrone_core::random::Noise;
use smartdrone_core::records::{Fix, Odometry, Quality, Record};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};

/// Passes every request on to the system, and counts them.
struct Counting;

static REQUESTS: AtomicU64 = AtomicU64::new(0);

// "unsafe" because the compiler cannot check that an allocator keeps its promises. This one adds
// nothing to the system's but a number.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Legs of 20 frames, up and down, with a fix on two frames out of three.
fn record(frame: u64) -> Record {
    let up = (frame / 20).is_multiple_of(2);
    let north = if up { frame % 20 } else { 20 - frame % 20 };
    let quality = Quality { scale: Some(1.01), rotation_deg: Some(2.0) };
    let at = [100.0 * (frame / 20) as f64, 90.0 * north as f64];
    let fix = Fix { e: at[0], n: at[1], cov: [225.0, 0.0, 225.0], quality };
    let dn = if up { 90.0 } else { -90.0 };
    Record {
        flight: String::new(),
        frame,
        t: 7.0 * frame as f64,
        odom: Odometry { de: 0.0, dn, cov: [9.0, 0.0, 9.0], ok: frame % 50 != 7, zoom: Some(0.99) },
        fix: (!frame.is_multiple_of(3)).then_some(fix),
        agl: None,
        heading_deg: Some(if up { 0.0 } else { 180.0 }),
    }
}

#[test]
fn a_frame_asks_for_no_memory() {
    let records: Vec<Record> = (0..600).map(record).collect();
    let settings = ParticleSettings { count: 500, ..ParticleSettings::default() };
    let mut particle = ParticleFilter::new(1.6e7, settings, Noise::new(0)).unwrap();
    let mut kalman = KalmanFilter::new(KalmanSettings::default());
    let growth = Growth::TermsGround;
    let mut monitor = Monitor::new(MonitorSettings { growth, ..Default::default() }).unwrap();

    let before = REQUESTS.load(Ordering::Relaxed);
    assert!(before > 0, "the counter does not count");
    for seen in &records {
        let estimate = particle.step(seen, 0.05);
        black_box(kalman.step(seen));
        let quality = seen.fix.map(|fix| fix.quality).unwrap_or_default();
        let report = monitor.step(&Observation {
            estimate,
            motion: [seen.odom.de, seen.odom.dn],
            motion_ok: seen.odom.ok,
            fixed: seen.fix.is_some(),
            heading_deg: seen.heading_deg,
            variance: Some([seen.odom.cov[0], seen.odom.cov[2]]),
            rotation_deg: quality.rotation_deg,
            scale: quality.scale,
            zoom: seen.odom.zoom,
        });
        black_box(report).unwrap();
    }
    assert_eq!(REQUESTS.load(Ordering::Relaxed) - before, 0);
}
