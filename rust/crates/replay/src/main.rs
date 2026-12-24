//! Fly a recorded flight again through the filter and the monitor, one frame at a time.
//!
//! The records come from scripts/run_fusion.py: odometry and map fixes, no images. The result has
//! the columns of the Python path files, so the Python scripts can score it like any other.
//! True positions are opened only with --truth, and only after the last frame was flown.

mod files;
mod score;

use clap::{Parser, ValueEnum};
use files::{Outcome, Row};
use smartdrone_core::geometry::LocalFrame;
use smartdrone_core::kalman::{KalmanFilter, KalmanSettings};
use smartdrone_core::monitor::{Growth, Monitor, MonitorSettings, Observation};
use smartdrone_core::particle::{Estimate, FALSE_PROBABILITY, ParticleFilter, ParticleSettings};
use smartdrone_core::random::Noise;
use smartdrone_core::records::{MotionReader, Record, TURN_SIGMA_M};
use smartdrone_core::stats::quantile;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(about = "Fly a recorded flight again through the Rust filter and monitor")]
struct Args {
    /// outputs/phase2/records_<flight>.jsonl
    records: PathBuf,
    /// outputs/phase2/origin_<flight>.json, the point that the records count metres from
    #[arg(long)]
    origin: PathBuf,
    /// The path, level, state and time taken of every frame, as CSV
    #[arg(long)]
    out: PathBuf,
    #[arg(long, value_enum, default_value_t = Filter::Particle)]
    filter: Filter,
    /// The area searched for map fixes, in square metres (the particle filter needs it)
    #[arg(long, default_value_t = 8000.0 * 8000.0)]
    area_m2: f64,
    /// The largest error the mission tolerates, in metres
    #[arg(long, default_value_t = 200.0)]
    alert_limit: f64,
    /// How the monitor takes odometry error to grow
    #[arg(long, value_enum, default_value_t = Drift::TermsGround)]
    growth: Drift,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Wait between frames as in the real flight, this many times faster. Default: do not wait
    #[arg(long)]
    speed: Option<f64>,
    /// data/processed/<flight>/truth.csv, to score the result
    #[arg(long)]
    truth: Option<PathBuf>,
    /// The first frame to score: how many were flown with GPS
    #[arg(long, default_value_t = 0)]
    first_frame: usize,
}

#[derive(Clone, Copy, ValueEnum)]
enum Filter {
    Particle,
    Kalman,
}

#[derive(Clone, Copy, ValueEnum)]
enum Drift {
    Flat,
    Terms,
    TermsRoot,
    TermsGround,
}

/// Either filter behind one step().
enum Navigator {
    // In a Box, which keeps it on the heap: it is much larger than the other one, and an enum is
    // as large as its largest member.
    Particle(Box<ParticleFilter>),
    Kalman(Box<KalmanFilter>),
}

impl Navigator {
    fn step(&mut self, record: &Record) -> Option<Estimate> {
        match self {
            Navigator::Particle(filter) => filter.step(record, FALSE_PROBABILITY),
            Navigator::Kalman(filter) => filter.step(record),
        }
    }
}

fn main() -> Outcome<()> {
    let args = Args::parse();
    let records = files::read_records(&args.records)?;
    let origin = files::read_origin(&args.origin)?;
    let rows = fly(&args, &records, &origin)?;
    files::write_path(&args.out, &rows)?;

    let mut times: Vec<f64> = rows.iter().map(|row| row.step_us).collect();
    let mut at = |share: f64| quantile(&mut times, share).unwrap_or(f64::NAN);
    println!("{} frames, path in {}", rows.len(), args.out.display());
    println!(
        "filter and monitor, microseconds per frame: p50 {:.0}, p95 {:.0}, p99 {:.0}, most {:.0}",
        at(0.50),
        at(0.95),
        at(0.99),
        at(1.0)
    );
    if let Some(truth) = &args.truth {
        score::print(&files::read_truth(truth)?, &rows, args.first_frame)?;
    }
    Ok(())
}

fn fly(args: &Args, records: &[Record], origin: &LocalFrame) -> Outcome<Vec<Row>> {
    let mut navigator = match args.filter {
        Filter::Particle => {
            let (settings, noise) = (ParticleSettings::default(), Noise::new(args.seed));
            Navigator::Particle(Box::new(ParticleFilter::new(args.area_m2, settings, noise)?))
        }
        Filter::Kalman => Navigator::Kalman(Box::new(KalmanFilter::new(KalmanSettings::default()))),
    };
    let growth = match args.growth {
        Drift::Flat => Growth::Flat,
        Drift::Terms => Growth::Terms,
        Drift::TermsRoot => Growth::TermsRoot,
        Drift::TermsGround => Growth::TermsGround,
    };
    let alert_limit_m = args.alert_limit;
    let mut monitor =
        Monitor::new(MonitorSettings { alert_limit_m, growth, ..MonitorSettings::default() })?;
    let missing_sigma_mps = ParticleSettings::default().motion.missing_sigma_mps;
    let mut motion = MotionReader::new(missing_sigma_mps, TURN_SIGMA_M);

    let start = Instant::now();
    let mut rows = Vec::with_capacity(records.len());
    for record in records {
        if let Some(speed) = args.speed.filter(|speed| *speed > 0.0) {
            let due = Duration::try_from_secs_f64((record.t - records[0].t) / speed)?;
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
        let began = Instant::now();
        let estimate = navigator.step(record);
        let moved = motion.step(record);
        let fix = record.usable_fix();
        let report = monitor.step(&Observation {
            estimate,
            motion: moved.step,
            motion_ok: record.odom.usable(),
            fixed: fix.is_some(),
            heading_deg: record.heading_deg,
            variance: Some([moved.cov[0], moved.cov[2]]),
            rotation_deg: fix.and_then(|fix| fix.quality.rotation_deg),
            scale: fix.and_then(|fix| fix.quality.scale),
            zoom: record.odom.zoom,
        })?;
        let step_us = began.elapsed().as_secs_f64() * 1e6;
        let place = estimate.map(|e| origin.to_latlon(e.position[0], e.position[1])).transpose()?;
        let radius_m = estimate.map(|e| e.radius_m);
        rows.push(Row { frame: record.frame, t: record.t, place, radius_m, report, step_us });
    }
    Ok(rows)
}
