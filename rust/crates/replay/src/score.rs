//! Compare a finished flight with the true positions, as eval/metrics.py does.

use crate::files::{Outcome, Row, Truth};
use smartdrone_core::geometry::LocalFrame;
use smartdrone_core::metrics::{ALERT_LIMITS_M, Run, alerts, position_error, rates};
use smartdrone_core::stats::quantile;

/// Prints the errors and the rates from frame `first` on.
pub fn print(truth: &[Truth], rows: &[Row], first: usize) -> Outcome<()> {
    // Leaving out the frames a system could not handle would make it look better than it is.
    if truth.len() != rows.len() || truth.iter().zip(rows).any(|(t, row)| t.frame != row.frame) {
        return Err("refused: the path and the truth do not have exactly the same frames".into());
    }
    let start = truth.first().ok_or("the truth holds no frames")?;
    let local = LocalFrame::new(start.lat, start.lon)?;
    let (mut errors, mut levels) = (Vec::new(), Vec::new());
    let (mut times, mut distances) = (Vec::new(), Vec::new());
    let (mut before, mut flown) = ([0.0, 0.0], 0.0);
    for (number, (truth, row)) in truth.iter().zip(rows).enumerate() {
        let at = local.to_en(truth.lat, truth.lon)?;
        flown += position_error(Some(at), before); // how far this frame is from the last one
        before = at;
        if number >= first {
            let estimate = row.place.map(|(lat, lon)| local.to_en(lat, lon)).transpose()?;
            errors.push(position_error(estimate, at));
            levels.push(row.report.level_m);
            times.push(row.t);
            distances.push(flown);
        }
    }
    let run = Run::new(errors, levels, times, distances)?;
    let mut known: Vec<f64> = run.error_m().iter().copied().filter(|x| !x.is_nan()).collect();
    let mut at = |share: f64| quantile(&mut known, share).unwrap_or(f64::NAN);
    let (median, p90, most) = (at(0.5), at(0.9), at(1.0));
    println!("from frame {first}: median error {median:.3} m, p90 {p90:.3} m, most {most:.3} m");
    let runs = [run];
    for limit in ALERT_LIMITS_M {
        let (found, events) = (rates(&runs, limit)?, alerts(&runs, limit));
        println!(
            "limit {limit:.0} m: hmi {:.4}%, available {:.4}%, mi {:.4}%, events {}, missed {}",
            found.hmi_pct,
            found.availability_pct,
            found.mi_pct,
            events.error_events,
            events.missed_events
        );
    }
    Ok(())
}
