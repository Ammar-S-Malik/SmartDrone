//! Every function against the answers of the Python code, in tests/golden/*.json.
//!
//! scripts/make_golden.py writes those files, and tests/test_golden.py keeps Python to them too.
//! So if either language changes its behaviour, one of the two test suites fails.

// A test may stop at the first surprise; the crate itself may not.
#![allow(clippy::unwrap_used, clippy::panic)]

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use smartdrone_core::Error;
use smartdrone_core::geometry::{LocalFrame, ground_sample_distance, tilt_offset};
use smartdrone_core::metrics::{Run, alerts, events, position_error, rates};
use smartdrone_core::monitor::{Monitor, MonitorSettings, Observation};
use smartdrone_core::particle::{
    Estimate, ParticleFilter, ParticleSettings, normal, weighted_median,
};
use smartdrone_core::random::{Draws, Noise};
use smartdrone_core::records::{MotionReader, Record, sharp_turn};

/// Runs one function over its cases and compares the answers.
fn check(file: &str, function: &str, answer: impl Fn(&Value) -> Result<Value, Error>) {
    check_some(file, function, |_| true, answer);
}

fn check_some(
    file: &str,
    function: &str,
    wanted: impl Fn(&Value) -> bool,
    answer: impl Fn(&Value) -> Result<Value, Error>,
) {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/golden");
    let text = std::fs::read_to_string(format!("{folder}/{file}.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let cases: Vec<&Value> =
        all[function].as_array().unwrap().iter().filter(|case| wanted(case)).collect();
    assert!(!cases.is_empty());
    for case in cases {
        let (name, found) = (format!("{function} {}", case["name"]), answer(&case["input"]));
        if case["refused"] == true {
            assert!(found.is_err(), "{name} should be refused");
        } else {
            let found = found.unwrap_or_else(|error| panic!("{name}: {error}"));
            compare(&case["expected"], &found, case["tolerance"].as_f64().unwrap(), &name);
        }
    }
}

/// Numbers must agree to within the tolerance, everything else exactly. JSON has no infinity and
/// no nan: both languages write null for them.
fn compare(expected: &Value, found: &Value, tolerance: f64, place: &str) {
    match (expected, found) {
        (Value::Object(names), Value::Object(_)) => {
            for (name, value) in names {
                compare(value, &found[name], tolerance, &format!("{place}, {name}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{place}: another number of entries");
            for (k, (one, other)) in a.iter().zip(b).enumerate() {
                compare(one, other, tolerance, &format!("{place}, {k}"));
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let gap = (a.as_f64().unwrap() - b.as_f64().unwrap()).abs();
            assert!(gap <= tolerance, "{place}: {b} instead of {a}");
        }
        _ => assert_eq!(expected, found, "{place}"),
    }
}

fn read<T: DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

/// A number, or nan where the case has none.
fn number(input: &Value, name: &str) -> f64 {
    input[name].as_f64().unwrap_or(f64::NAN)
}

/// A list of numbers in which null stands for `missing`.
fn numbers(list: &Value, missing: f64) -> Vec<f64> {
    list.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(missing)).collect()
}

#[test]
fn geometry() {
    let file = "1_geometry";
    check(file, "ground_sample_distance", |i| {
        let (height, focal) = (number(i, "height_agl_m"), number(i, "focal_length_m"));
        Ok(json!(ground_sample_distance(height, number(i, "pixel_pitch_m"), focal)?))
    });
    check(file, "tilt_offset", |i| {
        let (omega, kappa) = (number(i, "omega_deg"), number(i, "kappa_deg"));
        let (ahead, right) = tilt_offset(number(i, "height_m"), omega, kappa);
        Ok(json!({"ahead_m": ahead, "right_m": right}))
    });
    check(file, "to_east_north", |i| {
        let frame = LocalFrame::new(number(i, "lat0"), number(i, "lon0"))?;
        let [east, north] = frame.to_en(number(i, "lat"), number(i, "lon"))?;
        Ok(json!({"east_m": east, "north_m": north}))
    });
    check(file, "to_lat_lon", |i| {
        let frame = LocalFrame::new(number(i, "lat0"), number(i, "lon0"))?;
        let (lat, lon) = frame.to_latlon(number(i, "east_m"), number(i, "north_m"))?;
        Ok(json!({"lat": lat, "lon": lon}))
    });
}

fn run(flight: &Value) -> Result<Run, Error> {
    Run::new(
        numbers(&flight["error_m"], f64::NAN),
        numbers(&flight["protection_m"], f64::INFINITY),
        numbers(&flight["t_s"], f64::NAN),
        numbers(&flight["distance_m"], f64::NAN),
    )
}

fn runs(flights: &Value) -> Result<Vec<Run>, Error> {
    flights.as_array().unwrap().iter().map(run).collect()
}

#[test]
fn scoring() {
    let file = "2_metrics";
    check(file, "position_error", |i| {
        let estimates: Vec<Option<[f64; 2]>> = read(&i["estimate_en"]);
        let truths: Vec<[f64; 2]> = read(&i["truth_en"]);
        let pairs = estimates.into_iter().zip(truths);
        Ok(pairs.map(|(at, truth)| json!(position_error(at, truth))).collect())
    });
    check(file, "rates", |i| {
        let found = rates(&runs(&i["flights"])?, number(i, "alert_limit_m"))?;
        Ok(json!({
            "mi_pct": found.mi_pct,
            "hmi_pct": found.hmi_pct,
            "availability_pct": found.availability_pct,
        }))
    });
    check(file, "events", |i| {
        let found = events(&run(&i["flight"])?, number(i, "alert_limit_m"));
        let listed = found.iter().map(|e| {
            json!({
                "start": e.start,
                "alerted": e.alerted,
                "alert_s": e.alert_s,
                "alert_m": e.alert_m,
                "cut_short": e.cut_short,
            })
        });
        Ok(listed.collect())
    });
    check(file, "alerts", |i| {
        let found = alerts(&runs(&i["flights"])?, number(i, "alert_limit_m"));
        Ok(json!({
            "error_events": found.error_events,
            "missed_events": found.missed_events,
            "alert_median_s": found.alert_median_s,
            "longest_silent_s": found.longest_silent_s,
            "longest_silent_m": found.longest_silent_m,
        }))
    });
}

#[test]
fn motion() {
    check("3_motion", "sharp_turn", |i| {
        Ok(json!(sharp_turn(i["before_deg"].as_f64(), i["now_deg"].as_f64())))
    });
    check("3_motion", "motion", |i| {
        let mut reader =
            MotionReader::new(number(i, "missing_sigma_mps"), number(i, "turn_sigma_m"));
        let records: Vec<Record> = read(&i["records"]);
        let rows = records.iter().map(|record| {
            let found = reader.step(record);
            let (step, cov, turning) = (found.step, found.cov, found.turning);
            json!({"frame": record.frame, "step": step, "cov": cov, "turning": turning})
        });
        Ok(rows.collect())
    });
}

/// Stands in for the random generator, and hands out the numbers written in a case.
#[derive(Default)]
struct Replay {
    gaussian: Vec<f64>, // last one first, because pop() takes from the end
    picks: Vec<usize>,
    offset: f64,
    resampled: bool,
}

/// The order in which the filter asks for its Gaussian numbers. A frame uses only some of them.
const ASKED_FOR: [&str; 9] = [
    "start_position",
    "start_bias",
    "start_scale",
    "heading_walk",
    "turn_bias",
    "scale_walk",
    "step_noise",
    "inject_position",
    "inject_bias",
];

impl Replay {
    /// The draws of one frame.
    fn load(&mut self, draws: &Value) {
        assert!(self.gaussian.is_empty() && self.picks.is_empty(), "some draws were not used");
        *self = Replay { offset: number(draws, "resample_offset"), ..Replay::default() };
        if let Some(picks) = draws.get("inject_pick") {
            self.picks = read(picks);
        }
        for name in ASKED_FOR {
            if let Some(values) = draws.get(name) {
                flatten(values, &mut self.gaussian);
            }
        }
        for name in draws.as_object().unwrap().keys() {
            let known = ASKED_FOR.contains(&name.as_str());
            assert!(known || name == "inject_pick" || name == "resample_offset", "{name}?");
        }
        self.gaussian.reverse();
    }
}

fn flatten(value: &Value, into: &mut Vec<f64>) {
    match value {
        Value::Array(list) => list.iter().for_each(|one| flatten(one, into)),
        _ => into.push(value.as_f64().unwrap()),
    }
}

impl Draws for Replay {
    fn gaussian(&mut self) -> f64 {
        self.gaussian.pop().unwrap()
    }

    fn uniform(&mut self) -> f64 {
        self.resampled = true;
        self.offset
    }

    fn pick(&mut self, deck: &mut [usize], count: usize) {
        assert_eq!(self.picks.len(), count);
        for (front, wanted) in std::mem::take(&mut self.picks).into_iter().enumerate() {
            let place = deck.iter().position(|&k| k == wanted).unwrap();
            deck.swap(front, place);
        }
    }
}

#[test]
fn particle_filter_with_the_same_draws() {
    let file = "4_particle";
    check(file, "gaussian_density", |i| {
        Ok(json!(normal(number(i, "x"), number(i, "mean"), number(i, "sigma"))))
    });
    check(file, "weighted_median", |i| {
        let (values, weights) = (numbers(&i["values"], 0.0), numbers(&i["weights"], 0.0));
        let mut pairs: Vec<(f64, f64)> = values.into_iter().zip(weights).collect();
        Ok(json!(weighted_median(&mut pairs)))
    });
    check(file, "particles", |i| {
        let settings: ParticleSettings = read(&i["settings"]);
        let mut filter = ParticleFilter::new(number(i, "area_m2"), settings, Replay::default())?;
        let mut rows = Vec::new();
        for frame in i["frames"].as_array().unwrap() {
            filter.draws_mut().load(&frame["draws"]);
            let record: Record = read(&frame["record"]);
            let found = filter.step(&record, number(i, "false_probability"));
            rows.push(json!({
                "frame": record.frame,
                "position": found.map(|e| e.position),
                "radius_m": found.map(|e| e.radius_m),
                "resampled": filter.draws_mut().resampled,
            }));
        }
        filter.draws_mut().load(&json!({})); // checks that none are left
        let inside = filter.particles().iter().map(|p| {
            json!({
                "east": p.at[0],
                "north": p.at[1],
                "heading_bias_rad": p.bias,
                "scale": p.scale,
                "weight": p.weight,
            })
        });
        Ok(json!({"frames": rows, "particles_after": inside.collect::<Value>()}))
    });
}

#[test]
fn particle_filter_with_its_own_draws() {
    for seed in 0..5 {
        check("4_particle", "particles_own_random", |i| {
            let settings: ParticleSettings = read(&i["settings"]);
            let mut filter = ParticleFilter::new(number(i, "area_m2"), settings, Noise::new(seed))?;
            let checked: Vec<u64> = read(&i["checked_frames"]);
            let mut rows = Vec::new();
            for record in read::<Vec<Record>>(&i["records"]) {
                let found = filter.step(&record, number(i, "false_probability")).unwrap();
                if checked.contains(&record.frame) {
                    let (position, radius) = (found.position, found.radius_m);
                    let row =
                        json!({"frame": record.frame, "position": position, "radius_m": radius});
                    rows.push(row);
                }
            }
            Ok(json!(rows))
        });
    }
}

fn judge(input: &Value) -> Result<Value, Error> {
    let settings: MonitorSettings = read(&input["settings"]);
    let mut monitor = Monitor::new(settings)?;
    let mut rows = Vec::new();
    for frame in input["frames"].as_array().unwrap() {
        let estimate = read::<Option<[f64; 2]>>(&frame["position"])
            .map(|position| Estimate { position, radius_m: number(frame, "radius_m") });
        let report = monitor.step(&Observation {
            estimate,
            motion: read(&frame["motion"]),
            motion_ok: read(&frame["motion_ok"]),
            fixed: read(&frame["fixed"]),
            heading_deg: read(&frame["heading_deg"]),
            variance: read(&frame["variance"]),
            rotation_deg: read(&frame["rotation_deg"]),
            scale: read(&frame["scale"]),
            zoom: read(&frame["zoom"]),
        })?;
        rows.push(json!({
            "frame": frame["frame"],
            "level_m": report.level_m,
            "state": report.state.name(),
            "reason": report.reason.to_string(),
        }));
    }
    Ok(json!(rows))
}

#[test]
fn monitor() {
    check("5_monitor", "monitor", judge);
    let ported = |case: &Value| {
        serde_json::from_value::<MonitorSettings>(case["input"]["settings"].clone()).is_ok()
    };
    check_some("6_monitor_options", "monitor", ported, judge);
}

#[test]
fn ideas_that_are_not_ported_are_refused() {
    // Flying without an option that was asked for would be worse than not starting.
    for idea in ["fit_growth", "model_runs", "independent_exit", "parallel_filters"] {
        let settings = json!({ idea: true });
        assert!(serde_json::from_value::<MonitorSettings>(settings).is_err(), "{idea}");
    }
}
