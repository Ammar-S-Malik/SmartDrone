//! Reading and writing the files of a flight. Everything that can go wrong names the file.

use serde::Deserialize;
use smartdrone_core::geometry::LocalFrame;
use smartdrone_core::monitor::Report;
use smartdrone_core::records::Record;
use std::error::Error;
use std::fmt::Write;
use std::path::Path;

/// A value, or any kind of error. `?` turns every error of a file or a number into this one.
pub type Outcome<T> = Result<T, Box<dyn Error>>;

pub struct Row {
    pub frame: u64,
    pub t: f64,
    pub place: Option<(f64, f64)>, // latitude and longitude
    pub radius_m: Option<f64>,     // what the filter itself claims
    pub report: Report,
    pub step_us: f64, // time taken by the filter and the monitor together
}

pub struct Truth {
    pub frame: u64,
    pub lat: f64,
    pub lon: f64,
}

fn read(path: &Path) -> Outcome<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()).into())
}

/// One JSON record per line.
pub fn read_records(path: &Path) -> Outcome<Vec<Record>> {
    let mut records = Vec::new();
    for (number, line) in read(path)?.lines().enumerate() {
        let record = serde_json::from_str(line)
            .map_err(|e| format!("{}, line {}: {e}", path.display(), number + 1))?;
        records.push(record);
    }
    if records.is_empty() {
        return Err(format!("{} holds no records", path.display()).into());
    }
    Ok(records)
}

pub fn read_origin(path: &Path) -> Outcome<LocalFrame> {
    #[derive(Deserialize)]
    struct Origin {
        lat: f64,
        lon: f64,
    }
    let origin: Origin =
        serde_json::from_str(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(LocalFrame::new(origin.lat, origin.lon)?)
}

/// A table with the columns frame, lat and lon, in this order.
pub fn read_truth(path: &Path) -> Outcome<Vec<Truth>> {
    let text = read(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("frame,lat,lon") {
        return Err(format!("{} should start with frame,lat,lon", path.display()).into());
    }
    let mut rows = Vec::new();
    for line in lines {
        let mut cells = line.split(',');
        let (Some(frame), Some(lat), Some(lon)) = (cells.next(), cells.next(), cells.next()) else {
            return Err(format!("{}: too few columns in {line}", path.display()).into());
        };
        rows.push(Truth { frame: frame.parse()?, lat: lat.parse()?, lon: lon.parse()? });
    }
    Ok(rows)
}

/// A blank position means there was none, and a blank pl_m that nothing is promised.
pub fn write_path(path: &Path, rows: &[Row]) -> Outcome<()> {
    let mut text = String::from("frame,t,lat,lon,pl_m,state,reason,radius_m,step_us\n");
    for row in rows {
        let (lat, lon) = row.place.map_or_else(Default::default, |(lat, lon)| {
            (format!("{lat:.10}"), format!("{lon:.10}"))
        });
        let level = Some(row.report.level_m).filter(|level| level.is_finite());
        let metres = |value: Option<f64>| value.map_or_else(String::new, |x| format!("{x:.6}"));
        writeln!(
            text,
            "{},{},{lat},{lon},{},{},{},{},{:.1}",
            row.frame,
            row.t,
            metres(level),
            row.report.state.name(),
            row.report.reason,
            metres(row.radius_m),
            row.step_us
        )?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()).into())
}
