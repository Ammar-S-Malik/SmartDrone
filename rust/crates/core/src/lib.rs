//! The arithmetic of the navigation system: no files, no clock, no network.
//!
//! Each module is a port of one Python file and uses its names, so the two can be read side by
//! side. The Python code is the reference. docs/rust_port.md explains the code step by step and
//! lists where this one behaves differently on purpose.
//!
//! | module   | Python                          |
//! |----------|---------------------------------|
//! | geometry | geo/camera.py and geo/frames.py |
//! | records  | data/records.py                 |
//! | metrics  | eval/metrics.py                 |
//! | settings | fusion/settings.py              |
//! | particle | fusion/particle.py              |
//! | kalman   | fusion/kalman.py                |
//! | monitor  | integrity/monitor.py            |
//! | stats    | np.median and np.quantile       |
//! | random   | numpy.random                    |

#![forbid(unsafe_code)]

pub mod error;
pub mod geometry;
pub mod kalman;
pub mod metrics;
pub mod monitor;
pub mod particle;
pub mod random;
pub mod records;
pub mod settings;
pub mod stats;

pub use error::Error;
