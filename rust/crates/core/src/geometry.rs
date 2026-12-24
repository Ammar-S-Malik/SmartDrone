//! Camera geometry, and conversion between latitude/longitude and local east-north metres.
//!
//! Python leaves the map projection to the PROJ library. Here it is written out, with
//! Vincenty's formulas (1975) for distance and bearing on the WGS84 ellipsoid. Within the few
//! kilometres of a flight the two agree to well under a millimetre.

use crate::Error;

/// Metres of ground covered by one pixel.
///
/// Similar triangles: a pixel is to the focal length what its ground footprint is to the
/// height. Height must be above the ground, not above sea level.
pub fn ground_sample_distance(
    height_agl_m: f64,
    pixel_pitch_m: f64,
    focal_length_m: f64,
) -> Result<f64, Error> {
    // Asking for "greater than 0" and not refusing "at most 0" also refuses nan.
    if height_agl_m > 0.0 && pixel_pitch_m > 0.0 && focal_length_m > 0.0 {
        Ok(height_agl_m * pixel_pitch_m / focal_length_m)
    } else {
        Err(Error::CameraNotPositive)
    }
}

/// (ahead, right) in metres from the point below the aircraft to the image centre.
///
/// A camera tilted by an angle looks at ground height * tan(angle) away. On UAV-VisLoc
/// flight 03 the image centre moves ahead with kappa and left with omega.
pub fn tilt_offset(height_m: f64, omega_deg: f64, kappa_deg: f64) -> (f64, f64) {
    let ahead = height_m * kappa_deg.to_radians().tan();
    let right = -height_m * omega_deg.to_radians().tan();
    (ahead, right)
}

// The WGS84 ellipsoid: radius at the equator, how much flatter it is, radius at the poles.
const EQUATOR_M: f64 = 6_378_137.0;
const FLATTENING: f64 = 1.0 / 298.257_223_563;
const POLE_M: f64 = EQUATOR_M * (1.0 - FLATTENING);

// Both formulas improve an angle in rounds. A few are enough on a map; when this many are not,
// the point is almost on the other side of the Earth.
const ROUNDS: usize = 100;
const CLOSE_ENOUGH_RAD: f64 = 1e-13; // under a thousandth of a millimetre on the ground

/// East-north metres around an origin given in WGS84 degrees.
///
/// The projection is "azimuthal equidistant": distance and bearing from the origin are exact.
#[derive(Debug, Clone, Copy)]
pub struct LocalFrame {
    lat0: f64, // radians, as is lon0
    lon0: f64,
}

impl LocalFrame {
    pub fn new(lat0_deg: f64, lon0_deg: f64) -> Result<LocalFrame, Error> {
        if !on_earth(lat0_deg, lon0_deg) {
            return Err(Error::OffTheMap);
        }
        Ok(LocalFrame { lat0: lat0_deg.to_radians(), lon0: lon0_deg.to_radians() })
    }

    /// [east, north] in metres.
    pub fn to_en(&self, lat_deg: f64, lon_deg: f64) -> Result<[f64; 2], Error> {
        if !on_earth(lat_deg, lon_deg) {
            return Err(Error::OffTheMap);
        }
        // "Reduced" latitudes turn the ellipsoid into a sphere, where triangles are easy.
        let (sin1, cos1) = reduced(self.lat0).sin_cos();
        let (sin2, cos2) = reduced(lat_deg.to_radians()).sin_cos();
        let difference = lon_deg.to_radians() - self.lon0;
        // The longitude difference on that sphere is slightly larger than the real one, by an
        // amount that depends on the answer. So guess, correct, and repeat.
        let mut lambda = difference;
        for _ in 0..ROUNDS {
            let (sin_lambda, cos_lambda) = lambda.sin_cos();
            let across = cos2 * sin_lambda;
            let along = cos1 * sin2 - sin1 * cos2 * cos_lambda;
            let sin_sigma = across.hypot(along); // sigma: the angle between the two points
            if sin_sigma == 0.0 {
                return Ok([0.0, 0.0]); // the origin itself
            }
            let cos_sigma = sin1 * sin2 + cos1 * cos2 * cos_lambda;
            let sigma = sin_sigma.atan2(cos_sigma);
            let sin_alpha = cos1 * cos2 * sin_lambda / sin_sigma; // bearing at the equator
            let cos2_alpha = 1.0 - sin_alpha * sin_alpha;
            let middle = if cos2_alpha > 0.0 {
                cos_sigma - 2.0 * sin1 * sin2 / cos2_alpha
            } else {
                0.0 // along the equator
            };
            let before = lambda;
            let stretch = longitude_stretch(sigma, sin_alpha, cos2_alpha, middle);
            lambda = difference + stretch;
            if (lambda - before).abs() < CLOSE_ENOUGH_RAD {
                let (size, shift) = length_terms(sigma, cos2_alpha, middle);
                let distance = POLE_M * size * (sigma - shift);
                // sin and cos of the bearing, clockwise from north, are across and along
                // divided by their length.
                return Ok([distance * across / sin_sigma, distance * along / sin_sigma]);
            }
        }
        Err(Error::OffTheMap)
    }

    /// (lat, lon) in degrees.
    pub fn to_latlon(&self, east_m: f64, north_m: f64) -> Result<(f64, f64), Error> {
        let distance = east_m.hypot(north_m);
        if !distance.is_finite() {
            return Err(Error::OffTheMap);
        }
        if distance == 0.0 {
            return Ok((self.lat0.to_degrees(), self.lon0.to_degrees()));
        }
        let (sin_bearing, cos_bearing) = (east_m / distance, north_m / distance);
        let start = reduced(self.lat0);
        let (sin1, cos1) = start.sin_cos();
        let sigma1 = start.tan().atan2(cos_bearing); // from the equator to the origin
        let sin_alpha = cos1 * sin_bearing;
        let cos2_alpha = 1.0 - sin_alpha * sin_alpha;
        let (size, _) = length_terms(0.0, cos2_alpha, 0.0);
        let first = distance / (POLE_M * size);
        let mut sigma = first;
        for _ in 0..ROUNDS {
            let middle = (2.0 * sigma1 + sigma).cos();
            let (_, shift) = length_terms(sigma, cos2_alpha, middle);
            let before = sigma;
            sigma = first + shift;
            if (sigma - before).abs() < CLOSE_ENOUGH_RAD {
                let middle = (2.0 * sigma1 + sigma).cos();
                let (sin_sigma, cos_sigma) = sigma.sin_cos();
                let to_pole = sin1 * sin_sigma - cos1 * cos_sigma * cos_bearing;
                let lat = (sin1 * cos_sigma + cos1 * sin_sigma * cos_bearing)
                    .atan2((1.0 - FLATTENING) * sin_alpha.hypot(to_pole));
                let lambda = (sin_sigma * sin_bearing)
                    .atan2(cos1 * cos_sigma - sin1 * sin_sigma * cos_bearing);
                let stretch = longitude_stretch(sigma, sin_alpha, cos2_alpha, middle);
                let lon = self.lon0 + lambda - stretch;
                return Ok((lat.to_degrees(), lon.to_degrees()));
            }
        }
        Err(Error::OffTheMap)
    }
}

fn on_earth(lat_deg: f64, lon_deg: f64) -> bool {
    lat_deg.abs() <= 90.0 && lon_deg.abs() <= 360.0 // both false for nan
}

fn reduced(lat: f64) -> f64 {
    ((1.0 - FLATTENING) * lat.tan()).atan()
}

/// How much larger the longitude difference is on the helper sphere than on the ellipsoid.
/// middle is cos(2 sigma_m) in Vincenty's paper, sigma_m being halfway between the points.
fn longitude_stretch(sigma: f64, sin_alpha: f64, cos2_alpha: f64, middle: f64) -> f64 {
    let (sin_sigma, cos_sigma) = sigma.sin_cos();
    let c = FLATTENING / 16.0 * cos2_alpha * (4.0 + FLATTENING * (4.0 - 3.0 * cos2_alpha));
    let inner = middle + c * cos_sigma * (2.0 * middle * middle - 1.0);
    (1.0 - c) * FLATTENING * sin_alpha * (sigma + c * sin_sigma * inner)
}

/// (A, delta sigma) in Vincenty's paper: distance = POLE_M * A * (sigma - delta sigma).
fn length_terms(sigma: f64, cos2_alpha: f64, middle: f64) -> (f64, f64) {
    let (sin_sigma, cos_sigma) = sigma.sin_cos();
    let u2 = cos2_alpha * (EQUATOR_M * EQUATOR_M - POLE_M * POLE_M) / (POLE_M * POLE_M);
    let a = 1.0 + u2 / 16384.0 * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)));
    let b = u2 / 1024.0 * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)));
    let twice = 2.0 * middle * middle - 1.0;
    let last =
        b / 6.0 * middle * (4.0 * sin_sigma * sin_sigma - 3.0) * (4.0 * middle * middle - 3.0);
    let shift = b * sin_sigma * (middle + b / 4.0 * (cos_sigma * twice - last));
    (a, shift)
}
