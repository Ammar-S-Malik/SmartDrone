//! Medians and quantiles, worked out the way numpy does by default.
//!
//! Both sort the list they are given instead of a copy. Copying would ask the system for memory,
//! which can take a different time on every call, and these run on every frame.

/// The value below which this share of the values lies. None if there are no values.
///
/// The position in the sorted list is usually between two values. Then the answer lies on the
/// straight line between them, as with np.quantile.
pub fn quantile(values: &mut [f64], share: f64) -> Option<f64> {
    // total_cmp also has a place for nan (at the end), so sorting can never fail.
    values.sort_unstable_by(f64::total_cmp);
    let last = values.len().checked_sub(1)?;
    let place = share.clamp(0.0, 1.0) * last as f64;
    let below = place.floor() as usize;
    let above = (below + 1).min(last);
    Some(values[below] + (values[above] - values[below]) * (place - below as f64))
}

/// The middle value, or the mean of the two middle ones. None if there are no values.
pub fn median(values: &mut [f64]) -> Option<f64> {
    quantile(values, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_numpy() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), Some(2.5));
        // np.quantile([10, 20, 30, 40, 50], 0.9) is 46.
        let found = quantile(&mut [50.0, 10.0, 40.0, 20.0, 30.0], 0.9).unwrap();
        assert!((found - 46.0).abs() < 1e-12);
    }
}
