//! Memory, ETA and cost estimation, price catalog and machine recommendation.
//! See `docs/wiki/Cost-and-Estimation.md`.

/// One observed benchmark run comparing estimated vs actual cost (#55).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimateSample {
    pub estimated_usd: f64,
    pub actual_usd: f64,
}

impl EstimateSample {
    /// Absolute percentage error relative to `actual_usd`, or `None` if
    /// `actual_usd` is non-positive or non-finite.
    pub fn abs_pct_error(&self) -> Option<f64> {
        if !self.actual_usd.is_finite() || self.actual_usd <= 0.0 || !self.estimated_usd.is_finite() {
            return None;
        }
        Some(((self.estimated_usd - self.actual_usd).abs() / self.actual_usd) * 100.0)
    }
}

/// Mean absolute percentage error across all valid samples.
pub fn mean_abs_pct_error(samples: &[EstimateSample]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for s in samples {
        if let Some(err) = s.abs_pct_error() {
            sum += err;
            count += 1;
        }
    }
    (count > 0).then_some(sum / count as f64)
}

/// Returns `true` when the benchmark MAPE is strictly below `max_pct`
/// (issue #55 targets `< 20.0`).
pub fn within_error_target(samples: &[EstimateSample], max_pct: f64) -> bool {
    mean_abs_pct_error(samples).is_some_and(|mape| mape < max_pct)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mape_and_target_check() {
        let good = [
            EstimateSample {
                estimated_usd: 1.10,
                actual_usd: 1.00,
            },
            EstimateSample {
                estimated_usd: 0.90,
                actual_usd: 1.00,
            },
        ];
        let Some(mape) = mean_abs_pct_error(&good) else {
            panic!("expected mape");
        };
        assert!((mape - 10.0).abs() < 1e-9);
        assert!(within_error_target(&good, 20.0));

        let bad = [EstimateSample {
            estimated_usd: 1.50,
            actual_usd: 1.00,
        }];
        assert!(!within_error_target(&bad, 20.0));
    }

    #[test]
    fn invalid_samples_are_ignored() {
        let samples = [
            EstimateSample {
                estimated_usd: 1.0,
                actual_usd: 0.0,
            },
            EstimateSample {
                estimated_usd: f64::NAN,
                actual_usd: 1.0,
            },
        ];
        assert_eq!(mean_abs_pct_error(&samples), None);
        assert!(!within_error_target(&samples, 20.0));
    }
}
