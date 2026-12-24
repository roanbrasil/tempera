//! Class-imbalance weighting helpers shared by training backends (#86).

/// Computes `scale_pos_weight = negatives / positives` for binary boosting
/// models (LightGBM / XGBoost). Returns `None` if either count is zero.
pub fn scale_pos_weight(negatives: u64, positives: u64) -> Option<f64> {
    if negatives == 0 || positives == 0 {
        return None;
    }
    Some(negatives as f64 / positives as f64)
}

/// Computes scikit-learn compatible balanced class weights:
/// `w_c = n_samples / (n_classes * count_c)`.
///
/// Returns `None` if `counts` is empty or any class has count `0`.
pub fn balanced_class_weights(counts: &[u64]) -> Option<Vec<f64>> {
    if counts.is_empty() || counts.contains(&0) {
        return None;
    }
    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    let k = counts.len() as f64;
    Some(counts.iter().map(|&c| total / (k * c as f64)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_pos_weight_for_rare_positives() {
        // 0.5% positives in 4,000 rows: 3,980 neg / 20 pos = 199.0
        assert_eq!(scale_pos_weight(3_980, 20), Some(199.0));
        assert_eq!(scale_pos_weight(100, 0), None);
        assert_eq!(scale_pos_weight(0, 10), None);
    }

    #[test]
    fn balanced_class_weights_match_sklearn_formula() {
        let Some(w) = balanced_class_weights(&[90, 10]) else {
            panic!("expected balanced class weights");
        };
        assert!((w[0] - (100.0 / 180.0)).abs() < 1e-9);
        assert!((w[1] - 5.0).abs() < 1e-9);
        assert_eq!(balanced_class_weights(&[]), None);
        assert_eq!(balanced_class_weights(&[10, 0]), None);
    }
}
