//! Cross-job test-set evaluation counter keyed by dataset hash (#71).
//!
//! Tracks how many times a held-out test set has been evaluated across jobs
//! for the same dataset so repeated reuse triggers a warning or hard stop.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Records how many times each dataset's held-out test set has been evaluated.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestReuseLedger {
    counts: BTreeMap<String, u32>,
}

impl TestReuseLedger {
    pub fn count(&self, dataset_hash: &str) -> u32 {
        self.counts.get(dataset_hash).copied().unwrap_or(0)
    }

    /// Increments the evaluation count for `dataset_hash` and returns the new
    /// total. Returns `Err` if `max_allowed` is exceeded.
    pub fn record(&mut self, dataset_hash: &str, max_allowed: Option<u32>) -> Result<u32, u32> {
        let next = self.count(dataset_hash).saturating_add(1);
        if let Some(limit) = max_allowed
            && next > limit
        {
            return Err(next);
        }
        self.counts.insert(dataset_hash.to_owned(), next);
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_and_limits_test_reuse_per_dataset_hash() {
        let mut ledger = TestReuseLedger::default();
        assert_eq!(ledger.count("ds-a"), 0);
        assert_eq!(ledger.record("ds-a", Some(2)), Ok(1));
        assert_eq!(ledger.record("ds-b", Some(2)), Ok(1));
        assert_eq!(ledger.record("ds-a", Some(2)), Ok(2));
        assert_eq!(ledger.record("ds-a", Some(2)), Err(3));
        assert_eq!(ledger.count("ds-a"), 2);
        assert_eq!(ledger.count("ds-b"), 1);
    }
}
