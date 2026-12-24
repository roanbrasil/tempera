//! Deterministic fingerprinting for cached experiment inputs and evaluation
//! contracts (#114).
//!
//! Every dependency of a cached result — data, splits, preprocessing, metric
//! definition, and model revision — is fingerprinted separately so any drift
//! can be diagnosed precisely before reusing an artifact.

use serde::{Deserialize, Serialize};

/// Inputs and evaluation contract that govern whether a cached experiment
/// artifact may be reused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentContract {
    pub data_hash: String,
    pub split_hash: String,
    pub preprocessing_hash: String,
    pub metric_definition: String,
    pub model_revision: String,
    /// Must remain `true` during search so the held-out test set is never
    /// consulted to select or tune candidates.
    pub held_out_test_isolated: bool,
}

/// Reason a cached artifact cannot be reused against the current contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftReason {
    Data,
    Split,
    Preprocessing,
    MetricDefinition,
    ModelRevision,
    TestNotIsolated,
}

impl ExperimentContract {
    /// Computes a stable, platform-independent hex digest using 64-bit FNV-1a
    /// with length-prefixed fields to avoid delimiter collisions.
    pub fn fingerprint(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let fields: [&str; 6] = [
            &self.data_hash,
            &self.split_hash,
            &self.preprocessing_hash,
            &self.metric_definition,
            &self.model_revision,
            if self.held_out_test_isolated {
                "isolated"
            } else {
                "exposed"
            },
        ];
        for f in fields {
            for b in (f.len() as u64).to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            for b in f.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        format!("{h:016x}")
    }

    /// Checks whether a cached artifact produced under `cached` can be reused
    /// for `self`. Returns every drifted dependency on mismatch.
    pub fn check_reuse(&self, cached: &Self) -> Result<(), Vec<DriftReason>> {
        let mut reasons = Vec::new();
        if self.data_hash != cached.data_hash {
            reasons.push(DriftReason::Data);
        }
        if self.split_hash != cached.split_hash {
            reasons.push(DriftReason::Split);
        }
        if self.preprocessing_hash != cached.preprocessing_hash {
            reasons.push(DriftReason::Preprocessing);
        }
        if self.metric_definition != cached.metric_definition {
            reasons.push(DriftReason::MetricDefinition);
        }
        if self.model_revision != cached.model_revision {
            reasons.push(DriftReason::ModelRevision);
        }
        if !self.held_out_test_isolated || !cached.held_out_test_isolated {
            reasons.push(DriftReason::TestNotIsolated);
        }
        if reasons.is_empty() {
            Ok(())
        } else {
            Err(reasons)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> ExperimentContract {
        ExperimentContract {
            data_hash: "data-v1".into(),
            split_hash: "split-v1".into(),
            preprocessing_hash: "prep-v1".into(),
            metric_definition: "pr_auc".into(),
            model_revision: "lgbm-1".into(),
            held_out_test_isolated: true,
        }
    }

    #[test]
    fn unchanged_contract_reuses_and_keeps_same_fingerprint() {
        let a = base();
        let b = base();
        assert_eq!(a.fingerprint(), b.fingerprint());
        assert_eq!(a.check_reuse(&b), Ok(()));
    }

    #[test]
    fn mutating_each_dependency_invalidates_independently() {
        let c = base();

        let mut d = base();
        d.data_hash = "data-v2".into();
        assert_ne!(d.fingerprint(), c.fingerprint());
        assert_eq!(d.check_reuse(&c), Err(vec![DriftReason::Data]));

        let mut s = base();
        s.split_hash = "split-v2".into();
        assert_ne!(s.fingerprint(), c.fingerprint());
        assert_eq!(s.check_reuse(&c), Err(vec![DriftReason::Split]));

        let mut p = base();
        p.preprocessing_hash = "prep-v2".into();
        assert_ne!(p.fingerprint(), c.fingerprint());
        assert_eq!(p.check_reuse(&c), Err(vec![DriftReason::Preprocessing]));

        let mut m = base();
        m.metric_definition = "roc_auc".into();
        assert_ne!(m.fingerprint(), c.fingerprint());
        assert_eq!(m.check_reuse(&c), Err(vec![DriftReason::MetricDefinition]));

        let mut r = base();
        r.model_revision = "lgbm-2".into();
        assert_ne!(r.fingerprint(), c.fingerprint());
        assert_eq!(r.check_reuse(&c), Err(vec![DriftReason::ModelRevision]));
    }

    #[test]
    fn exposed_held_out_test_is_rejected() {
        let mut exposed = base();
        exposed.held_out_test_isolated = false;
        assert_ne!(exposed.fingerprint(), base().fingerprint());
        assert_eq!(
            exposed.check_reuse(&base()),
            Err(vec![DriftReason::TestNotIsolated])
        );
    }

    #[test]
    fn length_prefix_prevents_delimiter_collisions() {
        let mut a = base();
        a.data_hash = "ab".into();
        a.split_hash = "c".into();
        let mut b = base();
        b.data_hash = "a".into();
        b.split_hash = "bc".into();
        assert_ne!(a.fingerprint(), b.fingerprint());
    }
}
