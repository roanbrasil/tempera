//! Generic checkpoint and resume contract (#42).
//!
//! Defines the metadata envelope that any `Algorithm` implementation emits so
//! interrupted or preempted runs can resume with the same `run_id` and sync
//! asynchronously when connectivity returns.

use serde::{Deserialize, Serialize};

/// Sync status of a checkpoint produced on a worker or offline agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncState {
    LocalOnly,
    Uploading,
    Synced,
}

/// Metadata describing one recoverable training checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub run_id: String,
    pub algorithm: String,
    pub step: u64,
    pub artifact_path: String,
    pub checksum: String,
    /// Fingerprint of the [`crate::ExperimentContract`] under which this
    /// checkpoint was produced.
    pub contract_fingerprint: String,
    pub sync_state: SyncState,
}

/// Reason a checkpoint cannot be used to resume a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResumeError {
    RunIdMismatch,
    AlgorithmMismatch,
    ContractDrift,
    EmptyChecksum,
    NonMonotonicStep,
}

impl CheckpointManifest {
    /// Verifies that `self` can safely resume a run with the given identifiers
    /// and contract fingerprint. If `previous_step` is provided, requires
    /// `self.step >= previous_step`.
    pub fn validate_resume(
        &self,
        expected_run_id: &str,
        expected_algorithm: &str,
        expected_contract_fp: &str,
        previous_step: Option<u64>,
    ) -> Result<(), Vec<ResumeError>> {
        let mut errors = Vec::new();
        if self.run_id != expected_run_id {
            errors.push(ResumeError::RunIdMismatch);
        }
        if self.algorithm != expected_algorithm {
            errors.push(ResumeError::AlgorithmMismatch);
        }
        if self.contract_fingerprint != expected_contract_fp {
            errors.push(ResumeError::ContractDrift);
        }
        if self.checksum.trim().is_empty() {
            errors.push(ResumeError::EmptyChecksum);
        }
        if let Some(prev) = previous_step
            && self.step < prev
        {
            errors.push(ResumeError::NonMonotonicStep);
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn is_synced(&self) -> bool {
        self.sync_state == SyncState::Synced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CheckpointManifest {
        CheckpointManifest {
            run_id: "run-123".into(),
            algorithm: "lightgbm".into(),
            step: 40,
            artifact_path: "checkpoints/step-40.bin".into(),
            checksum: "abc123def456".into(),
            contract_fingerprint: "0123456789abcdef".into(),
            sync_state: SyncState::LocalOnly,
        }
    }

    #[test]
    fn valid_resume_succeeds_for_offline_local_checkpoint() {
        let ck = sample();
        assert!(!ck.is_synced());
        assert_eq!(
            ck.validate_resume("run-123", "lightgbm", "0123456789abcdef", Some(20)),
            Ok(())
        );
    }

    #[test]
    fn mismatches_and_empty_checksum_are_reported() {
        let mut ck = sample();
        ck.checksum.clear();
        assert_eq!(
            ck.validate_resume("run-999", "xgboost", "deadbeefdeadbeef", Some(50)),
            Err(vec![
                ResumeError::RunIdMismatch,
                ResumeError::AlgorithmMismatch,
                ResumeError::ContractDrift,
                ResumeError::EmptyChecksum,
                ResumeError::NonMonotonicStep,
            ])
        );
    }
}
