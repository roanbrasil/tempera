//! Core domain types for Têmpera: the job spec (`tempera.yaml`), backend
//! events, and shared errors. Every other crate depends on this one.

pub mod checkpoint;
pub mod contract;
pub mod error;
pub mod events;
pub mod fingerprint;
pub mod imbalance;
pub mod metrics;
pub mod schema;
pub mod spec;
pub mod test_budget;

pub use checkpoint::{CheckpointManifest, ResumeError, SyncState};
pub use error::{SpecError, ValidationIssue};
pub use events::{Event, EventReader, Line};
pub use fingerprint::{DriftReason, ExperimentContract};
pub use spec::JobSpec;
