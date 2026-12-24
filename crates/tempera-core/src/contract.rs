//! Versioned Rust↔Python contract metadata generated from a single source (#82).

use serde::{Deserialize, Serialize};

/// Current wire-protocol schema version shared between Rust and Python workers.
pub const PROTOCOL_VERSION: u32 = 1;

/// Envelope metadata carried by every Rust↔Python contract message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractEnvelope {
    pub version: u32,
    pub schema: String,
}

impl ContractEnvelope {
    pub fn new(schema: impl Into<String>) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            schema: schema.into(),
        }
    }

    /// Returns `Ok(())` when `other` matches the supported protocol version and
    /// expected schema name.
    pub fn check_compatible(&self, expected_schema: &str) -> Result<(), String> {
        if self.version != PROTOCOL_VERSION {
            return Err(format!(
                "incompatible protocol version {} (expected {PROTOCOL_VERSION})",
                self.version
            ));
        }
        if self.schema != expected_schema {
            return Err(format!(
                "unexpected schema `{}` (expected `{expected_schema}`)",
                self.schema
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_envelope_passes() {
        let env = ContractEnvelope::new("train_request");
        assert_eq!(env.check_compatible("train_request"), Ok(()));
    }

    #[test]
    fn mismatched_version_or_schema_fails() {
        let bad_ver = ContractEnvelope {
            version: PROTOCOL_VERSION + 1,
            schema: "train_request".into(),
        };
        assert!(bad_ver.check_compatible("train_request").is_err());
        let env = ContractEnvelope::new("eval_request");
        assert!(env.check_compatible("train_request").is_err());
    }
}
