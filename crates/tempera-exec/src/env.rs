//! Environment scrubbing for untrusted training worker subprocesses (#95).
//!
//! Ensures cloud provider API keys and generic secret tokens are never
//! inherited by training code spawned by an executor.

/// Environment variable names and suffixes considered sensitive and stripped
/// from worker subprocess environments.
const SENSITIVE_EXACT: &[&str] = &[
    "VAST_API_KEY",
    "RUNPOD_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "TEMPERA_API_TOKEN",
];

const SENSITIVE_SUFFIXES: &[&str] = &["_API_KEY", "_SECRET_KEY", "_ACCESS_TOKEN", "_PRIVATE_KEY"];

/// Returns `true` if an environment variable name looks like a credential or
/// API secret that should not be passed to training workers.
pub fn is_sensitive_env(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    SENSITIVE_EXACT.iter().any(|&k| upper == k)
        || SENSITIVE_SUFFIXES.iter().any(|s| upper.ends_with(s))
}

/// Removes sensitive environment variables from a `tokio::process::Command`.
pub fn scrub_command_env(cmd: &mut tokio::process::Command) {
    for (k, _) in std::env::vars() {
        if is_sensitive_env(&k) {
            cmd.env_remove(k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_known_and_suffixed_secrets() {
        assert!(is_sensitive_env("RUNPOD_API_KEY"));
        assert!(is_sensitive_env("vast_api_key"));
        assert!(is_sensitive_env("AWS_SECRET_ACCESS_KEY"));
        assert!(is_sensitive_env("CUSTOM_ACCESS_TOKEN"));
        assert!(is_sensitive_env("GITHUB_TOKEN"));
        assert!(!is_sensitive_env("PATH"));
        assert!(!is_sensitive_env("HOME"));
        assert!(!is_sensitive_env("TEMPERA_AGENT_BIN"));
    }
}
