//! Transcript parameters that a deployment may override.
//!
//! These fix the Fiat--Shamir transcript, so a prover and a verifier that
//! disagree on any of them do not share a protocol.  They are therefore read
//! once, through this module, and every one of them is carried in
//! [`crate::profile::transcript_profile`], whose digest a consumer checks: an
//! override moves the digest rather than silently changing the transcript.
//!
//! The defaults are solved so that every component of the transcript reaches
//! the zero-credit floor.  The environment is read only in this crate's tests
//! and in a `zk-test-hooks` build (which only builds with `ZKM_ZK_TEST_HOOKS=1`):
//! a production build ignores every override, so no environment variable can
//! move a schedule the profile digest does not carry.

/// Read a `usize` parameter, falling back to `default` if unset or unparsable.
pub fn env_usize(name: &str, default: usize) -> usize {
    #[cfg(any(test, feature = "zk-test-hooks"))]
    {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }
    #[cfg(not(any(test, feature = "zk-test-hooks")))]
    {
        let _ = name;
        default
    }
}

/// [`env_usize`] for an optional parameter: `default` when unset or
/// unparsable.
pub fn env_opt_usize(name: &str, default: Option<usize>) -> Option<usize> {
    #[cfg(any(test, feature = "zk-test-hooks"))]
    {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).or(default)
    }
    #[cfg(not(any(test, feature = "zk-test-hooks")))]
    {
        let _ = name;
        default
    }
}

/// Read an `f64` parameter, falling back to `default` if unset or unparsable.
pub fn env_f64(name: &str, default: f64) -> f64 {
    #[cfg(any(test, feature = "zk-test-hooks"))]
    {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }
    #[cfg(not(any(test, feature = "zk-test-hooks")))]
    {
        let _ = name;
        default
    }
}
