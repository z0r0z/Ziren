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

/// The query count of a legacy FRI configuration: `FRI_QUERIES` when it is
/// set, else `default`.
///
/// A value that is not a positive integer is a configuration error and stops
/// the process with a message, instead of the bare `unwrap` panic it was or a
/// silent fall back to the default.  Zero queries prove nothing, so it is
/// refused.  These FRI rings are not the production jagged-WHIR transcript;
/// the override exists for fast tests (`FRI_QUERIES=1`).
pub fn fri_queries(default: usize) -> usize {
    match std::env::var("FRI_QUERIES") {
        Err(_) => default,
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => panic!("FRI_QUERIES must be a positive integer, got {v:?}"),
        },
    }
}
