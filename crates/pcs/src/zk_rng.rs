//! The zk prover's randomness: random rows, row seeds, masks and pads.
//!
//! Every draw is fresh OS entropy.  Builds with the `zk-test-hooks` feature
//! (and this crate's tests) can fix a seed instead, so that a test proves the
//! same statement twice under chosen randomness; nothing else may enable it,
//! since a fixed seed removes the hiding.

use rand::rngs::StdRng;
use rand::SeedableRng;

#[cfg(any(test, feature = "zk-test-hooks"))]
mod hooks {
    use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static SEEDED: AtomicBool = AtomicBool::new(false);
    static NEXT: AtomicU64 = AtomicU64::new(0);

    /// Fix the prover's randomness to a stream seeded by `seed` (`None`
    /// restores OS entropy).  Test-only.
    pub fn set_seed(seed: Option<u64>) {
        match seed {
            Some(s) => {
                NEXT.store(s, Ordering::SeqCst);
                SEEDED.store(true, Ordering::SeqCst);
            }
            None => SEEDED.store(false, Ordering::SeqCst),
        }
    }

    pub(super) fn next_seed() -> Option<u64> {
        SEEDED.load(Ordering::SeqCst).then(|| NEXT.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::SeqCst))
    }
}

#[cfg(any(test, feature = "zk-test-hooks"))]
pub use hooks::set_seed;

/// A generator for one batch of the zk prover's randomness.
pub fn rng() -> StdRng {
    #[cfg(any(test, feature = "zk-test-hooks"))]
    if let Some(seed) = hooks::next_seed() {
        return StdRng::seed_from_u64(seed);
    }
    StdRng::from_entropy()
}
