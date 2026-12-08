//! A STARK framework.

//#![no_std]

extern crate alloc;

pub mod air;
mod chip;
mod config;
mod debug;
pub mod device_byte_lookups;
pub mod diagnostics;
pub mod folder;
#[cfg(test)]
mod global_lookup_tests;
pub mod jagged;
pub mod jagged_branching_program;
pub mod jagged_eval_sumcheck;
pub mod jagged_long;
pub mod jagged_pcs;
pub mod jagged_sumcheck;
mod kb31_poseidon2;
pub mod logup_gkr;
mod lookup;
mod machine;
pub mod multilinear;
mod opts;
pub mod params;
mod permutation;
pub mod profile;
mod proof;
mod prover;
mod record;
pub mod shape;
pub mod shard_level;
#[cfg(feature = "compact-shrink")]
pub mod shrink;
pub mod stacked_shapes;
#[cfg(test)]
mod stark_testing;
pub mod tensor;
#[cfg(feature = "test-harness")]
pub mod test_harness;
mod traces;
mod types;
mod verifier;
pub mod whir;
mod word;
pub mod zerocheck_prover;
#[cfg(feature = "zk")]
pub mod jagged_zk;
#[cfg(feature = "zk")]
pub mod zk_budget;
pub mod zk_mask;
#[cfg(feature = "zk")]
pub mod zk_rng;
#[cfg(feature = "zk")]
pub mod zk_p2;
#[cfg(all(feature = "zk", any(test, feature = "zk-test-hooks")))]
pub mod zk_test_hooks;

// The `zk-test-hooks` feature exposes a fixed prover seed, a transcript with
// fixed challenges and hooks that switch the zero-knowledge masks off or make
// the prover dishonest: a build that enables it proves nothing and hides
// nothing.  It refuses to compile unless the build opts in explicitly with
// `ZKM_ZK_TEST_HOOKS=1` in the environment (the zk tests' command line), so
// that no feature unification can switch it on unnoticed.
#[cfg(feature = "zk-test-hooks")]
const _: () = assert!(
    option_env!("ZKM_ZK_TEST_HOOKS").is_some(),
    "the `zk-test-hooks` feature breaks zero knowledge and soundness on purpose; it builds only \
     with ZKM_ZK_TEST_HOOKS=1 set, for the zk tests"
);

pub use air::*;
pub use chip::*;
pub use config::*;
pub use debug::*;
pub use folder::*;
pub use kb31_poseidon2::*;
pub use lookup::*;
pub use machine::*;
pub use opts::*;
pub use permutation::*;
pub use proof::*;
pub use prover::*;
pub use record::*;
#[cfg(feature = "compact-shrink")]
pub use shrink::{Blake3Suite, CompactShrink, HashSuite, Keccak256Suite, Sha256Suite};
#[cfg(feature = "zk")]
pub use shrink::ZkCompactShrink;
#[cfg(feature = "zk")]
pub use zk_p2::{zk_p2_key_digest, ZkP2VerifierData, ZkPoseidon2, ZkPoseidon2Challenger};
pub use traces::Traces;
pub use types::*;
pub use verifier::*;
pub use word::*;
