//! Step 4 of the "zk inside, plain outside" leg: a PLAIN recursion program
//! that verifies the zk wrap proof (zk compact shrink over
//! Poseidon2-KoalaBear) and re-commits its statement, so the plain Keccak
//! compact shrink that follows sees only a proof of "a valid zk proof of this
//! statement exists" and never the compress root.
//!
//! Privacy rests on two things this program enforces:
//! - it verifies ONLY the zk proof (no child of the zk proof is a witness);
//! - every height, round count and shape is fixed by the key, so the program
//!   (and thus the plain proof over it) is the same for every block.
//!
//! The statement it commits is exactly the one
//! [`PublicValuesOutputDigest::ReduceToStatement`] commits: application key,
//! committed-value digest, exit code, recursion root, completeness and
//! execution-shard flags as one, their root digest, zero elsewhere.  The
//! Keccak shrink over this program then runs with
//! [`PublicValuesOutputDigest::Root`] (child committed a root digest; commit
//! it), so ZirenBlockVerifier's statement is unchanged.
//!
//! The zk shard verifier's stages are pluggable through [`ZkStageVerifiers`].
//! Until the circuit ports land (branches zk-rec-gkr, zk-rec-zc, zk-rec-whir)
//! the only implementation is [`PlaceholderStages`], which VERIFIES NOTHING.
//! A program built with it is refused unless `ZKM_ZK_REC_ALLOW_PLACEHOLDER=1`
//! is set, and it must never be pinned.

use std::borrow::Borrow;

use p3_field::PrimeCharacteristicRing;
use zkm_recursion_compiler::ir::{Builder, Felt};
use zkm_recursion_core::air::{RecursionPublicValues, RECURSIVE_PROOF_NUM_PV_ELTS};
use zkm_recursion_core::DIGEST_SIZE;

use crate::{machine::root_public_values_digest, CircuitConfig};

/// The zk wrap proof as the program reads it.  `proof` is the zk shard
/// proof's field elements in the zk verifier's read order; the stage ports
/// replace it with typed variables.
pub struct ZkRecInputVariable<C: CircuitConfig> {
    /// The zk wrap key's digest, constrained against the constant the
    /// program was built for.
    pub vk_digest: [Felt<C::F>; DIGEST_SIZE],
    /// The zk wrap proof's public values (the statement).
    pub public_values: [Felt<C::F>; RECURSIVE_PROOF_NUM_PV_ELTS],
    /// The zk shard proof body.
    pub proof: Vec<Felt<C::F>>,
}

/// One zk shard verifier, split by stage.  Each call observes into and draws
/// from the same transcript, so the order below is the verifier's order.
pub trait ZkStageVerifiers<C: CircuitConfig> {
    /// Whether this implementation verifies anything (false for the stub).
    const SOUND: bool;
    /// Transcript setup: observe the key and the public values, the main
    /// and random-row commitments.
    fn observe_header(&self, builder: &mut Builder<C>, input: &ZkRecInputVariable<C>);
    /// Masked LogUp-GKR (port: zk-rec-gkr).
    fn verify_gkr(&self, builder: &mut Builder<C>, input: &ZkRecInputVariable<C>);
    /// Masked zerocheck with univariate skip (port: zk-rec-zc).
    fn verify_zerocheck(&self, builder: &mut Builder<C>, input: &ZkRecInputVariable<C>);
    /// Jagged evaluation and hiding WHIR opening (port: zk-rec-whir).
    fn verify_opening(&self, builder: &mut Builder<C>, input: &ZkRecInputVariable<C>);
}

/// PLACEHOLDER: verifies nothing.  For wiring and gas sizing only.
pub struct PlaceholderStages;

impl<C: CircuitConfig> ZkStageVerifiers<C> for PlaceholderStages {
    const SOUND: bool = false;
    fn observe_header(&self, _: &mut Builder<C>, _: &ZkRecInputVariable<C>) {}
    fn verify_gkr(&self, _: &mut Builder<C>, _: &ZkRecInputVariable<C>) {}
    fn verify_zerocheck(&self, _: &mut Builder<C>, _: &ZkRecInputVariable<C>) {}
    fn verify_opening(&self, _: &mut Builder<C>, _: &ZkRecInputVariable<C>) {}
}

/// Verify the zk wrap proof and return the statement to commit.
///
/// `expected_vk_digest` is the zk wrap key's digest, baked into the program:
/// the outer key thus fixes the inner key, and with it every height.
pub fn verify_zk_wrap<C, H, V>(
    builder: &mut Builder<C>,
    input: &ZkRecInputVariable<C>,
    expected_vk_digest: [C::F; DIGEST_SIZE],
    stages: &V,
) -> RecursionPublicValues<Felt<C::F>>
where
    C: CircuitConfig,
    H: crate::hash::Poseidon2KoalaBearHasherVariable<C>,
    V: ZkStageVerifiers<C>,
{
    if !V::SOUND {
        assert!(
            std::env::var("ZKM_ZK_REC_ALLOW_PLACEHOLDER").as_deref() == Ok("1"),
            "zk_rec: placeholder stages verify nothing; set ZKM_ZK_REC_ALLOW_PLACEHOLDER=1 \
             only for wiring runs, never for a pinned key"
        );
    }
    for (v, e) in input.vk_digest.iter().zip(expected_vk_digest) {
        builder.assert_felt_eq(*v, e);
    }

    stages.observe_header(builder, input);
    stages.verify_gkr(builder, input);
    stages.verify_zerocheck(builder, input);
    stages.verify_opening(builder, input);

    zk_statement::<C, H>(builder, &input.public_values)
}


/// The statement the child's public values must already be: flags one, digest the root digest of its fields, every
/// other slot zero. Rebuilt from the bound fields so no free slot passes through.
pub fn zk_statement<C, H>(builder: &mut Builder<C>, public_values: &[Felt<C::F>]) -> RecursionPublicValues<Felt<C::F>>
where
    C: CircuitConfig,
    H: crate::hash::Poseidon2KoalaBearHasherVariable<C>,
{
    assert_eq!(public_values.len(), RECURSIVE_PROOF_NUM_PV_ELTS, "the zk wrap's public values are a statement");
    let input_public_values = public_values;
    // The child's public values must already be a statement: flags one,
    // digest the root digest of its fields, every other slot zero.  Rebuild
    // it from the bound fields so no free slot passes through.
    let pv: &RecursionPublicValues<Felt<C::F>> = input_public_values.borrow();
    let one: Felt<C::F> = builder.eval(C::F::ONE);
    let zero: Felt<C::F> = builder.eval(C::F::ZERO);
    builder.assert_felt_eq(pv.is_complete, C::F::ONE);
    builder.assert_felt_eq(pv.contains_execution_shard, C::F::ONE);
    let zeros = [zero; RECURSIVE_PROOF_NUM_PV_ELTS];
    let blank: &RecursionPublicValues<Felt<C::F>> = zeros.as_slice().borrow();
    let mut statement = *blank;
    statement.committed_value_digest = pv.committed_value_digest;
    statement.zkm_vk_digest = pv.zkm_vk_digest;
    statement.vk_root = pv.vk_root;
    statement.exit_code = pv.exit_code;
    statement.is_complete = one;
    statement.contains_execution_shard = one;
    statement.digest = root_public_values_digest::<C, H>(builder, &statement);
    for (a, b) in statement.digest.iter().zip(pv.digest.iter()) {
        builder.assert_felt_eq(*a, *b);
    }
    // Every slot the statement zeroes must be zero in the child too.
    for (r, c) in statement.into_iter().zip(input_public_values.iter()) {
        builder.assert_felt_eq(r, *c);
    }
    statement
}

/// The real step-4 verifier: the whole zk shard verifier ([`crate::zk_shard::verify_zk_shard`]) on the typed zk
/// wrap proof, under the key baked into `key` (never parsed from the proof), then the statement.
#[cfg(feature = "zk")]
pub fn verify_zk_wrap_whole<H>(
    builder: &mut Builder<zkm_recursion_compiler::config::InnerConfig>,
    key: &crate::zk_shard::ZkShardKey,
    proof: &crate::zk_shard::ZkShardVariables,
) -> RecursionPublicValues<Felt<p3_koala_bear::KoalaBear>>
where
    H: crate::hash::Poseidon2KoalaBearHasherVariable<zkm_recursion_compiler::config::InnerConfig>,
{
    crate::zk_shard::verify_zk_shard(builder, key, proof);
    zk_statement::<zkm_recursion_compiler::config::InnerConfig, H>(builder, &proof.public_values)
}
