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
//! The verifier is [`verify_zk_wrap_whole`]: the whole zk shard verifier
//! (`crate::zk_shard`) under a key baked into the program.

use std::borrow::Borrow;

use p3_field::PrimeCharacteristicRing;
use zkm_recursion_compiler::ir::{Builder, Felt};
use zkm_recursion_core::air::{RecursionPublicValues, RECURSIVE_PROOF_NUM_PV_ELTS};
use zkm_recursion_core::DIGEST_SIZE;

use crate::{machine::root_public_values_digest, CircuitConfig};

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
    vk_root: [p3_koala_bear::KoalaBear; DIGEST_SIZE],
) -> RecursionPublicValues<Felt<p3_koala_bear::KoalaBear>>
where
    H: crate::hash::Poseidon2KoalaBearHasherVariable<zkm_recursion_compiler::config::InnerConfig>,
{
    crate::zk_shard::verify_zk_shard(builder, key, proof);
    zk_statement_pinned::<zkm_recursion_compiler::config::InnerConfig, H>(builder, &proof.public_values, vk_root)
}

/// [`zk_statement`] with the recursion root and a zero exit code pinned as constants: the statement step 4 commits.
pub fn zk_statement_pinned<C, H>(
    builder: &mut Builder<C>,
    public_values: &[Felt<C::F>],
    vk_root: [C::F; DIGEST_SIZE],
) -> RecursionPublicValues<Felt<C::F>>
where
    C: CircuitConfig,
    H: crate::hash::Poseidon2KoalaBearHasherVariable<C>,
{
    let statement = zk_statement::<C, H>(builder, public_values);
    // The recursion root and a zero exit code are the program's, not only the on-chain check's.
    for (v, e) in statement.vk_root.iter().zip(vk_root) {
        builder.assert_felt_eq(*v, e);
    }
    builder.assert_felt_eq(statement.exit_code, C::F::ZERO);
    statement
}
