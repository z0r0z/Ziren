//! The zero-knowledge compact shrink strategy (feature `zk`) and its native
//! verifier, beside the compact shrink of [`super::compact`].
//!
//! [`ZkCompactShrink`] proves the compress root's verification as a terminal
//! proof on the zk compact shrink ring: every trace column carries random
//! rows, every sumcheck is masked and the opening is the hiding WHIR, so the
//! shard proof reveals nothing of the root proof it verifies
//! (`zkm_pcs::shard_level::zk`, `zkm_pcs::zk_mask`, `zkm_pcs::whir::zk`).  Its
//! program commits the statement alone
//! ([`PublicValuesOutputDigest::ReduceToStatement`]): the application key, the
//! committed-value digest, the exit code, the recursion root, their root
//! digest, the completeness and execution-shard flags as one, and zero in
//! every other slot.  [`ZKMProver::verify_zk_shrink_with`] checks the proof
//! against a trusted key and requires the whole public-value vector to be
//! that statement.

use std::borrow::Borrow;

use p3_field::{PrimeCharacteristicRing, PrimeField32};
use p3_koala_bear::KoalaBear;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::shrink::{HashSuite, ZkCompactShrink, ZkShrinkVerifierData};
use zkm_pcs::{
    CpuProver, MachineProof, MachineProver, MachineVerificationError, StarkGenericConfig,
    ZKMProverOpts,
};
use zkm_primitives::io::ZKMPublicValues;
use zkm_recursion_circuit::machine::{
    PublicValuesOutputDigest, RootPublicValues, ZKMWrapWitnessValues,
};
use zkm_recursion_circuit::witness::Witnessable;
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_core::{air::RecursionPublicValues, Runtime};

use super::ShrinkStrategy;
use crate::{
    components::ZKMProverComponents, CompressedSC, HashableKey, InnerSC, ShrinkAir, ZKMProver,
    ZKMRecursionProverError, ZKMVerifyingKey,
};

/// How many times the zk shrink proves before giving up: each proof is
/// verified, and one whose transcript drew a degenerate challenge (a
/// singular random-row matrix, a zero mask or batching challenge) is proved
/// again with fresh randomness.  An honest proof meets one with probability
/// near `2^-20`.
pub const ZK_SHRINK_ATTEMPTS: usize = 4;

/// The shard prover of the zk compact shrink machine.
pub fn zk_compact_shrink_prover<S: HashSuite>(
) -> CpuProver<ZkCompactShrink<S>, ShrinkAir<KoalaBear>> {
    CpuProver::new(ShrinkAir::shrink_machine(ZkCompactShrink::<S>::default()))
}

/// The zk shrink's recursion program over the compress root of `input`.
pub fn zk_compact_shrink_program<C: ZKMProverComponents>(
    prover: &ZKMProver<C>,
    input: &ZKMWrapWitnessValues<CompressedSC>,
) -> std::sync::Arc<zkm_recursion_core::RecursionProgram<KoalaBear>> {
    std::sync::Arc::new(
        zkm_recursion_circuit::machine::programs::build_wrap_program_with_digest(
            prover.root_prover.machine(),
            input,
            prover.root_prover.machine().max_log_row_count(),
            prover.vk_verification,
            PublicValuesOutputDigest::ReduceToStatement,
        ),
    )
}

/// Whether a shard verification error is a degenerate-challenge rejection.
pub fn is_degenerate<E: core::fmt::Debug>(e: &E) -> bool {
    format!("{e:?}").contains("degenerate challenge")
}

impl<S: HashSuite> ShrinkStrategy for ZkCompactShrink<S> {
    type Config = ZkCompactShrink<S>;

    fn shrink<C: ZKMProverComponents>(
        prover: &ZKMProver<C>,
        reduced_proof: ZKMReduceProof<CompressedSC>,
        opts: ZKMProverOpts,
    ) -> Result<ZKMReduceProof<Self::Config>, ZKMRecursionProverError> {
        if !prover.vk_verification {
            return Err(ZKMRecursionProverError::RuntimeError(
                "the zk compact shrink requires recursion-key admission".into(),
            ));
        }
        let ZKMReduceProof { vk, proof } = reduced_proof;
        let vk_merkle_data = prover.make_merkle_proofs(std::slice::from_ref(&vk))?;
        let input = ZKMWrapWitnessValues {
            vks_and_proofs: vec![(vk, *proof.jagged_shard_proof)],
            vk_merkle_data,
        };
        let program = zk_compact_shrink_program(prover, &input);
        let mut runtime = Runtime::<zkm_pcs::Val<InnerSC>, zkm_pcs::Challenge<InnerSC>, _>::new(
            program.clone(),
            prover.shrink_prover.machine().config().perm.clone(),
        );
        let mut witness_stream = Vec::new();
        Witnessable::<InnerConfig>::write(&input, &mut witness_stream);
        runtime.witness_stream = witness_stream.into();
        runtime.run().map_err(|e| ZKMRecursionProverError::RuntimeError(e.to_string()))?;
        let zk_prover = zk_compact_shrink_prover::<S>();
        let (pk, vk) = zk_prover.setup(&program);
        let record = runtime.record;
        for attempt in 1..=ZK_SHRINK_ATTEMPTS {
            let mut challenger = zk_prover.machine().config().challenger();
            let mut proof = zk_prover
                .prove(&pk, vec![record.clone()], &mut challenger, opts.recursion_opts)
                .map_err(|e| ZKMRecursionProverError::RuntimeError(e.to_string()))?;
            let mut challenger = zk_prover.machine().config().challenger();
            match zk_prover.machine().verify(&vk, &proof, &mut challenger) {
                Ok(()) => {
                    return Ok(ZKMReduceProof {
                        vk,
                        proof: proof.shard_proofs.pop().expect("one zk shrink shard"),
                    })
                }
                Err(e) if is_degenerate(&e) => {
                    tracing::info!("zk shrink attempt {attempt} drew a degenerate challenge");
                }
                Err(e) => return Err(ZKMRecursionProverError::RuntimeError(format!("{e:?}"))),
            }
        }
        Err(ZKMRecursionProverError::RuntimeError(format!(
            "{ZK_SHRINK_ATTEMPTS} zk shrink proofs in a row drew a degenerate challenge"
        )))
    }
}

/// Decode a zk compact shrink proof (`bincode` of [`ZKMReduceProof`]) from
/// untrusted bytes, strictly: the shard proof's bytes must be its own
/// encoding, so trailing bytes and any second encoding of one proof are
/// refused.  The key part is decoded as is: its chip-ordering map is written
/// in a process's hash order, and [`ZKMProver::verify_zk_shrink_for_digest`]
/// admits it only by its digest against the trusted key.  Together with the
/// zk shard verifier's canonical-field checks (`zkm_pcs::shard_level::
/// zk_verifier`) a statement has one accepted proof encoding up to the
/// prover's randomness in the fields the verifier reads.
pub fn decode_zk_shrink_strict<S: HashSuite>(
    bytes: &[u8],
) -> Result<ZKMReduceProof<ZkCompactShrink<S>>, &'static str> {
    let mut rest = bytes;
    let vk: zkm_pcs::StarkVerifyingKey<ZkCompactShrink<S>> =
        bincode::deserialize_from(&mut rest).map_err(|_| "zk shrink key encoding")?;
    let proof: zkm_pcs::ShardProof<ZkCompactShrink<S>> =
        bincode::deserialize(rest).map_err(|_| "zk shrink proof encoding")?;
    if bincode::serialize(&proof).map_err(|_| "zk shrink proof encoding")? != rest {
        return Err("zk shrink proof bytes are not its canonical encoding");
    }
    Ok(ZKMReduceProof { vk, proof })
}

impl<C: ZKMProverComponents> ZKMProver<C> {
    /// The public values a zk compact shrink of `application_vk` with
    /// `public_values` must carry: the statement, with the root digest over
    /// it, the two flags one and every other slot zero.
    pub fn zk_shrink_statement(
        &self,
        application_vk: &ZKMVerifyingKey,
        public_values: &ZKMPublicValues,
    ) -> Vec<KoalaBear> {
        self.zk_shrink_statement_for_digest(application_vk, &public_values.hash())
    }

    /// [`Self::zk_shrink_statement`] for the committed-value digest itself:
    /// the 32 bytes the program commits, which an on-chain verifier computes
    /// as the hash of the public values.
    pub fn zk_shrink_statement_for_digest(
        &self,
        application_vk: &ZKMVerifyingKey,
        committed_value_digest: &[u8; 32],
    ) -> Vec<KoalaBear> {
        let zeros = [KoalaBear::ZERO; zkm_recursion_core::air::RECURSIVE_PROOF_NUM_PV_ELTS];
        let blank: &RecursionPublicValues<KoalaBear> = zeros.as_slice().borrow();
        let mut pv = *blank;
        let words = pv.committed_value_digest.iter_mut();
        for (word, chunk) in words.zip(committed_value_digest.chunks(4)) {
            for (limb, &byte) in word.0.iter_mut().zip(chunk) {
                *limb = KoalaBear::from_u32(u32::from(byte));
            }
        }
        pv.zkm_vk_digest = application_vk.hash_koalabear();
        pv.vk_root = self.recursion_vk_root;
        pv.exit_code = KoalaBear::ZERO;
        pv.is_complete = KoalaBear::ONE;
        pv.contains_execution_shard = KoalaBear::ONE;
        pv.digest = crate::utils::root_public_values_digest(
            self.compress_prover.machine().config(),
            &RootPublicValues::new(pv),
        );
        pv.as_array().to_vec()
    }

    /// Verify a zk compact shrink proof against `trusted`, the zk shrink key
    /// from independently approved setup (never from the submitted proof):
    /// the key's identity, the shard proof, and the whole public-value vector
    /// equal to [`Self::zk_shrink_statement`].
    pub fn verify_zk_shrink_with<S: HashSuite>(
        &self,
        proof: &ZKMReduceProof<ZkCompactShrink<S>>,
        application_vk: &ZKMVerifyingKey,
        trusted: &ZkShrinkVerifierData<S>,
        public_values: &ZKMPublicValues,
    ) -> Result<(), MachineVerificationError<ZkCompactShrink<S>>> {
        self.verify_zk_shrink_for_digest(proof, application_vk, trusted, &public_values.hash())
    }

    /// [`Self::verify_zk_shrink_with`] against the committed-value digest
    /// itself ([`Self::zk_shrink_statement_for_digest`]).
    pub fn verify_zk_shrink_for_digest<S: HashSuite>(
        &self,
        proof: &ZKMReduceProof<ZkCompactShrink<S>>,
        application_vk: &ZKMVerifyingKey,
        trusted: &ZkShrinkVerifierData<S>,
        committed_value_digest: &[u8; 32],
    ) -> Result<(), MachineVerificationError<ZkCompactShrink<S>>> {
        use zkm_pcs::shard_level::shard_proof::EvaluationProof;
        if !self.vk_verification || zkm_pcs::shrink::zk_shrink_key_digest(&proof.vk) != *trusted.id()
        {
            return Err(MachineVerificationError::InvalidVerificationKey);
        }
        let expected = self.zk_shrink_statement_for_digest(application_vk, committed_value_digest);
        if proof.proof.public_values != expected {
            return Err(MachineVerificationError::InvalidPublicValues(
                "zk shrink public values are not the statement",
            ));
        }
        let bytes = match &proof.proof.jagged_shard_proof.evaluation_proof {
            EvaluationProof::Bytes(bytes) => bytes,
            _ => return Err(MachineVerificationError::InvalidPublicValues("zk shrink opening")),
        };
        let bundle = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric::<
            zkm_pcs::shrink::CompactMmcs<S>,
        >::from_bytes_for_verification(bytes)
        .ok_or(MachineVerificationError::InvalidPublicValues("zk shrink opening encoding"))?;
        if bundle.commit.original_commitment.roots().len() != 1 {
            return Err(MachineVerificationError::InvalidPublicValues(
                "zk shrink requires a single-root cap",
            ));
        }
        // The bare machine verify below binds the public values through the
        // transcript, but the recursion machine constrains only the digest
        // slots (no public-value buses on any recursion ring): a generic
        // machine cannot know which vector is the statement.  It is
        // therefore never a verifier on its own; the statement equality
        // above and the root-digest check below make this function the only
        // zk shrink verifier.  (The Ethereum path exports main's plain
        // compact shrink, not this proof.)
        let zk_prover = zk_compact_shrink_prover::<S>();
        let mut challenger = zk_prover.machine().config().challenger();
        zk_prover.machine().verify(
            trusted.vk(),
            &MachineProof::from_shards(vec![proof.proof.clone()]),
            &mut challenger,
        )?;
        let root: &RootPublicValues<_> = proof.proof.public_values.as_slice().borrow();
        if !crate::utils::is_root_public_values_valid(self.compress_prover.machine().config(), root)
        {
            return Err(MachineVerificationError::InvalidPublicValues("zk shrink root digest"));
        }
        let pv: &RecursionPublicValues<KoalaBear> = proof.proof.public_values.as_slice().borrow();
        debug_assert_eq!(pv.exit_code.as_canonical_u32(), 0);
        Ok(())
    }
}
