//! The zero-knowledge wrap of a compress root over Poseidon2-KoalaBear
//! (feature `zk`), beside the Keccak zk shrink of [`super::zk`].
//!
//! [`ZkPoseidon2`] proves the same recursion program as the Keccak zk shrink
//! ([`super::zk::zk_compact_shrink_program`]: the compress root's
//! verification, committing the statement alone) on the zk Poseidon2 ring
//! (`zkm_pcs::zk_p2`): random rows, masked sumchecks and the hiding WHIR,
//! with Poseidon2-KoalaBear Merkle trees and the inner ring's duplex
//! transcript, so that a later recursion program can verify it.  The native
//! verifier ([`ZKMProver::verify_zk_p2_for_digest`]) keeps every check of
//! the Keccak one: the trusted key's identity, the whole public-value vector
//! equal to the statement, a single-root opening, the zk shard verifier
//! (canonical encodings, the full jagged-eval sumcheck, a zero proof-of-work
//! witness at zero bits) and the root digest.

use std::borrow::Borrow;

use p3_field::PrimeField32;
use p3_koala_bear::KoalaBear;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::{
    CpuProver, MachineProof, MachineProver, MachineVerificationError, StarkGenericConfig,
    ZKMProverOpts, ZkP2VerifierData, ZkPoseidon2,
};
use zkm_primitives::io::ZKMPublicValues;
use zkm_recursion_circuit::machine::{RootPublicValues, ZKMWrapWitnessValues};
use zkm_recursion_circuit::witness::Witnessable;
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_core::{air::RecursionPublicValues, Runtime};

use super::zk::{is_degenerate, zk_compact_shrink_program, ZK_SHRINK_ATTEMPTS};
use super::ShrinkStrategy;
use crate::{
    components::ZKMProverComponents, CompressedSC, InnerSC, ShrinkAir, ZKMProver,
    ZKMRecursionProverError, ZKMVerifyingKey,
};

/// The shard prover of the zk Poseidon2 wrap machine (the shrink machine on
/// the zk Poseidon2 ring).
pub fn zk_p2_prover() -> CpuProver<ZkPoseidon2, ShrinkAir<KoalaBear>> {
    CpuProver::new(ShrinkAir::shrink_machine(ZkPoseidon2::default()))
}

/// The recursion record of the zk wrap of `reduced_proof`, its program, and
/// the time spent (for the example's report).
pub fn zk_p2_record<C: ZKMProverComponents>(
    prover: &ZKMProver<C>,
    reduced_proof: ZKMReduceProof<CompressedSC>,
) -> Result<
    (
        std::sync::Arc<zkm_recursion_core::RecursionProgram<KoalaBear>>,
        zkm_recursion_core::ExecutionRecord<KoalaBear>,
    ),
    ZKMRecursionProverError,
> {
    if !prover.vk_verification {
        return Err(ZKMRecursionProverError::RuntimeError(
            "the zk Poseidon2 wrap requires recursion-key admission".into(),
        ));
    }
    let ZKMReduceProof { vk, proof } = reduced_proof;
    let vk_merkle_data = prover.make_merkle_proofs(std::slice::from_ref(&vk))?;
    let input =
        ZKMWrapWitnessValues { vks_and_proofs: vec![(vk, *proof.jagged_shard_proof)], vk_merkle_data };
    let program = zk_compact_shrink_program(prover, &input);
    let mut runtime = Runtime::<zkm_pcs::Val<InnerSC>, zkm_pcs::Challenge<InnerSC>, _>::new(
        program.clone(),
        prover.shrink_prover.machine().config().perm.clone(),
    );
    let mut witness_stream = Vec::new();
    Witnessable::<InnerConfig>::write(&input, &mut witness_stream);
    runtime.witness_stream = witness_stream.into();
    runtime.run().map_err(|e| ZKMRecursionProverError::RuntimeError(e.to_string()))?;
    Ok((program, runtime.record))
}

/// Prove `record` on the zk Poseidon2 ring under `pk`/`vk`, verifying each
/// attempt and proving again on a degenerate challenge.
pub fn zk_p2_prove_record(
    zk_prover: &CpuProver<ZkPoseidon2, ShrinkAir<KoalaBear>>,
    pk: &<CpuProver<ZkPoseidon2, ShrinkAir<KoalaBear>> as MachineProver<
        ZkPoseidon2,
        ShrinkAir<KoalaBear>,
    >>::DeviceProvingKey,
    vk: &zkm_pcs::StarkVerifyingKey<ZkPoseidon2>,
    record: zkm_recursion_core::ExecutionRecord<KoalaBear>,
    opts: ZKMProverOpts,
) -> Result<ZKMReduceProof<ZkPoseidon2>, ZKMRecursionProverError> {
    for attempt in 1..=ZK_SHRINK_ATTEMPTS {
        let mut challenger = zk_prover.machine().config().challenger();
        let mut proof = zk_prover
            .prove(pk, vec![record.clone()], &mut challenger, opts.recursion_opts)
            .map_err(|e| ZKMRecursionProverError::RuntimeError(e.to_string()))?;
        let mut challenger = zk_prover.machine().config().challenger();
        match zk_prover.machine().verify(vk, &proof, &mut challenger) {
            Ok(()) => {
                return Ok(ZKMReduceProof {
                    vk: vk.clone(),
                    proof: proof.shard_proofs.pop().expect("one zk wrap shard"),
                })
            }
            Err(e) if is_degenerate(&e) => {
                tracing::info!("zk Poseidon2 wrap attempt {attempt} drew a degenerate challenge");
            }
            Err(e) => return Err(ZKMRecursionProverError::RuntimeError(format!("{e:?}"))),
        }
    }
    Err(ZKMRecursionProverError::RuntimeError(format!(
        "{ZK_SHRINK_ATTEMPTS} zk Poseidon2 wraps in a row drew a degenerate challenge"
    )))
}

impl ShrinkStrategy for ZkPoseidon2 {
    type Config = ZkPoseidon2;

    fn shrink<C: ZKMProverComponents>(
        prover: &ZKMProver<C>,
        reduced_proof: ZKMReduceProof<CompressedSC>,
        opts: ZKMProverOpts,
    ) -> Result<ZKMReduceProof<Self::Config>, ZKMRecursionProverError> {
        let (program, record) = zk_p2_record(prover, reduced_proof)?;
        let zk_prover = zk_p2_prover();
        let (pk, vk) = zk_prover.setup(&program);
        zk_p2_prove_record(&zk_prover, &pk, &vk, record, opts)
    }
}

/// Decode a zk Poseidon2 wrap (`bincode` of [`ZKMReduceProof`]) from
/// untrusted bytes, strictly, as [`super::zk::decode_zk_shrink_strict`]
/// does: the shard proof's bytes must be its own encoding.  Field elements
/// at or above the modulus do not decode.
pub fn decode_zk_p2_strict(bytes: &[u8]) -> Result<ZKMReduceProof<ZkPoseidon2>, &'static str> {
    let mut rest = bytes;
    let vk: zkm_pcs::StarkVerifyingKey<ZkPoseidon2> =
        bincode::deserialize_from(&mut rest).map_err(|_| "zk wrap key encoding")?;
    let proof: zkm_pcs::ShardProof<ZkPoseidon2> =
        bincode::deserialize(rest).map_err(|_| "zk wrap proof encoding")?;
    if bincode::serialize(&proof).map_err(|_| "zk wrap proof encoding")? != rest {
        return Err("zk wrap proof bytes are not its canonical encoding");
    }
    Ok(ZKMReduceProof { vk, proof })
}

impl<C: ZKMProverComponents> ZKMProver<C> {
    /// Verify a zk Poseidon2 wrap against `trusted`, the zk wrap key from
    /// independently approved setup: see [`Self::verify_zk_p2_for_digest`].
    pub fn verify_zk_p2_with(
        &self,
        proof: &ZKMReduceProof<ZkPoseidon2>,
        application_vk: &ZKMVerifyingKey,
        trusted: &ZkP2VerifierData,
        public_values: &ZKMPublicValues,
    ) -> Result<(), MachineVerificationError<ZkPoseidon2>> {
        self.verify_zk_p2_for_digest(proof, application_vk, trusted, &public_values.hash())
    }

    /// The zk Poseidon2 wrap's native verifier, the twin of
    /// [`Self::verify_zk_shrink_for_digest`]: the key's identity, the whole
    /// public-value vector equal to the statement
    /// ([`Self::zk_shrink_statement_for_digest`]), a single-root opening, the
    /// zk shard verification, and the root digest.
    pub fn verify_zk_p2_for_digest(
        &self,
        proof: &ZKMReduceProof<ZkPoseidon2>,
        application_vk: &ZKMVerifyingKey,
        trusted: &ZkP2VerifierData,
        committed_value_digest: &[u8; 32],
    ) -> Result<(), MachineVerificationError<ZkPoseidon2>> {
        use zkm_pcs::shard_level::shard_proof::EvaluationProof;
        if !self.vk_verification || zkm_pcs::zk_p2_key_digest(&proof.vk) != *trusted.id() {
            return Err(MachineVerificationError::InvalidVerificationKey);
        }
        let expected = self.zk_shrink_statement_for_digest(application_vk, committed_value_digest);
        if proof.proof.public_values != expected {
            return Err(MachineVerificationError::InvalidPublicValues(
                "zk wrap public values are not the statement",
            ));
        }
        let bytes = match &proof.proof.jagged_shard_proof.evaluation_proof {
            EvaluationProof::Bytes(bytes) => bytes,
            _ => return Err(MachineVerificationError::InvalidPublicValues("zk wrap opening")),
        };
        let bundle = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric::<
            zkm_pcs::jagged_pcs::JaggedMmcs,
        >::from_bytes_for_verification(bytes)
        .ok_or(MachineVerificationError::InvalidPublicValues("zk wrap opening encoding"))?;
        if bundle.commit.original_commitment.roots().len() != 1 {
            return Err(MachineVerificationError::InvalidPublicValues(
                "zk wrap requires a single-root cap",
            ));
        }
        // As on the Keccak zk shrink, the bare machine verify binds the
        // public values through the transcript but cannot know which vector
        // is the statement; the equality above and the digest check below
        // make this function the verifier.
        let zk_prover = zk_p2_prover();
        let mut challenger = zk_prover.machine().config().challenger();
        zk_prover.machine().verify(
            trusted.vk(),
            &MachineProof::from_shards(vec![proof.proof.clone()]),
            &mut challenger,
        )?;
        let root: &RootPublicValues<_> = proof.proof.public_values.as_slice().borrow();
        if !crate::utils::is_root_public_values_valid(self.compress_prover.machine().config(), root)
        {
            return Err(MachineVerificationError::InvalidPublicValues("zk wrap root digest"));
        }
        let pv: &RecursionPublicValues<KoalaBear> = proof.proof.public_values.as_slice().borrow();
        debug_assert_eq!(pv.exit_code.as_canonical_u32(), 0);
        Ok(())
    }
}
