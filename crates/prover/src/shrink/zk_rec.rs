//! Steps 4 and 5 of the "zk inside, plain outside" leg.
//!
//! Step 4 ([`zk_rec_step4`]): a plain Poseidon2 recursion proof of the
//! program that verifies the zk Poseidon2 wrap
//! (`zkm_recursion_circuit::machine::zk_rec`) and re-commits its statement.
//! Step 5 ([`zk_rec_step5`]): the plain compact Keccak shrink over the step-4
//! proof, in `Root` mode, with the step-4 key fixed in the program.
//!
//! The stage verifiers come from the whole-proof circuit.  Until it lands the
//! only stages are `PlaceholderStages`, which verify nothing: building with
//! them needs `ZKM_ZK_REC_ALLOW_PLACEHOLDER=1`, and every key or proof so made
//! is a PLACEHOLDER, never to be pinned.

use p3_koala_bear::KoalaBear;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::shrink::{CompactShrink, HashSuite};
use zkm_pcs::{MachineProver, StarkGenericConfig, ZKMProverOpts, ZkPoseidon2};
use zkm_recursion_circuit::machine::programs::{build_wrap_program_fixed_vk, build_zk_rec_program};
use zkm_recursion_circuit::machine::zk_rec::ZkStageVerifiers;
use zkm_recursion_circuit::machine::zk_rec_input::ZkRecInputValues;
use zkm_recursion_circuit::machine::{PublicValuesOutputDigest, ZKMWrapWitnessValues};
use zkm_recursion_circuit::machine::ZKMMerkleProofWitnessValues;
use zkm_recursion_circuit::witness::Witnessable;
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_core::air::RECURSIVE_PROOF_NUM_PV_ELTS;
use zkm_recursion_core::Runtime;

use super::compact_shrink_prover;
use crate::{
    components::ZKMProverComponents, CompressedSC, HashableKey, InnerSC, ZKMProver,
    ZKMRecursionProverError,
};

fn err<E: core::fmt::Debug>(e: E) -> ZKMRecursionProverError {
    ZKMRecursionProverError::RuntimeError(format!("{e:?}"))
}

/// The step-4 program's input from a zk wrap proof.  `proof` stays empty
/// until the whole-proof circuit defines its witness.
pub fn zk_rec_input(zk: &ZKMReduceProof<ZkPoseidon2>) -> ZkRecInputValues {
    let pv: [KoalaBear; RECURSIVE_PROOF_NUM_PV_ELTS] = zk.proof.public_values
        [..RECURSIVE_PROOF_NUM_PV_ELTS]
        .try_into()
        .expect("zk wrap public values");
    ZkRecInputValues { vk_digest: zk.vk.hash_koalabear(), public_values: pv, proof: Vec::new() }
}

/// Step 4: prove the program verifying `zk` with `stages`, on the root
/// (compress) machine.
pub fn zk_rec_step4<C: ZKMProverComponents, V: ZkStageVerifiers<InnerConfig>>(
    prover: &ZKMProver<C>,
    zk: &ZKMReduceProof<ZkPoseidon2>,
    stages: &V,
    opts: ZKMProverOpts,
) -> Result<ZKMReduceProof<CompressedSC>, ZKMRecursionProverError> {
    let input = zk_rec_input(zk);
    let program = std::sync::Arc::new(build_zk_rec_program(input.vk_digest, &input, stages));
    let mut runtime = Runtime::<zkm_pcs::Val<InnerSC>, zkm_pcs::Challenge<InnerSC>, _>::new(
        program.clone(),
        prover.root_prover.machine().config().perm.clone(),
    );
    let mut stream = Vec::new();
    Witnessable::<InnerConfig>::write(&input, &mut stream);
    runtime.witness_stream = stream.into();
    runtime.run().map_err(err)?;
    let (pk, vk) = prover.root_prover.setup(&program);
    let mut challenger = prover.root_prover.machine().config().challenger();
    let proof = prover
        .root_prover
        .prove(&pk, vec![runtime.record], &mut challenger, opts.recursion_opts)
        .map_err(err)?;
    let mut challenger = prover.root_prover.machine().config().challenger();
    prover.root_prover.machine().verify(&vk, &proof, &mut challenger).map_err(err)?;
    let mut proof = proof;
    Ok(ZKMReduceProof { vk, proof: proof.shard_proofs.pop().expect("one step-4 shard") })
}

/// Step 5: the compact Keccak shrink over the step-4 proof, in `Root` mode,
/// with the step-4 key digest fixed in the program.  Returns the proof and
/// its program (the export reads the program).
#[allow(clippy::type_complexity)]
pub fn zk_rec_step5<C: ZKMProverComponents, S: HashSuite>(
    prover: &ZKMProver<C>,
    step4: ZKMReduceProof<CompressedSC>,
    opts: ZKMProverOpts,
) -> Result<
    (ZKMReduceProof<CompactShrink<S>>, std::sync::Arc<zkm_recursion_core::RecursionProgram<KoalaBear>>),
    ZKMRecursionProverError,
> {
    let ZKMReduceProof { vk, proof } = step4;
    let fixed = vk.hash_koalabear();
    let input = ZKMWrapWitnessValues {
        vks_and_proofs: vec![(vk, *proof.jagged_shard_proof)],
        // Unread: the key is fixed, not admitted by the recursion-key tree.
        vk_merkle_data: ZKMMerkleProofWitnessValues::dummy(1, crate::VK_MERKLE_TREE_HEIGHT),
    };
    let machine = prover.root_prover.machine();
    let program = std::sync::Arc::new(build_wrap_program_fixed_vk(
        machine,
        &input,
        machine.max_log_row_count(),
        PublicValuesOutputDigest::Root,
        fixed,
    ));
    let mut runtime = Runtime::<zkm_pcs::Val<InnerSC>, zkm_pcs::Challenge<InnerSC>, _>::new(
        program.clone(),
        prover.shrink_prover.machine().config().perm.clone(),
    );
    let mut stream = Vec::new();
    Witnessable::<InnerConfig>::write(&input, &mut stream);
    runtime.witness_stream = stream.into();
    runtime.run().map_err(err)?;
    let shrink = compact_shrink_prover::<S>();
    let (pk, svk) = shrink.setup(&program);
    let mut challenger = shrink.machine().config().challenger();
    let mut proof =
        shrink.prove(&pk, vec![runtime.record], &mut challenger, opts.recursion_opts).map_err(err)?;
    Ok((ZKMReduceProof { vk: svk, proof: proof.shard_proofs.pop().expect("one shrink shard") }, program))
}
