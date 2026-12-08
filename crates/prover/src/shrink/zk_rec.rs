//! Steps 4 and 5 of the "zk inside, plain outside" leg.
//!
//! Step 4 ([`zk_rec_step4`]): a plain Poseidon2 recursion proof of the
//! program that verifies the zk Poseidon2 wrap
//! (`zkm_recursion_circuit::machine::zk_rec`) and re-commits its statement.
//! Step 5 ([`zk_rec_step5`]): the plain compact Keccak shrink over the step-4
//! proof, in `Root` mode, with the step-4 key fixed in the program.
//!
//! Step 4's verifier is `verify_zk_wrap_whole` under a `ZkShardKey` built
//! from the zk wrap's key and its shard heights: the program, and so the
//! step-4 key that step 5 fixes, changes with either.

use p3_koala_bear::KoalaBear;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::shrink::{CompactShrink, HashSuite};
use zkm_pcs::{
    MachineProver, StarkGenericConfig, StarkProvingKey, StarkVerifyingKey, ZKMProverOpts, ZkPoseidon2,
};
use zkm_recursion_circuit::machine::programs::build_wrap_program_fixed_vk;
use zkm_recursion_circuit::machine::zk_rec::verify_zk_wrap_whole;
use zkm_recursion_circuit::machine::ZKMMerkleProofWitnessValues;
use zkm_recursion_circuit::machine::{PublicValuesOutputDigest, ZKMWrapWitnessValues};
use zkm_recursion_circuit::witness::Witnessable;
use zkm_recursion_circuit::zk_shard::{ZkShardKey, ZkShardValues};
use zkm_recursion_circuit::KoalaBearFriParametersVariable;
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::Builder;
use zkm_recursion_core::Runtime;

use super::compact_shrink_prover;
use crate::{
    components::ZKMProverComponents, CompressAir, CompressedSC, HashableKey, InnerSC, ZKMProver,
    ZKMRecursionProverError,
};

type RootPk<C> = <<C as ZKMProverComponents>::RootProver as MachineProver<
    CompressedSC,
    CompressAir<KoalaBear>,
>>::DeviceProvingKey;

/// The step-4 and step-5 proving keys, kept across blocks.  Both programs are
/// fixed by the deployment (the zk wrap's key and heights, then the step-4
/// key), so a prover that proves many blocks sets each up once (about a
/// minute each).  Each key is held beside its program's `setup_digest` and
/// is used only for a program with that digest: a block whose program
/// differs sets up afresh and replaces it.
pub struct ZkRecKeys<C: ZKMProverComponents, S: HashSuite> {
    step4: Option<([u8; 32], RootPk<C>, StarkVerifyingKey<CompressedSC>)>,
    step5: Option<(
        [u8; 32],
        StarkProvingKey<CompactShrink<S>>,
        StarkVerifyingKey<CompactShrink<S>>,
    )>,
}

impl<C: ZKMProverComponents, S: HashSuite> Default for ZkRecKeys<C, S> {
    fn default() -> Self {
        Self { step4: None, step5: None }
    }
}

fn err<E: core::fmt::Debug>(e: E) -> ZKMRecursionProverError {
    ZKMRecursionProverError::RuntimeError(format!("{e:?}"))
}

/// The step-4 key and witness of a zk wrap proof: its typed witness after the
/// native decode checks, and the key from its zk wrap key and heights.
pub fn zk_rec_key(
    zk: &ZKMReduceProof<ZkPoseidon2>,
) -> Result<(ZkShardKey, ZkShardValues), ZKMRecursionProverError> {
    let values = ZkShardValues::from_proof(
        &zk.proof.public_values,
        zk.proof.global_chain_lane,
        &zk.proof.jagged_shard_proof,
    )
    .map_err(err)?;
    let zk_prover = super::zk_p2::zk_p2_prover();
    let machine = zk_prover.machine();
    if machine.has_public_value_buses() {
        return Err(err("the zk wrap machine has public-value buses"));
    }
    let key = ZkShardKey::new(
        &zk.vk,
        values.clone(),
        machine.max_log_row_count(),
        machine.num_pv_elts(),
        machine.has_public_value_buses(),
    )
    .map_err(err)?;
    key.admit(&values).map_err(err)?;
    Ok((key, values))
}

/// The step-4 program for `key`: verify the zk wrap, commit its statement.
pub fn zk_rec_program(
    key: &ZkShardKey,
    vk_root: [KoalaBear; zkm_recursion_core::DIGEST_SIZE],
) -> zkm_recursion_core::RecursionProgram<KoalaBear> {
    type HP = zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
    let mut builder = Builder::<InnerConfig>::new(zkm_primitives::types::RecursionProgramType::Compress);
    let vars = key.template.read(&mut builder);
    let statement = verify_zk_wrap_whole::<HP>(&mut builder, key, &vars, vk_root);
    <CompressedSC as KoalaBearFriParametersVariable<InnerConfig>>::commit_recursion_public_values(
        &mut builder,
        statement,
    );
    let mut program = zkm_recursion_compiler::circuit::AsmCompiler::<InnerConfig>::default()
        .compile(builder.into_operations());
    // Commit under the root pin class, not the machine's default (2^27) heights:
    // about 7x faster and a third of the memory, and the same shape whatever
    // FIX_RECURSION_SHAPES says, so the step-4 key does not move with the env.
    zkm_recursion_core::shape::RecursionShapeConfig::<KoalaBear, crate::CompressAir<KoalaBear>>::default()
        .fix_shape_kind(&mut program, "zk-rec-root");
    program
}

/// Step 4: prove the program verifying `zk` on the root (compress) machine.
pub fn zk_rec_step4<C: ZKMProverComponents>(
    prover: &ZKMProver<C>,
    zk: &ZKMReduceProof<ZkPoseidon2>,
    opts: ZKMProverOpts,
) -> Result<ZKMReduceProof<CompressedSC>, ZKMRecursionProverError> {
    zk_rec_step4_with(prover, zk, opts, &mut ZkRecKeys::<C, zkm_pcs::shrink::Keccak256Suite>::default())
}

/// [`zk_rec_step4`] with its proving key kept in `keys`.
pub fn zk_rec_step4_with<C: ZKMProverComponents, S: HashSuite>(
    prover: &ZKMProver<C>,
    zk: &ZKMReduceProof<ZkPoseidon2>,
    opts: ZKMProverOpts,
    keys: &mut ZkRecKeys<C, S>,
) -> Result<ZKMReduceProof<CompressedSC>, ZKMRecursionProverError> {
    let (key, values) = zk_rec_key(zk)?;
    let program = std::sync::Arc::new(zk_rec_program(&key, prover.recursion_vk_root));
    let mut runtime = Runtime::<zkm_pcs::Val<InnerSC>, zkm_pcs::Challenge<InnerSC>, _>::new(
        program.clone(),
        prover.root_prover.machine().config().perm.clone(),
    );
    let mut stream = Vec::new();
    Witnessable::<InnerConfig>::write(&values, &mut stream);
    runtime.witness_stream = stream.into();
    runtime.run().map_err(err)?;
    let digest = zkm_recursion_core::setup_digest(&*program);
    if keys.step4.as_ref().map(|k| k.0) != Some(digest) {
        let t = std::time::Instant::now();
        let (pk, vk) = prover.root_prover.setup(&program);
        tracing::info!("zk-rec step 4 setup: {:.1?}", t.elapsed());
        keys.step4 = Some((digest, pk, vk));
    } else {
        tracing::info!("zk-rec step 4 setup: kept from an earlier block");
    }
    let (_, pk, vk) = keys.step4.as_ref().expect("set above");
    let mut challenger = prover.root_prover.machine().config().challenger();
    let mut proof = prover
        .root_prover
        .prove(pk, vec![runtime.record], &mut challenger, opts.recursion_opts)
        .map_err(err)?;
    let mut challenger = prover.root_prover.machine().config().challenger();
    prover.root_prover.machine().verify(vk, &proof, &mut challenger).map_err(err)?;
    Ok(ZKMReduceProof { vk: vk.clone(), proof: proof.shard_proofs.pop().expect("one step-4 shard") })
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
    zk_rec_step5_with(prover, step4, opts, &mut ZkRecKeys::<C, S>::default())
}

/// [`zk_rec_step5`] with its proving key kept in `keys`.
#[allow(clippy::type_complexity)]
pub fn zk_rec_step5_with<C: ZKMProverComponents, S: HashSuite>(
    prover: &ZKMProver<C>,
    step4: ZKMReduceProof<CompressedSC>,
    opts: ZKMProverOpts,
    keys: &mut ZkRecKeys<C, S>,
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
    let shrink_machine = compact_shrink_prover::<S>();
    if machine.has_public_value_buses() || shrink_machine.machine().has_public_value_buses() {
        return Err(err("the step-4 or shrink machine has public-value buses"));
    }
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
    let digest = zkm_recursion_core::setup_digest(&*program);
    if keys.step5.as_ref().map(|k| k.0) != Some(digest) {
        let t = std::time::Instant::now();
        let (pk, svk) = shrink.setup(&program);
        tracing::info!("zk-rec step 5 setup: {:.1?}", t.elapsed());
        keys.step5 = Some((digest, pk, svk));
    } else {
        tracing::info!("zk-rec step 5 setup: kept from an earlier block");
    }
    let (_, pk, svk) = keys.step5.as_ref().expect("set above");
    let mut challenger = shrink.machine().config().challenger();
    let mut proof =
        shrink.prove(pk, vec![runtime.record], &mut challenger, opts.recursion_opts).map_err(err)?;
    Ok((ZKMReduceProof { vk: svk.clone(), proof: proof.shard_proofs.pop().expect("one shrink shard") }, program))
}
