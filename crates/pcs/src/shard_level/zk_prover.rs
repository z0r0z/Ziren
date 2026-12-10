//! The zk shard prover: [`super::prover::prove_shard_with_data`] on the zk
//! compact shrink ring.  The transcript, in order:
//!
//! ```text
//!   observe  pv, C_main, n, (h_i, |name_i|, name_i)_{i<n}       prologue (C_main covers the mask region)
//!   masked LogUp-GKR (row_gkr::zk): grind, α, β, the hidden output, masked rounds
//!   sample   α, β                                          constraint and opening batching
//!   sample   λ, ρ_Z                                         chip batching, zerocheck mask
//!   zerocheck: masked skip message, masked rounds          reduces to z* = (z_hi, r0)
//!   observe  n, (prep_i(z*), main_i(z*))_{i<n}
//!   jagged open (jagged_zk): z_col, ρ_J, masked reduction, jagged eval, hiding WHIR
//! ```
//!
//! Each chip's main trace carries `2·DIM` random rows (appended at commit by
//! the CPU prover), every mask lives in the main round's mask region, and
//! every residue the masks leave is a cell claim the hiding opening binds.

use p3_field::{BasedVectorSpace, ExtensionField, PrimeField};

use super::shard_proof::JaggedShardProof;
use crate::air::MachineAir;
use crate::prover::ShardData;
use crate::zk_mask::{SkipMask, ZkCellClaim, ZkCellLayout};
use crate::{Challenge, StarkGenericConfig, Val};

/// The mask region of a zk main round, read off its extra entry, as the
/// ring's own field elements (`Val` is KoalaBear on every WHIR ring).
pub fn zk_region_of<SC>(
    commit: &crate::jagged_pcs::jagged::PrecomputedJaggedCommitGeneric<
        <SC as crate::WhirRing>::WhirMmcs,
    >,
) -> alloc::vec::Vec<Val<SC>>
where
    SC: StarkGenericConfig + crate::WhirRing,
    Val<SC>: 'static,
{
    assert!(
        core::any::TypeId::of::<Val<SC>>() == core::any::TypeId::of::<crate::InnerVal>(),
        "the mask region is read off a KoalaBear stripe"
    );
    let cells = crate::whir::zk::zk_region(&commit.whir_data);
    let cells: &[Val<SC>] =
        unsafe { core::slice::from_raw_parts(cells.as_ptr() as *const Val<SC>, cells.len()) };
    cells.to_vec()
}

/// The constrained height of every chip of a zk shard, in the chips' order:
/// the committed height less the random rows for a chip with main columns,
/// the preprocessed height for one without.
pub fn constrained_heights<SC, A>(
    chips: &[&crate::Chip<Val<SC>, A>],
    preprocessed_traces: &[crate::multilinear::PaddedMle<Val<SC>>],
    shared_trace_mles: &[crate::multilinear::PaddedMle<Val<SC>>],
) -> alloc::vec::Vec<usize>
where
    SC: StarkGenericConfig,
    A: MachineAir<Val<SC>>,
{
    let rows = super::zk::zk_random_rows::<Val<SC>, Challenge<SC>>();
    chips
        .iter()
        .zip(shared_trace_mles)
        .zip(preprocessed_traces)
        .map(|((chip, pm), prep)| {
            let width = pm.num_polynomials();
            if width == 0 {
                prep.real_trace_ref().map_or(0, |pt| pt.values.len() / pt.width.max(1))
            } else {
                super::zk::constrained_height(pm.num_real_entries(), width, rows).unwrap_or_else(
                    || panic!("zk shard: chip {} holds no random rows", chip.name()),
                )
            }
        })
        .collect()
}

/// Proves one zk shard from host-resident traces whose main traces already
/// carry the random rows.
pub fn prove_shard_with_data_zk<SC, A>(
    data: ShardData<'_, SC, A>,
    challenger: &mut SC::Challenger,
) -> JaggedShardProof<Val<SC>, Challenge<SC>>
where
    SC: StarkGenericConfig + crate::WhirRing,
    A: MachineAir<Val<SC>> + crate::shard_level::constraint_folder::ShardProvableAir<SC>,
    Val<SC>: PrimeField + 'static,
    Challenge<SC>: ExtensionField<Val<SC>> + 'static,
    SC::Challenger: 'static
        + p3_challenger::FieldChallenger<crate::jagged_pcs::JaggedVal>
        + p3_challenger::GrindingChallenger<Witness = crate::jagged_pcs::JaggedVal>
        + p3_challenger::CanObserve<crate::WhirRingCommitment<SC>>,
{
    use super::prover::*;
    let ShardData {
        chips,
        main_pin,
        preprocessed_traces,
        preprocessed_commit_data,
        main_traces,
        public_values,
        commit_data,
        preceding_rounds,
        global_challenge,
        max_log_row_count,
    } = data;
    assert!(global_challenge.is_none(), "a zk shard has no global lookups");
    let shared_trace_mles: alloc::vec::Vec<crate::multilinear::PaddedMle<Val<SC>>> = chips
        .iter()
        .map(|chip| {
            main_traces
                .get(&chip.name())
                .unwrap_or_else(|| panic!("zk shard: chip {} has no main trace", chip.name()))
                .clone()
        })
        .collect();
    let n_chips = chips.len();
    let _shard_span = tracing::info_span!("prove zk shard", chips = n_chips).entered();

    let (preceding_commits, main_commitment, precomputed_commit) = match commit_data {
        Some(retained) => (retained.preceding, retained.main_commitment, retained.precomputed),
        None => commit_trace_rounds::<SC>(&main_traces, preceding_rounds, main_pin),
    };
    assert!(preceding_commits.is_empty(), "a zk shard commits a single main round");

    observe_transcript_prologue_with_global::<SC, A>(
        challenger,
        None,
        &public_values,
        &[],
        &main_commitment,
        chips,
        &shared_trace_mles,
    );

    let dim = <Challenge<SC> as BasedVectorSpace<Val<SC>>>::DIMENSION;
    let layout = ZkCellLayout::for_shard(
        dim,
        max_log_row_count,
        super::zk::num_interaction_variables(chips),
    );
    let region = zk_region_of::<SC>(&precomputed_commit);
    #[cfg(any(test, feature = "zk-test-hooks"))]
    crate::zk_test_hooks::note_layout(&layout);

    let (logup_gkr_proof, mut zk_claims) = {
        let _span = tracing::info_span!("zk logup gkr proof").entered();
        super::row_gkr::zk::prove_shard_logup_gkr_zk::<Val<SC>, Challenge<SC>, A, SC::Challenger>(
            chips,
            preprocessed_traces,
            max_log_row_count,
            challenger,
            &shared_trace_mles,
            &region,
            &layout,
        )
    };

    let constrained = constrained_heights::<SC, A>(chips, preprocessed_traces, &shared_trace_mles);
    let (alpha, gkr_batch_open) =
        super::zerocheck_prover::sample_zerocheck_batching_challenges::<SC>(challenger);
    let mask = SkipMask::<Challenge<SC>>::from_cells(
        &region[layout.zerocheck_skip..layout.zerocheck],
        &region[layout.zerocheck..layout.jagged],
    );
    let (zerocheck_proof, trace_at_z) = {
        let _span = tracing::info_span!("zk zerocheck").entered();
        let (zerocheck_proof, trace_at_z, rho) = super::zk_zerocheck::prove_shard_zerocheck_zk::<
            SC,
            A,
        >(
            chips,
            preprocessed_traces,
            &public_values,
            alpha,
            gkr_batch_open,
            &logup_gkr_proof.logup_evaluations,
            max_log_row_count,
            challenger,
            &shared_trace_mles,
            &constrained,
            &mask,
        );
        let n = zerocheck_proof.point_and_eval.0.len();
        let r0 = zerocheck_proof.point_and_eval.0[n - 1];
        let z_hi = &zerocheck_proof.point_and_eval.0[..n - super::univariate_skip::SKIP_BITS];
        let weights = crate::zk_mask::skip_mask_claim_weights::<Val<SC>, Challenge<SC>>(
            layout.zerocheck_skip,
            layout.zerocheck,
            r0,
            z_hi,
            rho,
        );
        let claim = ZkCellClaim {
            value: crate::zk_mask::claim_over_cells::<Val<SC>, Challenge<SC>>(&weights, &region),
            weights,
        };
        debug_assert_eq!(claim.value, rho * mask.evaluate(r0, z_hi), "the zerocheck residue");
        zk_claims.push(claim);
        observe_zerocheck_openings_from_residual::<SC, A>(challenger, chips, &trace_at_z);
        (zerocheck_proof, trace_at_z)
    };

    let open_heights: alloc::vec::Vec<Option<usize>> = shared_trace_mles
        .iter()
        .map(|pm| if pm.inner().is_none() { pm.metadata_height() } else { None })
        .collect();
    let has_preprocessed =
        chips.iter().any(|chip| p3_air::BaseAir::<Val<SC>>::preprocessed_width(*chip) > 0);
    let prep_chip_infos: &[_] =
        if has_preprocessed { &preprocessed_commit_data.packing.chip_infos } else { &[] };
    let mut preprocessed_named: alloc::vec::Vec<(
        alloc::string::String,
        crate::multilinear::PaddedMle<Val<SC>>,
    )> = alloc::vec::Vec::with_capacity(prep_chip_infos.len());
    let mut preprocessed_claims: alloc::vec::Vec<alloc::vec::Vec<Challenge<SC>>> =
        alloc::vec::Vec::with_capacity(prep_chip_infos.len());
    for info in prep_chip_infos.iter() {
        let idx = chips
            .iter()
            .position(|c| MachineAir::<Val<SC>>::name(*c) == info.name)
            .unwrap_or_else(|| panic!("zk preprocessed round: chip {} is absent", info.name));
        preprocessed_named.push((info.name.clone(), preprocessed_traces[idx].clone()));
        let evals = trace_at_z
            .get(&info.name)
            .unwrap_or_else(|| panic!("zk preprocessed round: chip {} has no opening", info.name));
        preprocessed_claims.push(evals[..info.column_count].to_vec());
    }
    let residual_y = compute_residual_y_openings::<SC, A>(
        chips,
        &shared_trace_mles,
        preprocessed_traces,
        &trace_at_z,
        &logup_gkr_proof.logup_evaluations,
        &open_heights,
    );
    let zk_claims_inner: &[ZkCellClaim<crate::InnerChallenge>] = {
        assert!(
            core::any::TypeId::of::<Challenge<SC>>()
                == core::any::TypeId::of::<crate::InnerChallenge>(),
            "the zk ring's challenge is the inner challenge"
        );
        unsafe {
            core::slice::from_raw_parts(
                zk_claims.as_ptr() as *const ZkCellClaim<crate::InnerChallenge>,
                zk_claims.len(),
            )
        }
    };
    let evaluation_proof = {
        let _span = tracing::info_span!("zk prove evaluation claims").entered();
        prove_trusted_evaluations_zk::<SC, A>(
            chips,
            &preprocessed_named,
            preprocessed_claims,
            preprocessed_commit_data,
            &shared_trace_mles,
            &zerocheck_proof.point_and_eval.0,
            challenger,
            precomputed_commit,
            residual_y,
            &[],
            zk_claims_inner,
            &layout,
        )
    };

    let chip_heights = build_chip_heights::<SC, A>(chips, &shared_trace_mles);
    let opened_values =
        build_opened_values::<SC, A>(chips, trace_at_z, &chip_heights, max_log_row_count);
    let shard = assemble_jagged_shard_proof_with_global::<SC>(
        public_values,
        alloc::vec::Vec::new(),
        main_commitment,
        logup_gkr_proof,
        zerocheck_proof,
        opened_values,
        chip_heights,
        evaluation_proof,
    );
    // The prover refuses to return a shard that breaks a hiding budget (the budget is a hiding
    // property, so only the prover can enforce it; the verifier does not check it).
    assert_hiding_budget::<SC>(&shard, &layout);
    shard
}

/// The most evaluation points at which one main column is opened in the shard,
/// COUNTED from the proof object: the LogUp-GKR evaluation, the zerocheck
/// `local` opening and a `next` opening.  The margin-0 budget allows two.
pub fn counted_column_evaluations<EF>(
    opened: &crate::ShardOpenedValues<EF>,
    logup: &super::types::LogUpEvaluations<EF>,
) -> usize {
    let zerocheck = opened
        .chips
        .iter()
        .map(|o| usize::from(!o.main.local.is_empty()) + usize::from(!o.main.next.is_empty()))
        .max()
        .unwrap_or(0);
    let gkr = logup
        .chip_openings
        .values()
        .any(|o| o.main_trace_evaluations_full.as_deref().is_some_and(|v| !v.is_empty()));
    zerocheck + usize::from(gkr)
}

/// Every hiding budget ([`crate::zk_budget::ZkBudget`]) of the shard the prover just built, at
/// the schedule, stripes and mask layout it used, with the column evaluations counted from the
/// proof object: empty when the shard hides.  Err when the opening does not decode.
pub fn hiding_violations<SC>(
    proof: &JaggedShardProof<Val<SC>, Challenge<SC>>,
    layout: &ZkCellLayout,
) -> Result<alloc::vec::Vec<alloc::string::String>, alloc::string::String>
where
    SC: StarkGenericConfig + crate::WhirRing,
{
    let super::shard_proof::EvaluationProof::Bytes(bytes) = &proof.evaluation_proof else {
        return Err("the zk opening is not bytes".into());
    };
    let bundle = crate::jagged_pcs::jagged::JaggedPcsProofGeneric::<
        <SC as crate::WhirRing>::WhirMmcs,
    >::from_bytes_for_verification(bytes)
    .ok_or_else(|| alloc::string::String::from("the opening the prover wrote does not decode"))?;
    let lsh = bundle.commit.log_stacking_height as usize;
    let mut stripes = 0usize;
    let mut main_stripes = 0usize;
    for (r, round) in bundle.packing.round_counts.iter().enumerate() {
        let real: usize = round.iter().fold(0usize, |a, (h, w)| a.saturating_add(h.saturating_mul(*w)));
        let pad: usize = bundle.packing.padding_heights.get(r).map_or(0, |p| p.iter().sum());
        let n = real.saturating_add(pad) >> lsh;
        stripes += n;
        main_stripes = n;
    }
    let config = <SC as crate::WhirRing>::whir_config(lsh);
    let evals =
        counted_column_evaluations(&proof.opened_values, &proof.logup_gkr_proof.logup_evaluations);
    Ok(crate::zk_budget::ZkBudget::for_schedule(&config, lsh, layout, main_stripes, stripes)
        .with_column_evaluations(evals)
        .violations())
}

/// Panics (the prover refuses to return the shard) on any budget violation.
pub fn assert_hiding_budget<SC>(proof: &JaggedShardProof<Val<SC>, Challenge<SC>>, layout: &ZkCellLayout)
where
    SC: StarkGenericConfig + crate::WhirRing,
{
    match hiding_violations::<SC>(proof, layout) {
        Ok(v) if v.is_empty() => {}
        Ok(v) => panic!("zk prover: refusing to return a shard that breaks a hiding budget: {v:?}"),
        Err(e) => panic!("zk prover: {e}"),
    }
}
