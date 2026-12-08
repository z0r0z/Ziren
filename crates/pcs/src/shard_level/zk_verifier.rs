//! The zk shard verifier: [`super::verifier::JaggedShardVerifier::verify_shard`]
//! on the zk compact shrink ring.  It replays the transcript of
//! [`super::zk_prover::prove_shard_with_data_zk`] and checks, beyond main's
//! shard checks:
//!
//! * every chip is a zk chip ([`super::zk::check_zk_chip`]) and its committed
//!   height holds its random rows; a chip with preprocessed columns is
//!   constrained exactly up to the key's preprocessed height (a lower cut
//!   would leave rows with live preprocessed multiplicities unconstrained);
//! * the masked LogUp-GKR ([`super::row_gkr::zk`]), the masked zerocheck with
//!   the cut constraint weight ([`super::zk_zerocheck`]), each leaving cell
//!   claims on the mask region;
//! * the jagged opening ([`crate::jagged_zk`]) under main's geometry checks
//!   for a compact-ring opening, with the hiding WHIR binding every cell claim.

use alloc::string::String;
use alloc::vec::Vec;

use p3_air::Air;
use p3_challenger::CanObserve;
use p3_field::{BasedVectorSpace, ExtensionField, PrimeCharacteristicRing, PrimeField};

use super::constraint_folder::ShardConstraintFolder;
use super::shard_proof::{EvaluationProof, JaggedShardProof};
use super::verifier::{height_bits, JaggedShardVerifyError as E};
use crate::air::MachineAir;
use crate::zk_mask::{ZkCellClaim, ZkCellLayout};
use crate::{Challenge, Chip, StarkGenericConfig, StarkVerifyingKey, Val};

/// Verify a zk shard proof; see the module documentation.  The arguments are
/// [`super::verifier::JaggedShardVerifier::verify_shard`]'s.
#[allow(clippy::too_many_arguments)]
pub fn verify_shard_zk<SC, A>(
    max_log_row_count: usize,
    vk: &StarkVerifyingKey<SC>,
    chips: &[&Chip<Val<SC>, A>],
    prep_chip_dims: &[(String, usize)],
    proof: &JaggedShardProof<Val<SC>, Challenge<SC>>,
    challenger: &mut SC::Challenger,
    num_pv_elts: usize,
    machine_has_pv_buses: bool,
    preceding_rounds: &[&std::collections::BTreeSet<String>],
    global_challenge: Option<&crate::logup_gkr::GlobalChallenge<Val<SC>, Challenge<SC>>>,
) -> Result<Challenge<SC>, E>
where
    SC: StarkGenericConfig + crate::WhirRing,
    A: MachineAir<Val<SC>>
        + for<'b> Air<ShardConstraintFolder<'b, Val<SC>, Challenge<SC>, Challenge<SC>>>,
    Val<SC>: PrimeField,
    Challenge<SC>: ExtensionField<Val<SC>> + BasedVectorSpace<Val<SC>>,
    SC::Challenger: 'static
        + p3_challenger::FieldChallenger<crate::jagged_pcs::JaggedVal>
        + p3_challenger::GrindingChallenger<Witness = crate::jagged_pcs::JaggedVal>
        + p3_challenger::CanObserve<crate::WhirRingCommitment<SC>>,
{
    let zk = |why: String| E::JaggedPcs(alloc::format!("zk shard: {why}"));
    if global_challenge.is_some() || !proof.preceding_rounds.is_empty() {
        return Err(zk("a zk shard has no global round and no global challenge".into()));
    }
    if proof.global_pow_witness.is_some() {
        return Err(zk("a zk shard carries no global proof of work".into()));
    }
    if proof.public_values.len() != num_pv_elts {
        return Err(E::PublicValuesLengthMismatch {
            expected: num_pv_elts,
            got: proof.public_values.len(),
        });
    }
    if proof.logup_gkr_proof.logup_evaluations.chip_openings.len() != chips.len()
        || proof.opened_values.chips.len() != chips.len()
    {
        return Err(E::ChipCountMismatch {
            expected: chips.len(),
            got: proof.opened_values.chips.len(),
        });
    }
    check_canonical_shard::<SC, A>(chips, proof, max_log_row_count).map_err(zk)?;
    let layout_rounds = super::round_layout::TraceRoundLayout::for_rounds(chips, preceding_rounds);
    if !layout_rounds.preceding().is_empty() {
        return Err(zk("the machine splits a global round".into()));
    }
    for chip in chips.iter() {
        super::zk::check_zk_chip(chip).map_err(zk)?;
    }

    for (chip, opening) in chips.iter().zip(proof.opened_values.chips.iter()) {
        let expected_main = <A as p3_air::BaseAir<Val<SC>>>::width(&chip.air);
        let expected_prep = p3_air::BaseAir::<Val<SC>>::preprocessed_width(*chip);
        if opening.main.local.len() != expected_main
            || opening.preprocessed.local.len() != expected_prep
        {
            return Err(E::OpeningWidthMismatch {
                chip: chip.name(),
                round: "zk opening",
                expected: expected_main,
                got: opening.main.local.len(),
            });
        }
        let name = chip.name();
        let logup = proof.logup_gkr_proof.logup_evaluations.chip_openings.get(name.as_str());
        let logup_main =
            logup.and_then(|o| o.main_trace_evaluations_full.as_deref()).map_or(0, <[_]>::len);
        let logup_prep = logup
            .and_then(|o| o.preprocessed_trace_evaluations_full.as_deref())
            .map_or(0, <[_]>::len);
        if logup_main != expected_main || logup_prep != expected_prep {
            return Err(E::OpeningWidthMismatch {
                chip: name,
                round: "zk LogUp-GKR",
                expected: expected_main,
                got: logup_main,
            });
        }
    }

    for &pv in proof.public_values.iter() {
        challenger.observe(pv);
    }
    for &c in proof.main_commitment.iter() {
        challenger.observe(c);
    }
    challenger.observe(Val::<SC>::from_u64(chips.len() as u64));
    for chip in chips.iter() {
        let name = chip.name();
        let h = proof.chip_heights.get(name.as_str()).copied().unwrap_or(0);
        challenger.observe(Val::<SC>::from_u64(h as u64));
        challenger.observe(Val::<SC>::from_u64(name.len() as u64));
        for byte in name.bytes() {
            challenger.observe(Val::<SC>::from_u64(byte as u64));
        }
    }

    // Heights: the observed (committed) heights, their bits, and the
    // constrained heights the cut and the leaf masks use.
    let random_rows = super::zk::zk_random_rows::<Val<SC>, Challenge<SC>>();
    let mut constrained: Vec<usize> = Vec::with_capacity(chips.len());
    for (chip, opening) in chips.iter().zip(proof.opened_values.chips.iter()) {
        let name = chip.name();
        let h = proof.chip_heights.get(name.as_str()).copied().unwrap_or(0);
        if h > 1usize << max_log_row_count {
            return Err(zk(alloc::format!("chip '{name}': height {h} is above the row cube")));
        }
        let expected = height_bits::<Challenge<SC>>(h, max_log_row_count + 1);
        if opening.quotient.first().map(|v| v.as_slice()) != Some(expected.as_slice()) {
            return Err(E::LogupGkr(alloc::format!(
                "chip '{name}': the opened degree bits are not the bits of its observed height"
            )));
        }
        let main_width = <A as p3_air::BaseAir<Val<SC>>>::width(&chip.air);
        let prep_width = p3_air::BaseAir::<Val<SC>>::preprocessed_width(*chip);
        let prep_height =
            vk.chip_information.iter().find(|(n, _, _)| *n == name).map(|(_, _, (_, h))| *h);
        let cut = if main_width == 0 {
            match prep_height {
                Some(p) if p == h => h,
                _ => {
                    return Err(zk(alloc::format!(
                        "chip '{name}': a chip without main columns is as tall as its key's \
                         preprocessed trace"
                    )))
                }
            }
        } else {
            super::zk::constrained_height(h, main_width, random_rows).ok_or_else(|| {
                zk(alloc::format!("chip '{name}': height {h} cannot hold the random rows"))
            })?
        };
        if prep_width > 0 && prep_height != Some(cut) {
            return Err(zk(alloc::format!(
                "chip '{name}': constrained height {cut} is not the key's preprocessed height \
                 {prep_height:?}"
            )));
        }
        constrained.push(cut);
    }

    let max_arity = chips
        .iter()
        .flat_map(|chip| chip.sends().iter().chain(chip.receives().iter()))
        .map(|interaction| interaction.values.len() + 1)
        .max()
        .unwrap_or(1);
    let beta_seed_dim = max_arity.next_power_of_two().trailing_zeros() as usize;
    let layout = ZkCellLayout::for_shard(
        <Challenge<SC> as BasedVectorSpace<Val<SC>>>::DIMENSION,
        max_log_row_count,
        super::zk::num_interaction_variables(chips),
    );

    if std::env::var_os("ZK_TLOG").is_some() { eprintln!("TLOG S gkr"); }
    let mut claims: Vec<ZkCellClaim<Challenge<SC>>> =
        super::row_gkr::zk::verify_logup_gkr_zk_host::<SC, A>(
            &proof.logup_gkr_proof,
            chips,
            &proof.opened_values,
            max_log_row_count,
            beta_seed_dim,
            &proof.public_values,
            machine_has_pv_buses,
            challenger,
            &constrained,
            &layout,
        )?;
    if std::env::var_os("ZK_TLOG").is_some() { eprintln!("TLOG S zerocheck"); }
    claims.push(super::zk_zerocheck::verify_zerocheck_zk_host::<SC, A>(
        chips,
        &proof.zerocheck_proof,
        &proof.logup_gkr_proof.logup_evaluations,
        &proof.public_values,
        max_log_row_count,
        challenger,
        &proof.opened_values,
        &constrained,
        &layout,
    )?);

    if std::env::var_os("ZK_TLOG").is_some() { eprintln!("TLOG S opening"); }
    verify_zk_opening::<SC, A>(
        vk,
        chips,
        prep_chip_dims,
        proof,
        challenger,
        &claims,
        &layout,
    )?;
    Ok(Challenge::<SC>::ZERO)
}

/// One accepted encoding per zk shard: every field of the shard proof that no
/// zk check reads holds the one value the honest prover writes (or is
/// derived from fields the checks read), so that two accepted proofs of one
/// statement differ only where the prover's randomness enters the checked
/// transcript.  The honest values are
/// [`super::prover::build_opened_values`]'s and
/// [`super::prover::assemble_jagged_shard_proof_with_global`]'s for a bundle
/// carried as bytes: no `next` rows, no permutation openings, one quotient
/// entry (the height bits, checked against the observed height below), a zero
/// cumulative sum, `log_degree = ceil(log2(height))`, the main original
/// commitment equal to the main commitment, a zero preprocessed original
/// commitment and empty row, padding and preprocessed counts.  The heights
/// name exactly the shard's chips: the machine selects the shard's chips by
/// the names it knows, so an unknown name would otherwise be skipped.
fn check_canonical_shard<SC, A>(
    chips: &[&Chip<Val<SC>, A>],
    proof: &JaggedShardProof<Val<SC>, Challenge<SC>>,
    max_log_row_count: usize,
) -> Result<(), String>
where
    SC: StarkGenericConfig,
    A: MachineAir<Val<SC>>,
{
    if proof.chip_heights.len() != chips.len()
        || chips.iter().any(|c| !proof.chip_heights.contains_key(c.name().as_str()))
    {
        return Err("the heights name a chip the machine does not have".into());
    }
    for (chip, o) in chips.iter().zip(proof.opened_values.chips.iter()) {
        let name = chip.name();
        let h = proof.chip_heights.get(name.as_str()).copied().unwrap_or(0);
        if h > 1usize << max_log_row_count {
            return Err(alloc::format!("chip '{name}': height {h} is above the row cube"));
        }
        let log_degree = if h <= 1 { 0 } else { (h - 1).next_power_of_two().trailing_zeros() as usize };
        if !o.preprocessed.next.is_empty()
            || !o.main.next.is_empty()
            || !o.permutation.local.is_empty()
            || !o.permutation.next.is_empty()
            || o.quotient.len() != 1
            || o.local_cumulative_sum != Challenge::<SC>::ZERO
            || o.log_degree != log_degree
        {
            return Err(alloc::format!("chip '{name}': an opening field no check reads is not empty"));
        }
    }
    if proof.main_original_commitment != proof.main_commitment
        || proof.preprocessed_original_commitment != [Val::<SC>::ZERO; 8]
        || !proof.row_counts.is_empty()
        || !proof.padding_column_counts.is_empty()
        || !proof.preprocessed_row_counts.is_empty()
        || !proof.padding_row_heights.is_empty()
    {
        return Err("a derived field is not the one the opening determines".into());
    }
    Ok(())
}

/// The jagged opening of a zk shard: main's compact-ring geometry checks on
/// the decoded bundle, then [`crate::jagged_zk::verify_jagged_inner_zk`].
fn verify_zk_opening<SC, A>(
    vk: &StarkVerifyingKey<SC>,
    chips: &[&Chip<Val<SC>, A>],
    prep_chip_dims: &[(String, usize)],
    proof: &JaggedShardProof<Val<SC>, Challenge<SC>>,
    challenger: &mut SC::Challenger,
    claims: &[ZkCellClaim<Challenge<SC>>],
    layout: &ZkCellLayout,
) -> Result<(), E>
where
    SC: StarkGenericConfig + crate::WhirRing,
    A: MachineAir<Val<SC>>,
    Val<SC>: PrimeField + 'static,
    Challenge<SC>: ExtensionField<Val<SC>> + BasedVectorSpace<Val<SC>> + Copy + 'static,
    SC::Challenger: 'static
        + p3_challenger::FieldChallenger<crate::jagged_pcs::JaggedVal>
        + p3_challenger::GrindingChallenger<Witness = crate::jagged_pcs::JaggedVal>
        + p3_challenger::CanObserve<crate::WhirRingCommitment<SC>>,
{
    use crate::jagged_pcs::jagged::{build_jagged_verify_inputs, JaggedPcsProofGeneric};
    use crate::{InnerChallenge, InnerVal};
    use core::any::TypeId;
    use p3_air::BaseAir;
    let fail = |why: String| E::JaggedPcs(alloc::format!("zk opening: {why}"));
    if TypeId::of::<Val<SC>>() != TypeId::of::<InnerVal>()
        || TypeId::of::<Challenge<SC>>() != TypeId::of::<InnerChallenge>()
    {
        return Err(fail("the zk ring is a KoalaBear ring".into()));
    }
    let bytes = match &proof.evaluation_proof {
        EvaluationProof::Bytes(b) => b,
        _ => return Err(fail("a zk shard carries its opening as bytes".into())),
    };
    let bundle =
        JaggedPcsProofGeneric::<<SC as crate::WhirRing>::WhirMmcs>::from_bytes_for_verification(
            bytes,
        )
        .ok_or_else(|| fail(alloc::format!("bundle deserialize failed ({} bytes)", bytes.len())))?;
    // One encoding: the bytes are the bundle's own encoding, so no trailing
    // bytes, no wider integer forms and no map-for-array layouts.
    if bundle.to_bytes() != *bytes {
        return Err(fail("the bundle bytes are not its canonical encoding".into()));
    }
    // The commit's shape is the one dense column of the committed area
    // (`config::jagged_commit_input`); no check reads it otherwise.
    {
        let a = bundle.commit.area.max(1);
        if bundle.commit.chip_dims != [(1usize, a.next_power_of_two().trailing_zeros())] {
            return Err(fail("the commit's shape is not its area's".into()));
        }
    }
    {
        let projected = <SC as crate::WhirRing>::digest_felts(&bundle.commit.original_commitment);
        let projected_val: [Val<SC>; 8] = unsafe {
            core::mem::transmute_copy::<[crate::jagged_pcs::JaggedVal; 8], [Val<SC>; 8]>(
                &projected,
            )
        };
        if projected_val != proof.main_commitment {
            return Err(fail("the bundle's commitment is not the observed main commitment".into()));
        }
    }
    let chip_widths: Vec<usize> = chips.iter().map(|c| <_ as BaseAir<Val<SC>>>::width(*c)).collect();
    let eval_point_inner: &[InnerChallenge] = unsafe {
        core::slice::from_raw_parts(
            proof.zerocheck_proof.point_and_eval.0.as_ptr() as *const InnerChallenge,
            proof.zerocheck_proof.point_and_eval.0.len(),
        )
    };
    let (chip_infos, r_row_per_chip, z_row) =
        build_jagged_verify_inputs(&bundle.packing, &chip_widths, eval_point_inner);
    let relabel = |cloned: Vec<Challenge<SC>>| -> Vec<InnerChallenge> {
        let (ptr, len, cap) = {
            let mut v = core::mem::ManuallyDrop::new(cloned);
            (v.as_mut_ptr(), v.len(), v.capacity())
        };
        unsafe { Vec::from_raw_parts(ptr as *mut InnerChallenge, len, cap) }
    };

    let expected_preceding = usize::from(!prep_chip_dims.is_empty());
    let rounds = &bundle.packing.round_counts;
    if bundle.preceding_commits.len() != expected_preceding
        || rounds.len() != expected_preceding + 1
        || bundle.packing.padding_heights.len() != rounds.len()
    {
        return Err(fail("the bundle's rounds are not the machine's".into()));
    }
    let mut opened_main: Vec<Vec<InnerChallenge>> = Vec::with_capacity(chip_infos.len());
    for (r, round) in rounds.iter().enumerate() {
        if r + 1 == rounds.len() {
            if round.len() != proof.opened_values.chips.len() {
                return Err(fail("the main round's chip count".into()));
            }
            let expected: Vec<(String, usize, usize)> = chips
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let name = c.name();
                    let h = proof.chip_heights.get(name.as_str()).copied().unwrap_or(0);
                    (name, chip_widths.get(i).copied().unwrap_or(0), h)
                })
                .collect();
            crate::jagged_pcs::check_round_geometry(round, &expected, "zk main round")
                .map_err(fail)?;
            opened_main.extend(proof.opened_values.chips.iter().map(|c| relabel(c.main.local.clone())));
        } else {
            let expected: Vec<(String, usize, usize)> =
                vk.chip_information.iter().map(|(name, _, (w, h))| (name.clone(), *w, *h)).collect();
            if expected.len() != prep_chip_dims.len()
                || expected.iter().zip(prep_chip_dims).any(|((kn, kw, _), (mn, mw))| kn != mn || kw != mw)
            {
                return Err(fail("the key's preprocessed chips are not the machine's".into()));
            }
            crate::jagged_pcs::check_round_geometry(round, &expected, "zk preprocessed round")
                .map_err(fail)?;
            for (name, _) in prep_chip_dims.iter() {
                let idx = chips
                    .iter()
                    .position(|c| c.name() == *name)
                    .ok_or_else(|| fail(alloc::format!("preprocessed chip {name} is absent")))?;
                opened_main.push(relabel(proof.opened_values.chips[idx].preprocessed.local.clone()));
            }
        }
        let pads = bundle.packing.padding_heights.get(r).map_or(0, |p| p.len());
        opened_main.extend(core::iter::repeat_with(|| alloc::vec![InnerChallenge::ZERO]).take(pads));
    }
    if opened_main.len() != chip_infos.len() {
        return Err(fail("the cross-bind's column groups".into()));
    }
    let cube = 1usize << proof.zerocheck_proof.point_and_eval.0.len();
    let log_stack = crate::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT as usize;
    let mut main_area = 0usize;
    for (r, (round, pads)) in rounds.iter().zip(bundle.packing.padding_heights.iter()).enumerate() {
        let total = round.iter().fold(0usize, |a, (h, w)| a.saturating_add(h.saturating_mul(*w)));
        let area = crate::jagged::committed_dense_len(total, log_stack);
        if crate::jagged::round_padding_heights(total, area, None, log_stack, cube).as_ref()
            != Some(pads)
        {
            return Err(fail(alloc::format!("round {r}'s padding split")));
        }
        main_area = pads.iter().fold(total, |a, h| a.saturating_add(*h));
    }
    if bundle.commit.area != main_area {
        return Err(fail("the main round's area".into()));
    }
    for raw in bundle.preceding_commits.iter() {
        if <SC as crate::WhirRing>::vk_commit_is_preceding_root(&vk.commit, raw) != Some(true) {
            return Err(fail("the preprocessed round is not the key's".into()));
        }
    }
    let claims_inner: &[ZkCellClaim<InnerChallenge>] = unsafe {
        core::slice::from_raw_parts(
            claims.as_ptr() as *const ZkCellClaim<InnerChallenge>,
            claims.len(),
        )
    };
    let config = <SC as crate::WhirRing>::whir_config(bundle.commit.log_stacking_height as usize);
    crate::jagged_zk::verify_jagged_inner_zk::<SC::Challenger, <SC as crate::WhirRing>::WhirMmcs>(
        &chip_infos,
        &r_row_per_chip,
        &z_row,
        &bundle,
        challenger,
        <SC as crate::WhirRing>::whir_mmcs(),
        config,
        &bundle
            .preceding_commits
            .iter()
            .enumerate()
            .map(|(r, c)| {
                let real: usize = bundle
                    .packing
                    .round_counts
                    .get(r)
                    .map(|round| round.iter().map(|(h, w)| h * w).sum())
                    .unwrap_or(0);
                let pad: usize =
                    bundle.packing.padding_heights.get(r).map(|p| p.iter().sum()).unwrap_or(0);
                (c.clone(), real + pad)
            })
            .collect::<Vec<_>>(),
        &opened_main,
        claims_inner,
        layout,
    )
    .map_err(|rejection| match rejection {
        crate::jagged_zk::ZkJaggedRejection::DegenerateChallenge(why) => E::DegenerateChallenge(why),
        crate::jagged_zk::ZkJaggedRejection::Invalid(why) => fail(why),
    })
}
