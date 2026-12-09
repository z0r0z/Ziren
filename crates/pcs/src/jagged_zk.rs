//! The jagged opening of the zk compact shrink ring (feature `zk`): main's
//! jagged layer ([`crate::jagged_pcs::jagged::prove_jagged_rounds_generic`])
//! with the reduction masked and the hiding WHIR opening of
//! [`crate::whir::zk`].
//!
//! Transcript, after the shard's openings at `z*`:
//!
//! ```text
//!   sample   z_col                                   column batching
//!   sample   ρ_J                                     the reduction's mask challenge
//!   jagged reduction, masked by ρ_J·h               rounds: evaluations at 0, 1, 2
//!   jagged-eval sub-protocol for w(z*)              as on main
//!   hiding WHIR: blinded stripe values, batching grind, λ, μ, stages …
//! ```
//!
//! The reduction never sends `q(z*)` (its proof's `q_at_z` is zero and the
//! verifier requires it): the final claim `q(z*)·w(z*) + ρ_J·h(z*)` reaches
//! the opening, which binds it through the blinded stripe values.  The
//! verifier keeps main's check of `w(z*)` against the jagged-eval proof.

use alloc::sync::Arc;
use alloc::vec::Vec;

use p3_challenger::CanObserve;
use p3_field::PrimeCharacteristicRing;

use crate::jagged::{JaggedChipInfo, JaggedPacking};
use crate::jagged_pcs::jagged::{
    validate_jagged_rounds, JaggedOpenRound, JaggedPcsProofGeneric, PackingMeta,
};
use crate::jagged_pcs::{JaggedVal, DEFAULT_LOG_STACKING_HEIGHT};
use crate::kb31_poseidon2::{InnerChallenge, InnerVal};
use crate::whir::zk::ZkJaggedInput;
use crate::zk_mask::{LibraMask, ZkCellClaim, ZkCellLayout, JAGGED_MASK_DEGREE, ZK_MASK_MAX_VARS};

/// The zk ring's multi-round jagged prove: the rounds of
/// [`crate::jagged_pcs::jagged::prove_jagged_rounds_generic`] with the masked
/// reduction and the hiding opening.  `shard_claims` are the shard's claims
/// on the mask region (the LogUp-GKR's and the zerocheck's), `layout` the
/// shard's mask layout.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn prove_jagged_rounds_zk<Challenger, MT, D>(
    rounds: &[JaggedOpenRound<'_, MT>],
    z_row: &[InnerChallenge],
    challenger: &mut Challenger,
    mmcs: MT,
    dft: Arc<D>,
    config: crate::whir::config::WhirConfig,
    shard_claims: &[ZkCellClaim<InnerChallenge>],
    layout: &ZkCellLayout,
) -> JaggedPcsProofGeneric<MT>
where
    MT: p3_commit::Mmcs<
            JaggedVal,
            Commitment: Clone,
            ProverData<p3_matrix::dense::RowMajorMatrix<JaggedVal>>: 'static,
        > + Clone,
    D: p3_dft::TwoAdicSubgroupDft<JaggedVal> + Send + Sync,
    Challenger: p3_challenger::FieldChallenger<JaggedVal>
        + p3_challenger::GrindingChallenger<Witness = JaggedVal>
        + Clone
        + Sync
        + CanObserve<<MT as p3_commit::Mmcs<JaggedVal>>::Commitment>
        + 'static,
{
    let log_stacking_height = validate_jagged_rounds(
        &rounds
            .iter()
            .map(|r| (r.precomputed, r.claims.as_slice(), Some(r.r_row_per_chip)))
            .collect::<Vec<_>>(),
        z_row.len(),
    );

    let mut chip_infos: Vec<JaggedChipInfo> = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    let mut round_padding_heights: Vec<Vec<usize>> = Vec::with_capacity(rounds.len());
    let mut y_per_chip: Vec<Vec<InnerChallenge>> = Vec::new();
    let mut r_row_per_chip: Vec<Vec<InnerChallenge>> = Vec::new();
    let mut base = 0usize;
    for r in rounds {
        let pk = &r.precomputed.packing;
        chip_infos.extend(pk.chip_infos.iter().cloned());
        let n_cols = pk.offsets.len().saturating_sub(1);
        offsets.extend(pk.offsets.iter().take(n_cols).map(|o| o + base));
        y_per_chip.extend(r.claims.iter().cloned());
        r_row_per_chip.extend(r.r_row_per_chip.iter().cloned());
        let area = r.precomputed.prover_data.area;
        let cube = 1usize << z_row.len();
        let pad_heights: Vec<usize> = crate::jagged::round_padding_heights(
            pk.total_values,
            area,
            r.precomputed.fixed_pad_columns,
            DEFAULT_LOG_STACKING_HEIGHT as usize,
            cube,
        )
        .expect("a round's padding gap fits its padding columns");
        let mut pad_off = base + pk.total_values;
        let mut this_round_pads: Vec<usize> = Vec::new();
        for h in pad_heights {
            this_round_pads.push(h);
            offsets.push(pad_off);
            chip_infos.push(JaggedChipInfo {
                name: alloc::format!("<stacking-pad:{}>", chip_infos.len()),
                row_count: h,
                column_count: 1,
            });
            y_per_chip.push(alloc::vec![InnerChallenge::ZERO]);
            let log_h = h.max(1).next_power_of_two().trailing_zeros() as usize;
            r_row_per_chip.push(z_row[z_row.len() - log_h..].to_vec());
            pad_off += h;
        }
        round_padding_heights.push(this_round_pads);
        base += area;
    }
    let total_values = base;
    offsets.push(total_values);
    let packing = JaggedPacking::<InnerVal> {
        dense_values: Vec::new(),
        chip_infos: chip_infos.clone(),
        offsets: offsets.clone(),
        total_values,
        dense_len: total_values,
    };
    let total_stripes: usize =
        rounds.iter().map(|r| r.precomputed.prover_data.area >> log_stacking_height).sum();
    let batch_dim = total_stripes.max(1).next_power_of_two().trailing_zeros() as usize;
    let log_dense_size = packing.log_dense_size();
    assert_eq!(
        log_dense_size,
        log_stacking_height + batch_dim,
        "zk jagged: the reduction's hypercube is the opening's"
    );
    assert!(log_dense_size <= ZK_MASK_MAX_VARS, "zk jagged: the mask covers the reduction");

    let num_cols = offsets.len().saturating_sub(1);
    let num_col_vars = num_cols.next_power_of_two().trailing_zeros() as usize;
    let z_col: Vec<InnerChallenge> =
        (0..num_col_vars).map(|_| challenger.sample_algebra_element()).collect();
    let rho: InnerChallenge = challenger.sample_algebra_element();

    let main = rounds.last().expect("a main round");
    let region = crate::whir::zk::zk_region(&main.precomputed.whir_data);
    let mask = LibraMask::<InnerChallenge>::from_cells(
        &region[layout.jagged..layout.jagged + crate::zk_mask::mask_cells(JAGGED_MASK_DEGREE, layout.dim)],
        JAGGED_MASK_DEGREE,
    );
    let (reduction, final_claim) = {
        let _span = tracing::info_span!("zk_jagged_reduction").entered();
        let weights = crate::jagged_sumcheck::build_weight_table_from_z_col(
            &packing,
            &r_row_per_chip,
            &z_col,
            z_row,
        );
        let mut dense_q: Vec<InnerVal> = Vec::with_capacity(1usize << log_dense_size);
        for r in rounds.iter() {
            let area = r.precomputed.prover_data.area;
            let round_dense = crate::whir::stripes::dense_from_interleaved_mles::<InnerVal>(
                &r.precomputed.prover_data.interleaved_mles,
                area,
            );
            dense_q.extend_from_slice(&round_dense[..area]);
        }
        dense_q.resize(1usize << log_dense_size, InnerVal::ZERO);
        let hp = crate::jagged_long::HadamardProduct {
            base: crate::jagged_long::LongMle::from_components(
                alloc::vec![crate::whir::mle::Mle::from_values(dense_q)],
                log_dense_size as u32,
            ),
            ext: crate::jagged_long::LongMle::from_components(
                alloc::vec![crate::whir::mle::Mle::from_values(weights)],
                log_dense_size as u32,
            ),
        };
        crate::jagged_long::prove_jagged_reduction_hadamard_poly_masked(hp, challenger, &mask, rho)
    };

    let z_star = reduction.eval_point.clone();
    let z_star_rev: Vec<InnerChallenge> = z_star.iter().rev().copied().collect();
    let jagged_eval = crate::jagged_eval_sumcheck::prove_jagged_evaluation(
        &offsets,
        z_row,
        &z_col,
        &z_star_rev,
        challenger,
    );
    let w_at_z = crate::jagged_branching_program::full_jagged_evaluation(
        &offsets,
        z_row,
        &z_col,
        &z_star_rev,
    );

    let wdatas: Vec<&crate::whir::jagged::JaggedWhirProverDataGeneric<MT>> =
        rounds.iter().map(|r| &r.precomputed.whir_data).collect();
    let ef_dft = Arc::new(p3_dft::Radix2DitParallel::<InnerChallenge>::default());
    let whir_proof = {
        let _span = tracing::info_span!("zk_whir_open").entered();
        crate::whir::zk::open_zk_whir_rounds::<Challenger, MT, D, _>(
            &wdatas,
            z_star,
            shard_claims,
            ZkJaggedInput {
                rho,
                w_at_z,
                jagged_offset: layout.jagged,
                blind_offset: layout.end,
                final_claim,
            },
            challenger,
            mmcs,
            dft,
            ef_dft,
            config,
        )
    };

    let preceding_commits: Vec<_> = rounds[..rounds.len() - 1]
        .iter()
        .map(|r| r.precomputed.commit.original_commitment.clone())
        .collect();
    let packing_meta = PackingMeta {
        offsets,
        total_values,
        log_dense_size,
        column_counts: chip_infos.iter().map(|ci| ci.column_count).collect(),
        round_counts: rounds
            .iter()
            .map(|r| {
                r.precomputed
                    .packing
                    .chip_infos
                    .iter()
                    .map(|ci| (ci.row_count, ci.column_count))
                    .collect()
            })
            .collect(),
        padding_heights: round_padding_heights,
    };
    JaggedPcsProofGeneric::<MT> {
        reduction,
        whir_proof,
        y_per_chip,
        commit: main.precomputed.commit.clone(),
        packing: packing_meta,
        jagged_eval,
        preceding_commits,
    }
}

/// Why a zk jagged bundle was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZkJaggedRejection {
    /// A challenge under which a mask degenerates; the bundle may be honest.
    DegenerateChallenge(alloc::string::String),
    /// The bundle does not verify, for the reason given.
    Invalid(alloc::string::String),
}

/// The verifier of [`prove_jagged_rounds_zk`], the zk sibling of
/// [`crate::jagged_pcs::jagged::verify_jagged_inner_generic`] (the commitment
/// was observed by the shard prologue).
/// Every input of one hiding WHIR opening, the transcript included, as `verify_jagged_inner_zk` hands them to
/// [`crate::whir::zk::verify_zk_whir_rounds`]: the recursion circuit's tests replay a real proof's opening from it.
#[derive(Clone)]
pub struct ZkWhirCapture<Challenger, MT: p3_commit::Mmcs<JaggedVal>> {
    pub mmcs: MT,
    pub config: crate::whir::config::WhirConfig,
    pub log_stacking_height: u32,
    pub commitments: Vec<<MT as p3_commit::Mmcs<JaggedVal>>::Commitment>,
    pub areas: Vec<usize>,
    pub point: Vec<InnerChallenge>,
    pub proof: crate::whir::stacked::StackedWhirProof<InnerVal, InnerChallenge, MT>,
    pub shard_claims: Vec<ZkCellClaim<InnerChallenge>>,
    pub jagged: crate::whir::zk::ZkJaggedInput,
    pub challenger: Challenger,
}

std::thread_local! {
    static ZK_WHIR_CAPTURE: core::cell::RefCell<Option<Option<alloc::boxed::Box<dyn core::any::Any>>>> =
        const { core::cell::RefCell::new(None) };
}

/// Arm the capture of the next hiding WHIR opening verified on this thread.
pub fn zk_whir_capture_arm() {
    ZK_WHIR_CAPTURE.with(|c| *c.borrow_mut() = Some(None));
}

/// The captured opening, if one was armed and reached (a [`ZkWhirCapture`]).
pub fn zk_whir_capture_take() -> Option<alloc::boxed::Box<dyn core::any::Any>> {
    ZK_WHIR_CAPTURE.with(|c| c.borrow_mut().take().flatten())
}

#[allow(clippy::too_many_arguments)]
/// Stage dumps for the EVM verifier's differential tests: `ZK_STAGES=<dir>` writes one JSON file per stage
/// (extension elements as five canonical base coordinates). The dump holds the
/// stage's challenges and openings, so it exists only in a build that enables
/// `zk-test-hooks` (or in this crate's own tests); a shipped build ignores the
/// variable instead of writing a proof's internals to disk.
pub fn zk_stage_dump(name: &str, body: alloc::string::String) {
    #[cfg(any(test, feature = "zk-test-hooks"))]
    if let Some(dir) = std::env::var_os("ZK_STAGES") {
        let _ = std::fs::write(std::path::Path::new(&dir).join(alloc::format!("{name}.json")), body);
    }
    #[cfg(not(any(test, feature = "zk-test-hooks")))]
    let _ = (name, body);
}

/// The transcript log's stage marker (`ZK_TLOG`).
pub fn zk_stage_mark(name: &str) {
    if std::env::var_os("ZK_TLOG").is_some() {
        eprintln!("TLOG S {name}");
    }
}

/// An extension element as JSON: its five canonical base coordinates.
pub fn zk_ef_json(e: &InnerChallenge) -> alloc::string::String {
    use p3_field::{BasedVectorSpace, PrimeField32};
    let c: &[InnerVal] = e.as_basis_coefficients_slice();
    alloc::format!("[{}]", c.iter().map(|x| alloc::format!("{}", x.as_canonical_u32())).collect::<Vec<_>>().join(","))
}

/// A vector of extension elements as JSON.
pub fn zk_efs_json(v: &[InnerChallenge]) -> alloc::string::String {
    alloc::format!("[{}]", v.iter().map(zk_ef_json).collect::<Vec<_>>().join(","))
}

/// Cell claims as JSON: `{"value": ef, "weights": [[offset, ef], ...]}`.
pub fn zk_claims_json(claims: &[ZkCellClaim<InnerChallenge>]) -> alloc::string::String {
    alloc::format!("[{}]", claims.iter().map(|c| alloc::format!(
        "{{\"value\":{},\"weights\":[{}]}}",
        zk_ef_json(&c.value),
        c.weights.iter().map(|(o, w)| alloc::format!("[{o},{}]", zk_ef_json(w))).collect::<Vec<_>>().join(",")
    )).collect::<Vec<_>>().join(","))
}

pub fn verify_jagged_inner_zk<Challenger, MT>(
    chip_infos: &[JaggedChipInfo],
    r_row_per_chip: &[Vec<InnerChallenge>],
    z_row: &[InnerChallenge],
    bundle: &JaggedPcsProofGeneric<MT>,
    challenger: &mut Challenger,
    mmcs: MT,
    config: crate::whir::config::WhirConfig,
    preceding_rounds: &[(<MT as p3_commit::Mmcs<JaggedVal>>::Commitment, usize)],
    opened_main: &[Vec<InnerChallenge>],
    shard_claims: &[ZkCellClaim<InnerChallenge>],
    layout: &ZkCellLayout,
) -> Result<(), ZkJaggedRejection>
where
    MT: p3_commit::Mmcs<JaggedVal, Commitment: Clone> + Clone + 'static,
    Challenger: p3_challenger::FieldChallenger<JaggedVal>
        + p3_challenger::GrindingChallenger<Witness = JaggedVal>
        + Clone
        + Sync
        + CanObserve<<MT as p3_commit::Mmcs<JaggedVal>>::Commitment>
        + 'static,
{
    let invalid = |why: &str| ZkJaggedRejection::Invalid(why.into());
    crate::jagged_pcs::check_canonical_packing(&bundle.packing, "zk jagged verify")
        .map_err(|why| ZkJaggedRejection::Invalid(why))?;
    if bundle.commit.log_stacking_height != DEFAULT_LOG_STACKING_HEIGHT {
        return Err(invalid("the stacking height is not the protocol's"));
    }
    if chip_infos.iter().any(|info| info.row_count > 1usize << z_row.len()) {
        return Err(invalid("a column is taller than the row cube"));
    }
    let packing = JaggedPacking {
        dense_values: Vec::new(),
        chip_infos: chip_infos.to_vec(),
        offsets: bundle.packing.offsets.clone(),
        total_values: bundle.packing.total_values,
        dense_len: bundle.packing.total_values,
    };
    let num_cols = packing.offsets.len().saturating_sub(1);
    let num_col_vars = num_cols.next_power_of_two().trailing_zeros() as usize;
    zk_stage_mark("reduction");
    zk_stage_dump("opening_in", alloc::format!(
        "{{\"z_row\":{},\"r_row_per_chip\":[{}],\"chip_infos\":\"{}\",\"opened_main\":[{}],\"shard_claims\":{},\"layout\":\"{}\",\"offsets\":{:?},\"total_values\":{}}}",
        zk_efs_json(z_row),
        r_row_per_chip.iter().map(|r| zk_efs_json(r)).collect::<Vec<_>>().join(","),
        alloc::format!("{chip_infos:?}").replace('"', "'"),
        opened_main.iter().map(|r| zk_efs_json(r)).collect::<Vec<_>>().join(","),
        zk_claims_json(shard_claims),
        alloc::format!("{layout:?}").replace('"', "'"),
        bundle.packing.offsets,
        bundle.packing.total_values,
    ));
    let z_col: Vec<InnerChallenge> =
        (0..num_col_vars).map(|_| challenger.sample_algebra_element()).collect();
    crate::jagged_pcs::jagged::cross_bind_openings(&bundle.y_per_chip, opened_main, &z_col)
        .map_err(|why| ZkJaggedRejection::Invalid(why))?;
    let rho: InnerChallenge = challenger.sample_algebra_element();
    if rho == InnerChallenge::ZERO {
        return Err(ZkJaggedRejection::DegenerateChallenge(
            "the jagged reduction's mask challenge is zero".into(),
        ));
    }
    if bundle.packing.log_dense_size != packing.log_dense_size() {
        return Err(invalid("the packing's dense size is not its total's"));
    }
    if packing.log_dense_size() > ZK_MASK_MAX_VARS {
        return Err(invalid("the reduction is wider than the jagged mask"));
    }
    let (z_star, w_at_z, final_claim) = crate::jagged_sumcheck::verify_jagged_reduction_zk(
        &bundle.reduction,
        &packing,
        r_row_per_chip,
        opened_main,
        &z_col,
        z_row,
        challenger,
    )
    .ok_or_else(|| invalid("the masked jagged reduction"))?;
    zk_stage_dump("reduction_out", alloc::format!(
        "{{\"z_col\":{},\"rho\":{},\"z_star\":{},\"w_at_z\":{},\"final_claim\":{}}}",
        zk_efs_json(&z_col), zk_ef_json(&rho), zk_efs_json(&z_star), zk_ef_json(&w_at_z), zk_ef_json(&final_claim)
    ));
    zk_stage_mark("jagged_eval");
    let z_star_rev: Vec<InnerChallenge> = z_star.iter().rev().copied().collect();
    crate::jagged_eval_sumcheck::verify_jagged_evaluation_full(
        &bundle.jagged_eval,
        &packing.offsets,
        z_row,
        &z_col,
        &z_star_rev,
        w_at_z,
        challenger,
    )
    .map_err(ZkJaggedRejection::Invalid)?;

    let lsh = bundle.commit.log_stacking_height as usize;
    let total_stripes: usize = preceding_rounds.iter().map(|(_, a)| a >> lsh).sum::<usize>()
        + (bundle.commit.area >> lsh);
    let target_dim = lsh + total_stripes.max(1).next_power_of_two().trailing_zeros() as usize;
    if z_star.len() != target_dim {
        return Err(invalid("the reduction's point is not the opening's"));
    }
    let mut commitments: Vec<_> = preceding_rounds.iter().map(|(c, _)| c.clone()).collect();
    commitments.push(bundle.commit.original_commitment.clone());
    let mut areas: Vec<usize> = preceding_rounds.iter().map(|(_, a)| *a).collect();
    areas.push(bundle.commit.area);
    zk_stage_mark("whir");
    zk_stage_dump("whir_in", alloc::format!(
        "{{\"z_star\":{},\"areas\":{:?},\"rho\":{},\"w_at_z\":{},\"final_claim\":{},\"jagged_offset\":{},\"blind_offset\":{}}}",
        zk_efs_json(&z_star), areas, zk_ef_json(&rho), zk_ef_json(&w_at_z), zk_ef_json(&final_claim), layout.jagged, layout.end
    ));
    ZK_WHIR_CAPTURE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(slot) = c.as_mut() {
            if slot.is_none() {
                *slot = Some(alloc::boxed::Box::new(ZkWhirCapture::<Challenger, MT> {
                    mmcs: mmcs.clone(),
                    config: config.clone(),
                    log_stacking_height: bundle.commit.log_stacking_height,
                    commitments: commitments.clone(),
                    areas: areas.clone(),
                    point: z_star.clone(),
                    proof: bundle.whir_proof.clone(),
                    shard_claims: shard_claims.to_vec(),
                    jagged: ZkJaggedInput { rho, w_at_z, jagged_offset: layout.jagged, blind_offset: layout.end, final_claim },
                    challenger: challenger.clone(),
                }));
            }
        }
    });
    let whir_result = crate::whir::zk::verify_zk_whir_rounds::<Challenger, MT>(
        mmcs,
        config,
        bundle.commit.log_stacking_height,
        &commitments,
        &areas,
        &z_star,
        &bundle.whir_proof,
        shard_claims,
        ZkJaggedInput {
            rho,
            w_at_z,
            jagged_offset: layout.jagged,
            blind_offset: layout.end,
            final_claim,
        },
        challenger,
    );
    zk_stage_mark("end");
    whir_result
    .map_err(|e| match e {
        crate::whir::error::WhirVerifierError::DegenerateChallenge(why) => {
            ZkJaggedRejection::DegenerateChallenge(why)
        }
        other => ZkJaggedRejection::Invalid(alloc::format!("hiding WHIR opening: {other:?}")),
    })
}
