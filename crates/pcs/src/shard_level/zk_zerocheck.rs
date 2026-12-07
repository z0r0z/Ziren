//! The zk shard's zerocheck: main's univariate-skip zerocheck with the
//! constraint part cut at each chip's constrained height and the messages
//! masked (see [`crate::shard_level::zk`] and [`crate::zk_mask`]).
//!
//! Per chip the summand over the rows `r = 16x + b` is
//!
//! ```text
//!   F(r) = eq(ζ, r)·[r < h]·C(r) + eq(ζ, r)·T(r)
//! ```
//!
//! with `C` the α-folded constraints, `T` the β-batched trace (the GKR
//! openings' batch), `h` the constrained height.  Random rows satisfy no
//! constraint and are excluded by the cut; padding rows past the committed
//! height are zero and excluded too, so no padded-row correction applies.
//!
//! The skip message of a chip is
//!
//! ```text
//!   s(Z) = eq#(ζ_lo, Z)·Σ_x eq(ζ_hi, x)·([x < ⌊h/16⌋]·C_x(Z) + T_x(Z))
//!        + eq(ζ_hi, x_b)·cut_b(Z)·C_{x_b}(Z)
//! ```
//!
//! where `cut_b` interpolates `b ↦ eq(ζ_lo, b)·[b < h mod 16]` on `D` and
//! `x_b = ⌊h/16⌋` is the boundary block.  The full blocks' constraint part
//! vanishes on `D` and is recovered from its quotient by `Z^16 − 1` on two
//! cosets, as on main; the boundary block's `C_{x_b}` does not vanish on `D`
//! (its random rows violate the constraints) and is interpolated from 48
//! points, then multiplied by `cut_b`, which vanishes on its random rows.  The
//! product has degree `15 + 45 = 60`, the skip message's degree.
//!
//! After `r0` the rounds run over the blocks with the constraint part
//! weighted by the cut's post-skip table
//! ([`crate::shard_level::zk::CutWeight::post_skip_table`]): a generic
//! multilinear, so the rounds keep degree 4.  The verifier's final check is
//!
//! ```text
//!   final = Σ_chips λ-RLC [ W̃(z_hi)·C(trace@z*) + eq#(ζ_lo, r0)·eq(ζ_hi, z_hi)·T(trace@z*) ]
//!         + ρ·(g_0(r0) + Σ_i g_i(z_hi_i))
//! ```
//!
//! and the mask term is a cell claim the WHIR opening binds.

use alloc::vec::Vec;

use p3_air::Air;
use p3_challenger::{CanObserve, FieldChallenger};
use p3_field::{BasedVectorSpace, ExtensionField, Field, PrimeCharacteristicRing, TwoAdicField};
use rayon::prelude::*;

use crate::air::MachineAir;
use crate::shard_level::constraint_folder::ShardConstraintFolder;
use crate::shard_level::types::{PartialSumcheckProof, UnivariatePolynomial};
use crate::shard_level::univariate_skip::{
    coeffs_from_domain_values, coset_points, eq_low_bits, lagrange_weights, skip_domain,
    SKIP_BITS, SKIP_POLY_LEN, SKIP_SIZE,
};
use crate::shard_level::zerocheck_poly::{
    eval_air_constraints_at_row, interpolate_univariate_polynomial, partial_lagrange_prefix,
};
use crate::shard_level::zk::CutWeight;
use crate::zk_mask::SkipMask;
use crate::{Challenge, Chip, StarkGenericConfig, Val};

fn poly_mul<EF: Field>(a: &[EF], b: &[EF]) -> Vec<EF> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = alloc::vec![EF::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// One zk chip's rows for the skip message: committed main cells (real rows
/// then random rows), the preprocessed cells (real rows only), the
/// GKR-batch powers.
pub struct ZkSkipChipInput<'a, F: Field, EF: Field, A> {
    pub chip: &'a Chip<F, A>,
    pub main_cells: &'a [F],
    pub num_main_cols: usize,
    pub prep_cells: Option<&'a [F]>,
    pub num_prep_cols: usize,
    /// Committed main height (real rows plus random rows).
    pub committed: usize,
    /// Preprocessed height (the real rows of a chip with preprocessed
    /// columns).
    pub prep_height: usize,
    pub gkr_powers: &'a [EF],
}

impl<F: Field, EF: Field, A> ZkSkipChipInput<'_, F, EF, A> {
    fn main_row(&self, r: usize, out: &mut [F]) {
        let nm = self.num_main_cols;
        if r < self.committed {
            out.copy_from_slice(&self.main_cells[r * nm..r * nm + nm]);
        } else {
            out.iter_mut().for_each(|v| *v = F::ZERO);
        }
    }

    fn prep_row(&self, r: usize, out: &mut [F]) {
        let np = self.num_prep_cols;
        match self.prep_cells {
            Some(p) if r < self.prep_height => out.copy_from_slice(&p[r * np..r * np + np]),
            _ => out.iter_mut().for_each(|v| *v = F::ZERO),
        }
    }
}

/// Block `x`'s rows interpolated at the univariate point with Lagrange
/// weights `w` (`Σ_b w_b·row_{16x+b}`), main and preprocessed.
fn interpolate_block<F: Field, EF: Field, A>(
    input: &ZkSkipChipInput<'_, F, EF, A>,
    x: usize,
    w: &[F; SKIP_SIZE],
    main: &mut [F],
    prep: &mut [F],
    scratch_m: &mut [F],
    scratch_p: &mut [F],
) {
    main.iter_mut().for_each(|v| *v = F::ZERO);
    prep.iter_mut().for_each(|v| *v = F::ZERO);
    for (b, &wb) in w.iter().enumerate() {
        let r = SKIP_SIZE * x + b;
        input.main_row(r, scratch_m);
        for (m, &c) in main.iter_mut().zip(scratch_m.iter()) {
            *m += wb * c;
        }
        input.prep_row(r, scratch_p);
        for (p, &c) in prep.iter_mut().zip(scratch_p.iter()) {
            *p += wb * c;
        }
    }
}

/// One zk chip's skip message `s_c(Z)` ([`SKIP_POLY_LEN`] coefficients), cut
/// at `cut.height`; `zeta` is the GKR point, LSB-first.
pub fn skip_round_poly_zk<F, EF, A>(
    input: &ZkSkipChipInput<'_, F, EF, A>,
    alpha: EF,
    public_values: &[F],
    zeta: &[EF],
    cut: &CutWeight<EF>,
) -> UnivariatePolynomial<EF>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    A: MachineAir<F> + for<'b> Air<ShardConstraintFolder<'b, F, F, EF>> + Sync,
{
    assert!(zeta.len() > SKIP_BITS, "univariate skip needs more than 4 row variables");
    let nm = input.num_main_cols;
    let np = input.num_prep_cols;
    let nblk = input.committed.div_ceil(SKIP_SIZE);
    if nblk == 0 {
        return UnivariatePolynomial { coefficients: alloc::vec![EF::ZERO; SKIP_POLY_LEN] };
    }
    let zeta_hi_be: Vec<EF> = zeta[SKIP_BITS..].iter().rev().copied().collect();
    let eq_hi = partial_lagrange_prefix(&zeta_hi_be, nblk);
    let full = cut.full_blocks().min(nblk);

    let pts = coset_points::<F>();
    let lz_f: Vec<[F; SKIP_SIZE]> = pts.iter().map(|&z| lagrange_weights::<F, F>(z)).collect();
    let gk = input.gkr_powers;

    // The openings part over every committed block; the constraint part over
    // the full blocks, read on the two cosets (it vanishes on D).
    let zero_acc = || ([EF::ZERO; 2 * SKIP_SIZE], [EF::ZERO; SKIP_SIZE]);
    let (a_vals, g_vals) = (0..nblk)
        .into_par_iter()
        .map_init(
            || {
                (
                    alloc::vec![F::ZERO; nm],
                    alloc::vec![F::ZERO; np],
                    alloc::vec![F::ZERO; nm],
                    alloc::vec![F::ZERO; np],
                )
            },
            |(mz, pz, sm, sp), x| {
                let mut a = [EF::ZERO; 2 * SKIP_SIZE];
                let mut g = [EF::ZERO; SKIP_SIZE];
                let eq = eq_hi[x];
                for (b, gb) in g.iter_mut().enumerate() {
                    let r = SKIP_SIZE * x + b;
                    if r >= input.committed && r >= input.prep_height {
                        break;
                    }
                    input.main_row(r, sm);
                    input.prep_row(r, sp);
                    let mut t = EF::ZERO;
                    for (c, power) in gk.iter().enumerate().take(nm) {
                        t += *power * sm[c];
                    }
                    for c in 0..np {
                        t += gk[nm + c] * sp[c];
                    }
                    *gb = t * eq;
                }
                if x < full {
                    for (j, w) in lz_f.iter().enumerate() {
                        interpolate_block(input, x, w, mz, pz, sm, sp);
                        let cz = eval_air_constraints_at_row::<F, F, EF, A>(
                            input.chip,
                            alpha,
                            public_values,
                            pz,
                            mz,
                        );
                        a[j] = cz * eq;
                    }
                }
                (a, g)
            },
        )
        .reduce(zero_acc, |(mut a1, mut g1), (a2, g2)| {
            for (x, y) in a1.iter_mut().zip(a2.iter()) {
                *x += *y;
            }
            for (x, y) in g1.iter_mut().zip(g2.iter()) {
                *x += *y;
            }
            (a1, g1)
        });

    let xs: Vec<EF> = pts.iter().map(|&z| EF::from(z)).collect();
    let qs: Vec<EF> = pts
        .iter()
        .zip(a_vals.iter())
        .map(|(&z, &a)| a * (z.exp_power_of_2(SKIP_BITS) - F::ONE).inverse())
        .collect();
    let q = interpolate_univariate_polynomial(&xs, &qs).coefficients;
    let mut inner = alloc::vec![EF::ZERO; SKIP_SIZE + q.len()];
    for (i, &c) in q.iter().enumerate() {
        inner[i + SKIP_SIZE] += c;
        inner[i] -= c;
    }
    for (i, c) in coeffs_from_domain_values::<F, EF>(&g_vals).into_iter().enumerate() {
        inner[i] += c;
    }
    let eq_sharp_coeffs = coeffs_from_domain_values::<F, EF>(&eq_low_bits(&zeta[..SKIP_BITS]));
    let mut s = poly_mul(&eq_sharp_coeffs, &inner);
    s.resize(SKIP_POLY_LEN.max(s.len()), EF::ZERO);

    // The boundary block: its constraint polynomial interpolated from 48
    // points (D and two cosets), times the cut.
    if let Some(xb) = cut.boundary_block().filter(|&xb| xb < nblk) {
        let dom = skip_domain::<F>();
        let mut pts48: Vec<F> = dom.to_vec();
        pts48.extend_from_slice(&pts);
        let mut mz = alloc::vec![F::ZERO; nm];
        let mut pz = alloc::vec![F::ZERO; np];
        let mut sm = alloc::vec![F::ZERO; nm];
        let mut sp = alloc::vec![F::ZERO; np];
        let ys: Vec<EF> = pts48
            .iter()
            .map(|&z| {
                let w = lagrange_weights::<F, F>(z);
                interpolate_block(input, xb, &w, &mut mz, &mut pz, &mut sm, &mut sp);
                eval_air_constraints_at_row::<F, F, EF, A>(
                    input.chip,
                    alpha,
                    public_values,
                    &pz,
                    &mz,
                )
            })
            .collect();
        let xs48: Vec<EF> = pts48.iter().map(|&z| EF::from(z)).collect();
        let c_b = interpolate_univariate_polynomial(&xs48, &ys).coefficients;
        let cut_coeffs = coeffs_from_domain_values::<F, EF>(&cut.boundary_lo);
        let boundary = poly_mul(&cut_coeffs, &c_b);
        if s.len() < boundary.len() {
            s.resize(boundary.len(), EF::ZERO);
        }
        for (o, &c) in s.iter_mut().zip(boundary.iter()) {
            *o += eq_hi[xb] * c;
        }
    }
    // Prover-side only: the verifier fixes the degree itself (it rejects a
    // skip message of any length but `SKIP_POLY_LEN`), so this guards no
    // verifier input.  A release prover truncates, which is what the tests
    // that prove a violated real row (and see it rejected) rely on.
    debug_assert!(
        s[SKIP_POLY_LEN..].iter().all(|c| c.is_zero()),
        "zk skip message exceeds degree 60: a constraint of degree > 3 or an unsatisfied real row"
    );
    s.truncate(SKIP_POLY_LEN);
    UnivariatePolynomial { coefficients: s }
}

/// The zk shard's zerocheck prover.  Mirrors
/// [`crate::shard_level::zerocheck_prover::prove_shard_zerocheck`] with the
/// cut constraint weights and the mask: `λ` then `ρ` are drawn, the skip
/// message is masked by `ρ·2^m·g_0`, the rounds by the multilinear mask.
///
/// `constrained` and `prep_heights` are per chip, in the chips' order.
/// Returns the proof, the openings at `z*` and `ρ`.
#[allow(clippy::too_many_arguments)]
pub fn prove_shard_zerocheck_zk<SC, A>(
    chips: &[&Chip<Val<SC>, A>],
    preprocessed_traces: &[crate::multilinear::PaddedMle<Val<SC>>],
    public_values: &[Val<SC>],
    alpha: Challenge<SC>,
    gkr_batch_open: Challenge<SC>,
    logup_evaluations: &super::types::LogUpEvaluations<Challenge<SC>>,
    max_log_row_count: usize,
    challenger: &mut SC::Challenger,
    shared_trace_mles: &[crate::multilinear::PaddedMle<Val<SC>>],
    constrained: &[usize],
    mask: &SkipMask<Challenge<SC>>,
) -> (
    PartialSumcheckProof<Challenge<SC>>,
    std::collections::BTreeMap<String, Vec<Challenge<SC>>>,
    Challenge<SC>,
)
where
    SC: StarkGenericConfig,
    A: super::constraint_folder::ShardProvableAir<SC>,
{
    use crate::shard_level::univariate_skip::fold_rows_16;
    use crate::shard_level::zerocheck_poly::{VirtualGeq, ZeroCheckPoly};

    type EF<SC> = Challenge<SC>;
    let lambda: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    let rho: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();

    let zeta: Vec<EF<SC>> = logup_evaluations.point.clone();
    assert_eq!(zeta.len(), max_log_row_count, "the GKR point spans the row cube");
    let num_vars_hi = (max_log_row_count - SKIP_BITS) as u32;

    let mut name_order: Vec<usize> = (0..chips.len()).collect();
    name_order.sort_by(|&i, &j| chips[i].name().cmp(&chips[j].name()));

    struct ChipPrep<'c, F: Field, EF> {
        main_cells: &'c [F],
        main_width: usize,
        prep_cells: Option<&'c [F]>,
        prep_width: usize,
        committed: usize,
        prep_height: usize,
        gkr_powers: Vec<EF>,
        cut: CutWeight<EF>,
    }

    let mut chip_claims: Vec<EF<SC>> = Vec::with_capacity(chips.len());
    let mut preps: Vec<ChipPrep<'_, Val<SC>, EF<SC>>> = Vec::with_capacity(chips.len());
    for &chip_idx in name_order.iter() {
        let chip = chips[chip_idx];
        let pm = &shared_trace_mles[chip_idx];
        let name = chip.name().to_string();
        let opening = logup_evaluations
            .chip_openings
            .get(&name)
            .unwrap_or_else(|| panic!("chip {name} missing from logup_evaluations.chip_openings"));
        let prep_trace = &preprocessed_traces[chip_idx];
        let prep_width = prep_trace.num_polynomials();
        let main_width = pm.num_polynomials();
        let committed = pm.num_real_entries();
        let mut gkr_powers: Vec<EF<SC>> = Vec::with_capacity(main_width + prep_width);
        let mut acc = EF::<SC>::ONE;
        for _ in 0..main_width + prep_width {
            acc *= gkr_batch_open;
            gkr_powers.push(acc);
        }
        let main_full = opening.main_trace_evaluations_full.as_deref().unwrap_or(&[]);
        let prep_full = opening.preprocessed_trace_evaluations_full.as_deref().unwrap_or(&[]);
        chip_claims.push(
            main_full
                .iter()
                .chain(prep_full.iter())
                .zip(gkr_powers.iter())
                .fold(EF::<SC>::ZERO, |acc, (o, p)| acc + *o * *p),
        );
        let main_cells: &[Val<SC>] = match pm.inner().as_ref() {
            Some(mle) => mle.guts().as_slice(),
            None => &[],
        };
        let prep_ref = prep_trace.real_trace_ref();
        let prep_cells: Option<&[Val<SC>]> = prep_ref.map(|pt| pt.values);
        let prep_height = prep_ref.map_or(0, |pt| pt.values.len() / pt.width.max(1));
        preps.push(ChipPrep {
            main_cells,
            main_width,
            prep_cells,
            prep_width,
            committed,
            prep_height,
            gkr_powers,
            cut: CutWeight::new(&zeta, constrained[chip_idx]),
        });
    }

    let skip_polys: Vec<UnivariatePolynomial<EF<SC>>> = name_order
        .iter()
        .zip(preps.iter())
        .map(|(&chip_idx, p)| {
            skip_round_poly_zk::<Val<SC>, EF<SC>, A>(
                &ZkSkipChipInput {
                    chip: chips[chip_idx],
                    main_cells: p.main_cells,
                    num_main_cols: p.main_width,
                    prep_cells: p.prep_cells,
                    num_prep_cols: p.prep_width,
                    committed: p.committed.max(p.prep_height),
                    prep_height: p.prep_height,
                    gkr_powers: &p.gkr_powers,
                },
                alpha,
                public_values,
                &zeta,
                &p.cut,
            )
        })
        .collect();
    let mut skip_msg = alloc::vec![EF::<SC>::ZERO; SKIP_POLY_LEN];
    for sp in &skip_polys {
        for (acc, c) in skip_msg.iter_mut().zip(sp.coefficients.iter()) {
            *acc = *acc * lambda + *c;
        }
    }
    let skip_scale = rho * EF::<SC>::TWO.exp_u64(num_vars_hi as u64);
    for (c, g) in skip_msg.iter_mut().zip(mask.skip.iter()) {
        *c += skip_scale * *g;
    }
    for c in &skip_msg {
        for b in c.as_basis_coefficients_slice() {
            challenger.observe(*b);
        }
    }
    let r0: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    let weights = lagrange_weights::<Val<SC>, EF<SC>>(r0);
    let eq_lo = eq_low_bits(&zeta[..SKIP_BITS]);
    let eq_sharp_r0 =
        eq_lo.iter().zip(weights.iter()).fold(EF::<SC>::ZERO, |a, (&e, &w)| a + e * w);
    let zeta_anchor_hi: Vec<EF<SC>> = zeta[SKIP_BITS..].iter().rev().copied().collect();

    let post_claims: Vec<EF<SC>> = skip_polys.iter().map(|sp| sp.eval_at_point(r0)).collect();
    let zerocheck_polys: Vec<ZeroCheckPoly<Val<SC>, EF<SC>, EF<SC>, A>> = name_order
        .iter()
        .zip(preps)
        .map(|(&chip_idx, p)| {
            let height = p.committed.max(p.prep_height);
            let blocks = height.div_ceil(SKIP_SIZE);
            let main_folded =
                fold_rows_16::<Val<SC>, EF<SC>>(p.main_cells, p.main_width, p.committed, &weights);
            let mut main_folded = main_folded;
            main_folded.resize(blocks * p.main_width, EF::<SC>::ZERO);
            let prep_folded = p.prep_cells.map(|c| {
                let mut f =
                    fold_rows_16::<Val<SC>, EF<SC>>(c, p.prep_width, p.prep_height, &weights);
                f.resize(blocks * p.prep_width, EF::<SC>::ZERO);
                f
            });
            let eq_hi = partial_lagrange_prefix(&zeta_anchor_hi, blocks);
            let table = p.cut.post_skip_table::<Val<SC>>(&eq_hi, eq_sharp_r0, r0, blocks);
            ZeroCheckPoly::<Val<SC>, EF<SC>, EF<SC>, A>::new(
                chips[chip_idx],
                public_values,
                alpha,
                p.gkr_powers,
                zeta_anchor_hi.clone(),
                main_folded,
                p.main_width,
                prep_folded,
                p.prep_width,
                blocks,
                num_vars_hi,
                eq_sharp_r0,
                EF::<SC>::ZERO,
                EF::<SC>::ZERO,
                VirtualGeq::new(0, EF::<SC>::ZERO, EF::<SC>::ZERO, num_vars_hi),
            )
            .folded_rows()
            .with_constraint_weight(table)
        })
        .collect();

    let (mut sumcheck_proof, component_poly_evals) =
        crate::shard_level::sumcheck_poly::reduce_sumcheck_to_evaluation_masked::<
            Val<SC>,
            EF<SC>,
            _,
            SC::Challenger,
        >(
            zerocheck_polys,
            challenger,
            post_claims,
            1,
            lambda,
            Some((&mask.multilinear, rho, mask.skip_at(r0))),
        );
    sumcheck_proof
        .univariate_polys
        .insert(0, UnivariatePolynomial { coefficients: skip_msg });
    sumcheck_proof.claimed_sum =
        chip_claims.iter().fold(EF::<SC>::ZERO, |acc, &c| acc * lambda + c);
    sumcheck_proof.point_and_eval.0.extend(core::iter::repeat_n(r0, SKIP_BITS));
    let mut trace_at_z: std::collections::BTreeMap<String, Vec<EF<SC>>> =
        std::collections::BTreeMap::new();
    for (k, &chip_idx) in name_order.iter().enumerate() {
        trace_at_z.insert(chips[chip_idx].name().to_string(), component_poly_evals[k].clone());
    }
    (sumcheck_proof, trace_at_z, rho)
}

/// The zk shard's zerocheck verifier, the host counterpart of
/// [`prove_shard_zerocheck_zk`]: replays `α, β, λ, ρ`, checks the claimed
/// sum against the GKR openings, the skip message's subgroup sum and every
/// round identity, rejects a zero `ρ` and opening points under which some
/// chip's random rows leave a functional of its real cells in the clear, and
/// returns the cell claim `final − Σ_chips (cut-weighted constraints +
/// openings batch) = ρ·g(r0, z_hi)` for the WHIR opening to bind.
///
/// `constrained` holds every chip's constrained height in the chips' order.
#[allow(clippy::too_many_arguments)]
pub fn verify_zerocheck_zk_host<SC, A>(
    chips: &[&Chip<Val<SC>, A>],
    zerocheck_proof: &PartialSumcheckProof<Challenge<SC>>,
    gkr_evaluations: &super::types::LogUpEvaluations<Challenge<SC>>,
    public_values: &[Val<SC>],
    max_log_row_count: usize,
    challenger: &mut SC::Challenger,
    opened_values: &crate::ShardOpenedValues<Challenge<SC>>,
    constrained: &[usize],
    layout: &crate::zk_mask::ZkCellLayout,
) -> Result<crate::zk_mask::ZkCellClaim<Challenge<SC>>, super::verifier::JaggedShardVerifyError>
where
    SC: StarkGenericConfig,
    A: MachineAir<Val<SC>>
        + for<'b> Air<ShardConstraintFolder<'b, Val<SC>, Challenge<SC>, Challenge<SC>>>,
    Val<SC>: p3_field::PrimeField,
    Challenge<SC>: ExtensionField<Val<SC>> + BasedVectorSpace<Val<SC>> + Copy,
{
    use super::verifier::JaggedShardVerifyError as E;
    use crate::shard_level::constraint_folder::eval_constraints_shard_host;
    use crate::shard_level::univariate_skip::eq_sharp;
    type EF<SC> = Challenge<SC>;

    let alpha: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    let gkr_batch_open: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    let lambda: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    let rho: EF<SC> = challenger.sample_algebra_element::<EF<SC>>();
    if rho == EF::<SC>::ZERO {
        return Err(E::DegenerateChallenge("the zerocheck mask challenge is zero".into()));
    }
    if max_log_row_count <= SKIP_BITS {
        return Err(E::Zerocheck(alloc::format!(
            "max_log_row_count {max_log_row_count} leaves no row variable past the skip"
        )));
    }
    let n = max_log_row_count;
    if zerocheck_proof.point_and_eval.0.len() != n || gkr_evaluations.point.len() != n {
        return Err(E::Zerocheck("zerocheck or GKR point dimension".into()));
    }
    if constrained.len() != chips.len() || opened_values.chips.len() != chips.len() {
        return Err(E::Zerocheck("one constrained height and opening per chip".into()));
    }

    let max_elements = chips
        .iter()
        .map(|chip| {
            <A as p3_air::BaseAir<Val<SC>>>::width(&chip.air)
                + <A as p3_air::BaseAir<Val<SC>>>::preprocessed_width(&chip.air)
        })
        .max()
        .unwrap_or(0);
    let mut beta_powers: Vec<EF<SC>> = Vec::with_capacity(max_elements);
    let mut acc = EF::<SC>::ONE;
    for _ in 0..max_elements {
        acc *= gkr_batch_open;
        beta_powers.push(acc);
    }
    let claimed: EF<SC> = gkr_evaluations
        .chip_openings
        .values()
        .map(|chip_evaluation| {
            let main_full = chip_evaluation.main_trace_evaluations_full.as_deref().unwrap_or(&[]);
            let prep_full =
                chip_evaluation.preprocessed_trace_evaluations_full.as_deref().unwrap_or(&[]);
            main_full
                .iter()
                .copied()
                .chain(prep_full.iter().copied())
                .zip(beta_powers.iter().copied())
                .fold(EF::<SC>::ZERO, |a, (o, p)| a + o * p)
        })
        .fold(EF::<SC>::ZERO, |acc, m| acc * lambda + m);
    if zerocheck_proof.claimed_sum != claimed {
        return Err(E::Zerocheck(
            "GKR sum-modification identity failed (claimed_sum != lambda-RLC(GKR openings))"
                .into(),
        ));
    }

    super::verifier::verify_zerocheck_skip_sumcheck_host::<Val<SC>, EF<SC>, SC::Challenger>(
        zerocheck_proof,
        challenger,
        n,
    )
    .map_err(|e| match e {
        E::LogupGkr(msg) => E::Zerocheck(msg),
        other => other,
    })?;

    let z_star = &zerocheck_proof.point_and_eval.0;
    let zeta = &gkr_evaluations.point;
    let r0 = z_star[n - 1];
    let z_hi = &z_star[..n - SKIP_BITS];
    let zeta_hi_be: Vec<EF<SC>> = zeta[SKIP_BITS..].iter().rev().copied().collect();
    let eq_sharp_r0 = eq_sharp::<Val<SC>, EF<SC>>(&zeta[..SKIP_BITS], r0);
    let openings_eq = eq_sharp_r0
        * zeta_hi_be
            .iter()
            .zip(z_hi.iter())
            .fold(EF::<SC>::ONE, |a, (&x, &y)| a * (x * y + (EF::<SC>::ONE - x) * (EF::<SC>::ONE - y)));

    let random_rows = crate::shard_level::zk::zk_random_rows::<Val<SC>, EF<SC>>();
    let mut rlc_eval = EF::<SC>::ZERO;
    for ((chip, opening), &h) in chips.iter().zip(opened_values.chips.iter()).zip(constrained) {
        if !opening.main.local.is_empty() {
            if h + random_rows > 1usize << n {
                return Err(E::Zerocheck(alloc::format!(
                    "chip {}: its random rows do not fit the row cube",
                    chip.name()
                )));
            }
            if !crate::shard_level::zk::random_rows_hide::<Val<SC>, EF<SC>>(zeta, z_star, h) {
                return Err(E::DegenerateChallenge(alloc::format!(
                    "chip {}: the random rows' weight matrix at its two opening points has rank \
                     below {}",
                    chip.name(),
                    random_rows
                )));
            }
        }
        let ce = eval_constraints_shard_host::<Val<SC>, EF<SC>, A>(
            chip,
            opening,
            alpha,
            public_values,
        );
        let batch: EF<SC> = opening
            .main
            .local
            .iter()
            .chain(opening.preprocessed.local.iter())
            .copied()
            .zip(beta_powers.iter().copied())
            .fold(EF::<SC>::ZERO, |acc, (o, p)| acc + o * p);
        let cut = CutWeight::new(zeta, h);
        let weight = cut.eval_at::<Val<SC>>(&zeta_hi_be, z_hi, eq_sharp_r0, r0);
        rlc_eval = rlc_eval * lambda + weight * ce + openings_eq * batch;
    }

    crate::shard_level::prover::observe_zerocheck_openings::<
        Val<SC>,
        EF<SC>,
        SC::Challenger,
        _,
    >(
        challenger,
        chips.len(),
        opened_values
            .chips
            .iter()
            .map(|c| (c.preprocessed.local.as_slice(), c.main.local.as_slice())),
    );

    Ok(crate::zk_mask::ZkCellClaim {
        value: zerocheck_proof.point_and_eval.1 - rlc_eval,
        weights: crate::zk_mask::skip_mask_claim_weights::<Val<SC>, EF<SC>>(
            layout.zerocheck_skip,
            layout.zerocheck,
            r0,
            z_hi,
            rho,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::air::{AirLookup, BaseAirBuilder, LookupScope};
    use crate::lookup::LookupKind;
    use crate::shard_level::test_machine::{MockProgram, MockRecord};
    use crate::shard_level::univariate_skip::sum_over_domain;
    use p3_air::{BaseAir, WindowAccess};
    use p3_field::extension::QuinticTrinomialExtensionField;
    use p3_koala_bear::KoalaBear;
    use rand::{Rng, SeedableRng};

    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;

    fn rand_ef(rng: &mut impl Rng) -> EF {
        EF::from_basis_coefficients_iter((0..5).map(|_| F::from_u32(rng.gen::<u32>() % 0x7f00_0001)))
            .unwrap()
    }

    /// `(x − 1)(x − 2)(x − 3) = 0` and `y = x²`: the zero row violates the
    /// first, and a random row violates both.
    #[derive(Clone)]
    struct CubicAir;
    impl<T> BaseAir<T> for CubicAir {
        fn width(&self) -> usize {
            2
        }
    }
    impl<AB: BaseAirBuilder> Air<AB> for CubicAir {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let row = main.current_slice();
            let x: AB::Expr = row[0].into();
            let y: AB::Expr = row[1].into();
            let one = AB::Expr::ONE;
            let two = one.clone() + one.clone();
            let three = two.clone() + one.clone();
            builder.assert_zero((x.clone() - one) * (x.clone() - two) * (x.clone() - three));
            builder.assert_zero(y - x.clone() * x.clone());
            builder
                .send(AirLookup::new(vec![x], AB::Expr::ONE, LookupKind::Byte), LookupScope::Local);
        }
    }
    impl MachineAir<F> for CubicAir {
        type Record = MockRecord;
        type Program = MockProgram;
        type Error = std::convert::Infallible;
        fn name(&self) -> String {
            "Cubic".to_string()
        }
        fn generate_trace(
            &self,
            _input: &MockRecord,
            _output: &mut MockRecord,
        ) -> Result<p3_matrix::dense::RowMajorMatrix<F>, Self::Error> {
            unreachable!("not used by this test")
        }
        fn included(&self, _shard: &MockRecord) -> bool {
            true
        }
    }

    fn eq_row(zeta: &[EF], r: usize) -> EF {
        zeta.iter()
            .enumerate()
            .map(|(i, &z)| if (r >> i) & 1 == 1 { z } else { EF::ONE - z })
            .product()
    }

    /// The zk skip message against its definition, for constrained heights
    /// on and off the 16-row blocks, with ten random rows that violate every
    /// constraint: (a) at a random point it is
    /// `Σ_x eq(ζ_hi, x)·(cut_x(z)·C_x(z) + eq#(ζ_lo, z)·T_x(z))`; (b) its sum
    /// over the subgroup is the cut multilinear claim
    /// `Σ_r eq(ζ, r)·([r < h]·C_r + T_r)`, which the real rows reduce to the
    /// openings' batch.  (An unsatisfied real row is caught by the rounds
    /// after the skip and the final check, not by the subgroup sum: see the
    /// shard-level tests.)
    #[test]
    fn zk_skip_round_poly_matches_its_definition() {
        const N: usize = 7;
        const W: usize = 2;
        const R: usize = 10;
        let mut rng = rand::rngs::StdRng::seed_from_u64(41);
        for h in [37usize, 48, 21, 64] {
            let committed = h + R;
            let mut cells = Vec::with_capacity(committed * W);
            for _ in 0..h {
                let x = F::from_u32(1 + rng.gen::<u32>() % 3);
                cells.extend([x, x * x]);
            }
            for _ in 0..R * W {
                cells.push(F::from_u32(rng.gen::<u32>() % 0x7f00_0001));
            }
            let chip = Chip::new(CubicAir);
            let pv: Vec<F> = Vec::new();
            let alpha = rand_ef(&mut rng);
            let beta = rand_ef(&mut rng);
            let gkr_powers = [beta, beta * beta];
            let zeta: Vec<EF> = (0..N).map(|_| rand_ef(&mut rng)).collect();
            let cut = CutWeight::new(&zeta, h);
            let skip = |cells: &[F]| {
                skip_round_poly_zk::<F, EF, CubicAir>(
                    &ZkSkipChipInput {
                        chip: &chip,
                        main_cells: cells,
                        num_main_cols: W,
                        prep_cells: None,
                        num_prep_cols: 0,
                        committed,
                        prep_height: 0,
                        gkr_powers: &gkr_powers,
                    },
                    alpha,
                    &pv,
                    &zeta,
                    &cut,
                )
            };
            let s = skip(&cells);
            let cell = |cells: &[F], r: usize, c: usize| -> EF {
                if r < committed {
                    EF::from(cells[r * W + c])
                } else {
                    EF::ZERO
                }
            };
            let constraints = |row: &[EF]| -> EF {
                eval_air_constraints_at_row::<F, EF, EF, CubicAir>(&chip, alpha, &pv, &[], row)
            };
            let batch = |row: &[EF]| -> EF { row[0] * gkr_powers[0] + row[1] * gkr_powers[1] };

            // (a)
            let z = rand_ef(&mut rng);
            let l = lagrange_weights::<F, EF>(z);
            let eq_lo = eq_low_bits(&zeta[..SKIP_BITS]);
            let eq_sharp_z: EF = eq_lo.iter().zip(l.iter()).map(|(&a, &b)| a * b).sum();
            let mut expected = EF::ZERO;
            for x in 0..(1usize << (N - SKIP_BITS)) {
                let eq_hi: EF = zeta[SKIP_BITS..]
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| if (x >> j) & 1 == 1 { v } else { EF::ONE - v })
                    .product();
                let row: Vec<EF> = (0..W)
                    .map(|c| (0..SKIP_SIZE).map(|b| l[b] * cell(&cells, SKIP_SIZE * x + b, c)).sum())
                    .collect();
                let t: EF = (0..SKIP_SIZE)
                    .map(|b| {
                        let r = SKIP_SIZE * x + b;
                        l[b] * batch(&[cell(&cells, r, 0), cell(&cells, r, 1)])
                    })
                    .sum();
                let cut_x: EF = (0..SKIP_SIZE)
                    .filter(|&b| SKIP_SIZE * x + b < h)
                    .map(|b| eq_lo[b] * l[b])
                    .sum();
                expected += eq_hi * (cut_x * constraints(&row) + eq_sharp_z * t);
            }
            assert_eq!(s.eval_at_point(z), expected, "h {h}: s(z) differs from its definition");

            // (b)
            let mut claim = EF::ZERO;
            let mut openings = EF::ZERO;
            for r in 0..(1usize << N) {
                let row = [cell(&cells, r, 0), cell(&cells, r, 1)];
                let cut_r = if r < h { constraints(&row) } else { EF::ZERO };
                claim += eq_row(&zeta, r) * (cut_r + batch(&row));
                openings += eq_row(&zeta, r) * batch(&row);
            }
            assert_eq!(sum_over_domain(&s.coefficients), claim, "h {h}: the subgroup sum");
            assert_eq!(claim, openings, "h {h}: real rows satisfy the AIR");

        }
    }
}
