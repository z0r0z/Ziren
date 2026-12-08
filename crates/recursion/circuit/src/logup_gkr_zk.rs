//! In-circuit masked LogUp-GKR of a zk shard (feature-independent circuit code): the recursion-circuit twin of
//! [`zkm_pcs::shard_level::row_gkr::zk::verify_logup_gkr_zk_host`], line for line.
//!
//! The circuit replays the transcript (grinding witness, `α`, `β` seed, the hidden two-fraction output, then per round
//! `λ`, `ρ`, the degree-[`GKR_MASK_DEGREE`] sumcheck, the four masked child values and the line), checks every relation
//! the host checks, rebuilds the leaves from the chips' lookups at the reduced point, and returns the claims on the zk
//! mask region that the zk WHIR opening must bind, in the host's order: one per round, then the leaf numerator and
//! the leaf denominator.
//!
//! A claim is returned unexpanded ([`ZkCellClaimVariable`]): `cells` are extension cells `(offset, w)` (the host's
//! `ef_cell_weights(offset, w)`: weight `w·e_l` on base cell `offset + l`) and `mask` is `(offset, ρ, point)`, the host's
//! `mask_claim_weights(offset, GKR_MASK_DEGREE, point, ρ)`. The expansion is linear and public, so the opening can
//! weigh the cells without the claim ever listing them (see [`expand_claim_host`] for the host-side expansion).
//!
//! Shape (round count, variables per round, polynomial degree, chip openings, heights) is fixed by the verifying key
//! and checked when the circuit is built (a proof of another shape has no circuit). Every value-dependent check is a
//! circuit constraint.

use p3_field::{Field, PrimeCharacteristicRing};
use zkm_pcs::air::MachineAir;
use zkm_pcs::zk_mask::{ZkCellLayout, GKR_MASK_DEGREE, LAYER_MASK_CELLS};
use zkm_pcs::MachineChip;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt, SymbolicExt};

use crate::challenger::FieldChallengerVariable;
use crate::logup_gkr::{
    evaluate_mle_ext, observe_ext_element, observe_ext_slice,
    observe_length_prefixed_ext_slice, partial_lagrange_symbolic,
};
use crate::logup_proof::LogupGkrProof;
use crate::{CircuitConfig, KoalaBearFriParametersVariable};

type Sym<C> = SymbolicExt<<C as zkm_recursion_compiler::ir::Config>::F, <C as zkm_recursion_compiler::ir::Config>::EF>;

/// One claim on the zk mask region: `Σ_{(o, w) ∈ cells} Σ_l (w·e_l)·cell[o + l] + ρ·g(point) = value`, with `g` the
/// degree-[`GKR_MASK_DEGREE`] Libra mask whose cells start at the mask offset.
#[derive(Clone)]
pub struct ZkCellClaimVariable<C: zkm_recursion_compiler::ir::Config> {
    pub value: Ext<C::F, C::EF>,
    pub cells: Vec<(usize, Ext<C::F, C::EF>)>,
    /// `(offset, degree, ρ, point)`: the degree is explicit (GKR uses [`GKR_MASK_DEGREE`], zerocheck 4).
    pub mask: Option<(usize, usize, Ext<C::F, C::EF>, Vec<Ext<C::F, C::EF>>)>,
}

/// `CellAffine` of the host, over unexpanded extension cells.
#[derive(Clone)]
struct Affine<C: CircuitConfig> {
    constant: Sym<C>,
    cells: Vec<(usize, Sym<C>)>,
}

impl<C: CircuitConfig> Affine<C> {
    fn zero() -> Self {
        Self { constant: Sym::<C>::ZERO, cells: Vec::new() }
    }
    fn scaled(&self, s: Sym<C>) -> Self {
        Self { constant: self.constant * s, cells: self.cells.iter().map(|&(o, w)| (o, w * s)).collect() }
    }
    fn add(&mut self, other: &Self) {
        self.constant += other.constant;
        self.cells.extend(other.cells.iter().copied());
    }
}

/// The host's `num_interaction_variables`: `log2` of the interaction count rounded up to a power of two.
pub fn num_interaction_variables<SC, A>(chips: &[&MachineChip<SC, A>]) -> usize
where
    SC: zkm_pcs::StarkGenericConfig,
    A: MachineAir<SC::Val>,
{
    let total: usize = chips.iter().map(|c| c.sends().len() + c.receives().len()).sum();
    total.max(1).next_power_of_two().trailing_zeros() as usize
}

/// `height_bits(h, n)` of the host: big-endian bits of `h` as constants.
fn height_bits<C: CircuitConfig>(h: usize, n: usize) -> Vec<Sym<C>> {
    (0..n)
        .map(|i| {
            let shift = n - 1 - i;
            let bit = if shift < usize::BITS as usize { (h >> shift) & 1 } else { 0 };
            if bit == 1 {
                Sym::<C>::ONE
            } else {
                Sym::<C>::ZERO
            }
        })
        .collect()
}

/// Verify the masked LogUp-GKR of a zk shard in-circuit; see the module documentation.
///
/// * `degree_bits[i]`: chip `i`'s opened height bits (`quotient[0]`, `max_log_row_count + 1` values), which the caller
///   has bound to the observed height (the host's `height_bits(h, L+1)` check).
/// * `constrained_heights[i]`: chip `i`'s constrained height (fixed by the shape).
/// * `machine_has_pv_buses` must be false (a zk shrink machine has no public-value buses; the host would compare the
///   output sum with the public-values digest).
#[allow(clippy::too_many_arguments)]
pub fn verify_logup_gkr_zk<C, SC, A, FC>(
    builder: &mut Builder<C>,
    proof: &LogupGkrProof<Felt<C::F>, Ext<C::F, C::EF>>,
    chips: &[&MachineChip<SC, A>],
    degree_bits: &[Vec<Ext<C::F, C::EF>>],
    constrained_heights: &[usize],
    layout: &ZkCellLayout,
    max_log_row_count: usize,
    beta_seed_dim: usize,
    machine_has_pv_buses: bool,
    grinding_bits: usize,
    challenger: &mut FC,
) -> Vec<ZkCellClaimVariable<C>>
where
    C: CircuitConfig<F = SC::Val>,
    SC: KoalaBearFriParametersVariable<C>,
    A: MachineAir<C::F>,
    FC: FieldChallengerVariable<C, C::Bit>,
{
    assert!(!machine_has_pv_buses, "the zk LogUp-GKR circuit supports machines without public-value buses");
    let dim = layout.dim;
    let i_vars = num_interaction_variables::<SC, A>(chips);
    assert!(i_vars > 0, "the zk LogUp-GKR needs an interaction variable");
    assert_eq!(
        layout.gkr.iter().map(|r| r.variables).collect::<Vec<_>>(),
        ZkCellLayout::gkr_round_variables(max_log_row_count, i_vars),
        "the mask layout's rounds are not the shard's"
    );
    let numerator = &proof.circuit_output.numerator;
    let denominator = &proof.circuit_output.denominator;
    assert!(numerator.len() == 2 && denominator.len() == 2, "a zk circuit output has two fractions");
    assert_eq!(proof.round_proofs.len(), layout.gkr.len(), "GKR round count");
    assert_eq!(degree_bits.len(), chips.len(), "one degree point per chip");
    assert_eq!(constrained_heights.len(), chips.len(), "one constrained height per chip");
    assert_eq!(proof.logup_evaluations.chip_openings.len(), chips.len(), "one LogUp opening per chip");

    // The key's grinding bits; at zero bits the witness must be zero (as native and the WHIR circuit).
    if grinding_bits == 0 {
        builder.assert_felt_eq(proof.witness, C::F::ZERO);
    } else {
        challenger.gkr_check_witness(builder, grinding_bits, proof.witness);
    }
    let alpha = challenger.sample_ext(builder);
    let beta_seed: Vec<Ext<C::F, C::EF>> = (0..beta_seed_dim).map(|_| challenger.sample_ext(builder)).collect();
    let beta_sym: Vec<Sym<C>> = beta_seed.iter().map(|b| (*b).into()).collect();
    let betas: Vec<Sym<C>> = if beta_sym.is_empty() { vec![Sym::<C>::ONE] } else { partial_lagrange_symbolic::<C>(&beta_sym) };

    // the hidden output: nonzero denominators, Σ n/d = 0 (= -pv digest, zero without pv buses)
    for d in denominator.iter() {
        builder.assert_ext_ne(*d, Sym::<C>::ZERO);
    }
    {
        let (n0, n1): (Sym<C>, Sym<C>) = (numerator[0].into(), numerator[1].into());
        let (d0, d1): (Sym<C>, Sym<C>) = (denominator[0].into(), denominator[1].into());
        // n0/d0 + n1/d1 = 0  ⇔  n0·d1 + n1·d0 = 0 since d0·d1 ≠ 0
        builder.assert_ext_eq(n0 * d1 + n1 * d0, Sym::<C>::ZERO);
    }
    observe_ext_slice::<C, FC>(builder, challenger, numerator);
    observe_ext_slice::<C, FC>(builder, challenger, denominator);
    let z0 = challenger.sample_ext(builder);
    let mut point: Vec<Ext<C::F, C::EF>> = vec![z0];
    let mut masked_n: Ext<C::F, C::EF> = evaluate_mle_ext::<C>(builder, numerator, &point);
    let mut masked_d: Ext<C::F, C::EF> = evaluate_mle_ext::<C>(builder, denominator, &point);
    let (mut offset_n, mut offset_d) = (Affine::<C>::zero(), Affine::<C>::zero());
    let mut scale: Sym<C> = Sym::<C>::ONE;
    let mut claims: Vec<ZkCellClaimVariable<C>> = Vec::with_capacity(layout.gkr.len() + 2);
    let one = Sym::<C>::ONE;

    for (k, (round, cells)) in proof.round_proofs.iter().zip(&layout.gkr).enumerate() {
        let m = cells.variables;
        assert_eq!(point.len(), m, "round {k}: point size");
        let sc = &round.sumcheck_proof;
        assert_eq!(sc.univariate_polys.len(), m, "round {k}: sumcheck rounds");
        assert_eq!(sc.point_and_eval.0.len(), m, "round {k}: sumcheck point");
        for poly in &sc.univariate_polys {
            assert_eq!(poly.coefficients.len(), GKR_MASK_DEGREE + 1, "round {k}: message degree");
        }
        let lambda = challenger.sample_ext(builder);
        let rho = challenger.sample_ext(builder);
        builder.assert_ext_ne(rho, Sym::<C>::ZERO);
        let lam: Sym<C> = lambda.into();
        builder.assert_ext_eq(sc.claimed_sum, lam * Sym::<C>::from(masked_n) + Sym::<C>::from(masked_d));
        crate::sumcheck::verify_sumcheck::<C, FC>(builder, challenger, sc);
        let reduced = &sc.point_and_eval.0;
        // the children's offsets must not vanish at the first challenge
        builder.assert_ext_ne(reduced[0], Sym::<C>::ZERO);
        builder.assert_ext_ne(reduced[0], Sym::<C>::ONE);
        let red: Vec<Sym<C>> = reduced.iter().map(|e| (*e).into()).collect();
        let pt: Vec<Sym<C>> = point.iter().map(|e| (*e).into()).collect();
        let eq_val = crate::zerocheck::eq_eval::<C>(&red, &pt);
        let (n0, n1, d0, d1): (Sym<C>, Sym<C>, Sym<C>, Sym<C>) = (
            round.numerator_0.into(),
            round.numerator_1.into(),
            round.denominator_0.into(),
            round.denominator_1.into(),
        );
        let combination = lam * (n0 * d1 + n1 * d0) + d0 * d1;
        let residue = Sym::<C>::from(sc.point_and_eval.1) - scale * eq_val * combination;
        // κ = (λ·E_N + E_D)/2^m; the round's claim: residue − κ.constant = κ.cells + ρ·g(reduced)
        let inv_2m: C::F = C::F::TWO.exp_u64(m as u64).inverse();
        let mut kappa = offset_n.scaled(lam);
        kappa.add(&offset_d);
        let kappa = kappa.scaled(Sym::<C>::from(inv_2m));
        let value: Ext<C::F, C::EF> = builder.eval(residue - kappa.constant);
        let claim_cells = kappa.cells.iter().map(|&(o, w)| (o, builder.eval(w))).collect();
        claims.push(ZkCellClaimVariable { value, cells: claim_cells, mask: Some((cells.sumcheck, GKR_MASK_DEGREE, rho, reduced.clone())) });

        for v in [round.numerator_0, round.numerator_1, round.denominator_0, round.denominator_1] {
            observe_ext_element::<C, FC>(builder, challenger, v);
        }
        let line = challenger.sample_ext(builder);
        let ln: Sym<C> = line.into();
        let z: Sym<C> = red[0] * (one - red[0]);
        let z_e: Ext<C::F, C::EF> = builder.eval(z);
        let zl: Ext<C::F, C::EF> = builder.eval(z * ln);
        let layer = |j: usize| cells.layer + j * dim;
        debug_assert_eq!(LAYER_MASK_CELLS, 4);
        offset_n = Affine { constant: Sym::<C>::ZERO, cells: vec![(layer(0), z_e.into()), (layer(1), zl.into())] };
        offset_d = Affine { constant: Sym::<C>::ZERO, cells: vec![(layer(2), z_e.into()), (layer(3), zl.into())] };
        masked_n = builder.eval(n0 + (n1 - n0) * ln);
        masked_d = builder.eval(d0 + (d1 - d0) * ln);
        scale = Sym::<C>::ONE;
        // next point: the mini rounds append the line, the last mini round re-orders to (z_c, z_h), the layer rounds
        // insert the line at the row position
        let mut next = reduced.clone();
        if k < i_vars + 1 {
            next.push(line);
            if k == i_vars {
                let z_h = next[0];
                let mut real = next[1..=i_vars].to_vec();
                real.push(z_h);
                next = real;
            }
        } else {
            next.insert(i_vars, line);
        }
        point = next;
        if k == i_vars {
            // the virtual slice at (z_h, z_c) times z_s, z_s = line
            let (z_h, z_c) = (red[0], &red[1..]);
            let rest: Sym<C> = z_c[1..].iter().fold(one, |acc, &z| acc * (one - z));
            let eq0 = (one - z_c[0]) * rest;
            let eq1 = z_c[0] * rest;
            let v = |j: usize| layout.virtual_leaves + j * dim;
            let vn = Affine::<C> { constant: Sym::<C>::ZERO, cells: vec![(v(0), eq0 * (one - z_h - z_h))] };
            let vd = Affine::<C> {
                constant: one - eq1,
                cells: vec![(v(1), eq1 * (one - z_h)), (v(2), eq1 * z_h)],
            };
            offset_n.add(&vn.scaled(ln));
            offset_d.add(&vd.scaled(ln));
            scale = one - ln;
        }
    }

    let (leaf_n, leaf_d) = reconstruct_zk_leaves::<C, SC, A>(
        builder,
        chips,
        proof,
        degree_bits,
        &point,
        i_vars,
        max_log_row_count,
        alpha,
        &betas,
        constrained_heights,
    );
    for (offset, masked, leaf) in [(&offset_n, masked_n, leaf_n), (&offset_d, masked_d, leaf_d)] {
        let value: Ext<C::F, C::EF> = builder.eval(Sym::<C>::from(masked) - leaf - offset.constant);
        let cells = offset.cells.iter().map(|&(o, w)| (o, builder.eval(w))).collect();
        claims.push(ZkCellClaimVariable { value, cells, mask: None });
    }

    let num_chips: Felt<C::F> = builder.constant(C::F::from_canonical_usize(chips.len()));
    challenger.observe(builder, num_chips);
    for opening in proof.logup_evaluations.chip_openings.values() {
        observe_length_prefixed_ext_slice::<C, FC>(
            builder,
            challenger,
            opening.preprocessed_trace_evaluations_full.as_deref().unwrap_or(&[]),
        );
        observe_length_prefixed_ext_slice::<C, FC>(
            builder,
            challenger,
            opening.main_trace_evaluations_full.as_deref().unwrap_or(&[]),
        );
    }
    claims
}

/// The host's `reconstruct_zk_leaves`: every chip's lookups at its openings, numerators cut at the constrained height,
/// denominators set to one past the committed height, packed along the interaction axis and read at the point's
/// interaction coordinates.
#[allow(clippy::too_many_arguments)]
fn reconstruct_zk_leaves<C, SC, A>(
    builder: &mut Builder<C>,
    chips: &[&MachineChip<SC, A>],
    proof: &LogupGkrProof<Felt<C::F>, Ext<C::F, C::EF>>,
    degree_bits: &[Vec<Ext<C::F, C::EF>>],
    eval_point: &[Ext<C::F, C::EF>],
    i_vars: usize,
    max_log_row_count: usize,
    alpha: Ext<C::F, C::EF>,
    betas: &[Sym<C>],
    constrained_heights: &[usize],
) -> (Sym<C>, Sym<C>)
where
    C: CircuitConfig<F = SC::Val>,
    SC: KoalaBearFriParametersVariable<C>,
    A: MachineAir<C::F>,
{
    assert_eq!(eval_point.len(), i_vars + max_log_row_count, "reconstruction: reduced point");
    let (interaction_point, trace_point) = eval_point.split_at(i_vars);
    let evals = &proof.logup_evaluations;
    assert_eq!(evals.point.len(), trace_point.len(), "reconstruction: logup_evaluations.point");
    for (claimed, expected) in evals.point.iter().zip(trace_point) {
        builder.assert_ext_eq(*claimed, *expected);
    }
    let mut point_extended: Vec<Sym<C>> = Vec::with_capacity(max_log_row_count + 1);
    point_extended.push(Sym::<C>::ZERO);
    point_extended.extend(trace_point.iter().rev().map(|p| Sym::<C>::from(*p)));
    let alpha_sym: Sym<C> = alpha.into();
    let zero: Ext<C::F, C::EF> = builder.constant(C::EF::ZERO);
    let mut numerators: Vec<Sym<C>> = Vec::new();
    let mut denominators: Vec<Sym<C>> = Vec::new();
    for ((chip, degree), &constrained) in chips.iter().zip(degree_bits).zip(constrained_heights) {
        let name = chip.name();
        assert_eq!(degree.len(), point_extended.len(), "reconstruction: chip '{name}' degree bits");
        let degree_sym: Vec<Sym<C>> = degree.iter().map(|d| (*d).into()).collect();
        let geq_committed = crate::zerocheck::full_geq::<C>(&degree_sym, &point_extended);
        let geq_constrained =
            crate::zerocheck::full_geq::<C>(&height_bits::<C>(constrained, max_log_row_count + 1), &point_extended);
        let geq_committed: Ext<C::F, C::EF> = builder.eval(geq_committed);
        let geq_constrained: Ext<C::F, C::EF> = builder.eval(geq_constrained);
        let opening = evals.chip_openings.get(name.as_str()).unwrap_or_else(|| panic!("no opening for chip '{name}'"));
        let main: &[Ext<C::F, C::EF>] = opening.main_trace_evaluations_full.as_deref().unwrap_or(&[]);
        let prep: Option<&[Ext<C::F, C::EF>]> = opening.preprocessed_trace_evaluations_full.as_deref();
        let padding_main = vec![zero; main.len()];
        let padding_prep: Option<Vec<Ext<C::F, C::EF>>> = prep.map(|p| vec![zero; p.len()]);
        for (lookup, is_send) in chip.sends().iter().map(|s| (s, true)).chain(chip.receives().iter().map(|r| (r, false))) {
            assert!(
                zkm_pcs::shard_level::zk::multiplicity_is_constant_on_main(lookup) && !lookup.is_global(),
                "chip '{name}': a zk shard's lookups are local with multiplicities that ignore the main columns"
            );
            assert!(betas.len() > lookup.values.len(), "chip '{name}': a lookup wider than the β table");
            let (real_n, real_d) = lookup.eval::<Sym<C>, Ext<C::F, C::EF>>(prep, main, alpha_sym, betas);
            let (pad_n, pad_d) =
                lookup.eval::<Sym<C>, Ext<C::F, C::EF>>(padding_prep.as_deref(), &padding_main, alpha_sym, betas);
            let n = real_n - pad_n * Sym::<C>::from(geq_constrained);
            let d = real_d + (Sym::<C>::ONE - pad_d) * Sym::<C>::from(geq_committed);
            numerators.push(if is_send { n } else { -n });
            denominators.push(d);
        }
    }
    let width = 1usize << interaction_point.len();
    assert!(numerators.len() <= width, "reconstruction: the interaction axis is too narrow");
    numerators.resize(width, Sym::<C>::ZERO);
    denominators.resize(width, Sym::<C>::ONE);
    let nums: Vec<Ext<C::F, C::EF>> = numerators.into_iter().map(|x| builder.eval(x)).collect();
    let dens: Vec<Ext<C::F, C::EF>> = denominators.into_iter().map(|x| builder.eval(x)).collect();
    (
        evaluate_mle_ext::<C>(builder, &nums, interaction_point).into(),
        evaluate_mle_ext::<C>(builder, &dens, interaction_point).into(),
    )
}

/// The host-side expansion of a claim's unexpanded weights into the host `ZkCellClaim` weights (in the host's order),
/// for tests: `ef_cell_weights` per cell, then `mask_claim_weights`.
pub fn expand_claim_host<F, EF>(
    cells: &[(usize, EF)],
    mask: Option<(usize, usize, EF, &[EF])>,
) -> Vec<(usize, EF)>
where
    F: Field,
    EF: p3_field::ExtensionField<F>,
{
    let mut out: Vec<(usize, EF)> = cells.iter().flat_map(|&(o, w)| zkm_pcs::zk_mask::ef_cell_weights::<F, EF>(o, w)).collect();
    if let Some((offset, degree, rho, point)) = mask {
        out.extend(zkm_pcs::zk_mask::mask_claim_weights::<F, EF>(offset, degree, point, rho));
    }
    out
}
