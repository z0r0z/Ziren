//! In-circuit jagged opening of a zk shard up to the hiding WHIR opening: the recursion-circuit twin of the host's
//! [`zkm_pcs::jagged_zk::verify_jagged_inner_zk`] (column batching, the cross-bind, `ρ_J`, the masked reduction,
//! [`zkm_pcs::jagged_eval_sumcheck::verify_jagged_evaluation_full`]), line for line.
//!
//! The packing (chip infos, offsets, total, dense size, stacking height) is fixed by the verifying key and checked
//! when the circuit is built: a proof of another packing has no circuit. Every value-dependent check is a constraint.
//!
//! `w(z*)` is the jagged-eval sumcheck's claimed sum. The host also computes it in closed form
//! (`full_jagged_evaluation`) and requires the claimed sum to equal it; here the sumcheck and its closing identity
//! (the branching program times the column eq-sum at the sumcheck's point) prove the claimed sum is that closed form,
//! up to the sumcheck's soundness error (degree 2 over `2·(⌈log₂ total⌉ + 1)` rounds against `|EF| = p⁵`).

use p3_field::{Field, PrimeCharacteristicRing, TwoAdicField};
use zkm_pcs::shard_level::univariate_skip::SKIP_BITS;
use zkm_pcs::zk_mask::ZK_MASK_MAX_VARS;
use zkm_recursion_compiler::ir::{Builder, Ext, SymbolicExt};

use crate::challenger::FieldChallengerVariable;
use crate::logup_gkr::observe_ext_element;
use crate::partial_sumcheck::PartialSumcheckProof;
use crate::CircuitConfig;

type Sym<C> = SymbolicExt<<C as zkm_recursion_compiler::ir::Config>::F, <C as zkm_recursion_compiler::ir::Config>::EF>;

/// The packing of a zk shard's jagged opening, fixed by its verifying key.
#[derive(Clone, Debug)]
pub struct ZkJaggedShape {
    /// `(row_count, column_count)` per column group: the preprocessed round's chips and pads, then main's.
    pub chip_infos: Vec<(usize, usize)>,
    pub offsets: Vec<usize>,
    pub total_values: usize,
    pub log_dense_size: usize,
    pub log_stacking_height: usize,
}

/// The masked reduction's rounds: evaluations at 0, 1, 2.
pub struct JaggedReductionVariable<C: zkm_recursion_compiler::ir::Config> {
    pub rounds: Vec<[Ext<C::F, C::EF>; 3]>,
    pub eval_point: Vec<Ext<C::F, C::EF>>,
    pub q_at_z: Ext<C::F, C::EF>,
}

/// What the hiding WHIR opening takes from the jagged layer.
pub struct ZkJaggedOutput<C: zkm_recursion_compiler::ir::Config> {
    pub z_col: Vec<Ext<C::F, C::EF>>,
    pub rho: Ext<C::F, C::EF>,
    /// The reduction's point, sample order.
    pub z_star: Vec<Ext<C::F, C::EF>>,
    pub w_at_z: Ext<C::F, C::EF>,
    pub final_claim: Ext<C::F, C::EF>,
}

fn log2ceil(n: usize) -> usize {
    n.max(1).next_power_of_two().trailing_zeros() as usize
}

fn sx<C: CircuitConfig>(e: Ext<C::F, C::EF>) -> Sym<C> {
    e.into()
}

fn ev<C: CircuitConfig>(builder: &mut Builder<C>, e: Sym<C>) -> Sym<C> {
    let x: Ext<C::F, C::EF> = builder.eval(e);
    x.into()
}

/// `partial_lagrange(point)`: entry `i` is `Π_k (bit k of i ? p_k : 1 − p_k)`, evaluated as it grows.
fn partial_lagrange<C: CircuitConfig>(builder: &mut Builder<C>, point: &[Sym<C>]) -> Vec<Sym<C>> {
    let mut w: Vec<Sym<C>> = vec![Sym::<C>::ONE];
    for &p in point {
        let mut next = vec![Sym::<C>::ZERO; w.len() * 2];
        for (i, &x) in w.iter().enumerate() {
            let hi = ev(builder, x * p);
            next[i + w.len()] = hi;
            next[i] = ev(builder, x - hi);
        }
        w = next;
    }
    w
}

/// The host's round-message coefficients from the evaluations at 0, 1, 2 (`observe_round_poly_evals`).
fn round_coeffs<C: CircuitConfig>(p: [Sym<C>; 3]) -> [Sym<C>; 3] {
    let half = Sym::<C>::from(C::F::TWO.inverse());
    let [p0, p1, p2] = p;
    let c0 = p0;
    let c1 = -((p0 + p0 + p0) * half) + p1 + p1 - p2 * half;
    let c2 = p0 * half - p1 + p2 * half;
    [c0, c1, c2]
}

/// The degree-2 interpolant of the evaluations at 0, 1, 2, at `x` (`jagged_eval_round_poly`).
fn round_eval<C: CircuitConfig>(p: [Sym<C>; 3], x: Sym<C>) -> Sym<C> {
    let one = Sym::<C>::ONE;
    let two = one + one;
    let half = Sym::<C>::from(C::F::TWO.inverse());
    let xm1 = x - one;
    let xm2 = x - two;
    p[0] * xm1 * xm2 * half - p[1] * x * xm2 + p[2] * x * xm1 * half
}

/// The branching program's transitions: `(bits, state) ↦ state'` with bits `row | index<<1 | curr<<2 | next<<3` and
/// states `carry | comparison<<1` (`jagged_branching_program`).
fn transition(bs: usize, ms: usize) -> Option<usize> {
    let (row, idx, curr, nxt) = (bs & 1, (bs >> 1) & 1, (bs >> 2) & 1, (bs >> 3) & 1);
    let (carry, cmp) = (ms & 1, ms >> 1);
    let new_cmp = if idx == nxt { cmp } else { nxt };
    let s = row + carry + curr;
    if (s & 1) != idx {
        return None;
    }
    Some((s >> 1) | (new_cmp << 1))
}

fn layer_step<C: CircuitConfig>(builder: &mut Builder<C>, results: &[Sym<C>; 4], point4: [Sym<C>; 4]) -> [Sym<C>; 4] {
    let eq = partial_lagrange::<C>(builder, &point4);
    let mut out = [Sym::<C>::ZERO; 4];
    for (ms, slot) in out.iter_mut().enumerate() {
        let mut accum = [Sym::<C>::ZERO; 4];
        for (i, &e) in eq.iter().enumerate() {
            if let Some(o) = transition(i, ms) {
                accum[o] += e;
            }
        }
        let mut s = Sym::<C>::ZERO;
        for (a, r) in accum.iter().zip(results.iter()) {
            s += *a * *r;
        }
        *slot = ev(builder, s);
    }
    out
}

/// `BranchingProgram::new(z_row, z_index).eval(prefix, next)`: points stored most significant first, `z_row` in the
/// univariate-skip form (its last coordinate the skip point).
fn branching_program_eval<C: CircuitConfig>(
    builder: &mut Builder<C>,
    z_row: &[Sym<C>],
    z_index: &[Sym<C>],
    prefix: &[Sym<C>],
    next: &[Sym<C>],
) -> Sym<C>
where
    C::F: TwoAdicField,
{
    assert!(z_row.len() > SKIP_BITS, "branching program: row point too short");
    let num_vars = z_row.len().max(z_index.len());
    let lsb = |p: &[Sym<C>], i: usize| if i < p.len() { p[p.len() - i - 1] } else { Sym::<C>::ZERO };
    let mut results = [Sym::<C>::ZERO, Sym::<C>::ZERO, Sym::<C>::ONE, Sym::<C>::ZERO];
    for layer in (SKIP_BITS..=num_vars).rev() {
        let bits = [lsb(z_row, layer), lsb(z_index, layer), lsb(prefix, layer), lsb(next, layer)];
        results = layer_step::<C>(builder, &results, bits);
    }
    let mut branches = vec![results];
    for layer in (0..SKIP_BITS).rev() {
        let mut nb = Vec::with_capacity(branches.len() * 2);
        for r in &branches {
            for row in [Sym::<C>::ZERO, Sym::<C>::ONE] {
                let bits = [row, lsb(z_index, layer), lsb(prefix, layer), lsb(next, layer)];
                nb.push(layer_step::<C>(builder, r, bits));
            }
        }
        branches = nb;
    }
    let r0 = z_row[z_row.len() - 1];
    crate::univariate_skip::assert_off_skip_domain(builder, r0);
    let weights = crate::univariate_skip::lagrange_weights::<C>(r0);
    let mut acc = Sym::<C>::ZERO;
    for (r, w) in branches.iter().zip(weights) {
        acc += w * r[0];
    }
    ev(builder, acc)
}

/// The host's `verify_jagged_inner_zk` up to the hiding WHIR opening, with `verify_jagged_reduction_zk` and
/// `verify_jagged_evaluation_full`. `z_row` is the zerocheck's point, `opened_main` the column groups' openings (the
/// preprocessed chips', the pads' single zero, main's), `y_per_chip` the bundle's column claims.
#[allow(clippy::too_many_arguments)]
pub fn verify_jagged_zk<C, FC>(
    builder: &mut Builder<C>,
    shape: &ZkJaggedShape,
    z_row: &[Ext<C::F, C::EF>],
    y_per_chip: &[Vec<Ext<C::F, C::EF>>],
    opened_main: &[Vec<Ext<C::F, C::EF>>],
    reduction: &JaggedReductionVariable<C>,
    jagged_eval: &PartialSumcheckProof<Ext<C::F, C::EF>>,
    challenger: &mut FC,
) -> ZkJaggedOutput<C>
where
    C: CircuitConfig,
    C::F: TwoAdicField,
    FC: FieldChallengerVariable<C, C::Bit>,
{
    // The packing (build time).
    assert_eq!(
        shape.log_stacking_height,
        zkm_pcs::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT as usize,
        "the stacking height is not the protocol's"
    );
    let cube = 1usize << z_row.len();
    assert!(shape.chip_infos.iter().all(|&(rc, _)| rc <= cube), "a column is taller than the row cube");
    let num_cols = shape.offsets.len().saturating_sub(1);
    let lds = log2ceil(shape.total_values);
    let lds = if shape.total_values == 0 { 0 } else { lds };
    assert_eq!(shape.log_dense_size, lds, "the packing's dense size is not its total's");
    assert!(lds <= ZK_MASK_MAX_VARS, "the reduction is wider than the jagged mask");
    let ncols: usize = shape.chip_infos.iter().map(|&(_, cc)| cc).sum();
    assert_eq!(shape.offsets.len(), ncols + 1, "offsets length");
    assert!(shape.offsets[ncols] == shape.total_values && shape.total_values <= 1usize << lds, "offsets sentinel");
    {
        let mut k = 0;
        for &(rc, cc) in &shape.chip_infos {
            for _ in 0..cc {
                assert!(
                    shape.offsets[k + 1] >= shape.offsets[k] && shape.offsets[k + 1] - shape.offsets[k] == rc,
                    "column run"
                );
                k += 1;
            }
        }
    }
    // The proof's shape (build time).
    assert_eq!(opened_main.len(), shape.chip_infos.len(), "opened-main column groups");
    assert_eq!(y_per_chip.len(), shape.chip_infos.len(), "column-claim groups");
    for ((y, o), &(_, cc)) in y_per_chip.iter().zip(opened_main).zip(&shape.chip_infos) {
        assert_eq!(y.len(), cc, "column claims per group");
        assert_eq!(o.len(), cc, "openings per group");
    }
    assert_eq!(reduction.rounds.len(), lds, "reduction rounds");
    assert_eq!(reduction.eval_point.len(), lds, "reduction point");
    assert!(num_cols >= 1, "a jagged opening over no columns");
    let je_rounds = 2 * (log2ceil(shape.offsets[num_cols]) + 1);
    assert_eq!(jagged_eval.univariate_polys.len(), je_rounds, "jagged-eval round count");
    assert_eq!(jagged_eval.point_and_eval.0.len(), je_rounds, "jagged-eval point");
    assert!(jagged_eval.univariate_polys.iter().all(|p| p.coefficients.len() == 3), "jagged-eval round degree");

    // z_col, the cross-bind and ρ_J.
    let z_col: Vec<Ext<C::F, C::EF>> = (0..log2ceil(num_cols)).map(|_| challenger.sample_ext(builder)).collect();
    let z_col_s: Vec<Sym<C>> = z_col.iter().map(|x| (*x).into()).collect();
    let w = partial_lagrange::<C>(builder, &z_col_s);
    assert!(w.len() >= num_cols);
    let (mut sy, mut so) = (Sym::<C>::ZERO, Sym::<C>::ZERO);
    let mut k = 0;
    for (yc, oc) in y_per_chip.iter().zip(opened_main) {
        for (y, o) in yc.iter().zip(oc) {
            sy = ev(builder, sy + w[k] * sx::<C>(*y));
            so = ev(builder, so + w[k] * sx::<C>(*o));
            k += 1;
        }
    }
    builder.assert_ext_eq(sy, so);
    let rho = challenger.sample_ext(builder);
    builder.assert_ext_ne(rho, Sym::<C>::ZERO);

    // The masked reduction.
    builder.assert_ext_eq(reduction.q_at_z, Sym::<C>::ZERO);
    let mut claim = sy;
    let mut sampled: Vec<Ext<C::F, C::EF>> = Vec::with_capacity(lds);
    for round in &reduction.rounds {
        let p: [Sym<C>; 3] = [round[0].into(), round[1].into(), round[2].into()];
        for c in round_coeffs::<C>(p) {
            let c: Ext<C::F, C::EF> = builder.eval(c);
            observe_ext_element::<C, FC>(builder, challenger, c);
        }
        builder.assert_ext_eq(p[0] + p[1], claim);
        let r = challenger.sample_ext(builder);
        sampled.push(r);
        claim = ev(builder, round_eval::<C>(p, r.into()));
    }
    for (s, e) in sampled.iter().zip(&reduction.eval_point) {
        builder.assert_ext_eq(*s, *e);
    }
    let final_claim: Ext<C::F, C::EF> = builder.eval(claim);

    // The jagged-eval sumcheck (`verify_jagged_evaluation_full`, z_trace = z* reversed).
    observe_ext_element::<C, FC>(builder, challenger, jagged_eval.claimed_sum);
    crate::sumcheck::verify_sumcheck::<C, FC>(builder, challenger, jagged_eval);
    let point: Vec<Sym<C>> = jagged_eval.point_and_eval.0.iter().map(|x| (*x).into()).collect();
    let half = je_rounds / 2;
    let one = Sym::<C>::ONE;
    let lo1: Vec<Sym<C>> = point.iter().map(|&x| ev(builder, one - x)).collect();
    let mut eq_sum = Sym::<C>::ZERO;
    for c in 0..num_cols {
        let bits = |v: usize| (0..half).map(move |i| (v >> (half - 1 - i)) & 1);
        let mut e = w[c];
        for (j, b) in bits(shape.offsets[c]).chain(bits(shape.offsets[c + 1])).enumerate() {
            e *= if b == 1 { point[j] } else { lo1[j] };
        }
        eq_sum = ev(builder, eq_sum + e);
    }
    let z_row_s: Vec<Sym<C>> = z_row.iter().map(|x| (*x).into()).collect();
    let z_trace: Vec<Sym<C>> = reduction.eval_point.iter().rev().map(|x| (*x).into()).collect();
    let bp = branching_program_eval::<C>(builder, &z_row_s, &z_trace, &point[..half], &point[half..]);
    builder.assert_ext_eq(bp * eq_sum, jagged_eval.point_and_eval.1);

    ZkJaggedOutput { z_col, rho, z_star: reduction.eval_point.clone(), w_at_z: jagged_eval.claimed_sum, final_claim }
}
