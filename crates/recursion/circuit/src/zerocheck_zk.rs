//! In-circuit masked zerocheck of a zk shard: the recursion-circuit twin of
//! [`zkm_pcs::shard_level::zk_zerocheck::verify_zerocheck_zk_host`], line for line.
//!
//! The shape (row variables, chips, constrained heights, mask layout) is fixed when the circuit is built; every
//! value-dependent check of the host is a circuit constraint. The host's base-field rank test of the random rows'
//! weight matrix (`random_rows_hide`, rank `2·DIM` of a `2·DIM × 2·DIM` matrix) is a nonzero determinant here,
//! computed division-free (Samuelson–Berkowitz), so no pivot choice depends on values.

use p3_air::{Air, BaseAir};
use p3_field::{Algebra, PrimeCharacteristicRing, TwoAdicField};
use zkm_pcs::air::MachineAir;
use zkm_pcs::shard_level::univariate_skip::{SKIP_BITS, SKIP_POLY_LEN, SKIP_SIZE};
use zkm_pcs::zk_mask::{ZkCellLayout, ZEROCHECK_MASK_DEGREE};
use zkm_pcs::MachineChip;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt, SymbolicExt, SymbolicFelt};

use crate::challenger::FieldChallengerVariable;
use crate::chip_opened_values::JaggedShardOpenedValuesVariable;
use crate::constraint_folder::ShardConstraintFolder;
use crate::logup_gkr::observe_length_prefixed_ext_slice;
use crate::logup_proof::LogUpEvaluations;
use crate::partial_sumcheck::PartialSumcheckProof;
use crate::zerocheck::ShardZerocheckVerifier;
use crate::{CircuitConfig, KoalaBearFriParametersVariable};

type Sym<C> = SymbolicExt<<C as zkm_recursion_compiler::ir::Config>::F, <C as zkm_recursion_compiler::ir::Config>::EF>;

pub use crate::logup_gkr_zk::ZkCellClaimVariable;

fn sx<C: CircuitConfig>(e: Ext<C::F, C::EF>) -> Sym<C> {
    e.into()
}

fn ev<C: CircuitConfig>(builder: &mut Builder<C>, e: Sym<C>) -> Sym<C> {
    let x: Ext<C::F, C::EF> = builder.eval(e);
    x.into()
}

/// `eq(point, row)` with `point` LSB-first (the host's `eq_lsb_at`).
fn eq_lsb_at<C: CircuitConfig>(point: &[Sym<C>], row: usize) -> Sym<C> {
    point.iter().enumerate().fold(Sym::<C>::ONE, |acc, (i, &x)| {
        acc * if (row >> i) & 1 == 1 { x } else { Sym::<C>::ONE - x }
    })
}

/// `eq(a, x)` at the big-endian index `x` (the host's `eq_be_at`).
fn eq_be_at<C: CircuitConfig>(a: &[Sym<C>], x: usize) -> Sym<C> {
    let m = a.len();
    a.iter().enumerate().fold(Sym::<C>::ONE, |acc, (k, &z)| {
        acc * if (x >> (m - 1 - k)) & 1 == 1 { z } else { Sym::<C>::ONE - z }
    })
}

/// `Σ_{x < rows} eq(a, x)·eq(b, x)` over big-endian indices (the host's `masked_eq_eval`), `rows` a build-time constant.
fn masked_eq_eval<C: CircuitConfig>(builder: &mut Builder<C>, a: &[Sym<C>], b: &[Sym<C>], rows: usize) -> Sym<C> {
    let m = a.len();
    assert_eq!(b.len(), m);
    assert!(rows <= 1usize << m);
    let one = Sym::<C>::ONE;
    let lo: Vec<Sym<C>> = (0..m).map(|k| ev(builder, (one - a[k]) * (one - b[k]))).collect();
    let hi: Vec<Sym<C>> = (0..m).map(|k| ev(builder, a[k] * b[k])).collect();
    let mut suffix = vec![one; m + 1];
    for k in (0..m).rev() {
        suffix[k] = ev(builder, suffix[k + 1] * (lo[k] + hi[k]));
    }
    if rows == 1usize << m {
        return suffix[0];
    }
    let mut acc = Sym::<C>::ZERO;
    let mut prefix = one;
    let mut remaining = rows;
    for k in 0..m {
        if remaining == 0 {
            break;
        }
        let half = 1usize << (m - 1 - k);
        if remaining >= half {
            acc = ev(builder, acc + prefix * lo[k] * suffix[k + 1]);
            prefix = ev(builder, prefix * hi[k]);
            remaining -= half;
        } else {
            prefix = ev(builder, prefix * lo[k]);
        }
    }
    acc
}

/// The determinant of the square base-field matrix `m` without divisions (Samuelson–Berkowitz): the characteristic
/// polynomial grows one leading principal block at a time by a Toeplitz product, `det = (−1)^n·p_n(0)`.
pub fn det_division_free<T, Add, Mul, Neg>(m: &[Vec<T>], zero: T, one: T, add: Add, mul: Mul, neg: Neg) -> T
where
    T: Clone,
    Add: Fn(&T, &T) -> T,
    Mul: Fn(&T, &T) -> T,
    Neg: Fn(&T) -> T,
{
    let n = m.len();
    // p: characteristic polynomial coefficients, highest degree first.
    let mut p: Vec<T> = vec![one.clone()];
    for k in 0..n {
        // t = (1, −a, −R·C, −R·M·C, …, −R·M^{k−1}·C), M = m[..k][..k], R = m[k][..k], C = m[..k][k], a = m[k][k].
        let mut t: Vec<T> = Vec::with_capacity(k + 2);
        t.push(one.clone());
        t.push(neg(&m[k][k]));
        let mut v: Vec<T> = (0..k).map(|i| m[i][k].clone()).collect();
        for j in 0..k {
            if j > 0 {
                v = (0..k)
                    .map(|i| (0..k).fold(zero.clone(), |acc, l| add(&acc, &mul(&m[i][l], &v[l]))))
                    .collect();
            }
            let rv = (0..k).fold(zero.clone(), |acc, l| add(&acc, &mul(&m[k][l], &v[l])));
            t.push(neg(&rv));
        }
        // p' = T·p, T the (k+2)×(k+1) lower-triangular Toeplitz matrix with first column t.
        let mut next: Vec<T> = Vec::with_capacity(k + 2);
        for i in 0..k + 2 {
            let mut acc = zero.clone();
            for (j, pj) in p.iter().enumerate() {
                if i >= j {
                    acc = add(&acc, &mul(&t[i - j], pj));
                }
            }
            next.push(acc);
        }
        p = next;
    }
    let last = p[n].clone();
    if n % 2 == 1 {
        neg(&last)
    } else {
        last
    }
}

/// Assert the random rows hide a column opened at `zeta` and `z_star` (the host's `random_rows_hide`): the
/// `2·DIM × R` base matrix of the two openings' weights on rows `constrained..constrained + R` has full rank.
fn assert_random_rows_hide<C: CircuitConfig>(
    builder: &mut Builder<C>,
    zeta: &[Sym<C>],
    z_hi: &[Sym<C>],
    lagrange_r0: &[Sym<C>],
    constrained: usize,
    random_rows: usize,
) {
    let dim = zkm_recursion_core::D;
    assert_eq!(random_rows, 2 * dim, "random_rows_hide: the matrix is square");
    assert!(constrained + random_rows <= 1usize << zeta.len(), "random rows past the row cube");
    let mut rows: Vec<Vec<Felt<C::F>>> = vec![Vec::with_capacity(random_rows); 2 * dim];
    for row in constrained..constrained + random_rows {
        let a: Ext<C::F, C::EF> = builder.eval(eq_lsb_at::<C>(zeta, row));
        let b: Ext<C::F, C::EF> =
            builder.eval(eq_be_at::<C>(z_hi, row >> SKIP_BITS) * lagrange_r0[row % SKIP_SIZE]);
        for (c, f) in C::ext2felt(builder, a).into_iter().enumerate() {
            rows[c].push(f);
        }
        for (c, f) in C::ext2felt(builder, b).into_iter().enumerate() {
            rows[dim + c].push(f);
        }
    }
    let zero: Felt<C::F> = builder.constant(C::F::ZERO);
    let one: Felt<C::F> = builder.constant(C::F::ONE);
    let det = {
        let b = core::cell::RefCell::new(&mut *builder);
        det_division_free(
            &rows,
            zero,
            one,
            |x, y| b.borrow_mut().eval(SymbolicFelt::from(*x) + *y),
            |x, y| b.borrow_mut().eval(SymbolicFelt::from(*x) * *y),
            |x| b.borrow_mut().eval(-SymbolicFelt::from(*x)),
        )
    };
    builder.assert_felt_ne(det, C::F::ZERO);
}

/// The host's `verify_zerocheck_zk_host`: the zerocheck's claim on the mask region (the skip cells and the degree-4
/// mask at `z_hi`). `chips`, `opened_values.chips` and `constrained` are in the shard's chip order; the GKR openings
/// are read in name order (their map's), as on the host.
#[allow(clippy::too_many_arguments)]
pub fn verify_zerocheck_zk<C, SC, A, FC>(
    builder: &mut Builder<C>,
    chips: &[&MachineChip<SC, A>],
    zerocheck_proof: &PartialSumcheckProof<Ext<C::F, C::EF>>,
    gkr_evaluations: &LogUpEvaluations<Ext<C::F, C::EF>>,
    public_values: &[Felt<C::F>],
    max_log_row_count: usize,
    challenger: &mut FC,
    opened_values: &JaggedShardOpenedValuesVariable<C>,
    heights: &[usize],
    constrained: &[usize],
    layout: &ZkCellLayout,
) -> ZkCellClaimVariable<C>
where
    C::F: TwoAdicField,
    SC: KoalaBearFriParametersVariable<C>,
    C: CircuitConfig<F = SC::Val>,
    A: MachineAir<C::F> + for<'b> Air<ShardConstraintFolder<'b, C>>,
    SymbolicExt<C::F, C::EF>: Algebra<C::EF>,
    FC: FieldChallengerVariable<C, C::Bit>,
{
    let one = Sym::<C>::ONE;
    let alpha = challenger.sample_ext(builder);
    let beta = challenger.sample_ext(builder);
    let lambda = challenger.sample_ext(builder);
    let rho = challenger.sample_ext(builder);
    builder.assert_ext_ne(rho, Sym::<C>::ZERO);

    let n = max_log_row_count;
    assert!(n > SKIP_BITS, "no row variable past the skip");
    assert_eq!(zerocheck_proof.point_and_eval.0.len(), n, "zerocheck point dimension");
    assert_eq!(gkr_evaluations.point.len(), n, "GKR point dimension");
    assert_eq!(constrained.len(), chips.len(), "one constrained height per chip");
    assert_eq!(opened_values.chips.len(), chips.len(), "one opening per chip");
    assert_eq!(gkr_evaluations.chip_openings.len(), chips.len(), "one GKR opening per chip");
    assert_eq!(zerocheck_proof.univariate_polys.len(), n - SKIP_BITS + 1, "zerocheck message count");
    assert_eq!(zerocheck_proof.univariate_polys[0].coefficients.len(), SKIP_POLY_LEN, "skip message length");
    for (chip, opening) in chips.iter().zip(opened_values.chips.iter()) {
        assert_eq!(opening.main.local.len(), chip.width(), "main opening width");
        assert_eq!(opening.preprocessed.local.len(), chip.preprocessed_width(), "preprocessed opening width");
    }
    // The opening fields no zerocheck check reads hold their one honest value (`verify_shard_zk`,
    // `check_canonical_shard`): the degree is the observed height's n + 1 big-endian bits, the cumulative sum zero.
    assert_eq!(heights.len(), chips.len(), "one committed height per chip");
    for (opening, &hc) in opened_values.chips.iter().zip(heights) {
        assert_eq!(opening.degree.len(), n + 1, "degree bits");
        for (i, d) in opening.degree.iter().enumerate() {
            let bit = (hc >> (n - i)) & 1;
            builder.assert_ext_eq(*d, if bit == 1 { Sym::<C>::ONE } else { Sym::<C>::ZERO });
        }
        builder.assert_ext_eq(opening.local_cumulative_sum, Sym::<C>::ZERO);
    }

    // β powers and the GKR sum-modification identity.
    let max_elements = chips.iter().map(|c| c.width() + c.preprocessed_width()).max().unwrap_or(0);
    let beta_s: Sym<C> = beta.into();
    let mut beta_powers: Vec<Sym<C>> = Vec::with_capacity(max_elements);
    let mut acc = one;
    for _ in 0..max_elements {
        acc = ev(builder, acc * beta_s);
        beta_powers.push(acc);
    }
    let lambda_s: Sym<C> = lambda.into();
    let mut claimed = Sym::<C>::ZERO;
    for ce in gkr_evaluations.chip_openings.values() {
        let main_full = ce.main_trace_evaluations_full.as_deref().unwrap_or(&[]);
        let prep_full = ce.preprocessed_trace_evaluations_full.as_deref().unwrap_or(&[]);
        assert!(main_full.len() + prep_full.len() <= max_elements, "GKR opening wider than every chip");
        let mut m = Sym::<C>::ZERO;
        for (o, p) in main_full.iter().chain(prep_full.iter()).zip(beta_powers.iter()) {
            m += sx::<C>(*o) * *p;
        }
        claimed = ev(builder, claimed * lambda_s + m);
    }
    builder.assert_ext_eq(zerocheck_proof.claimed_sum, claimed);

    crate::sumcheck::verify_zerocheck_skip_sumcheck::<C, FC>(builder, challenger, zerocheck_proof);

    let z_star: Vec<Sym<C>> = zerocheck_proof.point_and_eval.0.iter().map(|x| (*x).into()).collect();
    let zeta: Vec<Sym<C>> = gkr_evaluations.point.iter().map(|x| (*x).into()).collect();
    let r0 = z_star[n - 1];
    let z_hi = &z_star[..n - SKIP_BITS];
    let zeta_hi_be: Vec<Sym<C>> = zeta[SKIP_BITS..].iter().rev().copied().collect();
    // r0 off D (the Lagrange basis divides by z − ω^b); r0 ∈ D has probability 16/|EF|.
    crate::univariate_skip::assert_off_skip_domain(builder, r0);
    let lag: Vec<Sym<C>> =
        crate::univariate_skip::lagrange_weights::<C>(r0).into_iter().map(|w| ev(builder, w)).collect();
    let eq_sharp_r0 = ev(builder, crate::univariate_skip::eq_sharp::<C>(&zeta[..SKIP_BITS], &lag));
    let openings_eq = ev(builder, eq_sharp_r0 * crate::zerocheck::eq_eval::<C>(&zeta_hi_be, z_hi));
    // eq(ζ_lo, b) for the boundary blocks
    let eq_lo: Vec<Sym<C>> = (0..SKIP_SIZE).map(|b| ev(builder, eq_lsb_at::<C>(&zeta[..SKIP_BITS], b))).collect();

    let random_rows = 2 * zkm_recursion_core::D;
    let mut rlc_eval = Sym::<C>::ZERO;
    for ((chip, opening), &h) in chips.iter().zip(opened_values.chips.iter()).zip(constrained) {
        if !opening.main.local.is_empty() {
            assert!(h + random_rows <= 1usize << n, "random rows do not fit the row cube");
            assert_random_rows_hide::<C>(builder, &zeta, z_hi, &lag, h, random_rows);
        }
        let ce: Sym<C> = ShardZerocheckVerifier::<C, SC, A>::eval_constraints_jagged(
            builder,
            chip,
            opening,
            alpha,
            public_values,
        )
        .into();
        let mut batch = Sym::<C>::ZERO;
        for (o, p) in opening.main.local.iter().chain(opening.preprocessed.local.iter()).zip(beta_powers.iter()) {
            batch += sx::<C>(*o) * *p;
        }
        // CutWeight::eval_at
        let full = h / SKIP_SIZE;
        let mut weight = eq_sharp_r0 * masked_eq_eval::<C>(builder, &zeta_hi_be, z_hi, full);
        if h % SKIP_SIZE != 0 {
            let lo = h % SKIP_SIZE;
            let mut boundary = Sym::<C>::ZERO;
            for b in 0..lo {
                boundary += eq_lo[b] * lag[b];
            }
            weight += boundary * eq_be_at::<C>(&zeta_hi_be, full) * eq_be_at::<C>(z_hi, full);
        }
        let weight = ev(builder, weight);
        rlc_eval = ev(builder, rlc_eval * lambda_s + weight * ce + openings_eq * batch);
    }

    // observe_zerocheck_openings
    let num_chips: Felt<C::F> = builder.constant(C::F::from_usize(chips.len()));
    challenger.observe(builder, num_chips);
    for opening in opened_values.chips.iter() {
        observe_length_prefixed_ext_slice::<C, FC>(builder, challenger, &opening.preprocessed.local);
        observe_length_prefixed_ext_slice::<C, FC>(builder, challenger, &opening.main.local);
    }

    // skip_mask_claim_weights(zerocheck_skip, zerocheck, r0, z_hi, ρ)
    let dim = layout.dim;
    assert_eq!(dim, zkm_recursion_core::D, "mask layout dimension");
    let rho_s: Sym<C> = rho.into();
    let mut cells: Vec<(usize, Ext<C::F, C::EF>)> = Vec::with_capacity(SKIP_POLY_LEN - 1);
    let mut power = one;
    for j in 1..SKIP_POLY_LEN {
        power = ev(builder, power * r0);
        let w = if j % SKIP_SIZE == 0 { power - one } else { power };
        cells.push((layout.zerocheck_skip + (j - 1) * dim, builder.eval(rho_s * w)));
    }
    let value: Ext<C::F, C::EF> = builder.eval(sx::<C>(zerocheck_proof.point_and_eval.1) - rlc_eval);
    let z_hi_ext: Vec<Ext<C::F, C::EF>> = zerocheck_proof.point_and_eval.0[..n - SKIP_BITS].to_vec();
    ZkCellClaimVariable { value, cells, mask: Some((layout.zerocheck, ZEROCHECK_MASK_DEGREE, rho, z_hi_ext)) }
}

#[cfg(test)]
mod tests {
    use super::det_division_free;
    use p3_field::{Field, PrimeCharacteristicRing};
    use p3_koala_bear::KoalaBear as F;
    use rand::{Rng, SeedableRng};

    /// The division-free determinant is nonzero exactly when the host's rank test passes.
    #[test]
    fn berkowitz_matches_base_rank() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for trial in 0..200 {
            let n = 1 + trial % 10;
            let mut m: Vec<Vec<F>> =
                (0..n).map(|_| (0..n).map(|_| F::from_u32(rng.gen::<u32>() % 5)).collect()).collect();
            if trial % 3 == 0 && n > 1 {
                let r = m[0].clone();
                m[n - 1] = r.iter().map(|x| *x + *x).collect();
            }
            let det = det_division_free(&m, F::ZERO, F::ONE, |a, b| *a + *b, |a, b| *a * *b, |a| -*a);
            let full = zkm_pcs::shard_level::zk::base_rank(m.clone(), n) == n;
            assert_eq!(det != F::ZERO, full, "trial {trial}");
            // the determinant itself, by Gaussian elimination
            let mut g = m.clone();
            let mut d = F::ONE;
            for c in 0..n {
                let Some(p) = (c..n).find(|&i| g[i][c] != F::ZERO) else {
                    d = F::ZERO;
                    break;
                };
                if p != c {
                    g.swap(p, c);
                    d = -d;
                }
                d *= g[c][c];
                let inv = g[c][c].inverse();
                for i in c + 1..n {
                    let f = g[i][c] * inv;
                    for k in c..n {
                        let v = g[c][k];
                        g[i][k] -= f * v;
                    }
                }
            }
            assert_eq!(det, d, "trial {trial}");
        }
    }
}
