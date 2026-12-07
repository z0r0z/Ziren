//! Random rows for the zk compact shrink ring: the trace-level half of the
//! zero-knowledge shard proof (feature `zk` for the sampling; the rules and
//! the verifier's arithmetic are always compiled, so one verifier serves both
//! builds).
//!
//! The verifier of a shard learns every main column's multilinear extension
//! at two points: the LogUp-GKR anchor `ζ` (a multilinear point) and the
//! zerocheck's reduced point `z* = (z_hi, r0)`, at which row `16x + b` weighs
//! `eq(z_hi, x)·L_b(r0)` (the univariate-skip weights, never a multilinear
//! `eq` at `(z_hi, r0, r0, r0, r0)`).  Each opening is one extension element,
//! `DIM` base-field coordinates, so a column reveals `2·DIM` base linear
//! functionals.  On the zk ring every chip with main columns therefore
//! commits [`zk_random_rows`] `= 2·DIM` extra rows after its real ones, drawn
//! uniformly and independently: when the `2·DIM × 2·DIM` matrix of the two
//! weights' coordinates at those rows is invertible
//! ([`random_rows_hide`]), each column's two openings are uniform and reveal
//! nothing of its real cells.
//!
//! The random rows must leave both arguments of the shard proof intact:
//!
//! * **Constraints.**  A random row satisfies no constraint, so the zerocheck
//!   weighs the constraint part by the equality table cut at the constrained
//!   (real) height `h` ([`CutWeight`]).  With the univariate skip that weight
//!   is `eq#(ζ_lo, Z)·eq(ζ_hi, x)` on the full blocks `x < ⌊h/16⌋`, the
//!   interpolant of `b ↦ eq(ζ_lo, b)·[b < h mod 16]` on the boundary block,
//!   and zero past it; the openings part keeps the plain table, since the
//!   openings are of the committed columns, random rows included.
//! * **Lookups.**  Every lookup of a zk chip must have a multiplicity that
//!   ignores the main columns (a constant plus preprocessed columns, which
//!   are zero past the real rows): the LogUp first layer zeroes its numerator
//!   on the random rows, and the verifier reconstructs the leaf with the
//!   constrained height.  The random rows then need no structure at all, and
//!   every main column is free on all of them.  A chip with a
//!   main-dependent multiplicity is refused ([`check_zk_chip`]).
//! * **Heights.**  The constrained height of a chip with preprocessed columns
//!   must be the key's preprocessed height: a cut below it would leave rows
//!   with live preprocessed multiplicities unconstrained.
//!
//! A chip without main columns commits no random rows and is proved and
//! verified as on a plain shard (its leaf and constraint weights use its
//! height, which is then its constrained height).

use alloc::vec::Vec;

use p3_air::PairCol;
use p3_field::{BasedVectorSpace, ExtensionField, Field, TwoAdicField};

use crate::air::MachineAir;
use crate::lookup::Lookup;
use crate::shard_level::univariate_skip::{
    eq_low_bits, lagrange_weights, SKIP_BITS, SKIP_SIZE,
};
use crate::Chip;

/// Random rows appended to every main trace of a zk shard: one per base
/// coordinate of a column's two openings, `2·DIM`.
pub const fn zk_random_rows_for_dim(dim: usize) -> usize {
    2 * dim
}

/// [`zk_random_rows_for_dim`] of the extension `EF` over `F`.
pub fn zk_random_rows<F: Field, EF: ExtensionField<F>>() -> usize {
    zk_random_rows_for_dim(<EF as BasedVectorSpace<F>>::DIMENSION)
}

/// Does a ring's shard carry the random rows?  The zk compact shrink ring's
/// does; prover and verifier both read it off their own ring type, never off
/// a proof.
#[cfg(feature = "zk")]
pub fn ring_has_random_rows<SC: crate::WhirRing>() -> bool {
    SC::WHIR_PROFILE.is_zk()
}

/// Without the `zk` feature no ring carries random rows.
#[cfg(not(feature = "zk"))]
pub fn ring_has_random_rows<SC: crate::WhirRing>() -> bool {
    false
}

/// `log2` of the interaction axis of a shard's LogUp-GKR, as the first layer
/// sizes it: the chips' interactions rounded up to a power of two.
pub fn num_interaction_variables<F: Field, A: MachineAir<F>>(chips: &[&Chip<F, A>]) -> usize {
    let total: usize = chips.iter().map(|chip| chip.sends().len() + chip.receives().len()).sum();
    total.max(1).next_power_of_two().trailing_zeros() as usize
}

/// The constrained (real) height of a zk chip from its committed height: a
/// chip with main columns committed `random_rows` rows past its real ones, a
/// chip without has nothing to hide.  `None` when a committed height cannot
/// hold the random rows, which no honest zk shard produces.
pub fn constrained_height(committed: usize, main_width: usize, random_rows: usize) -> Option<usize> {
    if main_width == 0 {
        Some(committed)
    } else {
        committed.checked_sub(random_rows)
    }
}

/// Does `lookup`'s multiplicity ignore the main columns?  Such a lookup keeps
/// a known multiplicity on a random row (the preprocessed columns are zero
/// there), so its leaf is zeroed past the constrained height.
pub fn multiplicity_is_constant_on_main<F: Field>(lookup: &Lookup<F>) -> bool {
    lookup
        .multiplicity
        .column_weights()
        .iter()
        .all(|(column, weight)| matches!(column, PairCol::Preprocessed(_)) || *weight == F::ZERO)
}

/// Whether a chip can carry uniform random rows: every one of its lookups
/// has a multiplicity that ignores the main columns, and none is global (the
/// zk shard has no global round).  The error names the first offending
/// lookup.
pub fn check_zk_chip<F: Field, A: MachineAir<F>>(chip: &Chip<F, A>) -> Result<(), alloc::string::String> {
    for (k, lookup) in chip.sends().iter().chain(chip.receives().iter()).enumerate() {
        if !multiplicity_is_constant_on_main(lookup) {
            return Err(alloc::format!(
                "chip {}: lookup {k} has a multiplicity that depends on the main columns, \
                 which uniform random rows would make live",
                chip.name()
            ));
        }
        if lookup.is_global() {
            return Err(alloc::format!(
                "chip {}: lookup {k} is global; the zk shard has no global round",
                chip.name()
            ));
        }
    }
    Ok(())
}

/// The LogUp first layer's numerator mask for a zk chip: every lookup is
/// zeroed past the constrained height.
pub fn numerator_masks<F: Field, A: MachineAir<F>>(chip: &Chip<F, A>) -> Vec<bool> {
    chip.sends().iter().chain(chip.receives().iter()).map(|_| true).collect()
}

/// `eq(point, row)` for a multilinear point in the LogUp-GKR convention:
/// LSB-first, `point[i]` pairs with bit `i` of the row.
fn eq_lsb_at<EF: Field>(point: &[EF], row: usize) -> EF {
    point.iter().enumerate().fold(EF::ONE, |acc, (i, &x)| {
        acc * if (row >> i) & 1 == 1 { x } else { EF::ONE - x }
    })
}

/// The weight of `row` in the zerocheck's opening at the skip point
/// `z_star = (z_hi big-endian, r0, r0, r0, r0)`: `eq(z_hi, row >> 4)·
/// L_{row mod 16}(r0)`, the [`crate::shard_level::univariate_skip::skip_row_eq_table`]
/// entry.
pub fn skip_row_weight<F: TwoAdicField, EF: ExtensionField<F>>(z_star: &[EF], row: usize) -> EF {
    let n = z_star.len();
    assert!(n > SKIP_BITS, "a skip point has more than four coordinates");
    let z_hi = &z_star[..n - SKIP_BITS];
    let m = z_hi.len();
    let x = row >> SKIP_BITS;
    let eq_hi = z_hi.iter().enumerate().fold(EF::ONE, |acc, (k, &z)| {
        acc * if (x >> (m - 1 - k)) & 1 == 1 { z } else { EF::ONE - z }
    });
    eq_hi * lagrange_weights::<F, EF>(z_star[n - 1])[row % SKIP_SIZE]
}

/// The base-field rank of `rows` (each a vector over `n` unknowns).
pub fn base_rank<F: Field>(mut rows: Vec<Vec<F>>, n: usize) -> usize {
    let m = rows.len();
    let mut r = 0usize;
    for c in 0..n {
        if r == m {
            break;
        }
        let Some(p) = (r..m).find(|&i| rows[i][c] != F::ZERO) else {
            continue;
        };
        rows.swap(r, p);
        let inv = rows[r][c].inverse();
        for v in rows[r].iter_mut() {
            *v *= inv;
        }
        let pivot = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i == r || row[c] == F::ZERO {
                continue;
            }
            let f = row[c];
            for (v, p) in row.iter_mut().zip(pivot.iter()) {
                *v -= f * *p;
            }
        }
        r += 1;
    }
    r
}

/// The `2·DIM × R` base-field matrix of a column's two openings restricted
/// to the random rows `constrained..constrained + R`: rows `0..DIM` are the
/// coordinates of `eq(ζ, row)`, rows `DIM..2·DIM` those of the skip weight at
/// `z*`.  `zeta` is the LogUp-GKR point (LSB-first), `z_star` the zerocheck
/// point.
pub fn random_row_matrix<F: TwoAdicField, EF: ExtensionField<F>>(
    zeta: &[EF],
    z_star: &[EF],
    constrained: usize,
    random_rows: usize,
) -> Vec<Vec<F>> {
    let dim = <EF as BasedVectorSpace<F>>::DIMENSION;
    let mut rows: Vec<Vec<F>> = alloc::vec![Vec::with_capacity(random_rows); 2 * dim];
    for row in constrained..constrained + random_rows {
        let a = eq_lsb_at(zeta, row);
        let b = skip_row_weight::<F, EF>(z_star, row);
        for (c, &v) in a.as_basis_coefficients_slice().iter().enumerate() {
            rows[c].push(v);
        }
        for (c, &v) in b.as_basis_coefficients_slice().iter().enumerate() {
            rows[dim + c].push(v);
        }
    }
    rows
}

/// Whether the random rows hide a column opened at `zeta` and `z_star`: the
/// `2·DIM` base coordinates of its two openings are `A·w + B·r` for the real
/// cells `w` and the random cells `r`, and `B` ([`random_row_matrix`]) of full
/// rank `2·DIM` makes them uniform.  A rank below that leaves a linear
/// functional of the real cells in the clear, so the honest prover proves
/// again and the verifier rejects the transcript
/// ([`crate::shard_level::verifier::JaggedShardVerifyError::DegenerateChallenge`]).
///
/// # Panics
/// When the random rows do not fit the cube of `zeta`.
#[must_use]
pub fn random_rows_hide<F: TwoAdicField, EF: ExtensionField<F>>(
    zeta: &[EF],
    z_star: &[EF],
    constrained: usize,
) -> bool {
    let random_rows = zk_random_rows::<F, EF>();
    assert!(
        constrained + random_rows <= 1usize << zeta.len(),
        "random_rows_hide: the random rows do not fit the row cube"
    );
    let rows = random_row_matrix::<F, EF>(zeta, z_star, constrained, random_rows);
    base_rank(rows, random_rows) == 2 * <EF as BasedVectorSpace<F>>::DIMENSION
}

/// `Σ_{x < rows} eq(a, x)·eq(b, x)` over the big-endian indices `x` of the
/// cube (`a[0]` and `b[0]` pair with the index's top bit).
pub fn masked_eq_eval<EF: Field>(a: &[EF], b: &[EF], rows: usize) -> EF {
    let m = a.len();
    assert_eq!(b.len(), m, "masked_eq_eval: the points disagree on dimension");
    assert!(rows <= 1usize << m, "masked_eq_eval: {rows} rows do not fit 2^{m}");
    let lo = |k: usize| (EF::ONE - a[k]) * (EF::ONE - b[k]);
    let hi = |k: usize| a[k] * b[k];
    let mut suffix = alloc::vec![EF::ONE; m + 1];
    for k in (0..m).rev() {
        suffix[k] = suffix[k + 1] * (lo(k) + hi(k));
    }
    if rows == 1usize << m {
        return suffix[0];
    }
    let mut acc = EF::ZERO;
    let mut prefix = EF::ONE;
    let mut remaining = rows;
    for k in 0..m {
        if remaining == 0 {
            break;
        }
        let half = 1usize << (m - 1 - k);
        if remaining >= half {
            acc += prefix * lo(k) * suffix[k + 1];
            prefix *= hi(k);
            remaining -= half;
        } else {
            prefix *= lo(k);
        }
    }
    acc
}

/// `eq(a, x)` at the big-endian index `x` of the cube.
pub fn eq_be_at<EF: Field>(a: &[EF], x: usize) -> EF {
    let m = a.len();
    a.iter().enumerate().fold(EF::ONE, |acc, (k, &z)| {
        acc * if (x >> (m - 1 - k)) & 1 == 1 { z } else { EF::ONE - z }
    })
}

/// The constraint weight of one zk chip in the skip zerocheck, cut at its
/// constrained height `h`: `eq(ζ_hi, x)·cut_x(Z)` with `cut_x = eq#(ζ_lo, ·)`
/// on the full blocks `x < ⌊h/16⌋`, the interpolant of `b ↦ eq(ζ_lo, b)·[b <
/// h mod 16]` on the boundary block `⌊h/16⌋`, and zero past it.
#[derive(Clone, Debug)]
pub struct CutWeight<EF> {
    /// The constrained height.
    pub height: usize,
    /// `eq(ζ_lo, b)·[b < h mod 16]`, the boundary block's weights on `D`.
    pub boundary_lo: [EF; SKIP_SIZE],
}

impl<EF: Field> CutWeight<EF> {
    /// The cut weight of height `height` for the GKR point `zeta` (LSB-first).
    pub fn new(zeta: &[EF], height: usize) -> Self {
        let eq_lo = eq_low_bits(&zeta[..SKIP_BITS]);
        let lo = height % SKIP_SIZE;
        let mut boundary_lo = [EF::ZERO; SKIP_SIZE];
        boundary_lo[..lo].copy_from_slice(&eq_lo[..lo]);
        Self { height, boundary_lo }
    }

    /// Full blocks: every row constrained.
    pub fn full_blocks(&self) -> usize {
        self.height / SKIP_SIZE
    }

    /// The boundary block, when the height is not a multiple of 16.
    pub fn boundary_block(&self) -> Option<usize> {
        (self.height % SKIP_SIZE != 0).then_some(self.height / SKIP_SIZE)
    }

    /// `cut_b(z) = Σ_{b < h mod 16} eq(ζ_lo, b)·L_b(z)`.
    pub fn boundary_at<F: TwoAdicField>(&self, z: EF) -> EF
    where
        EF: ExtensionField<F>,
    {
        let l = lagrange_weights::<F, EF>(z);
        self.boundary_lo.iter().zip(l.iter()).map(|(&a, &b)| a * b).sum()
    }

    /// The post-skip weight table over the folded rows (blocks) `x <
    /// blocks`: `eq(ζ_hi, x)·eq#(ζ_lo, r0)` below the boundary block,
    /// `eq(ζ_hi, x_b)·cut_b(r0)` on it, zero past it.  `eq_hi` is the table of
    /// `eq(ζ_hi, ·)` over the blocks, in the zerocheck's block order.
    pub fn post_skip_table<F: TwoAdicField>(
        &self,
        eq_hi: &[EF],
        eq_sharp_r0: EF,
        r0: EF,
        blocks: usize,
    ) -> Vec<EF>
    where
        EF: ExtensionField<F>,
    {
        let mut table = alloc::vec![EF::ZERO; blocks];
        for (x, slot) in table.iter_mut().enumerate().take(self.full_blocks().min(blocks)) {
            *slot = eq_hi[x] * eq_sharp_r0;
        }
        if let Some(xb) = self.boundary_block() {
            if xb < blocks {
                table[xb] = eq_hi[xb] * self.boundary_at::<F>(r0);
            }
        }
        table
    }

    /// The verifier's value of the cut weight at the reduced point: the
    /// multilinear extension of [`Self::post_skip_table`] at `z_hi`
    /// (big-endian), with `zeta_hi_be` the GKR point's high coordinates,
    /// big-endian.
    pub fn eval_at<F: TwoAdicField>(
        &self,
        zeta_hi_be: &[EF],
        z_hi: &[EF],
        eq_sharp_r0: EF,
        r0: EF,
    ) -> EF
    where
        EF: ExtensionField<F>,
    {
        let mut value = eq_sharp_r0 * masked_eq_eval(zeta_hi_be, z_hi, self.full_blocks());
        if let Some(xb) = self.boundary_block() {
            value += self.boundary_at::<F>(r0) * eq_be_at(zeta_hi_be, xb) * eq_be_at(z_hi, xb);
        }
        value
    }
}

/// A uniform element of `F`: a uniform draw below the field order.
#[cfg(feature = "zk")]
pub fn random_element<F: p3_field::PrimeField64>(rng: &mut impl rand::RngCore) -> F {
    use rand::Rng;
    F::from_u64(rng.gen_range(0..F::ORDER_U64))
}

/// Append the zk random rows to every main trace of a shard: `R =
/// 2·DIM` rows of independent uniform cells after the real ones.  A chip
/// without main columns is left alone.  The traces keep their cube.
///
/// # Panics
/// When a trace names no chip, a chip fails [`check_zk_chip`], or the random
/// rows do not fit the cube.
#[cfg(feature = "zk")]
pub fn append_random_rows<F, A>(
    chips: &[Chip<F, A>],
    traces: crate::traces::Traces<F>,
    random_rows: usize,
    rng: &mut impl rand::RngCore,
) -> crate::traces::Traces<F>
where
    F: p3_field::PrimeField64,
    A: MachineAir<F>,
{
    use crate::multilinear::PaddedMle;
    use crate::whir::mle::Mle;
    use p3_matrix::dense::RowMajorMatrix;

    let named_traces = traces
        .named_traces
        .into_iter()
        .map(|(name, pm)| {
            let chip = chips
                .iter()
                .find(|chip| chip.name() == name)
                .unwrap_or_else(|| panic!("zk random rows: trace {name} names no chip"));
            check_zk_chip(chip).unwrap_or_else(|e| panic!("zk random rows: {e}"));
            let width = pm.num_polynomials();
            let Some(mle) = pm.inner().as_ref() else {
                assert_eq!(width, 0, "zk random rows: chip {name} keeps its trace off the host");
                return (name, pm);
            };
            if width == 0 {
                return (name, pm);
            }
            let mut values: Vec<F> = mle.guts().as_slice().to_vec();
            let height = values.len() / width;
            assert!(
                height + random_rows <= 1usize << pm.num_variables(),
                "zk random rows: chip {name} has no room for its random rows"
            );
            #[allow(unused_mut)]
            let mut fresh: Vec<F> =
                (0..random_rows * width).map(|_| random_element::<F>(rng)).collect();
            // Test-only: the random rows off, or forced to given cells.
            #[cfg(all(feature = "zk", any(test, feature = "zk-test-hooks")))]
            match crate::zk_test_hooks::random_rows() {
                crate::zk_test_hooks::RandomRows::Zero => fresh.iter_mut().for_each(|c| *c = F::ZERO),
                crate::zk_test_hooks::RandomRows::Forced(_) => {
                    if let Some(forced) = crate::zk_test_hooks::forced_random_rows::<F>(&name) {
                        assert_eq!(forced.len(), fresh.len(), "zk test hooks: chip {name}'s forced rows");
                        fresh = forced;
                    }
                }
                crate::zk_test_hooks::RandomRows::Fresh => {}
            }
            values.extend(fresh);
            let padded = PaddedMle::padded_with_zeros(
                alloc::sync::Arc::new(Mle::from_row_major(RowMajorMatrix::new(values, width))),
                pm.num_variables(),
            );
            (name, padded)
        })
        .collect();
    crate::traces::Traces { named_traces }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{InnerChallenge as EF, InnerVal as F};
    use p3_field::PrimeCharacteristicRing;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn ef(rng: &mut StdRng) -> EF {
        EF::from_basis_coefficients_fn(|_| F::from_u32(rng.gen::<u32>() % 0x7f00_0001))
    }

    #[test]
    fn two_dim_random_rows() {
        assert_eq!(zk_random_rows::<F, EF>(), 10);
    }

    /// Generic points give a full-rank random-row matrix at every offset,
    /// aligned to the skip blocks or not; a point equal on the two openings'
    /// coordinates drops the rank.
    #[test]
    fn random_rows_hide_generic_points() {
        let mut rng = StdRng::seed_from_u64(7);
        for h in [0usize, 5, 16, 37, 64, 1000, 262_144] {
            let zeta: Vec<EF> = (0..20).map(|_| ef(&mut rng)).collect();
            let z_star: Vec<EF> = {
                let mut p: Vec<EF> = (0..16).map(|_| ef(&mut rng)).collect();
                let r0 = ef(&mut rng);
                p.extend([r0; 4]);
                p
            };
            assert!(random_rows_hide::<F, EF>(&zeta, &z_star, h), "height {h}");
        }
        // A degenerate skip point: r0 on the subgroup makes the skip weights
        // one-hot, so at most one random row reaches the second opening.
        let zeta: Vec<EF> = (0..20).map(|_| ef(&mut rng)).collect();
        let mut z_star: Vec<EF> = (0..16).map(|_| ef(&mut rng)).collect();
        z_star.extend([EF::ONE; 4]);
        assert!(!random_rows_hide::<F, EF>(&zeta, &z_star, 32));
    }

    #[test]
    fn masked_eq_eval_matches_the_sum() {
        let mut rng = StdRng::seed_from_u64(3);
        let m = 5;
        let a: Vec<EF> = (0..m).map(|_| ef(&mut rng)).collect();
        let b: Vec<EF> = (0..m).map(|_| ef(&mut rng)).collect();
        for rows in [0usize, 1, 7, 16, 31, 32] {
            let direct: EF = (0..rows).map(|x| eq_be_at(&a, x) * eq_be_at(&b, x)).sum();
            assert_eq!(masked_eq_eval(&a, &b, rows), direct, "{rows} rows");
        }
    }

    /// The cut weight's value at a point is the multilinear extension of its
    /// post-skip table there.
    #[test]
    fn cut_weight_evaluates_its_table() {
        let mut rng = StdRng::seed_from_u64(11);
        let n = 9usize;
        let zeta: Vec<EF> = (0..n).map(|_| ef(&mut rng)).collect();
        let zeta_hi_be: Vec<EF> = zeta[SKIP_BITS..].iter().rev().copied().collect();
        let r0 = ef(&mut rng);
        let eq_sharp_r0 = crate::shard_level::univariate_skip::eq_sharp::<F, EF>(&zeta[..4], r0);
        let blocks = 1usize << (n - SKIP_BITS);
        let eq_hi: Vec<EF> = (0..blocks).map(|x| eq_be_at(&zeta_hi_be, x)).collect();
        let z_hi: Vec<EF> = (0..n - SKIP_BITS).map(|_| ef(&mut rng)).collect();
        for h in [0usize, 3, 16, 37, 80, 511] {
            let cut = CutWeight::new(&zeta, h);
            let table = cut.post_skip_table::<F>(&eq_hi, eq_sharp_r0, r0, blocks);
            let direct: EF = (0..blocks).map(|x| table[x] * eq_be_at(&z_hi, x)).sum();
            assert_eq!(cut.eval_at::<F>(&zeta_hi_be, &z_hi, eq_sharp_r0, r0), direct, "h {h}");
        }
    }

    /// A lookup whose multiplicity reads a main column (directly, in a sum
    /// or beside a preprocessed column) is refused for a zk chip: uniform
    /// random rows would make it live.  A preprocessed or constant
    /// multiplicity, or a main column of weight zero, is admitted; a global
    /// lookup is refused by [`check_zk_chip`]'s second rule.
    #[test]
    fn multiplicities_reading_main_columns_are_refused() {
        use crate::air::LookupScope;
        use crate::lookup::LookupKind;
        use p3_air::{PairCol, VirtualPairCol};
        let lookup = |multiplicity: VirtualPairCol<F>| {
            crate::Lookup::new(
                alloc::vec![VirtualPairCol::single_main(0)],
                multiplicity,
                LookupKind::Memory,
                LookupScope::Local,
            )
        };
        let refused = [
            VirtualPairCol::single_main(1),
            VirtualPairCol::new_main(alloc::vec![(2, F::NEG_ONE)], F::ONE),
            VirtualPairCol::new(
                alloc::vec![(PairCol::Preprocessed(0), F::ONE), (PairCol::Main(3), F::TWO)],
                F::ZERO,
            ),
        ];
        for m in refused {
            assert!(!multiplicity_is_constant_on_main(&lookup(m)), "a main-dependent multiplicity");
        }
        let admitted = [
            VirtualPairCol::single_preprocessed(0),
            VirtualPairCol::constant(F::ONE),
            VirtualPairCol::new(
                alloc::vec![(PairCol::Preprocessed(1), F::ONE), (PairCol::Main(0), F::ZERO)],
                F::ZERO,
            ),
        ];
        for m in admitted {
            assert!(multiplicity_is_constant_on_main(&lookup(m)), "a main-independent multiplicity");
        }
    }
}
