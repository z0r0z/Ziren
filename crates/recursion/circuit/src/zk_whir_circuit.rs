//! In-circuit verifier for the hiding (zero-knowledge) stacked-WHIR opening.
//!
//! Mirror of the host `zkm_pcs::whir::zk::verify_zk_whir_rounds` (crates/pcs/src/whir/zk.rs): the
//! same transcript (blinded stripe values, batching grind, `λ`, `μ`, then per stage `µ̃`, `ε`, the
//! folding sumcheck with its grinds, and but for the last stage the next commitment, its OOD answers,
//! the query grind, the query indices and `ρ`; then `µ⋆`, `γ⋆`, the disclosed `D`, the final grind and
//! the final queries), the same Merkle bindings (every round-0 leaf against its round's commitment,
//! every folded leaf, with the last oracle's mask row, against the previous round's root), and the
//! same terminal identity.
//!
//! Differences in form only, each an identity of the host's arithmetic:
//! * the auxiliary weight vectors are kept folded: the host scales a stage's vector by `ε`, adds the
//!   mask weights and folds its low bits by the stage's challenges; folding is linear, so the circuit
//!   folds each contribution where it is made (an OOD table `eq(pa, ·)` folds to `eq(γ, pa_low)·
//!   eq(pa_high, ·)`, a power run `c·x^j` folds blockwise to `c·x^(wk)·Σ_b eq(γ)[b]·x^b`);
//! * the final main weight is `Σ_constraints factor·⟨table, D_main⟩`, the table's inner product an MLE
//!   or a Horner evaluation.
//! The same algorithm is `contracts/starfish/e2e/zk/whir_split.py` and `ZkWhirStage.sol` in the EVM
//! verifier repo, checked against the native verifier on the real proofs and their mutations.
//!
//! Grinding at zero bits requires a zero witness (host `check_witness_canonical`), which the
//! challenger's `check_witness` does not check by itself.
//!
//! Shapes (round count, folds, stripes, query counts, domain sizes, offsets) are compile-time; a proof
//! of another shape is a different program.
use alloc::vec::Vec;

use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, TwoAdicField};
use zkm_pcs::whir::config::WhirConfig;
use zkm_pcs::whir::zk::{region_cells, zk_stages, ZkStage, EF_DIM, INPUT_MASK_ROWS, ZK_MASK_COORDS};
use zkm_pcs::zk_mask::{JAGGED_MASK_DEGREE, ZK_MASK_MAX_VARS};
use zkm_pcs::{InnerChallenge, InnerVal};
use zkm_recursion_compiler::ir::{Builder, Ext, Felt, SymbolicExt};

use crate::challenger::{CanObserveVariable, FieldChallengerVariable};
use crate::hash::FieldHasherVariable;
use crate::logup_gkr::{evaluate_mle_ext, observe_ext_element};
use crate::whir_circuit::{RecursiveStackedWhirProof, RecursiveWhirLeafOpening, RecursiveWhirMerkleOpening};
use crate::CircuitConfig;

extern crate alloc;

type E<C> = Ext<<C as zkm_recursion_compiler::ir::Config>::F, <C as zkm_recursion_compiler::ir::Config>::EF>;
type S<C> = SymbolicExt<<C as zkm_recursion_compiler::ir::Config>::F, <C as zkm_recursion_compiler::ir::Config>::EF>;

/// A cell claim on the mask region, the shared shape of `logup_gkr_zk::ZkCellClaimVariable` (zk-rec-gkr 9014abb):
/// `value = Σ_cells ef_cell_weights(o, w) + mask_claim_weights(offset, degree, point, ρ)` over the region's cells.
/// The mask degree is explicit (GKR 5, zerocheck 4), never inferred from the offset.
pub use crate::logup_gkr_zk::ZkCellClaimVariable;

/// The base-cell weights of a claim (host `expand_claim_host`), in the host's order. Native drops zero mask weights
/// before its region bound; a circuit cannot branch on a value, so every mask cell is bound to the region: stricter
/// only for a mask that would reach past the region with zero weights, which no honest claim does.
fn expand_claim<C: CircuitConfig>(builder: &mut Builder<C>, c: &ZkCellClaimVariable<C>, region: usize) -> Vec<(usize, S<C>)> {
    let mut out = Vec::new();
    for &(o, w) in &c.cells {
        assert!(o + EF_DIM <= region, "zk whir: a claim on a cell outside the mask region");
        for u in 0..EF_DIM {
            out.push((o + u, S::<C>::from(w) * basis::<C>(u)));
        }
    }
    if let Some((offset, degree, rho, point)) = &c.mask {
        assert!(*degree >= 1, "zk whir: a mask needs a positive degree");
        assert!(offset + point.len() * degree * EF_DIM <= region, "zk whir: a claim on a cell outside the mask region");
        let half = C::EF::TWO.inverse();
        let mut k = *offset;
        for &z in point {
            let mut power = S::<C>::ONE;
            for _ in 0..*degree {
                power *= z;
                let wv: E<C> = builder.eval((power.clone() - half) * *rho);
                for u in 0..EF_DIM {
                    out.push((k, S::<C>::from(wv) * basis::<C>(u)));
                    k += 1;
                }
            }
        }
    }
    out
}

/// The jagged reduction's side of the opening (host [`zkm_pcs::whir::zk::ZkJaggedInput`]).
#[derive(Clone)]
pub struct ZkJaggedInputVariable<C: CircuitConfig> {
    pub rho: E<C>,
    pub w_at_z: E<C>,
    pub final_claim: E<C>,
    pub jagged_offset: usize,
    pub blind_offset: usize,
}

/// The host mirror of a zk stacked-WHIR proof: the stacked mirror, with every folded leaf's codeword
/// row in `ef_values` and the last oracle's mask row (one base row of `EF_DIM`) in `values[0]`.
pub fn host_zk_whir_to_recursive<MT, Dig>(
    proof: &zkm_pcs::whir::stacked::StackedWhirProof<InnerVal, InnerChallenge, MT>,
) -> RecursiveStackedWhirProof<InnerVal, InnerChallenge, Dig>
where
    MT: p3_commit::Mmcs<InnerVal, Commitment = p3_symmetric::MerkleCap<InnerVal, Dig>, Proof = Vec<Dig>>,
    Dig: Copy,
{
    let whir = &proof.whir_proof;
    let msgs = |m: &[zkm_pcs::whir::proof::SumcheckPoly<InnerChallenge>]| {
        m.iter()
            .map(|p| {
                assert_eq!(p.0.len(), 3, "zk whir: degree-2 messages");
                [p.0[0], p.0[1], p.0[2]]
            })
            .collect::<Vec<_>>()
    };
    let ef_row = |v: &[InnerVal]| {
        v.chunks_exact(EF_DIM)
            .map(|c| {
                <InnerChallenge as BasedVectorSpace<InnerVal>>::from_basis_coefficients_iter(c.iter().copied())
                    .expect("EF limbs")
            })
            .collect::<Vec<_>>()
    };
    RecursiveStackedWhirProof {
        round_sumcheck_polys: whir.round_sumcheck_polys.iter().map(|r| msgs(r)).collect(),
        round_ood_answers: whir.round_ood_answers.clone(),
        round_commitments: whir
            .round_commitments
            .iter()
            .map(|c| {
                assert_eq!(c.roots().len(), 1, "zk whir: a height-0 cap");
                c.roots()[0]
            })
            .collect(),
        round_query_openings: whir
            .round_query_openings
            .iter()
            .enumerate()
            .map(|(i, op)| RecursiveWhirMerkleOpening {
                leaves: op
                    .leaves
                    .iter()
                    .map(|l| {
                        if i == 0 {
                            RecursiveWhirLeafOpening { values: l.values.clone(), ef_values: Vec::new(), path: l.proof.clone() }
                        } else {
                            assert!(!l.values.is_empty() && l.values.len() <= 2, "zk whir: folded leaf matrices");
                            assert_eq!(l.values[0].len() % EF_DIM, 0, "zk whir: folded row");
                            RecursiveWhirLeafOpening {
                                values: l.values[1..].to_vec(),
                                ef_values: ef_row(&l.values[0]),
                                path: l.proof.clone(),
                            }
                        }
                    })
                    .collect(),
            })
            .collect(),
        final_poly: whir.final_poly.clone(),
        final_sumcheck_polys: msgs(&whir.final_sumcheck_polys),
        folding_pow: whir.folding_pow.iter().map(|p| p.0).collect(),
        final_pow: whir.final_pow.0,
        batch_evaluations: proof.batch_evaluations.clone(),
        batch_grinding_witness: proof.batch_grinding_witness,
    }
}

/// In-circuit verifier of the zk stacked-WHIR opening, generic over the Merkle hasher.
pub struct RecursiveZkWhirVerifier<HV> {
    pub config: WhirConfig,
    pub log_stacking_height: u32,
    pub _hasher: core::marker::PhantomData<HV>,
}

fn basis<C: CircuitConfig>(u: usize) -> C::EF {
    C::EF::from_basis_coefficients_fn(|i| if i == u { C::F::ONE } else { C::F::ZERO })
}

/// `eq(point, ·)` over `2^{point.len()}` cells, LSB first (host `eq_lsb`).
fn eq_table<C: CircuitConfig>(builder: &mut Builder<C>, point: &[E<C>]) -> Vec<E<C>> {
    let mut t: Vec<E<C>> = alloc::vec![builder.constant(C::EF::ONE)];
    for &z in point {
        let half = t.len();
        let mut next = Vec::with_capacity(2 * half);
        let hi: Vec<E<C>> = t.iter().map(|&lo| builder.eval(lo * z)).collect();
        for x in 0..half {
            next.push(builder.eval(t[x] - hi[x]));
        }
        next.extend(hi);
        t = next;
    }
    t
}

/// `Π_j (a_j b_j + (1 − a_j)(1 − b_j))`.
fn lagrange_eq<C: CircuitConfig>(a: &[E<C>], b: &[E<C>]) -> S<C> {
    let mut acc = S::<C>::ONE;
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (S::<C>::from(x), S::<C>::from(y));
        acc *= x * y + (S::<C>::ONE - x) * (S::<C>::ONE - y);
    }
    acc
}

/// `x^e` for a felt `x` and a compile-time exponent.
fn felt_pow<C: CircuitConfig>(builder: &mut Builder<C>, x: Felt<C::F>, mut e: u64) -> Felt<C::F> {
    let mut r: Felt<C::F> = builder.constant(C::F::ONE);
    let mut b = x;
    while e > 0 {
        if e & 1 == 1 {
            r = builder.eval(r * b);
        }
        e >>= 1;
        if e > 0 {
            b = builder.eval(b * b);
        }
    }
    r
}

/// `g^index` for a compile-time `g` and LSB-first index bits.
fn exp_bits_lsb<C: CircuitConfig>(builder: &mut Builder<C>, base: C::F, bits: &[C::Bit]) -> Felt<C::F> {
    let mut result: Felt<C::F> = builder.constant(C::F::ONE);
    let mut pow = base;
    for bit in bits {
        let factor = C::select_const_f(builder, *bit, C::F::ONE, pow);
        result = builder.eval(result * factor);
        pow = pow * pow;
    }
    result
}

/// Host `check_witness_canonical`: zero bits take a zero witness and leave the transcript alone.
fn grind<C, FC>(builder: &mut Builder<C>, challenger: &mut FC, bits: usize, witness: Felt<C::F>)
where
    C: CircuitConfig,
    FC: FieldChallengerVariable<C, C::Bit>,
{
    if bits == 0 {
        builder.assert_felt_eq(witness, C::F::ZERO);
    } else {
        challenger.check_witness(builder, bits, witness);
    }
}

fn merkle_bind<C, HV>(
    builder: &mut Builder<C>,
    leaf: &[Felt<C::F>],
    path: &[HV::DigestVariable],
    bits: &[C::Bit],
    root: &HV::DigestVariable,
) where
    C: CircuitConfig,
    HV: FieldHasherVariable<C>,
{
    assert_eq!(path.len(), bits.len(), "zk whir: the path consumes every index bit");
    let mut digest = HV::hash(builder, leaf);
    for (level, sibling) in path.iter().enumerate() {
        let pair = HV::select_chain_digest(builder, bits[level], [digest, *sibling]);
        digest = HV::compress(builder, pair);
    }
    HV::assert_digest_eq(builder, digest, *root);
}

enum Constraint<C: CircuitConfig> {
    Lagrange { point: Vec<E<C>>, coeff: E<C>, vars: usize },
    /// The point `(x, x^2, x^4, …)` of a query `x`.
    Monomial { x: Felt<C::F>, coeff: E<C>, vars: usize },
}

fn main_len(st: &ZkStage) -> usize {
    st.main * st.width
}
fn main_vars(st: &ZkStage) -> usize {
    main_len(st).trailing_zeros() as usize
}
fn aux_len(st: &ZkStage) -> usize {
    st.aux * st.width
}
fn aux_vars(st: &ZkStage) -> usize {
    aux_len(st).next_power_of_two().trailing_zeros() as usize
}

impl<HV> RecursiveZkWhirVerifier<HV> {
    /// `Σ_b eq(γ)[b]·x^b` and `x^w` for a felt `x`.
    fn power_block<C: CircuitConfig>(builder: &mut Builder<C>, eqg: &[E<C>], x: Felt<C::F>) -> (E<C>, Felt<C::F>) {
        let mut acc = S::<C>::ZERO;
        let mut xp: Felt<C::F> = builder.constant(C::F::ONE);
        for &e in eqg {
            acc += S::<C>::from(e) * xp;
            xp = builder.eval(xp * x);
        }
        (builder.eval(acc), xp)
    }

    /// `out[i / w] += eq(γ)[i % w]·cur·x^(i − lo)` for `i` in `[lo, hi)`, blockwise.
    #[allow(clippy::too_many_arguments)]
    fn fold_run<C: CircuitConfig>(
        builder: &mut Builder<C>,
        out: &mut [S<C>],
        lo: usize,
        hi: usize,
        mut cur: E<C>,
        x: Felt<C::F>,
        xw: Felt<C::F>,
        e_block: E<C>,
        eqg: &[E<C>],
    ) {
        let w = eqg.len();
        let mut i = lo;
        while i < hi {
            if i % w == 0 && i + w <= hi {
                out[i / w] += S::<C>::from(cur) * e_block;
                cur = builder.eval(cur * xw);
                i += w;
            } else {
                out[i / w] += S::<C>::from(cur) * eqg[i % w];
                cur = builder.eval(cur * x);
                i += 1;
            }
        }
    }

    /// Verify a zk stacked-WHIR opening of `commitments` (round areas `round_areas`) at `point`, with
    /// the shard's cell claims and the jagged side. The caller has observed the commitments as the host
    /// flow does; `proof.batch_evaluations` = `[blinded stripe values, mask sums]`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify<C, FC>(
        &self,
        builder: &mut Builder<C>,
        commitments: &[HV::DigestVariable],
        round_areas: &[usize],
        point: &[E<C>],
        proof: &RecursiveStackedWhirProof<Felt<C::F>, E<C>, HV::DigestVariable>,
        shard_claims: &[ZkCellClaimVariable<C>],
        jagged: &ZkJaggedInputVariable<C>,
        challenger: &mut FC,
    ) where
        C: CircuitConfig,
        FC: FieldChallengerVariable<C, C::Bit> + CanObserveVariable<C, HV::DigestVariable>,
        HV: FieldHasherVariable<C>,
    {
        let config = &self.config;
        let lsh = self.log_stacking_height as usize;
        // ---- shape (host IncorrectShape errors; compile-time here)
        assert!(point.len() >= lsh && lsh >= 2, "zk whir: point too short");
        let (sp, bp) = point.split_at(lsh);
        assert!(commitments.len() == round_areas.len() && !round_areas.is_empty(), "zk whir: round count");
        let covered: Vec<usize> = round_areas
            .iter()
            .map(|&a| {
                assert!(a != 0 && a % (1usize << lsh) == 0, "zk whir: area alignment");
                a >> lsh
            })
            .collect();
        let total: usize = covered.iter().sum();
        assert!(total <= 1usize << bp.len(), "zk whir: more stripes than batch points");
        let region = region_cells(lsh);
        assert!(jagged.blind_offset + total * EF_DIM <= region, "zk whir: blinds outside the region");
        let n = config.round_parameters.len();
        let folds: Vec<usize> = config.round_parameters.iter().map(|rp| rp.folding_factor).collect();
        assert!(n >= 2 && folds.iter().sum::<usize>() <= lsh && config.starting_ood_samples == 0, "zk whir: schedule");
        let stages = zk_stages(config, lsh);
        assert_eq!(proof.round_commitments.len(), n - 1);
        assert_eq!(proof.round_ood_answers.len(), n - 1);
        assert_eq!(proof.round_sumcheck_polys.len(), n - 1);
        assert_eq!(proof.round_query_openings.len(), n);
        assert_eq!(proof.final_sumcheck_polys.len(), folds[n - 1]);
        assert_eq!(proof.folding_pow.len(), folds.iter().sum::<usize>() + n - 1 + 1);
        assert_eq!(proof.final_poly.len(), stages[n - 1].coefficients());
        assert!(
            proof.batch_evaluations.len() == 2
                && proof.batch_evaluations[0].len() == total
                && proof.batch_evaluations[1].len() == n + 1,
            "zk whir: blinded stripe values and mask sums"
        );
        assert!(point.len() <= ZK_MASK_MAX_VARS, "zk whir: mask point");
        let expanded: Vec<(E<C>, Vec<(usize, S<C>)>)> =
            shard_claims.iter().map(|c| (c.value, expand_claim::<C>(builder, c, region))).collect();
        let sent = &proof.batch_evaluations[0];
        let masks_sent = &proof.batch_evaluations[1];

        // ---- blinded values, batching grind, λ, μ
        for &v in sent {
            observe_ext_element::<C, FC>(builder, challenger, v);
        }
        let eq_bp = eq_table::<C>(builder, bp);
        let mut acc = S::<C>::ZERO;
        for (&e, &v) in eq_bp.iter().zip(sent.iter()) {
            acc += S::<C>::from(e) * v;
        }
        let jagged_value: E<C> = builder.eval(S::<C>::from(jagged.final_claim) - S::<C>::from(jagged.w_at_z) * acc);
        grind::<C, FC>(builder, challenger, config.batch_pow_bits, proof.batch_grinding_witness);
        let lambda = challenger.sample_ext(builder);
        // λ ≠ 0 (host DegenerateChallenge): a zero has no inverse
        let one: E<C> = builder.constant(C::EF::ONE);
        let _lambda_inv: E<C> = builder.eval(one / lambda);
        let mut flat: Vec<E<C>> = Vec::with_capacity(total);
        let mut pw = one;
        for _ in 0..total {
            flat.push(pw);
            pw = builder.eval(pw * lambda);
        }
        let last_coefficient = flat[total - 1];
        let inverse_last: E<C> = builder.eval(one / last_coefficient);
        let input = stages[0];
        let mu = challenger.sample_ext(builder);

        let mut target_s = S::<C>::ZERO;
        for (&g, &v) in flat.iter().zip(sent.iter()) {
            target_s += S::<C>::from(g) * v;
        }
        // stage-0 aux weights before ε: sparse (index → weight), at `cells_at + offset`
        let cells_at = INPUT_MASK_ROWS * input.width;
        let mut aux0: alloc::collections::BTreeMap<usize, S<C>> = alloc::collections::BTreeMap::new();
        let mut put = |i: usize, w: S<C>| {
            let e = aux0.entry(i).or_insert(S::<C>::ZERO);
            *e += w;
        };
        for (j, &g) in flat.iter().enumerate() {
            let gi: E<C> = builder.eval(g * inverse_last);
            for u in 0..EF_DIM {
                put(cells_at + jagged.blind_offset + j * EF_DIM + u, S::<C>::from(gi) * basis::<C>(u));
            }
        }
        // the jagged claim: mask_claim_weights(jagged_offset, 2, point, ρ) and −w(z*)·eq(bp, j) on blind j
        let half = C::EF::TWO.inverse();
        let mut jw: Vec<(usize, S<C>)> = Vec::new();
        {
            let mut k = 0usize;
            for &z in point {
                let mut power = S::<C>::ONE;
                for _ in 0..JAGGED_MASK_DEGREE {
                    power *= z;
                    let wv: E<C> = builder.eval((power.clone() - half) * jagged.rho);
                    for u in 0..EF_DIM {
                        let o = jagged.jagged_offset + k;
                        assert!(o < region, "zk whir: the jagged mask outside the region");
                        jw.push((o, S::<C>::from(wv) * basis::<C>(u)));
                        k += 1;
                    }
                }
            }
            for (j, &e) in eq_bp.iter().enumerate().take(total) {
                let wj: E<C> = builder.eval(S::<C>::ZERO - S::<C>::from(jagged.w_at_z) * e);
                for u in 0..EF_DIM {
                    jw.push((jagged.blind_offset + j * EF_DIM + u, S::<C>::from(wj) * basis::<C>(u)));
                }
            }
        }
        let mut power = mu;
        for (value, weights) in expanded
            .into_iter()
            .chain(core::iter::once((jagged_value, jw)))
        {
            let pl: E<C> = builder.eval(power * last_coefficient);
            target_s += S::<C>::from(pl) * value;
            for (o, w) in weights {
                put(cells_at + o, w * power);
            }
            power = builder.eval(power * mu);
        }
        let aux0: Vec<(usize, E<C>)> = aux0.into_iter().map(|(i, w)| (i, builder.eval(w))).collect();
        let mut target: E<C> = builder.eval(target_s);

        // ---- the stages
        let mut constraints: Vec<Constraint<C>> =
            alloc::vec![Constraint::Lagrange { point: sp.to_vec(), coeff: one, vars: lsh }];
        let mut all_fr: Vec<E<C>> = Vec::with_capacity(lsh);
        let mut pow_flat = 0usize;
        let mut claim: E<C> = builder.constant(C::EF::ZERO);
        let mut folded: Vec<E<C>> = Vec::new();
        let mut eqg_last: Vec<E<C>> = Vec::new();
        // the previous round's next_aux, described: (carried folded, OOD (c, pa), stir (c, x))
        let mut pending: Option<(Vec<E<C>>, Vec<(E<C>, Vec<E<C>>)>, Vec<(E<C>, Felt<C::F>)>)> = None;
        for s in 0..n {
            let stage = stages[s];
            let rc = &config.round_parameters[s];
            let mu_t = masks_sent[s];
            observe_ext_element::<C, FC>(builder, challenger, mu_t);
            let eps = challenger.sample_ext(builder);
            for c in constraints.iter_mut() {
                match c {
                    Constraint::Lagrange { coeff, .. } | Constraint::Monomial { coeff, .. } => {
                        *coeff = builder.eval(*coeff * eps)
                    }
                }
            }
            claim = builder.eval(S::<C>::from(mu_t) + S::<C>::from(eps) * target);
            let msgs: &[[E<C>; 3]] =
                if s + 1 == n { &proof.final_sumcheck_polys } else { &proof.round_sumcheck_polys[s] };
            assert_eq!(msgs.len(), rc.folding_factor, "zk whir: round messages");
            let mut gamma: Vec<E<C>> = Vec::with_capacity(rc.folding_factor);
            for (var, poly) in msgs.iter().enumerate() {
                let (c0, c1, c2) = (poly[0], poly[1], poly[2]);
                builder.assert_ext_eq(S::<C>::from(c0) + c0 + c1 + c2, S::<C>::from(claim));
                observe_ext_element::<C, FC>(builder, challenger, c0);
                observe_ext_element::<C, FC>(builder, challenger, c1);
                observe_ext_element::<C, FC>(builder, challenger, c2);
                let pow = proof.folding_pow[pow_flat];
                pow_flat += 1;
                grind::<C, FC>(builder, challenger, rc.pow_bits.get(var).copied().unwrap_or(0), pow);
                let r = challenger.sample_ext(builder);
                claim = builder.eval(S::<C>::from(c0) + S::<C>::from(c1) * r + S::<C>::from(c2) * r * r);
                all_fr.push(r);
                gamma.push(r);
            }
            // fold of this stage's aux weights: ε·fold(aux) + fold(mask weights U)
            let eqg = eq_table::<C>(builder, &gamma);
            let w = stage.width;
            assert_eq!(eqg.len(), w);
            let mut f: Vec<S<C>> = alloc::vec![S::<C>::ZERO; stage.aux];
            match pending.take() {
                None => {
                    for &(i, a) in &aux0 {
                        f[i / w] += S::<C>::from(a) * eqg[i % w];
                    }
                }
                Some((prev, oods, stirs)) => {
                    let prev_stage = stages[s - 1];
                    let co = ZK_MASK_COORDS * w;
                    for (j, &v) in prev.iter().enumerate() {
                        let i = co + j;
                        f[i / w] += S::<C>::from(v) * eqg[i % w];
                    }
                    let k = rc.folding_factor;
                    for (c, pa) in &oods {
                        let low = lagrange_eq::<C>(&gamma, &pa[..k]);
                        let cl: E<C> = builder.eval(low * *c);
                        let hi = eq_table::<C>(builder, &pa[k..]);
                        for (blk, slot) in f.iter_mut().enumerate() {
                            *slot += S::<C>::from(cl) * hi[blk];
                        }
                    }
                    let lo2 = co + prev_stage.aux;
                    let hi2 = co + stage.carried;
                    let base = (prev_stage.seeds + prev_stage.main) as u64;
                    for &(c, x) in &stirs {
                        let (e_block, xw) = Self::power_block::<C>(builder, &eqg, x);
                        let xb = felt_pow::<C>(builder, x, base);
                        let start: E<C> = builder.eval(S::<C>::from(c) * xb);
                        Self::fold_run::<C>(builder, &mut f, co, lo2, start, x, xw, e_block, &eqg);
                        Self::fold_run::<C>(builder, &mut f, lo2, hi2, c, x, xw, e_block, &eqg);
                    }
                }
            }
            let mut f: Vec<S<C>> = f.into_iter().map(|v| v * eps).collect();
            let mut s0 = S::<C>::ZERO;
            let mut s1 = S::<C>::ZERO;
            for (b, &e) in eqg.iter().enumerate() {
                s0 += e;
                s1 += S::<C>::from(e) * C::F::from_u32(b.count_ones());
            }
            if s == 0 {
                for u in 0..EF_DIM {
                    f[u] += s0.clone() * basis::<C>(u);
                    f[EF_DIM + u] += s1.clone() * basis::<C>(u);
                }
            } else {
                f[0] += s0;
                f[1] += s1;
            }
            folded = f.into_iter().map(|v| builder.eval(v)).collect();
            if s + 1 == n {
                eqg_last = eqg;
                break;
            }

            // ---- the next oracle: commitment, OOD, query grind, indices, rows, ρ
            let next = stages[s + 1];
            challenger.observe(builder, proof.round_commitments[s]);
            let answers = &proof.round_ood_answers[s];
            assert_eq!(answers.len(), rc.ood_samples, "zk whir: round ood count");
            let mut ood_points: Vec<(Vec<E<C>>, Vec<E<C>>)> = Vec::with_capacity(answers.len());
            for &a in answers {
                let pt: Vec<E<C>> = (0..main_vars(&next)).map(|_| challenger.sample_ext(builder)).collect();
                let pa: Vec<E<C>> = (0..aux_vars(&next)).map(|_| challenger.sample_ext(builder)).collect();
                observe_ext_element::<C, FC>(builder, challenger, a);
                ood_points.push((pt, pa));
            }
            let qp = proof.folding_pow[pow_flat];
            pow_flat += 1;
            grind::<C, FC>(builder, challenger, rc.queries_pow_bits, qp);
            let bits: Vec<Vec<C::Bit>> =
                (0..rc.num_queries).map(|_| challenger.sample_bits(builder, stage.domain_log)).collect();
            let openings = &proof.round_query_openings[s];
            let per = if s == 0 { commitments.len() } else { 1 };
            assert_eq!(openings.leaves.len(), bits.len() * per, "zk whir: query openings");
            let g = C::F::two_adic_generator(stage.domain_log);
            let mut stir: Vec<(Felt<C::F>, E<C>)> = Vec::with_capacity(bits.len());
            for (qi, b) in bits.iter().enumerate() {
                let row: Vec<S<C>> = if s == 0 {
                    let mut row = alloc::vec![S::<C>::ZERO; input.width];
                    let mut j = 0usize;
                    for ri in 0..commitments.len() {
                        let leaf = &openings.leaves[qi * per + ri];
                        assert_eq!(leaf.values.len(), covered[ri], "zk whir: stripe rows");
                        let felts: Vec<Felt<C::F>> = leaf.values.iter().flatten().copied().collect();
                        merkle_bind::<C, HV>(builder, &felts, &leaf.path, b, &commitments[ri]);
                        for vals in &leaf.values {
                            assert_eq!(vals.len(), input.width, "zk whir: stripe row width");
                            for (a, &x) in row.iter_mut().zip(vals) {
                                *a += S::<C>::from(flat[j]) * x;
                            }
                            j += 1;
                        }
                    }
                    row
                } else {
                    let leaf = &openings.leaves[qi];
                    assert!(leaf.values.is_empty() && leaf.ef_values.len() == stage.width, "zk whir: folded row");
                    let felts: Vec<Felt<C::F>> =
                        leaf.ef_values.iter().flat_map(|v| C::ext2felt(builder, *v)).collect();
                    merkle_bind::<C, HV>(builder, &felts, &leaf.path, b, &proof.round_commitments[s - 1]);
                    leaf.ef_values.iter().map(|&v| S::<C>::from(v)).collect()
                };
                let mut v = S::<C>::ZERO;
                for (a, &e) in row.into_iter().zip(&eqg) {
                    v += a * e;
                }
                let x = exp_bits_lsb::<C>(builder, g, b);
                stir.push((x, builder.eval(v)));
            }
            let rho = challenger.sample_ext(builder);
            let mut t = S::<C>::from(claim);
            let mut c = rho;
            let mut oods = Vec::with_capacity(ood_points.len());
            for ((pt, pa), &a) in ood_points.into_iter().zip(answers) {
                t += S::<C>::from(c) * a;
                constraints.push(Constraint::Lagrange { point: pt, coeff: c, vars: main_vars(&next) });
                oods.push((c, pa));
                c = builder.eval(c * rho);
            }
            let mut stirs = Vec::with_capacity(stir.len());
            for (x, value) in stir {
                t += S::<C>::from(c) * value;
                let xs = felt_pow::<C>(builder, x, stage.seeds as u64);
                let coeff: E<C> = builder.eval(S::<C>::from(c) * xs);
                constraints.push(Constraint::Monomial { x, coeff, vars: main_vars(&next) });
                stirs.push((c, x));
                c = builder.eval(c * rho);
            }
            target = builder.eval(t);
            pending = Some((folded.clone(), oods, stirs));
        }

        // ---- µ⋆, γ⋆, D, final grind, final queries
        let last = stages[n - 1];
        let mu_star = masks_sent[n];
        observe_ext_element::<C, FC>(builder, challenger, mu_star);
        // the grind before γ⋆: the last entry of `folding_pow`
        grind::<C, FC>(
            builder,
            challenger,
            zkm_pcs::whir::zk::final_mix_pow_bits(config),
            *proof.folding_pow.last().expect("zk whir: final mix pow"),
        );
        let gamma_star = challenger.sample_ext(builder);
        for &d in &proof.final_poly {
            observe_ext_element::<C, FC>(builder, challenger, d);
        }
        grind::<C, FC>(builder, challenger, config.final_pow_bits, proof.final_pow);
        let fo = &proof.round_query_openings[n - 1];
        assert_eq!(fo.leaves.len(), config.final_queries, "zk whir: final query count");
        let g = C::F::two_adic_generator(last.domain_log);
        for leaf in &fo.leaves {
            let b = challenger.sample_bits(builder, last.domain_log);
            assert!(
                leaf.ef_values.len() == last.width && leaf.values.len() == 1 && leaf.values[0].len() == EF_DIM,
                "zk whir: final row"
            );
            let mut felts: Vec<Felt<C::F>> = leaf.ef_values.iter().flat_map(|v| C::ext2felt(builder, *v)).collect();
            felts.extend(leaf.values[0].iter().copied());
            merkle_bind::<C, HV>(builder, &felts, &leaf.path, &b, &proof.round_commitments[n - 2]);
            let mut mask = S::<C>::ZERO;
            for (u, &v) in leaf.values[0].iter().enumerate() {
                mask += S::<C>::from(v) * basis::<C>(u);
            }
            let mut fold = S::<C>::ZERO;
            for (&a, &e) in leaf.ef_values.iter().zip(&eqg_last) {
                fold += S::<C>::from(a) * e;
            }
            let x = exp_bits_lsb::<C>(builder, g, &b);
            let mut h = S::<C>::ZERO;
            for &d in proof.final_poly.iter().rev() {
                h = h * x + d;
            }
            builder.assert_ext_eq(h, mask + S::<C>::from(gamma_star) * fold);
        }

        // ---- terminal identity
        let final_log = main_vars(&last) - folds[n - 1];
        let dmain: Vec<E<C>> = proof.final_poly[last.seeds..last.seeds + last.main].to_vec();
        assert_eq!(dmain.len(), 1usize << final_log);
        let mut main_part = S::<C>::ZERO;
        for c in &constraints {
            match c {
                Constraint::Lagrange { point, coeff, vars } => {
                    let k = vars - final_log;
                    let off = lsh - vars;
                    let factor = lagrange_eq::<C>(&point[..k], &all_fr[off..off + k]);
                    let tv = evaluate_mle_ext::<C>(builder, &dmain, &point[k..]);
                    main_part += factor * *coeff * tv;
                }
                Constraint::Monomial { x, coeff, vars } => {
                    let k = vars - final_log;
                    let off = lsh - vars;
                    let mut factor = S::<C>::ONE;
                    let mut xp = *x;
                    for y in &all_fr[off..off + k] {
                        let y = S::<C>::from(*y);
                        factor *= S::<C>::ONE - y + y * xp;
                        xp = builder.eval(xp * xp);
                    }
                    // ⟨pow_lsb(x^(2^k), …), D_main⟩ = D_main(x^(2^k)) (Horner)
                    let mut h = S::<C>::ZERO;
                    for &d in dmain.iter().rev() {
                        h = h * xp + d;
                    }
                    let hv: E<C> = builder.eval(h);
                    main_part += factor * *coeff * hv;
                }
            }
        }
        let mut aux_part = S::<C>::ZERO;
        for (&a, &d) in folded.iter().zip(&proof.final_poly[last.seeds + last.main..]) {
            aux_part += S::<C>::from(a) * d;
        }
        builder.assert_ext_eq(main_part + aux_part, S::<C>::from(mu_star) + S::<C>::from(gamma_star) * claim);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use p3_dft::Radix2DitParallel;
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use zkm_pcs::jagged_pcs::{JaggedMmcs, DEFAULT_BATCH_SIZE};
    use zkm_pcs::whir::config::WhirConfig;
    use zkm_pcs::whir::jagged::{whir_config_for_fold_schedule, JaggedWhirProverDataGeneric};
    use zkm_pcs::whir::mle::Mle;
    use zkm_pcs::whir::stacked::StackedWhirProof;
    use zkm_pcs::whir::stripes::interleave_multilinears_with_fixed_rate;
    use zkm_pcs::whir::zk::{commit_zk_whir_round, open_zk_whir_rounds, verify_zk_whir_rounds, zk_region, ZkJaggedInput};
    use zkm_pcs::zk_mask::{claim_over_cells, ef_cell_weights, mask_claim_weights, LibraMask, ZkCellClaim};

    /// A host claim in the shared shape: ef cells plus an optional `(offset, degree, ρ, point)` mask.
    #[derive(Clone)]
    struct HClaim {
        value: EF,
        cells: Vec<(usize, EF)>,
        mask: Option<(usize, usize, EF, Vec<EF>)>,
    }

    fn expand(c: &HClaim) -> ZkCellClaim<EF> {
        let mut weights: Vec<(usize, EF)> = c.cells.iter().flat_map(|&(o, w)| ef_cell_weights::<F, EF>(o, w)).collect();
        if let Some((o, d, rho, pt)) = &c.mask {
            weights.extend(mask_claim_weights::<F, EF>(*o, *d, pt, *rho));
        }
        ZkCellClaim { value: c.value, weights }
    }
    use zkm_pcs::zk_p2::ZkPoseidon2Challenger;
    use zkm_pcs::{InnerChallenge, InnerVal};
    use zkm_recursion_compiler::config::InnerConfig;
    use zkm_recursion_compiler::ir::Builder;

    use super::*;
    use crate::challenger::DuplexChallengerVariable;
    use crate::whir_circuit::read_stacked_whir_from_stream;
    use crate::whir_circuit::write_stacked_whir_to_stream;
    use crate::witness::{WitnessBlock, Witnessable};

    type F = InnerVal;
    type EF = InnerChallenge;
    type Ch = ZkPoseidon2Challenger;
    type HP = zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
    type Host = RecursiveStackedWhirProof<F, EF, [F; 8]>;
    const LSH: usize = 11;
    const JAGGED_AT: usize = 0;
    const BLINDS_AT: usize = 320;

    fn mmcs() -> JaggedMmcs {
        let perm = zkm_pcs::koala_bear_poseidon2::my_perm();
        JaggedMmcs::new(zkm_pcs::InnerHash::new(perm.clone()), zkm_pcs::InnerCompress::new(perm), 0)
    }

    /// The pcs zk WHIR test's schedule (folds 4/3/3, small grinds), with `zero_bits` grinds at zero bits.
    fn config(zero_bits: bool) -> WhirConfig {
        let mut cfg = whir_config_for_fold_schedule(LSH, &[4, 3, 3], 1);
        for rp in cfg.round_parameters.iter_mut() {
            rp.num_queries = 5;
            rp.ood_samples = 2;
            rp.queries_pow_bits = 2;
            rp.pow_bits = vec![1; rp.folding_factor];
        }
        cfg.final_queries = 5;
        cfg.final_pow_bits = 2;
        cfg.batch_pow_bits = 3;
        if zero_bits {
            cfg.batch_pow_bits = 0;
            cfg.round_parameters[0].pow_bits[1] = 0;
            cfg.round_parameters[1].queries_pow_bits = 0;
            // no final-query grind and no terminal-mix grind (the trailing `folding_pow` entry)
            cfg.final_pow_bits = 0;
        }
        cfg
    }

    fn ef(rng: &mut StdRng) -> EF {
        EF::from_basis_coefficients_iter((0..EF_DIM).map(|_| F::from_u32(rng.gen::<u32>() >> 2))).unwrap()
    }

    fn eq(point: &[EF]) -> Vec<EF> {
        let mut t = vec![EF::ONE];
        for &z in point {
            let half = t.len();
            t.resize(2 * half, EF::ZERO);
            for x in 0..half {
                let lo = t[x];
                t[x + half] = lo * z;
                t[x] = lo - t[x + half];
            }
        }
        t
    }

    struct Inst {
        cfg: WhirConfig,
        prep: Arc<JaggedWhirProverDataGeneric<JaggedMmcs>>,
        main: Arc<JaggedWhirProverDataGeneric<JaggedMmcs>>,
        point: Vec<EF>,
        claims: Vec<HClaim>,
        jagged: ZkJaggedInput,
        proof: StackedWhirProof<F, EF, JaggedMmcs>,
    }

    fn instance(seed: u64, zero_bits: bool) -> Inst {
        let cfg = config(zero_bits);
        let mut rng = StdRng::seed_from_u64(seed);
        let commit = |rng: &mut StdRng, stripes: usize, main: bool| {
            let cells: Vec<Vec<F>> = (0..stripes)
                .map(|_| (0..1usize << LSH).map(|_| F::from_u32(rng.gen::<u32>() >> 2)).collect())
                .collect();
            let il = interleave_multilinears_with_fixed_rate(
                DEFAULT_BATCH_SIZE,
                cells.iter().map(|s| Arc::new(Mle::from_values(s.clone()))).collect(),
                LSH as u32,
            );
            let (_, data) = commit_zk_whir_round::<JaggedMmcs, Radix2DitParallel<F>>(
                &il,
                Vec::new(),
                stripes << LSH,
                LSH as u32,
                mmcs(),
                Arc::new(Radix2DitParallel::default()),
                cfg.clone(),
                main,
            );
            (cells, data)
        };
        let (pc, prep) = commit(&mut rng, 3, false);
        let (mc, main) = commit(&mut rng, 2, true);
        let point: Vec<EF> = (0..LSH + 3).map(|_| ef(&mut rng)).collect();
        let (esp, ebp) = (eq(&point[..LSH]), eq(&point[LSH..]));
        let dense: EF = pc
            .iter()
            .chain(mc.iter())
            .enumerate()
            .map(|(j, s)| ebp[j] * esp.iter().zip(s).map(|(&e, &v)| e * v).sum::<EF>())
            .sum();
        let region = zk_region(&main).to_vec();
        // cells only; a degree-4 mask (zerocheck) plus skip cells; a degree-5 mask (GKR)
        let mk = |rng: &mut StdRng, cells: Vec<(usize, EF)>, mask: Option<(usize, usize, usize)>| {
            let mask = mask.map(|(o, d, n)| (o, d, ef(rng), (0..n).map(|_| ef(rng)).collect::<Vec<EF>>()));
            let mut c = HClaim { value: EF::ZERO, cells, mask };
            c.value = claim_over_cells::<F, EF>(&expand(&c).weights, &region);
            c
        };
        let claims = vec![
            mk(&mut rng, (0..4).map(|k| (600 + 7 * k, EF::from_u32(11 + k as u32))).collect(), None),
            mk(&mut rng, vec![(640, EF::from_u32(3)), (645, EF::from_u32(4))], Some((660, 4, 3))),
            mk(&mut rng, vec![], Some((730, 5, 4))),
        ];
        let native_claims: Vec<ZkCellClaim<EF>> = claims.iter().map(expand).collect();
        let mask = LibraMask::<EF>::from_cells(&region[JAGGED_AT..JAGGED_AT + 320], 2);
        let (rho, w_at_z) = (EF::from_u32(1234), EF::from_u32(5678));
        let jagged = ZkJaggedInput {
            rho,
            w_at_z,
            jagged_offset: JAGGED_AT,
            blind_offset: BLINDS_AT,
            final_claim: w_at_z * dense + rho * mask.evaluate(&point),
        };
        let proof = open_zk_whir_rounds::<Ch, JaggedMmcs, _, _>(
            &[&prep, &main],
            point.clone(),
            &native_claims,
            jagged,
            &mut Ch::new(),
            mmcs(),
            Arc::new(Radix2DitParallel::<F>::default()),
            Arc::new(Radix2DitParallel::<EF>::default()),
            cfg.clone(),
        );
        Inst { cfg, prep: Arc::new(prep), main: Arc::new(main), point, claims, jagged, proof }
    }

    fn roots(inst: &Inst) -> Vec<[F; 8]> {
        [&inst.prep, &inst.main].iter().map(|d| d.stacked_data.commitment.roots()[0]).collect()
    }

    fn native(inst: &Inst) -> bool {
        verify_zk_whir_rounds::<Ch, JaggedMmcs>(
            mmcs(),
            inst.cfg.clone(),
            LSH as u32,
            &[inst.prep.stacked_data.commitment.clone(), inst.main.stacked_data.commitment.clone()],
            &[3 << LSH, 2 << LSH],
            &inst.point,
            &inst.proof,
            &inst.claims.iter().map(expand).collect::<Vec<_>>(),
            inst.jagged,
            &mut Ch::new(),
        )
        .is_ok()
    }

    /// Build the circuit for `host` (the mirror, possibly tampered) and execute it in the recursion
    /// runtime; `prove` also proves the execution. Returns whether every assertion held.
    fn circuit(inst: &Inst, host: &Host, prove: bool) -> bool {
        let mut builder = Builder::<InnerConfig>::default();
        let rts = roots(inst);
        let commit_vars: Vec<[Felt<F>; 8]> =
            rts.iter().map(|d| core::array::from_fn(|i| d[i].read(&mut builder))).collect();
        let point_vars: Vec<Ext<F, EF>> = inst.point.iter().map(|x| x.read(&mut builder)).collect();
        let claim_vars: Vec<ZkCellClaimVariable<InnerConfig>> = inst
            .claims
            .iter()
            .map(|c| ZkCellClaimVariable {
                value: c.value.read(&mut builder),
                cells: c.cells.iter().map(|&(o, w)| (o, w.read(&mut builder))).collect(),
                mask: c.mask.as_ref().map(|(o, d, rho, pt)| (*o, *d, rho.read(&mut builder), pt.iter().map(|x| x.read(&mut builder)).collect())),
            })
            .collect();
        let jv = ZkJaggedInputVariable {
            rho: inst.jagged.rho.read(&mut builder),
            w_at_z: inst.jagged.w_at_z.read(&mut builder),
            final_claim: inst.jagged.final_claim.read(&mut builder),
            jagged_offset: inst.jagged.jagged_offset,
            blind_offset: inst.jagged.blind_offset,
        };
        let proof_var = read_stacked_whir_from_stream(host, &mut builder);
        let mut challenger = DuplexChallengerVariable::new(&mut builder);
        RecursiveZkWhirVerifier::<HP> { config: inst.cfg.clone(), log_stacking_height: LSH as u32, _hasher: Default::default() }
            .verify::<InnerConfig, _>(
                &mut builder,
                &commit_vars,
                &[3 << LSH, 2 << LSH],
                &point_vars,
                &proof_var,
                &claim_vars,
                &jv,
                &mut challenger,
            );
        let mut ws: Vec<WitnessBlock<InnerConfig>> = Vec::new();
        for d in &rts {
            for f in d {
                Witnessable::<InnerConfig>::write(f, &mut ws);
            }
        }
        for x in &inst.point {
            Witnessable::<InnerConfig>::write(x, &mut ws);
        }
        for c in &inst.claims {
            Witnessable::<InnerConfig>::write(&c.value, &mut ws);
            for (_, w) in &c.cells {
                Witnessable::<InnerConfig>::write(w, &mut ws);
            }
            if let Some((_, _, rho, pt)) = &c.mask {
                Witnessable::<InnerConfig>::write(rho, &mut ws);
                for x in pt {
                    Witnessable::<InnerConfig>::write(x, &mut ws);
                }
            }
        }
        for x in [&inst.jagged.rho, &inst.jagged.w_at_z, &inst.jagged.final_claim] {
            Witnessable::<InnerConfig>::write(x, &mut ws);
        }
        write_stacked_whir_to_stream::<InnerConfig, _>(host, &mut ws);
        let ops = builder.into_operations();
        if prove {
            crate::utils::tests::run_test_recursion(ops, ws);
            return true;
        }
        execute(ops, ws)
    }

    fn execute(
        ops: zkm_recursion_compiler::ir::TracedVec<zkm_recursion_compiler::ir::DslIr<InnerConfig>>,
        ws: Vec<WitnessBlock<InnerConfig>>,
    ) -> bool {
        use zkm_recursion_compiler::circuit::AsmCompiler;
        let mut compiler = AsmCompiler::<InnerConfig>::default();
        let program = Arc::new(compiler.compile(ops));
        let mut runtime = zkm_recursion_core::Runtime::<F, EF, _>::new(program, HP::default().perm.clone());
        runtime.witness_stream.extend(ws);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || runtime.run().is_ok())).unwrap_or(false)
    }

    /// The honest opening verifies natively and in the circuit (executed and proved).
    #[test]
    fn zk_whir_circuit_accepts_and_proves() {
        let inst = instance(7, false);
        assert!(native(&inst));
        let host = host_zk_whir_to_recursive::<JaggedMmcs, [F; 8]>(&inst.proof);
        assert!(circuit(&inst, &host, false));
        circuit(&inst, &host, true);
    }

    /// Grinds at zero bits: an honest proof (zero witnesses) verifies; a nonzero witness there, which
    /// the transcript never sees, is refused by both.
    #[test]
    fn zk_whir_circuit_zero_witness_at_zero_bits() {
        let inst = instance(9, true);
        assert!(native(&inst));
        let host = host_zk_whir_to_recursive::<JaggedMmcs, [F; 8]>(&inst.proof);
        assert!(circuit(&inst, &host, false));
        // folding_pow[1] is round 0's second variable (0 bits); round 1's query pow is entry 4 + 3 + 1
        let mix = inst.proof.whir_proof.folding_pow.len() - 1;
        for (what, k) in [
            ("batch", usize::MAX),
            ("fold r0 v1", 1usize),
            ("query r1", 8usize),
            ("terminal mix (trailing entry)", mix),
        ] {
            let mut bad = inst.proof.clone();
            if k == usize::MAX {
                bad.batch_grinding_witness = F::ONE;
            } else {
                bad.whir_proof.folding_pow[k].0 = F::ONE;
            }
            let bi = Inst { proof: bad, ..instance_clone(&inst) };
            assert!(!native(&bi), "native accepts a nonzero zero-bit witness: {what}");
            let h = host_zk_whir_to_recursive::<JaggedMmcs, [F; 8]>(&bi.proof);
            assert!(!circuit(&bi, &h, false), "circuit accepts a nonzero zero-bit witness: {what}");
        }
    }

    fn instance_clone(i: &Inst) -> Inst {
        Inst {
            cfg: i.cfg.clone(),
            prep: i.prep.clone(),
            main: i.main.clone(),
            point: i.point.clone(),
            claims: i.claims.clone(),
            jagged: i.jagged,
            proof: i.proof.clone(),
        }
    }

    /// Every value the proof carries, and the stage inputs: each mutation the native verifier refuses
    /// fails the circuit.
    #[test]
    fn zk_whir_circuit_refuses_what_native_refuses() {
        let inst = instance(7, false);
        let mut cases: Vec<(String, Inst)> = Vec::new();
        let mut add = |name: String, f: &dyn Fn(&mut Inst)| {
            let mut m = instance_clone(&inst);
            f(&mut m);
            cases.push((name, m));
        };
        let p = &inst.proof;
        for l in 0..2 {
            for k in 0..p.batch_evaluations[l].len() {
                add(format!("batch {l}/{k}"), &move |m| m.proof.batch_evaluations[l][k] += EF::ONE);
            }
        }
        add("batch pow".into(), &|m| m.proof.batch_grinding_witness += F::ONE);
        for k in 0..p.whir_proof.folding_pow.len() {
            add(format!("fold pow {k}"), &move |m| m.proof.whir_proof.folding_pow[k].0 += F::ONE);
        }
        add("final pow".into(), &|m| m.proof.whir_proof.final_pow.0 += F::ONE);
        for r in 0..p.whir_proof.round_sumcheck_polys.len() {
            for v in 0..p.whir_proof.round_sumcheck_polys[r].len() {
                for c in 0..3 {
                    add(format!("msg {r}/{v}/{c}"), &move |m| m.proof.whir_proof.round_sumcheck_polys[r][v].0[c] += EF::ONE);
                }
            }
        }
        for v in 0..p.whir_proof.final_sumcheck_polys.len() {
            add(format!("final msg {v}"), &move |m| m.proof.whir_proof.final_sumcheck_polys[v].0[1] += EF::ONE);
        }
        for r in 0..p.whir_proof.round_ood_answers.len() {
            for k in 0..p.whir_proof.round_ood_answers[r].len() {
                add(format!("ood {r}/{k}"), &move |m| m.proof.whir_proof.round_ood_answers[r][k] += EF::ONE);
            }
        }
        for r in 0..p.whir_proof.round_commitments.len() {
            add(format!("root {r}"), &move |m| {
                let mut roots = m.proof.whir_proof.round_commitments[r].roots().to_vec();
                roots[0][0] += F::ONE;
                m.proof.whir_proof.round_commitments[r] = p3_symmetric::MerkleCap::new(roots);
            });
        }
        for r in 0..p.whir_proof.round_query_openings.len() {
            let nl = p.whir_proof.round_query_openings[r].leaves.len();
            for q in [0, nl - 1] {
                let nm = p.whir_proof.round_query_openings[r].leaves[q].values.len();
                for mi in 0..nm {
                    let w = p.whir_proof.round_query_openings[r].leaves[q].values[mi].len();
                    for vi in [0, w - 1] {
                        add(format!("row {r}/{q}/{mi}/{vi}"), &move |m| {
                            m.proof.whir_proof.round_query_openings[r].leaves[q].values[mi][vi] += F::ONE
                        });
                    }
                }
                let pl = p.whir_proof.round_query_openings[r].leaves[q].proof.len();
                for pi in [0, pl - 1] {
                    add(format!("path {r}/{q}/{pi}"), &move |m| {
                        m.proof.whir_proof.round_query_openings[r].leaves[q].proof[pi][3] += F::ONE
                    });
                }
            }
        }
        for k in 0..p.whir_proof.final_poly.len() {
            add(format!("disclosed {k}"), &move |m| m.proof.whir_proof.final_poly[k] += EF::ONE);
        }
        add("claim value".into(), &|m| m.claims[0].value += EF::ONE);
        add("claim cell".into(), &|m| m.claims[0].cells[1].1 += EF::ONE);
        add("claim cell offset".into(), &|m| m.claims[1].cells[0].0 += 1);
        add("zerocheck mask rho".into(), &|m| m.claims[1].mask.as_mut().unwrap().2 += EF::ONE);
        add("zerocheck mask point".into(), &|m| m.claims[1].mask.as_mut().unwrap().3[2] += EF::ONE);
        add("zerocheck mask degree".into(), &|m| m.claims[1].mask.as_mut().unwrap().1 = 5);
        add("gkr mask degree".into(), &|m| m.claims[2].mask.as_mut().unwrap().1 = 4);
        add("gkr mask offset".into(), &|m| m.claims[2].mask.as_mut().unwrap().0 += 5);
        add("gkr claim value".into(), &|m| m.claims[2].value += EF::ONE);
        add("jagged final".into(), &|m| m.jagged.final_claim += EF::ONE);
        add("jagged rho".into(), &|m| m.jagged.rho += EF::ONE);
        add("jagged w".into(), &|m| m.jagged.w_at_z += EF::ONE);
        add("point".into(), &|m| m.point[3] += EF::ONE);
        add("point batch".into(), &|m| m.point[LSH + 1] += EF::ONE);
        let mut disagree = Vec::new();
        let n = cases.len();
        for (name, m) in cases {
            let nat = native(&m);
            let h = host_zk_whir_to_recursive::<JaggedMmcs, [F; 8]>(&m.proof);
            let cir = circuit(&m, &h, false);
            if nat || cir {
                disagree.push(format!("{name}: native {nat} circuit {cir}"));
            }
        }
        assert!(disagree.is_empty(), "{n} cases, accepted: {disagree:?}");
        eprintln!("zk whir circuit: {n} mutations, all refused natively and in the circuit");
    }
}
