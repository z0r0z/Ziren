//! The zero-knowledge stacked WHIR opening (feature `zk`): what the zk
//! compact shrink ring commits, opens and verifies in place of
//! [`super::stacked`].
//!
//! The plain stacked open is not hiding: it echoes every stripe's evaluation
//! at the stack point, the jagged layer sends the dense polynomial's value at
//! the jagged point, and every folded polynomial, out-of-domain answer, query
//! row and sumcheck message is a linear functional of the committed cells.
//! The zk opening is the zero-knowledge IOPP of Chiesa, Fenzi and
//! Weissenberg (ePrint 2026/391, Construction 11.1 over Reed–Solomon codes,
//! the unsalted commitments of its Appendix B) run on the stacked layout:
//!
//! * **hiding rows** — every row of an oracle (one column of its interleaved
//!   codeword) is the polynomial `ev(seed, X) + X^T·ev(main, X) +
//!   X^{T+ℓ}·ev(aux, X)`, where `T` is one more than the oracle's query count.
//!   The seeds make the opened evaluations of a row uniform, and with the
//!   extra coefficient an unopened leaf keeps enough entropy to be hashed
//!   without a salt.  The preprocessed round has zero seeds: the key commits
//!   it and its cells are public.
//! * **blinded stripe values** — the prover sends `v_j = S_j(sp) + δ_j` for
//!   every stripe `j` (prep and main rounds, round-major), with `δ_j` a fresh
//!   extension cell of the mask region, observes them, grinds
//!   `batch_pow_bits` and draws `λ` exactly as the plain stacked opening
//!   does.  The input oracle is `G = Σ_j λ^j·S_j` (with every row's seeds and
//!   the main round's last stripe's auxiliary block, scaled by `λ^L`); its
//!   claim is `Σ_j λ^j·v_j − Σ_j λ^j·δ_j`, the `δ` part a public linear
//!   functional of `G`'s auxiliary block.  The jagged identity
//!   `claim_J = w(z*)·Σ_j eq(bp, j)·S_j(sp) + ρ_J·h(z*)` becomes the cell
//!   claim `ρ_J·h(z*) − w(z*)·Σ_j eq(bp, j)·δ_j = claim_J − w(z*)·Σ_j
//!   eq(bp, j)·v_j`, so neither the dense polynomial's value at the jagged
//!   point nor any stripe's value is ever revealed, and the stripes are
//!   batched under a ground challenge as on main.
//! * **masked sumchecks** — each stage holds a mask polynomial `U = ŝ_0 +
//!   ŝ_1·(X_1 + … + X_k)` over its `k` row variables, `ŝ_e = Σ_{j ≤ k}
//!   σ_{j,e}·X_{j+1}⋯X_k`, whose values `ŝ_e(b)` sit in row `b`'s auxiliary
//!   block.  The prover sends `µ̃ = Σ_b U(b)`, the verifier draws `ε`, and the
//!   stage folds `U + ε·⟨weights, message⟩`.
//! * **code switch** — the next oracle re-encodes the fold: its main block
//!   is the folded main block, its auxiliary block holds its own masks, the
//!   folded auxiliary block and seeds, and a uniform pad.  The out-of-domain
//!   answer weighs the whole auxiliary block, the pad included, so it is
//!   uniform; a query value is a linear constraint on the new message.
//! * **base case** — the last oracle carries one uniform mask row `g`; the
//!   prover sends `µ⋆ = ⟨weights, g⟩`, the verifier draws `γ⋆`, and the prover
//!   discloses `D = g + γ⋆·fold` in place of the final polynomial.  Each final
//!   query checks `D(x) = g(x) + γ⋆·fold(x)`.
//! * **the mask region** — the first [`region_cells`] cells of the main
//!   round's extra entry hold every mask of the shard, laid out by
//!   [`crate::zk_mask::ZkCellLayout`], and the stripe blinds after them.  They
//!   are committed in `G`'s auxiliary block, so each value the verifier must
//!   learn of them, a [`ZkCellClaim`], is a linear constraint on `G`'s
//!   message, batched into the input claim with the powers of one challenge
//!   `μ`.
//!
//! The proof type is the stacked one: `batch_evaluations` carries `[[v_0, …,
//! v_{N−1}], [µ̃_0, …, µ̃_{n−1}, µ⋆]]` and `final_poly` carries `D`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField32, TwoAdicField};
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use p3_maybe_rayon::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::config::WhirRing;
use crate::jagged_pcs::jagged::{ChipTraceView, PrecomputedJaggedCommitGeneric};
use crate::jagged_pcs::{JaggedChallenge, JaggedCommitGeneric, JaggedDft, JaggedVal};
use crate::whir::config::WhirConfig;
use crate::whir::error::WhirVerifierError;
use crate::whir::jagged::{split_stripes_to_polys, JaggedWhirProverDataGeneric};
use crate::whir::merkle::{LeafOpening, MerkleOpening};
use crate::whir::mle::Mle;
use crate::whir::monomial::map_to_pow_lsb;
use crate::whir::proof::{ProofOfWork, WhirProof};
use crate::whir::stacked::{
    eq_weighted_sum, lambda_combination, StackedWhirProof, StackedWhirProverData,
};
use crate::whir::sumcheck::WhirFolder;
use crate::zk_mask::{
    ef_cell_weights, mask_claim_weights, ZkCellClaim, JAGGED_MASK_DEGREE, ZK_MASK_CELLS,
};

type F = JaggedVal;
type EF = JaggedChallenge;

/// The dimension of `EF` over `F`.
pub const EF_DIM: usize = <EF as BasedVectorSpace<F>>::DIMENSION;

fn ef_from_base(coefficients: &[F]) -> EF {
    <EF as BasedVectorSpace<F>>::from_basis_coefficients_iter(coefficients.iter().copied())
        .expect("one extension element per EF_DIM base coefficients")
}

/// The `u`-th basis element of `EF` over `F`.
fn basis(u: usize) -> EF {
    let mut unit = [F::ZERO; EF_DIM];
    unit[u] = F::ONE;
    ef_from_base(&unit)
}

/// Mask coordinates of a row: `ŝ_0(b)` and `ŝ_1(b)`, two extension elements.
pub const ZK_MASK_COORDS: usize = 2;

/// Auxiliary rows the input oracle's mask coordinates take: its rows are base
/// cells, so each extension coordinate spans `EF_DIM` of them.
pub const INPUT_MASK_ROWS: usize = ZK_MASK_COORDS * EF_DIM;

/// The cells of the mask region at log stacking height `lsh`:
/// [`ZK_MASK_CELLS`], or a quarter of a stripe on a stack too short for that.
pub fn region_cells(lsh: usize) -> usize {
    ZK_MASK_CELLS.min(1usize << (lsh - 1))
}

/// Uniform seed coefficients of a row an oracle's `queries` queries open:
/// one more than the queries, so an unopened leaf keeps the entropy of one
/// coefficient (Appendix B of the paper) and no salt is needed.
pub fn zk_seeds(queries: usize) -> usize {
    queries + 1
}

/// The row geometry of one stage's oracle: `width` rows, each of `seeds +
/// main + aux` coefficients, encoded on `2^domain_log` points.  The stage's
/// message lists the seed block, the main block and the auxiliary block,
/// each `width`-wide row-major, so row `b`'s coefficient `q` is message entry
/// `q·width + b` and folding the low `log2(width)` bits of an index folds the
/// rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkStage {
    pub width: usize,
    pub seeds: usize,
    pub main: usize,
    pub aux: usize,
    /// Entries of the previous stage's fold this oracle carries in its
    /// auxiliary block: the folded auxiliary block, then the folded seeds.
    pub carried: usize,
    pub domain_log: usize,
    pub queries: usize,
}

impl ZkStage {
    /// Uniform pad cells of this stage's auxiliary block after the row
    /// rounding (`aux` rows of `width`, less the mask coordinates and the
    /// carried entries): the cells that absorb the previous round's OOD
    /// answers.  Meaningless for the input stage (`carried == 0`).
    pub fn pad_cells(&self) -> usize {
        (self.aux * self.width).saturating_sub(ZK_MASK_COORDS * self.width + self.carried)
    }

    pub fn coefficients(&self) -> usize {
        self.seeds + self.main + self.aux
    }

    pub fn len(&self) -> usize {
        self.coefficients() * self.width
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn main_offset(&self) -> usize {
        self.seeds * self.width
    }

    fn aux_offset(&self) -> usize {
        (self.seeds + self.main) * self.width
    }

    fn main_len(&self) -> usize {
        self.main * self.width
    }

    fn aux_len(&self) -> usize {
        self.aux * self.width
    }

    fn main_vars(&self) -> usize {
        self.main_len().trailing_zeros() as usize
    }

    fn aux_vars(&self) -> usize {
        ceil_log2(self.aux_len())
    }

    /// Where the carried entries start in the auxiliary block of a folded
    /// oracle, after its own mask rows.
    fn carried_offset(&self) -> usize {
        ZK_MASK_COORDS * self.width
    }

    /// `log2` of the oracle's rate: `coefficients / 2^domain_log`.
    pub fn log_inv_rate(&self) -> f64 {
        self.domain_log as f64 - (self.coefficients() as f64).log2()
    }
}

fn ceil_log2(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

/// The stages of a zk opening at log stacking height `lsh` under `config`:
/// stage 0 is the input oracle `G`, stage `s ≥ 1` the oracle committed after
/// round `s − 1`'s fold.  A stage's queries are round `s`'s, the last stage's
/// the final queries.
pub fn zk_stages(config: &WhirConfig, lsh: usize) -> Vec<ZkStage> {
    let stages = zk_stages_unchecked(config, lsh);
    // The hiding budgets, enforced wherever a schedule is used: the prover,
    // the verifier and the circuit all derive their stages here.
    let violations = crate::zk_budget::ZkBudget::stage_violations(config, lsh);
    assert!(
        violations.is_empty(),
        "zk opening: the schedule breaks a hiding budget: {violations:?}"
    );
    stages
}

/// Prover side only (a hiding property, not a soundness one: the verifier does not check it).
/// The first stage `s >= 1` whose pad cells, after row rounding, fall short of
/// the OOD samples the previous round sends (each answer is one more evaluation
/// of the committed oracle that a pad cell must absorb).
pub(crate) fn stage_pad_shortfall(config: &WhirConfig, stages: &[ZkStage]) -> Option<&'static str> {
    stages.iter().enumerate().skip(1).any(|(s, st)| st.pad_cells() < config.round_parameters[s - 1].ood_samples)
        .then_some("a stage has fewer pad cells than OOD samples")
}

/// [`stage_pad_shortfall`] as a proving-time assertion.
fn assert_stage_pads(config: &WhirConfig, stages: &[ZkStage]) {
    if let Some(bad) = stage_pad_shortfall(config, stages) {
        panic!("zk opening: {bad}");
    }
}

/// [`zk_stages`] without the budget assertion (the budget itself reads it).
pub(crate) fn zk_stages_unchecked(config: &WhirConfig, lsh: usize) -> Vec<ZkStage> {
    let n = config.round_parameters.len();
    assert!(n >= 2, "zk opening: the schedule commits no folded oracle");
    let mut stages: Vec<ZkStage> = Vec::with_capacity(n);
    let mut rem = lsh;
    for s in 0..n {
        let k = config.round_parameters[s].folding_factor;
        assert!(rem >= k, "zk opening: the schedule folds more variables than a stripe has");
        let width = 1usize << k;
        let queries =
            if s + 1 < n { config.round_parameters[s].num_queries } else { config.final_queries };
        let (aux, carried, rate) = match stages.last() {
            None => {
                assert!(
                    region_cells(lsh).is_multiple_of(width),
                    "zk opening: the mask region does not split into the input rows"
                );
                (INPUT_MASK_ROWS + region_cells(lsh) / width, 0, config.starting_log_inv_rate)
            }
            Some(prev) => {
                let carried = prev.aux + prev.seeds;
                let pad = config.round_parameters[s - 1].ood_samples.max(1);
                let mut aux = ZK_MASK_COORDS + (carried + pad).div_ceil(width);
                // ZK-OOD-SEEDS.md F1: an auxiliary block of `2^v` entries sums
                // (under `eq`) to one, like the main block, so the OOD answer
                // could not tell `(main + c, aux - c)` from `(main, aux)`.
                // One more row of uniform pad breaks the power of two.
                if (aux * width).is_power_of_two() {
                    aux += 1;
                }
                (aux, carried, config.round_parameters[s - 1].log_inv_rate)
            }
        };
        let stage = ZkStage {
            width,
            seeds: zk_seeds(queries),
            main: (1usize << rem) / width,
            aux,
            carried,
            domain_log: rem - k + rate,
            queries,
        };
        assert!(
            stage.coefficients() <= 1usize << stage.domain_log,
            "zk opening: stage {s} rows of {} coefficients exceed their 2^{} points",
            stage.coefficients(),
            stage.domain_log
        );
        stages.push(stage);
        rem -= k;
    }
    stages
}

/// The mask region of a main round, read off its extra entry.
pub fn zk_region<MT: Mmcs<F>>(data: &JaggedWhirProverDataGeneric<MT>) -> &[F] {
    let lsh = data.log_stacking_height as usize;
    assert_eq!(
        data.stacked_data.stripes.len(),
        (data.area >> lsh) + 1,
        "zk masks: the round carries no extra entry"
    );
    let extras = data.stacked_data.stripes.last().expect("an extra entry").guts().as_slice();
    &extras[..region_cells(lsh)]
}

/// `n` uniformly random field elements from `rng`, filled in parallel from
/// per-block seeds drawn serially, so the cells are a function of `rng` alone.
pub(crate) fn random_cells(rng: &mut StdRng, n: usize) -> Vec<F> {
    const BLOCK: usize = 1 << 16;
    let seeds: Vec<[u8; 32]> = (0..n.div_ceil(BLOCK)).map(|_| rng.gen()).collect();
    let mut out = alloc::vec![F::ZERO; n];
    out.par_chunks_mut(BLOCK).zip(seeds.into_par_iter()).for_each(
        |(block, seed): (&mut [F], _)| {
            let mut block_rng = StdRng::from_seed(seed);
            for cell in block.iter_mut() {
                *cell = F::from_u32(block_rng.gen_range(0..F::ORDER_U32));
            }
        },
    );
    out
}

fn random_ef(rng: &mut StdRng, n: usize) -> Vec<EF> {
    random_cells(rng, n * EF_DIM).chunks_exact(EF_DIM).map(ef_from_base).collect()
}

/// `eq(point, ·)` over `2^{point.len()}` cells, bit `j` of the index the
/// variable `j`.
pub(crate) fn eq_lsb(point: &[EF]) -> Vec<EF> {
    let mut table = alloc::vec![EF::ONE];
    for &z in point {
        let half = table.len();
        table.resize(2 * half, EF::ZERO);
        for x in 0..half {
            let lo = table[x];
            table[x + half] = lo * z;
            table[x] = lo - table[x + half];
        }
    }
    table
}

/// `Π_i point_i^{bit_i(x)}` over `2^{point.len()}` cells: the monomial
/// weights of the point `(y, y^2, y^4, …)` of `y`.
fn pow_lsb(point: &[EF]) -> Vec<EF> {
    let mut table = alloc::vec![EF::ONE];
    for &p in point {
        let half = table.len();
        table.extend_from_within(..);
        for v in table[half..].iter_mut() {
            *v *= p;
        }
    }
    table
}

fn dot(a: &[EF], b: &[EF]) -> EF {
    a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x * y).sum()
}

/// `a ← a + c·(x^start, x^{start+1}, …)`.
fn add_powers(a: &mut [EF], c: EF, x: EF, start: u64) {
    const CHUNK: usize = 1 << 12;
    let step = x.exp_u64(CHUNK as u64);
    let first = c * x.exp_u64(start);
    let heads: Vec<EF> = core::iter::successors(Some(first), |&h| Some(h * step))
        .take(a.len().div_ceil(CHUNK))
        .collect();
    a.par_chunks_mut(CHUNK).zip(heads.into_par_iter()).for_each(|(chunk, head)| {
        let mut p = head;
        for v in chunk.iter_mut() {
            *v += p;
            p *= x;
        }
    });
}

/// Fold the low `k` bits of an index of `table` with `challenges`, the first
/// challenge on bit 0, as the folding sumcheck folds its message.
fn fold_low_bits(table: &mut Vec<EF>, challenges: &[EF]) {
    for &r in challenges {
        let half = table.len() / 2;
        for i in 0..half {
            let (lo, hi) = (table[2 * i], table[2 * i + 1]);
            table[i] = lo + r * (hi - lo);
        }
        table.truncate(half);
    }
}

/// The row polynomial with coefficients `coefficients` at `x`.
fn horner(coefficients: &[EF], x: EF) -> EF {
    coefficients.iter().rev().fold(EF::ZERO, |acc, &c| acc * x + c)
}

/// The mask coordinates `(ŝ_0(b), ŝ_1(b))` of the `2^k` rows of `σ` (`k + 1`
/// pairs): `ŝ_e(b) = Σ_j σ_{j,e}` over the `j` whose bits `j..k` of `b` are
/// all set, the values of `ŝ_e = Σ_j σ_{j,e}·X_{j+1}⋯X_k` on the cube.
fn mask_rows(sigma: &[[EF; 2]]) -> Vec<[EF; 2]> {
    let k = sigma.len() - 1;
    (0..1usize << k)
        .map(|b| {
            let mut s = [EF::ZERO; 2];
            for (j, sj) in sigma.iter().enumerate() {
                if b >> j == (1usize << (k - j)) - 1 {
                    s[0] += sj[0];
                    s[1] += sj[1];
                }
            }
            s
        })
        .collect()
}

/// `U`'s weight on mask coordinate `e` of row `b`: `1` on `ŝ_0`,
/// `popcount(b)` on `ŝ_1`, so that `Σ_b weights·coordinates = Σ_b U(b)` and the
/// multilinear extension in the row variables is `U` itself.
fn mask_weight(e: usize, b: usize) -> EF {
    if e == 0 {
        EF::ONE
    } else {
        EF::from_u32(b.count_ones())
    }
}

/// Add `U`'s weights to the auxiliary block `aux` of `stage`: on the input
/// oracle each coordinate is `EF_DIM` base rows, weighed by the basis.
fn add_mask_weights(aux: &mut [EF], stage: &ZkStage, input: bool) {
    let w = stage.width;
    for e in 0..ZK_MASK_COORDS {
        for b in 0..w {
            let weight = mask_weight(e, b);
            if input {
                for u in 0..EF_DIM {
                    aux[(e * EF_DIM + u) * w + b] += weight * basis(u);
                }
            } else {
                aux[e * w + b] += weight;
            }
        }
    }
}

/// The input oracle's mask coordinates for `σ` in base rows: row
/// `e·EF_DIM + u`, column `b` holds base coordinate `u` of `ŝ_e(b)`.
fn input_mask_cells(sigma: &[[EF; 2]]) -> Vec<F> {
    let rows = mask_rows(sigma);
    let w = rows.len();
    let mut cells = alloc::vec![F::ZERO; INPUT_MASK_ROWS * w];
    for (b, s) in rows.iter().enumerate() {
        for (e, value) in s.iter().enumerate() {
            let coords = <EF as BasedVectorSpace<F>>::as_basis_coefficients_slice(value);
            for (u, &c) in coords.iter().enumerate() {
                cells[(e * EF_DIM + u) * w + b] = c;
            }
        }
    }
    cells
}

fn random_sigma(rng: &mut StdRng, width: usize) -> Vec<[EF; 2]> {
    let k = width.trailing_zeros() as usize;
    random_ef(rng, 2 * (k + 1)).chunks_exact(2).map(|p| [p[0], p[1]]).collect()
}

/// Encode base-field rows: `blocks` concatenated are the `width`-wide
/// row-major coefficients, padded to `2^domain_log` coefficients a row.
fn encode_base<D: TwoAdicSubgroupDft<F>>(
    dft: &D,
    blocks: &[&[F]],
    width: usize,
    domain_log: usize,
) -> RowMajorMatrix<F> {
    let mut coefficients = Vec::with_capacity(width << domain_log);
    for block in blocks {
        coefficients.extend_from_slice(block);
    }
    assert!(coefficients.len() <= width << domain_log, "zk encode: rows exceed the domain");
    coefficients.resize(width << domain_log, F::ZERO);
    dft.dft_batch(RowMajorMatrix::new(coefficients, width)).to_row_major_matrix()
}

/// Encode extension rows as base-coordinate leaves.
fn encode_ext<EFD: TwoAdicSubgroupDft<EF>>(
    dft: &EFD,
    coefficients: &[EF],
    width: usize,
    domain_log: usize,
) -> RowMajorMatrix<F> {
    let mut padded = coefficients.to_vec();
    assert!(padded.len() <= width << domain_log, "zk encode: rows exceed the domain");
    padded.resize(width << domain_log, EF::ZERO);
    let ef_mat = dft.dft_batch(RowMajorMatrix::new(padded, width)).to_row_major_matrix();
    let base: Vec<F> = ef_mat
        .values
        .par_iter()
        .flat_map_iter(|e| {
            <EF as BasedVectorSpace<F>>::as_basis_coefficients_slice(e).to_vec().into_iter()
        })
        .collect();
    RowMajorMatrix::new(base, width * EF_DIM)
}

/// The stripes of a zk opening, per round: the stripes the jagged polynomial
/// covers (`area >> lsh`); the main (last) round also stores its extra entry.
struct ZkLayout {
    covered: Vec<usize>,
}

impl ZkLayout {
    fn new(covered: Vec<usize>) -> Self {
        assert!(!covered.is_empty(), "zk opening: no rounds");
        Self { covered }
    }

    fn main(&self) -> usize {
        self.covered.len() - 1
    }

    fn total(&self) -> usize {
        self.covered.iter().sum()
    }

    /// `λ^j` of every stripe, per round, in commit order.
    fn coefficients(&self, lambda: EF) -> Vec<Vec<EF>> {
        let mut power = EF::ONE;
        self.covered
            .iter()
            .map(|&c| {
                (0..c)
                    .map(|_| {
                        let out = power;
                        power *= lambda;
                        out
                    })
                    .collect()
            })
            .collect()
    }
}

/// The main round's extra entry: the mask region, `G`'s mask coordinates,
/// then every data stripe's seeds, zero-padded to a power of two.
struct InputExtras<'a> {
    cells: &'a [F],
    masks: &'a [F],
    seeds: &'a [F],
}

fn input_extras<'a>(
    extras: &'a [F],
    stage: &ZkStage,
    lsh: usize,
    stripes: usize,
) -> InputExtras<'a> {
    let (cells, rest) = extras.split_at(region_cells(lsh));
    let (masks, rest) = rest.split_at(INPUT_MASK_ROWS * stage.width);
    InputExtras { cells, masks, seeds: &rest[..stripes * stage.seeds * stage.width] }
}

/// Commit one round of the zk ring over the jagged layer's stripes, every
/// stripe a hiding row block.  A `main` round draws fresh seeds, `G`'s masks
/// and the mask region, and stores them after its stripes; a preprocessed
/// round has zero seeds and is deterministic.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn commit_zk_whir_round<MT, D>(
    stripes: &[Arc<Mle<F>>],
    chip_dims: Vec<(usize, u32)>,
    area: usize,
    log_stacking_height: u32,
    mmcs: MT,
    dft: Arc<D>,
    config: WhirConfig,
    main: bool,
) -> (JaggedCommitGeneric<MT>, JaggedWhirProverDataGeneric<MT>)
where
    MT: Mmcs<F, Commitment: Clone, ProverData<RowMajorMatrix<F>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<F> + Send + Sync,
{
    let lsh = log_stacking_height as usize;
    let polys = split_stripes_to_polys(stripes);
    assert_eq!(
        polys.len(),
        area >> lsh,
        "zk commit: {} stripes for an area of {area} cells at height 2^{lsh}",
        polys.len(),
    );
    for poly in &polys {
        assert_eq!(poly.guts().as_slice().len(), 1usize << lsh, "zk commit: a short stripe");
    }
    let stage = zk_stages(&config, lsh)[0];
    let w = stage.width;
    let mut stored = polys.clone();
    let matrices: Vec<RowMajorMatrix<F>> = if main {
        let mut rng = crate::zk_rng::rng();
        #[allow(unused_mut)]
        let mut cells = random_cells(&mut rng, region_cells(lsh));
        #[allow(unused_mut)]
        let mut masks = input_mask_cells(&random_sigma(&mut rng, w));
        #[allow(unused_mut)]
        let mut seeds = random_cells(&mut rng, polys.len() * stage.seeds * w);
        #[cfg(any(test, feature = "zk-test-hooks"))]
        {
            crate::zk_test_hooks::override_region(&mut cells);
            if crate::zk_test_hooks::whir_family_off(crate::zk_test_hooks::WHIR_STAGE_MASKS) {
                masks.iter_mut().for_each(|c| *c = F::ZERO);
            }
            if crate::zk_test_hooks::whir_family_off(crate::zk_test_hooks::WHIR_SEEDS) {
                seeds.iter_mut().for_each(|c| *c = F::ZERO);
            }
        }
        let last = polys.len() - 1;
        let matrices = polys
            .iter()
            .enumerate()
            .map(|(j, poly)| {
                let seed = &seeds[j * stage.seeds * w..(j + 1) * stage.seeds * w];
                let data = poly.guts().as_slice();
                if j == last {
                    encode_base(dft.as_ref(), &[seed, data, &masks, &cells], w, stage.domain_log)
                } else {
                    encode_base(dft.as_ref(), &[seed, data], w, stage.domain_log)
                }
            })
            .collect();
        let mut extras =
            Vec::with_capacity((cells.len() + masks.len() + seeds.len()).next_power_of_two());
        extras.extend_from_slice(&cells);
        extras.extend_from_slice(&masks);
        extras.extend_from_slice(&seeds);
        extras.resize(extras.len().next_power_of_two(), F::ZERO);
        stored.push(Arc::new(Mle::from_values(extras)));
        matrices
    } else {
        let zeros = alloc::vec![F::ZERO; stage.seeds * w];
        polys
            .iter()
            .map(|poly| {
                encode_base(dft.as_ref(), &[&zeros, poly.guts().as_slice()], w, stage.domain_log)
            })
            .collect()
    };

    let (commitment, prover_data) = mmcs.commit(matrices);
    let stacked_data =
        StackedWhirProverData { stripes: stored, prover_data, commitment: commitment.clone() };
    let commit = JaggedCommitGeneric::<MT> {
        original_commitment: commitment,
        chip_dims: chip_dims.clone(),
        area,
        log_stacking_height,
    };
    let whir_data =
        JaggedWhirProverDataGeneric::<MT> { stacked_data, chip_dims, area, log_stacking_height };
    (commit, whir_data)
}

/// [`crate::config::WhirRing::commit_multilinears`]'s default body with the
/// round committed by [`commit_zk_whir_round`]: the zk ring's preprocessed
/// round (`main = false`) and main round (`main = true`).
pub fn commit_multilinears_zk<R: WhirRing>(
    chip_traces: &[ChipTraceView],
    pin: Option<crate::jagged::AreaPin>,
    main: bool,
) -> PrecomputedJaggedCommitGeneric<R::WhirMmcs> {
    let input = crate::config::jagged_commit_input(chip_traces, pin);
    let cfg = R::whir_config(input.log_stacking_height as usize);
    let (commit, whir_data) = commit_zk_whir_round::<R::WhirMmcs, JaggedDft>(
        &input.interleaved_mles,
        input.chip_dims.clone(),
        input.area,
        input.log_stacking_height,
        R::whir_mmcs(),
        Arc::new(JaggedDft::default()),
        cfg,
        main,
    );
    let prover_data = crate::jagged_pcs::JaggedProverData::new(
        input.interleaved_mles,
        input.chip_dims,
        input.area,
        input.log_stacking_height,
    );
    PrecomputedJaggedCommitGeneric {
        packing: input.packing,
        commit,
        prover_data,
        whir_data,
        fixed_pad_columns: pin.map(|p| p.pad_columns),
    }
}

/// The message of the next stage: the folded main block, then an auxiliary
/// block of fresh mask coordinates, the folded auxiliary block and seeds, and
/// a uniform pad, under fresh seeds.
fn next_message(rng: &mut StdRng, stage: &ZkStage, next: &ZkStage, folded: &[EF]) -> Vec<EF> {
    debug_assert_eq!(folded.len(), stage.coefficients());
    debug_assert_eq!(next.main_len(), stage.main);
    debug_assert_eq!(next.carried, stage.aux + stage.seeds);
    let mut msg = alloc::vec![EF::ZERO; next.len()];
    msg[..next.main_offset()].copy_from_slice(&random_ef(rng, next.main_offset()));
    msg[next.main_offset()..next.aux_offset()]
        .copy_from_slice(&folded[stage.seeds..stage.seeds + stage.main]);
    let aux = &mut msg[next.aux_offset()..];
    let w = next.width;
    for (b, s) in mask_rows(&random_sigma(rng, w)).iter().enumerate() {
        aux[b] = s[0];
        aux[w + b] = s[1];
    }
    let carried = next.carried_offset();
    aux[carried..carried + stage.aux].copy_from_slice(&folded[stage.seeds + stage.main..]);
    aux[carried + stage.aux..carried + next.carried].copy_from_slice(&folded[..stage.seeds]);
    let pad = next.aux_len() - carried - next.carried;
    aux[carried + next.carried..].copy_from_slice(&random_ef(rng, pad));
    // Test-only: the stage's seeds, mask coordinates and pad off, by family.
    #[cfg(any(test, feature = "zk-test-hooks"))]
    {
        use crate::zk_test_hooks::{whir_family_off, WHIR_PADS, WHIR_SEEDS, WHIR_STAGE_MASKS};
        if whir_family_off(WHIR_SEEDS) {
            msg[..next.main_offset()].iter_mut().for_each(|c| *c = EF::ZERO);
        }
        let aux = &mut msg[next.aux_offset()..];
        if whir_family_off(WHIR_STAGE_MASKS) {
            for b in 0..w {
                aux[b] = EF::ZERO;
                aux[w + b] = EF::ZERO;
            }
        }
        if whir_family_off(WHIR_PADS) {
            aux[carried + next.carried..].iter_mut().for_each(|c| *c = EF::ZERO);
        }
    }
    msg
}

/// The jagged reduction's side of the opening: its mask challenge `ρ_J`, the
/// branching program's `w(z*)`, and where the jagged mask and the stripe
/// blinds sit in the region.  The verifier also holds the reduction's final
/// claim `claim_J`; the prover computes the cell claim's value off its cells.
#[derive(Clone, Copy, Debug)]
pub struct ZkJaggedInput {
    pub rho: EF,
    pub w_at_z: EF,
    pub jagged_offset: usize,
    pub blind_offset: usize,
    /// The reduction's final claim `q(z*)·w(z*) + ρ_J·h(z*)`, on the verifier.
    pub final_claim: EF,
}

/// The cell claim the jagged identity leaves once the stripe values are
/// blinded: weights `ρ_J·h(z*)` on the jagged mask and `−w(z*)·eq(bp, j)` on
/// stripe `j`'s blind, value `claim_J − w(z*)·Σ_j eq(bp, j)·v_j`.
fn jagged_claim_weights(
    jagged: &ZkJaggedInput,
    point: &[EF],
    eq_bp: &[EF],
    stripes: usize,
) -> Vec<(usize, EF)> {
    let mut weights =
        mask_claim_weights::<F, EF>(jagged.jagged_offset, JAGGED_MASK_DEGREE, point, jagged.rho);
    for (j, &e) in eq_bp.iter().enumerate().take(stripes) {
        weights
            .extend(ef_cell_weights::<F, EF>(jagged.blind_offset + j * EF_DIM, -jagged.w_at_z * e));
    }
    weights
}

/// The zk sibling of [`super::jagged::open_jagged_whir_rounds_generic`]: one
/// batched opening of every round committed by [`commit_zk_whir_round`] at
/// `eval_point` (stack coordinates first, then the batch coordinates), under
/// the zk schedule `config`.  The transcript: the blinded stripe values, the
/// batching grind, `λ`, `μ`, then per stage `µ̃`, `ε`, the folding sumcheck
/// and, but for the last stage, the next commitment, its out-of-domain
/// answers and the queries; then `µ⋆`, `γ⋆`, `D` and the final queries.
///
/// `shard_claims`: the shard's claims on the mask region (the LogUp-GKR's and
/// the zerocheck's); the jagged claim is built here.
#[allow(clippy::too_many_arguments)]
pub fn open_zk_whir_rounds<Challenger, MT, D, EFD>(
    rounds: &[&JaggedWhirProverDataGeneric<MT>],
    eval_point: Vec<EF>,
    shard_claims: &[ZkCellClaim<EF>],
    jagged: ZkJaggedInput,
    challenger: &mut Challenger,
    mmcs: MT,
    _dft: Arc<D>,
    ef_dft: Arc<EFD>,
    config: WhirConfig,
) -> StackedWhirProof<F, EF, MT>
where
    MT: Mmcs<F, Commitment: Clone, ProverData<RowMajorMatrix<F>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<F> + Send + Sync,
    EFD: TwoAdicSubgroupDft<EF>,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + Clone
        + Sync
        + CanObserve<<MT as Mmcs<F>>::Commitment>
        + 'static,
{
    let lsh = rounds[0].log_stacking_height as usize;
    assert!(eval_point.len() >= lsh, "zk open: the point is shorter than the stacking height");
    assert!(
        config.starting_ood_samples == 0,
        "zk open: the stacked schedule carries its OOD in round constraints"
    );
    let stages = zk_stages(&config, lsh);
    assert_stage_pads(&config, &stages);
    let n = stages.len();
    let (sp, bp) = eval_point.split_at(lsh);
    let layout = ZkLayout::new(rounds.iter().map(|r| r.area >> lsh).collect());
    for (r, round) in rounds.iter().enumerate() {
        assert_eq!(round.log_stacking_height as usize, lsh, "zk open: rounds disagree on height");
        let stored = layout.covered[r] + usize::from(r == layout.main());
        assert_eq!(
            round.stacked_data.stripes.len(),
            stored,
            "zk open: round {r} stores {} entries, its area says {stored}",
            round.stacked_data.stripes.len(),
        );
    }
    let total = layout.total();
    let eq_bp = eq_lsb(bp);
    assert!(total <= eq_bp.len(), "zk open: more stripes than batch points");
    assert!(total <= ZK_MAX_STRIPES, "zk open: more stripes than the batching term is sized for");
    let main_round = rounds[layout.main()];
    let main_stripes = layout.covered[layout.main()];
    assert!(main_stripes > 0, "zk open: the main round covers no stripe");
    let input = stages[0];
    let w = input.width;
    let extras = input_extras(
        main_round.stacked_data.stripes[main_stripes].guts().as_slice(),
        &input,
        lsh,
        main_stripes,
    );
    let region = extras.cells;
    assert!(
        jagged.blind_offset + total * EF_DIM <= region.len(),
        "zk open: the stripe blinds do not fit the mask region"
    );

    // The blinded stripe values, as the plain stacked open echoes its stripe
    // evaluations, then the batching grind and λ.
    let eq_sp = eq_lsb(sp);
    let mut sent: Vec<EF> = Vec::with_capacity(total);
    for round in rounds.iter() {
        let covered = round.area >> lsh;
        for stripe in round.stacked_data.stripes.iter().take(covered) {
            let j = sent.len();
            let blind = ef_from_base(
                &region[jagged.blind_offset + j * EF_DIM..jagged.blind_offset + (j + 1) * EF_DIM],
            );
            sent.push(eq_weighted_sum(&eq_sp, stripe.guts().as_slice()) + blind);
        }
    }
    for &v in &sent {
        challenger.observe_algebra_element(v);
    }
    let weights = jagged_claim_weights(&jagged, &eval_point, &eq_bp, total);
    let mut claims = shard_claims.to_vec();
    claims.push(ZkCellClaim {
        value: crate::zk_mask::claim_over_cells::<F, EF>(&weights, region),
        weights,
    });
    let batch_grinding_witness =
        crate::whir::grind::accelerated_grind(challenger, config.batch_pow_bits);
    let lambda: EF = challenger.sample_algebra_element();
    let coefficients = layout.coefficients(lambda);
    let last_coefficient = coefficients[layout.main()][main_stripes - 1];
    let mu: EF = challenger.sample_algebra_element();

    // G's message: the λ-combination of every stripe's rows.
    let mut msg = alloc::vec![EF::ZERO; input.len()];
    let seed_len = input.seeds * w;
    for (j, &g) in coefficients[layout.main()].iter().enumerate() {
        for (m, &s) in
            msg[..seed_len].iter_mut().zip(&extras.seeds[j * seed_len..(j + 1) * seed_len])
        {
            *m += g * s;
        }
    }
    {
        let weighted: Vec<(&[F], EF)> = rounds
            .iter()
            .zip(&coefficients)
            .flat_map(|(round, gs)| {
                round.stacked_data.stripes.iter().zip(gs).map(|(s, &g)| (s.guts().as_slice(), g))
            })
            .collect();
        let data = lambda_combination(&weighted, 1usize << lsh);
        msg[input.main_offset()..input.aux_offset()].copy_from_slice(&data);
    }
    for (m, &c) in msg[input.aux_offset()..].iter_mut().zip(extras.masks.iter().chain(extras.cells))
    {
        *m = last_coefficient * c;
    }

    // The input claim's weights: eq(sp) on the main block, the blinds and the
    // μ-batched cell claims on the region.
    let mut real = alloc::vec![EF::ZERO; input.len()];
    real[input.main_offset()..input.aux_offset()].copy_from_slice(&eq_sp);
    {
        let cells_at = input.aux_offset() + INPUT_MASK_ROWS * w;
        // `λ = 0` (probability `2^-155`) has no inverse: the verifier rejects
        // that transcript as degenerate, and the prover stops here rather
        // than emit a proof whose masks it cannot weight.  A resample would
        // change the transcript the verifier replays.
        let inverse_last = last_coefficient
            .try_inverse()
            .expect("degenerate challenge: the zk WHIR batching challenge λ is zero");
        let mut j = 0usize;
        for gs in &coefficients {
            for &g in gs {
                for u in 0..EF_DIM {
                    real[cells_at + jagged.blind_offset + j * EF_DIM + u] +=
                        g * inverse_last * basis(u);
                }
                j += 1;
            }
        }
        let mut power = mu;
        for c in &claims {
            for &(o, weight) in &c.weights {
                assert!(o < region.len(), "zk open: a claim on cell {o} outside the mask region");
                real[cells_at + o] += power * weight;
            }
            power *= mu;
        }
    }
    debug_assert_eq!(
        dot(&real, &msg),
        coefficients.iter().flatten().zip(&sent).map(|(&g, &v)| g * v).sum::<EF>()
            + last_coefficient * {
                let mut power = mu;
                let mut acc = EF::ZERO;
                for c in &claims {
                    acc += power * c.value;
                    power *= mu;
                }
                acc
            },
        "zk open: the input claim"
    );

    let mut rng = crate::zk_rng::rng();
    let mut masks_sent: Vec<EF> = Vec::with_capacity(n + 1);
    let mut round_sumcheck_polys = Vec::new();
    let mut final_sumcheck_polys = Vec::new();
    let mut round_ood_answers: Vec<Vec<EF>> = Vec::new();
    let mut round_commitments: Vec<MT::Commitment> = Vec::new();
    let mut round_query_openings: Vec<MerkleOpening<F, MT>> = Vec::new();
    let mut folding_pow: Vec<ProofOfWork<F>> = Vec::new();
    let mut prev_tree: Option<MT::ProverData<RowMajorMatrix<F>>> = None;
    let mut mask_row: Vec<EF> = Vec::new();
    let mut disclosed: Vec<EF> = Vec::new();
    let mut final_pow = ProofOfWork(F::ZERO);

    for s in 0..n {
        let stage = stages[s];
        let round_cfg = &config.round_parameters[s];
        let mut mask_weights = alloc::vec![EF::ZERO; stage.aux_len()];
        add_mask_weights(&mut mask_weights, &stage, s == 0);
        let mu_tilde = dot(&mask_weights, &msg[stage.aux_offset()..]);
        challenger.observe_algebra_element(mu_tilde);
        masks_sent.push(mu_tilde);
        let eps: EF = challenger.sample_algebra_element();
        let mut weight: Vec<EF> = real.par_iter().map(|&x| x * eps).collect();
        for (x, &m) in weight[stage.aux_offset()..].iter_mut().zip(&mask_weights) {
            *x += m;
        }
        let claimed_sum = dot(&weight, &msg);
        let mut folder = WhirFolder { f_vec: msg, weight, claimed_sum };
        let mut gamma = Vec::with_capacity(round_cfg.folding_factor);
        let polys = folder.fold_variables::<F, _>(
            round_cfg.folding_factor,
            &round_cfg.pow_bits,
            challenger,
            &mut gamma,
        );
        let sumcheck: Vec<_> = polys.iter().map(|(p, _)| p.clone()).collect();
        folding_pow.extend(polys.into_iter().map(|(_, pow)| pow));
        let WhirFolder { f_vec: folded, weight: folded_weight, .. } = folder;

        if s + 1 == n {
            final_sumcheck_polys = sumcheck;
            let mu_star = dot(&folded_weight, &mask_row);
            challenger.observe_algebra_element(mu_star);
            masks_sent.push(mu_star);
            // The grind before γ⋆ (see `final_mix_pow_bits`): the last entry
            // of `folding_pow`.
            folding_pow.push(ProofOfWork(crate::whir::grind::accelerated_grind(
                challenger,
                final_mix_pow_bits(&config),
            )));
            let gamma_star: EF = challenger.sample_algebra_element();
            disclosed = mask_row.iter().zip(&folded).map(|(&g, &f)| g + gamma_star * f).collect();
            for d in &disclosed {
                challenger.observe_algebra_element(*d);
            }
            final_pow = ProofOfWork(crate::whir::grind::accelerated_grind(
                challenger,
                config.final_pow_bits,
            ));
            let tree = prev_tree.as_ref().expect("a folded oracle");
            let domain_mask = (1usize << stage.domain_log) - 1;
            let leaves = (0..config.final_queries)
                .map(|_| {
                    let idx = challenger.sample_bits(stage.domain_log) & domain_mask;
                    let opening = mmcs.open_batch(idx, tree);
                    LeafOpening { values: opening.opened_values, proof: opening.opening_proof }
                })
                .collect();
            round_query_openings.push(MerkleOpening { leaves });
            break;
        }
        round_sumcheck_polys.push(sumcheck);

        let next = stages[s + 1];
        let next_msg = next_message(&mut rng, &stage, &next, &folded);
        let mut matrices =
            alloc::vec![encode_ext(ef_dft.as_ref(), &next_msg, next.width, next.domain_log)];
        if s + 2 == n {
            mask_row = random_ef(&mut rng, next.coefficients());
            #[cfg(any(test, feature = "zk-test-hooks"))]
            if crate::zk_test_hooks::whir_family_off(crate::zk_test_hooks::WHIR_MASK_ROW) {
                mask_row.iter_mut().for_each(|c| *c = EF::ZERO);
            }
            matrices.push(encode_ext(ef_dft.as_ref(), &mask_row, 1, next.domain_log));
        }
        let (commitment, this_tree) = mmcs.commit(matrices);
        challenger.observe(commitment.clone());
        round_commitments.push(commitment);

        let next_main = &next_msg[next.main_offset()..next.aux_offset()];
        let next_aux = &next_msg[next.aux_offset()..];
        let mut ood_points: Vec<(Vec<EF>, Vec<EF>)> = Vec::with_capacity(round_cfg.ood_samples);
        let mut ood_answers = Vec::with_capacity(round_cfg.ood_samples);
        for _ in 0..round_cfg.ood_samples {
            let pt: Vec<EF> =
                (0..next.main_vars()).map(|_| challenger.sample_algebra_element()).collect();
            let pt_aux: Vec<EF> =
                (0..next.aux_vars()).map(|_| challenger.sample_algebra_element()).collect();
            let answer =
                dot(&eq_lsb(&pt), next_main) + dot(&eq_lsb(&pt_aux)[..next.aux_len()], next_aux);
            challenger.observe_algebra_element(answer);
            ood_points.push((pt, pt_aux));
            ood_answers.push(answer);
        }
        round_ood_answers.push(ood_answers);

        folding_pow.push(ProofOfWork(crate::whir::grind::accelerated_grind(
            challenger,
            round_cfg.queries_pow_bits,
        )));
        let domain_mask = (1usize << stage.domain_log) - 1;
        let indices: Vec<usize> = (0..round_cfg.num_queries)
            .map(|_| challenger.sample_bits(stage.domain_log) & domain_mask)
            .collect();
        let generator = EF::two_adic_generator(stage.domain_log);
        let mut leaves_open = Vec::with_capacity(indices.len());
        let mut points = Vec::with_capacity(indices.len());
        for &idx in &indices {
            match prev_tree.as_ref() {
                None => {
                    for round in rounds.iter() {
                        let opening = mmcs.open_batch(idx, &round.stacked_data.prover_data);
                        leaves_open.push(LeafOpening {
                            values: opening.opened_values,
                            proof: opening.opening_proof,
                        });
                    }
                }
                Some(tree) => {
                    let opening = mmcs.open_batch(idx, tree);
                    leaves_open.push(LeafOpening {
                        values: opening.opened_values,
                        proof: opening.opening_proof,
                    });
                }
            }
            points.push(generator.exp_u64(idx as u64));
        }
        round_query_openings.push(MerkleOpening { leaves: leaves_open });

        let rho: EF = challenger.sample_algebra_element();
        let mut next_real = alloc::vec![EF::ZERO; next.len()];
        next_real[next.main_offset()..next.aux_offset()]
            .copy_from_slice(&folded_weight[stage.seeds..stage.seeds + stage.main]);
        {
            let aux = &mut next_real[next.aux_offset()..];
            let carried = next.carried_offset();
            aux[carried..carried + stage.aux]
                .copy_from_slice(&folded_weight[stage.seeds + stage.main..]);
            aux[carried + stage.aux..carried + next.carried]
                .copy_from_slice(&folded_weight[..stage.seeds]);
        }
        let mut c = rho;
        for (pt, pt_aux) in &ood_points {
            let main_eq = eq_lsb(pt);
            next_real[next.main_offset()..next.aux_offset()]
                .par_iter_mut()
                .zip(main_eq.par_iter())
                .for_each(|(x, &e)| *x += c * e);
            let aux_eq = eq_lsb(pt_aux);
            for (x, &e) in next_real[next.aux_offset()..].iter_mut().zip(&aux_eq) {
                *x += c * e;
            }
            c *= rho;
        }
        for &x in &points {
            add_powers(
                &mut next_real[next.main_offset()..next.aux_offset()],
                c,
                x,
                stage.seeds as u64,
            );
            let carried = next.aux_offset() + next.carried_offset();
            add_powers(
                &mut next_real[carried..carried + stage.aux],
                c,
                x,
                (stage.seeds + stage.main) as u64,
            );
            add_powers(&mut next_real[carried + stage.aux..carried + next.carried], c, x, 0);
            c *= rho;
        }

        msg = next_msg;
        real = next_real;
        prev_tree = Some(this_tree);
    }

    StackedWhirProof {
        whir_proof: WhirProof {
            round_sumcheck_polys,
            round_ood_answers,
            round_commitments,
            round_query_openings,
            final_poly: disclosed,
            final_sumcheck_polys,
            folding_pow,
            final_pow,
        },
        batch_evaluations: alloc::vec![sent, masks_sent],
        batch_grinding_witness,
    }
}

/// A main-block constraint the verifier tracks to the end: `coeff·eq(point,
/// ·)` or `coeff·Π_i point_i^{bit_i(·)}` over the `vars` main variables of the
/// stage that added it.
enum MainConstraint {
    Lagrange { point: Vec<EF>, coeff: EF, vars: usize },
    Monomial { point: Vec<EF>, coeff: EF, vars: usize },
}

/// The zk sibling of [`super::jagged::verify_jagged_whir_rounds`]: verify an
/// [`open_zk_whir_rounds`] proof of `commitments` (one per round, areas in
/// `round_areas`) at `point`, with the shard's cell claims and the jagged
/// reduction's side ([`ZkJaggedInput`], its `final_claim` the reduction's
/// final claim).
#[allow(clippy::too_many_arguments)]
pub fn verify_zk_whir_rounds<Challenger, MT>(
    mmcs: MT,
    config: WhirConfig,
    log_stacking_height: u32,
    commitments: &[<MT as Mmcs<F>>::Commitment],
    round_areas: &[usize],
    point: &[EF],
    proof: &StackedWhirProof<F, EF, MT>,
    shard_claims: &[ZkCellClaim<EF>],
    jagged: ZkJaggedInput,
    challenger: &mut Challenger,
) -> Result<(), WhirVerifierError>
where
    MT: Mmcs<F, Commitment: Clone> + Clone,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + Clone
        + Sync
        + CanObserve<<MT as Mmcs<F>>::Commitment>
        + 'static,
{
    let shape = |what: &str| WhirVerifierError::IncorrectShape(what.into());
    let lsh = log_stacking_height as usize;
    if point.len() < lsh || lsh < 2 {
        return Err(shape("point too short"));
    }
    let (sp, bp) = point.split_at(lsh);
    if commitments.len() != round_areas.len() || round_areas.is_empty() {
        return Err(shape("round count"));
    }
    let mut covered = Vec::with_capacity(round_areas.len());
    for &area in round_areas {
        if area == 0 || !area.is_multiple_of(1usize << lsh) {
            return Err(shape("area alignment"));
        }
        covered.push(area >> lsh);
    }
    let layout = ZkLayout::new(covered);
    let total = layout.total();
    if total > 1usize << bp.len() {
        return Err(shape("more stripes than batch points"));
    }
    if total > ZK_MAX_STRIPES {
        return Err(shape("more stripes than the batching term is sized for"));
    }
    let region = region_cells(lsh);
    if jagged.blind_offset + total * EF_DIM > region {
        return Err(shape("the stripe blinds do not fit the mask region"));
    }
    let n = config.round_parameters.len();
    let folds: Vec<usize> = config.round_parameters.iter().map(|rp| rp.folding_factor).collect();
    if n < 2 || folds.iter().sum::<usize>() > lsh || config.starting_ood_samples != 0 {
        return Err(shape("schedule"));
    }
    let stages = zk_stages(&config, lsh);
    let whir = &proof.whir_proof;
    {
        let expect = |what: &'static str, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(WhirVerifierError::IncorrectShape(alloc::format!(
                    "{what}: {got} entries, the configuration fixes {want}"
                )))
            }
        };
        let non_final = n - 1;
        expect("round_commitments", whir.round_commitments.len(), non_final)?;
        expect("round_ood_answers", whir.round_ood_answers.len(), non_final)?;
        expect("round_sumcheck_polys", whir.round_sumcheck_polys.len(), non_final)?;
        expect("round_query_openings", whir.round_query_openings.len(), n)?;
        expect("final_sumcheck_polys", whir.final_sumcheck_polys.len(), folds[n - 1])?;
        expect("folding_pow", whir.folding_pow.len(), folds.iter().sum::<usize>() + non_final + 1)?;
        expect("final_poly", whir.final_poly.len(), stages[n - 1].coefficients())?;
    }
    let (sent, masks_sent) = match proof.batch_evaluations.as_slice() {
        [sent, masks] if sent.len() == total && masks.len() == n + 1 => (sent, masks),
        _ => return Err(shape("blinded stripe values and mask sums")),
    };

    for &v in sent.iter() {
        challenger.observe_algebra_element(v);
    }
    let eq_bp = eq_lsb(bp);
    let jagged_weights = jagged_claim_weights(&jagged, point, &eq_bp, total);
    let jagged_value = jagged.final_claim
        - jagged.w_at_z * eq_bp.iter().zip(sent.iter()).map(|(&e, &v)| e * v).sum::<EF>();
    if !crate::whir::grind::check_witness_canonical(
        challenger,
        config.batch_pow_bits,
        proof.batch_grinding_witness,
    ) {
        return Err(WhirVerifierError::BatchPowMismatch);
    }
    let lambda: EF = challenger.sample_algebra_element();
    if lambda == EF::ZERO {
        return Err(WhirVerifierError::DegenerateChallenge(
            "the batching challenge is zero, so G carries no mask".into(),
        ));
    }
    let coefficients = layout.coefficients(lambda);
    let main_stripes = layout.covered[layout.main()];
    let last_coefficient = coefficients[layout.main()][main_stripes - 1];
    let input = stages[0];
    let mu: EF = challenger.sample_algebra_element();

    let mut target: EF =
        coefficients.iter().flatten().zip(sent.iter()).map(|(&g, &v)| g * v).sum::<EF>();
    let mut aux_real = alloc::vec![EF::ZERO; input.aux_len()];
    {
        let cells_at = INPUT_MASK_ROWS * input.width;
        let inverse_last = last_coefficient.inverse();
        let mut j = 0usize;
        for gs in &coefficients {
            for &g in gs {
                for u in 0..EF_DIM {
                    aux_real[cells_at + jagged.blind_offset + j * EF_DIM + u] +=
                        g * inverse_last * basis(u);
                }
                j += 1;
            }
        }
        if point.len() > crate::zk_mask::ZK_MASK_MAX_VARS {
            return Err(shape("mask point"));
        }
        let jagged_claim = ZkCellClaim { value: jagged_value, weights: jagged_weights };
        let mut power = mu;
        for c in shard_claims.iter().chain(core::iter::once(&jagged_claim)) {
            target += power * last_coefficient * c.value;
            for &(o, weight) in &c.weights {
                if o >= region {
                    return Err(shape("a claim on a cell outside the mask region"));
                }
                aux_real[cells_at + o] += power * weight;
            }
            power *= mu;
        }
    }
    let mut constraints: Vec<MainConstraint> =
        alloc::vec![MainConstraint::Lagrange { point: sp.to_vec(), coeff: EF::ONE, vars: lsh }];

    let verify_input_leaf = |leaf: &LeafOpening<F, MT>,
                             ri: usize,
                             idx: usize,
                             row: &mut [EF]|
     -> Result<(), WhirVerifierError> {
        let stripes = layout.covered[ri];
        if leaf.values.len() != stripes {
            return Err(shape("stripe rows"));
        }
        let dims: Vec<p3_matrix::Dimensions> = (0..stripes)
            .map(|_| p3_matrix::Dimensions {
                width: input.width,
                height: 1usize << input.domain_log,
            })
            .collect();
        let opened =
            p3_commit::BatchOpeningRef { opened_values: &leaf.values, opening_proof: &leaf.proof };
        mmcs.verify_batch(&commitments[ri], &dims, idx, opened).map_err(|_| shape("merkle"))?;
        for (values, &g) in leaf.values.iter().zip(&coefficients[ri]) {
            if values.len() != input.width {
                return Err(shape("stripe row width"));
            }
            for (v, &x) in row.iter_mut().zip(values.iter()) {
                *v += g * x;
            }
        }
        Ok(())
    };
    let verify_folded_leaf = |leaf: &LeafOpening<F, MT>,
                              commitment: &<MT as Mmcs<F>>::Commitment,
                              idx: usize,
                              stage: &ZkStage,
                              with_mask: bool|
     -> Result<(Vec<EF>, EF), WhirVerifierError> {
        let matrices = 1 + usize::from(with_mask);
        if leaf.values.len() != matrices
            || leaf.values[0].len() != stage.width * EF_DIM
            || (with_mask && leaf.values[1].len() != EF_DIM)
        {
            return Err(shape("folded row"));
        }
        let mut dims = alloc::vec![p3_matrix::Dimensions {
            width: stage.width * EF_DIM,
            height: 1usize << stage.domain_log
        }];
        if with_mask {
            dims.push(p3_matrix::Dimensions { width: EF_DIM, height: 1usize << stage.domain_log });
        }
        let opened =
            p3_commit::BatchOpeningRef { opened_values: &leaf.values, opening_proof: &leaf.proof };
        mmcs.verify_batch(commitment, &dims, idx, opened).map_err(|_| shape("merkle"))?;
        let row = leaf.values[0].chunks_exact(EF_DIM).map(ef_from_base).collect();
        let g = if with_mask { ef_from_base(&leaf.values[1]) } else { EF::ZERO };
        Ok((row, g))
    };
    let row_fold = |row: Vec<EF>, gamma: &[EF]| -> EF {
        Mle::from_row_major(RowMajorMatrix::new(row, 1)).eval_at::<EF>(gamma)[0]
    };

    let mut all_fr: Vec<EF> = Vec::with_capacity(lsh);
    let mut pow_flat = 0usize;
    let mut claim = EF::ZERO;
    let mut gamma: Vec<EF> = Vec::new();
    let mut folded_aux: Vec<EF> = Vec::new();
    for s in 0..n {
        let stage = stages[s];
        let round_cfg = &config.round_parameters[s];
        let mu_tilde = masks_sent[s];
        challenger.observe_algebra_element(mu_tilde);
        let eps: EF = challenger.sample_algebra_element();
        for c in constraints.iter_mut() {
            match c {
                MainConstraint::Lagrange { coeff, .. } | MainConstraint::Monomial { coeff, .. } => {
                    *coeff *= eps
                }
            }
        }
        for x in aux_real.iter_mut() {
            *x *= eps;
        }
        add_mask_weights(&mut aux_real, &stage, s == 0);
        claim = mu_tilde + eps * target;

        let msgs = if s + 1 == n {
            &whir.final_sumcheck_polys
        } else {
            whir.round_sumcheck_polys.get(s).ok_or_else(|| shape("round messages"))?
        };
        if msgs.len() != round_cfg.folding_factor {
            return Err(shape("round messages"));
        }
        gamma = Vec::with_capacity(round_cfg.folding_factor);
        for (var, poly) in msgs.iter().enumerate() {
            let c = &poly.0;
            if c.len() != 3 {
                return Err(shape("degree-2"));
            }
            let (c0, c1, c2) = (c[0], c[1], c[2]);
            if c0 + (c0 + c1 + c2) != claim {
                return Err(WhirVerifierError::SumcheckMismatch { round: s, var });
            }
            challenger.observe_algebra_element(c0);
            challenger.observe_algebra_element(c1);
            challenger.observe_algebra_element(c2);
            let pow = whir.folding_pow.get(pow_flat).ok_or_else(|| shape("folding pow"))?;
            pow_flat += 1;
            if !crate::whir::grind::check_witness_canonical(
                challenger,
                round_cfg.pow_bits.get(var).copied().unwrap_or(0),
                pow.0,
            ) {
                return Err(WhirVerifierError::PowMismatch { round: s, var });
            }
            let r: EF = challenger.sample_algebra_element();
            claim = c0 + c1 * r + c2 * r * r;
            all_fr.push(r);
            gamma.push(r);
        }
        folded_aux = aux_real.clone();
        fold_low_bits(&mut folded_aux, &gamma);
        if s + 1 == n {
            break;
        }

        let next = stages[s + 1];
        challenger.observe(
            whir.round_commitments.get(s).ok_or_else(|| shape("round commitment"))?.clone(),
        );
        let ood_answers = whir.round_ood_answers.get(s).ok_or_else(|| shape("round ood"))?;
        if ood_answers.len() != round_cfg.ood_samples {
            return Err(shape("round ood count"));
        }
        let mut ood_points: Vec<(Vec<EF>, Vec<EF>)> = Vec::with_capacity(ood_answers.len());
        for answer in ood_answers.iter() {
            let pt: Vec<EF> =
                (0..next.main_vars()).map(|_| challenger.sample_algebra_element()).collect();
            let pt_aux: Vec<EF> =
                (0..next.aux_vars()).map(|_| challenger.sample_algebra_element()).collect();
            challenger.observe_algebra_element(*answer);
            ood_points.push((pt, pt_aux));
        }

        let query_pow = whir.folding_pow.get(pow_flat).ok_or_else(|| shape("query pow"))?;
        pow_flat += 1;
        if !crate::whir::grind::check_witness_canonical(
            challenger,
            round_cfg.queries_pow_bits,
            query_pow.0,
        ) {
            return Err(WhirVerifierError::PowMismatch { round: s, var: usize::MAX });
        }
        let domain_mask = (1usize << stage.domain_log) - 1;
        let indices: Vec<usize> = (0..round_cfg.num_queries)
            .map(|_| challenger.sample_bits(stage.domain_log) & domain_mask)
            .collect();
        let openings =
            whir.round_query_openings.get(s).ok_or_else(|| shape("round query openings"))?;
        let leaves_per_query = if s == 0 { commitments.len() } else { 1 };
        if openings.leaves.len() != indices.len() * leaves_per_query {
            return Err(shape("query openings"));
        }
        let generator = EF::two_adic_generator(stage.domain_log);
        let mut stir: Vec<(EF, EF)> = Vec::with_capacity(indices.len());
        for (qi, &idx) in indices.iter().enumerate() {
            let row = if s == 0 {
                let mut row = alloc::vec![EF::ZERO; input.width];
                for ri in 0..commitments.len() {
                    verify_input_leaf(
                        &openings.leaves[qi * leaves_per_query + ri],
                        ri,
                        idx,
                        &mut row,
                    )?;
                }
                row
            } else {
                let commitment =
                    whir.round_commitments.get(s - 1).ok_or_else(|| shape("prev commitment"))?;
                verify_folded_leaf(&openings.leaves[qi], commitment, idx, &stage, false)?.0
            };
            stir.push((generator.exp_u64(idx as u64), row_fold(row, &gamma)));
        }

        let rho: EF = challenger.sample_algebra_element();
        target = claim;
        let mut next_aux = alloc::vec![EF::ZERO; next.aux_len()];
        let carried = next.carried_offset();
        next_aux[carried..carried + stage.aux].copy_from_slice(&folded_aux);
        let mut c = rho;
        for ((pt, pt_aux), &answer) in ood_points.into_iter().zip(ood_answers) {
            target += c * answer;
            for (x, &e) in next_aux.iter_mut().zip(&eq_lsb(&pt_aux)) {
                *x += c * e;
            }
            constraints.push(MainConstraint::Lagrange {
                point: pt,
                coeff: c,
                vars: next.main_vars(),
            });
            c *= rho;
        }
        for (x, value) in stir {
            target += c * value;
            add_powers(
                &mut next_aux[carried..carried + stage.aux],
                c,
                x,
                (stage.seeds + stage.main) as u64,
            );
            add_powers(&mut next_aux[carried + stage.aux..carried + next.carried], c, x, 0);
            constraints.push(MainConstraint::Monomial {
                point: map_to_pow_lsb(x, next.main_vars()),
                coeff: c * x.exp_u64(stage.seeds as u64),
                vars: next.main_vars(),
            });
            c *= rho;
        }
        aux_real = next_aux;
    }

    let last = stages[n - 1];
    let mu_star = masks_sent[n];
    challenger.observe_algebra_element(mu_star);
    let mix_pow = whir.folding_pow.last().ok_or_else(|| shape("final mix pow"))?;
    if !crate::whir::grind::check_witness_canonical(
        challenger,
        final_mix_pow_bits(&config),
        mix_pow.0,
    ) {
        return Err(WhirVerifierError::PowMismatch { round: n, var: usize::MAX - 1 });
    }
    let gamma_star: EF = challenger.sample_algebra_element();
    let disclosed = &whir.final_poly;
    for d in disclosed.iter() {
        challenger.observe_algebra_element(*d);
    }
    if !crate::whir::grind::check_witness_canonical(
        challenger,
        config.final_pow_bits,
        whir.final_pow.0,
    ) {
        return Err(WhirVerifierError::PowMismatch { round: n, var: usize::MAX });
    }
    let final_openings =
        whir.round_query_openings.get(n - 1).ok_or_else(|| shape("final openings"))?;
    if final_openings.leaves.len() != config.final_queries {
        return Err(shape("final query count"));
    }
    let last_commitment =
        whir.round_commitments.get(n - 2).ok_or_else(|| shape("final commitment"))?;
    let generator = EF::two_adic_generator(last.domain_log);
    let domain_mask = (1usize << last.domain_log) - 1;
    for leaf in &final_openings.leaves {
        let idx = challenger.sample_bits(last.domain_log) & domain_mask;
        let (row, g) = verify_folded_leaf(leaf, last_commitment, idx, &last, true)?;
        let x = generator.exp_u64(idx as u64);
        if horner(disclosed, x) != g + gamma_star * row_fold(row, &gamma) {
            return Err(WhirVerifierError::TerminalMismatch);
        }
    }

    let final_log = last.main_vars() - folds[n - 1];
    let lagrange_eq = |a: &[EF], b: &[EF]| -> EF {
        a.iter().zip(b).map(|(&x, &y)| x * y + (EF::ONE - x) * (EF::ONE - y)).product()
    };
    let monomial_fold = |a: &[EF], b: &[EF]| -> EF {
        a.iter().zip(b).map(|(&x, &y)| EF::ONE - y + y * x).product()
    };
    let mut main_weight = alloc::vec![EF::ZERO; 1usize << final_log];
    for c in &constraints {
        let (table, factor) = match c {
            MainConstraint::Lagrange { point: p, coeff, vars } => {
                let k = vars - final_log;
                let offset = lsh - vars;
                (eq_lsb(&p[k..]), *coeff * lagrange_eq(&p[..k], &all_fr[offset..offset + k]))
            }
            MainConstraint::Monomial { point: p, coeff, vars } => {
                let k = vars - final_log;
                let offset = lsh - vars;
                (pow_lsb(&p[k..]), *coeff * monomial_fold(&p[..k], &all_fr[offset..offset + k]))
            }
        };
        for (x, &t) in main_weight.iter_mut().zip(&table) {
            *x += factor * t;
        }
    }
    let main_part: EF = main_weight
        .iter()
        .zip(&disclosed[last.seeds..last.seeds + last.main])
        .map(|(&a, &b)| a * b)
        .sum();
    let aux_part: EF =
        folded_aux.iter().zip(&disclosed[last.seeds + last.main..]).map(|(&a, &b)| a * b).sum();
    if main_part + aux_part != mu_star + gamma_star * claim {
        return Err(WhirVerifierError::TerminalMismatch);
    }
    Ok(())
}

/// Most bits of grinding the final mix `γ⋆` is given: what the last oracle's
/// proximity-gap term falls short of the component target by (see
/// [`final_mix_bits`]), rounded up.
pub const ZK_FINAL_MIX_POW_BITS: usize = 14;

/// Bits ground after `µ⋆` is absorbed and before `γ⋆` is drawn.  The grind
/// sits BEFORE the challenge it protects: an attempt at another `γ⋆` (another
/// `µ⋆`, another earlier message) costs `2^bits` hashes.  A grind after `γ⋆`
/// is known would only price the final queries, which `final_pow_bits`
/// already does.  It is `final_pow_bits` capped at [`ZK_FINAL_MIX_POW_BITS`],
/// so the test and hook schedules (which set every grind low) stay cheap and
/// the shipped schedule (27) grinds exactly 14.
pub fn final_mix_pow_bits(config: &WhirConfig) -> usize {
    config.final_pow_bits.min(ZK_FINAL_MIX_POW_BITS)
}

/// The error of the final mix `D = g + γ⋆·fold(f_{n-1})` of the last stage
/// `last`, in bits and before grinding: the proximity-gap/mutual-correlated-
/// agreement term of two words over the last oracle's code, the same
/// [`fold_soundness_bits_at`] charges every folding step (CFW26 Theorem 7.1
/// splits it as `ε_MCA + Λ·ε_PIL(C, 1, 2)`; at the last oracle's `2^-13.27`
/// rate it is about 119.5 bits at the shipped schedule).
pub fn final_mix_bits(last: &ZkStage, m: usize) -> f64 {
    // Maximum-degree convention: a row polynomial of `coefficients` entries has
    // degree `coefficients - 1`, and the BCHKS25 interpolant is charged with
    // that degree.  The rate rho = (coefficients - 1) / 2^domain_log is used for
    // everything the bound reads: the interpolation degree, the list size and
    // the proximity radius gamma = 1 - sqrt(rho) - sqrt(rho)/(2m) (the radius
    // moves with rho, it is NOT kept at the coefficient-count radius).
    let log_inv_rate = last.domain_log as f64 - ((last.coefficients() - 1) as f64).log2();
    fold_soundness_bits_at(log_inv_rate, last.domain_log, m)
}

/// The terminal mix `γ⋆` of `config` at `lsh` in bits: the last oracle's
/// proximity-gap term, floored, plus the exact credit of the grind before the
/// challenge ([`final_mix_pow_bits`]).  The production resolver asserts it
/// reaches the component target.
pub fn terminal_mix_credit(config: &WhirConfig, lsh: usize) -> f64 {
    let last = *zk_stages(config, lsh).last().expect("a stage");
    final_mix_bits(&last, zk_compact_parameters().johnson_m).floor()
        + crate::zk_budget::effective_grind_bits(final_mix_pow_bits(config))
}

/// What one query is worth at the fractional rate `2^-log_inv_rate` under the
/// Johnson bound with multiplicity `m`: `−log2(sqrt(ρ)·(1 + 1/(2m)))`.
pub fn bits_per_query_johnson_at(log_inv_rate: f64, m: usize) -> f64 {
    log_inv_rate / 2.0 - (1.0 + 1.0 / (2.0 * m as f64)).log2()
}

/// [`super::jagged::fold_soundness_bits`] at a fractional rate: the folding
/// error `3L/|F|` plus BCHKS25 Theorem 4.2's proximity gap for two functions
/// over a code of `2^log_len` points.
pub fn fold_soundness_bits_at(log_inv_rate: f64, log_len: usize, m: usize) -> f64 {
    let rho = 2f64.powf(-log_inv_rate);
    let sqrt_rho = rho.sqrt();
    let n = 2f64.powi(log_len as i32);
    // The smaller of two valid bounds is charged (see `jagged::fold_soundness_bits`):
    // DKT26 Theorem 4.4 (exact) and BCHKS25 Theorem 1.5 at max(m, 3).
    let (dkt_gap, dkt_list) = super::jagged::dkt_bounds(
        n * rho,
        n,
        super::jagged::DktRadius::Multiplicity(m),
        1.0,
    );
    let t = super::jagged::theorem_m(m) as f64 + 0.5;
    let gamma = 1.0 - sqrt_rho - sqrt_rho / (2.0 * m as f64);
    let bchks_gap =
        (2.0 * t.powi(5) + 3.0 * t * gamma * rho) * n / (3.0 * rho * sqrt_rho) + t / sqrt_rho;
    let bchks_list = t / sqrt_rho;
    let (list, gap) = if 3.0 * dkt_list + dkt_gap <= 3.0 * bchks_list + bchks_gap {
        (dkt_list, dkt_gap)
    } else {
        (bchks_list, bchks_gap)
    };
    let log_field = EF_DIM as f64 * (<F as p3_field::PrimeField64>::ORDER_U64 as f64).log2();
    log_field - (3.0 * list + gap).log2()
}

/// The most stripes one zk opening batches under its single batching challenge
/// (prover and verifier both refuse more).  The stripes are a curve of degree
/// `M = stripes - 1` over the first oracle's code, so the batching error is
/// `M` times the proximity-gap term ([`super::jagged::batching_soundness_bits`],
/// BCHKS25 Theorem 4.2 with the literal multiplicity `max(2m, 3)`, over the
/// plain code of `2^(lsh + rate)` points): 103.57 raw bits at this cap and the
/// first oracle's `2^-5` rate, which the 27-bit batching grind lifts to
/// 130.6, above the 129.5 credited target.  The zk shrink shard batches 6
/// stripes.  This term is the one the 112-bit raw floor does NOT reach: it
/// relies on the grind.
pub const ZK_MAX_STRIPES: usize = 544;

/// The batching challenge's proximity-gap error at the first oracle of
/// `config` for `stripes` stripes, in bits before grinding.
pub fn zk_batching_bits(config: &WhirConfig, lsh: usize, m: usize, stripes: usize) -> f64 {
    let first = zk_stages_unchecked(config, lsh)[0];
    // The stripes are a curve of degree stripes - 1 over the first oracle's row code
    // of 2^domain_log points (DKT26 Corollary 6.6).
    super::jagged::batching_soundness_bits(first.log_inv_rate(), first.domain_log, m, stripes)
}

/// The zk compact shrink schedule's parameters: folds `[4, 4, 4, 4]` at
/// queried rates `2^-[6, 9, 11, 13]`, Johnson multiplicity 1 (charged as 3), 27 bits of
/// query, folding and batching grind, two OOD samples, every component solved
/// for 129.5 bits credited and, with no grind at all, for at least
/// [`super::jagged::zero_credit_floor_bits`] (112) raw bits on every query phase and folding
/// step, the final polynomial `2^5`.  The batching term is checked at
/// [`ZK_MAX_STRIPES`] with its grind ([`zk_batching_bits`]).
pub fn zk_compact_parameters() -> super::compact_params::CompactWhirParameters {
    super::compact_params::CompactWhirParameters {
        folds: alloc::vec![4, 4, 4, 4],
        queried_log_inv_rates: alloc::vec![6, 9, 11, 13],
        johnson_m: 1,
        component_target_bits: 129.5,
        query_grinding_bits: 27,
        folding_grinding_bits: 27,
        batching_grinding_bits: 27,
        ood_samples: 2,
    }
}

/// The zk compact shrink schedule at stacking height `lsh`: [`zk_compact_parameters`]
/// resolved, then every query count solved again at the rate its oracle
/// actually has once the hiding rows' seeds and auxiliary blocks are in
/// (the seeds grow with the queries, so the solve iterates to a fixed point),
/// and every folding step checked at those rates.
///
/// # Panics
/// When a folding step falls below the target at its zk rate.
pub fn zk_compact_whir_config(lsh: usize) -> WhirConfig {
    let params = zk_compact_parameters();
    let mut cfg = params.resolve(lsh).expect("valid zk compact WHIR parameters");
    let target = params.component_target_bits;
    let m = params.johnson_m;
    let floor = super::jagged::zero_credit_floor_bits();
    let n = cfg.round_parameters.len();
    loop {
        let stages = zk_stages(&cfg, lsh);
        let mut changed = false;
        for (s, stage) in stages.iter().enumerate() {
            let pow = if s + 1 < n {
                cfg.round_parameters[s].queries_pow_bits
            } else {
                cfg.final_pow_bits
            };
            let bits = bits_per_query_johnson_at(stage.log_inv_rate(), m);
            // The credited count, raised to the count worth the zero-credit
            // floor with no grind.
            let credited = ((target - pow as f64) / bits).ceil() as usize;
            let queries = credited.max((floor / bits).ceil() as usize);
            let slot = if s + 1 < n {
                &mut cfg.round_parameters[s].num_queries
            } else {
                &mut cfg.final_queries
            };
            if *slot != queries {
                *slot = queries;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // The last round's queries are the final queries.
    cfg.round_parameters[n - 1].num_queries = cfg.final_queries;
    for (s, stage) in zk_stages(&cfg, lsh).iter().enumerate() {
        let rp = &cfg.round_parameters[s];
        for step in 1..=rp.folding_factor {
            let log_len = stage.domain_log + rp.folding_factor - step;
            let bits = fold_soundness_bits_at(stage.log_inv_rate(), log_len, m).floor()
                + crate::zk_budget::effective_grind_bits(rp.pow_bits[step - 1]);
            assert!(
                bits >= target,
                "zk compact schedule: stage {s} folding step {step} at {bits} bits < {target}"
            );
            let raw = fold_soundness_bits_at(stage.log_inv_rate(), log_len, m);
            assert!(
                raw >= floor,
                "zk compact schedule: stage {s} folding step {step} at {raw} raw bits < {floor}"
            );
        }
    }
    // The batching challenge at the most stripes an opening may carry.
    let batch = zk_batching_bits(&cfg, lsh, m, ZK_MAX_STRIPES).floor()
        + crate::zk_budget::effective_grind_bits(cfg.batch_pow_bits);
    assert!(
        batch >= target,
        "zk compact schedule: the batching term at {ZK_MAX_STRIPES} stripes is {batch} bits < {target}"
    );
    // Defense in depth: the terminal mix γ⋆ meets the target with its grind.
    let mix = terminal_mix_credit(&cfg, lsh);
    assert!(mix >= target, "zk compact schedule: the final mix at {mix} bits < {target}");
    // Test-only: every grind at the hooks' bits, the queries unchanged.
    #[cfg(any(test, feature = "zk-test-hooks"))]
    if let Some(g) = crate::zk_test_hooks::grinding_bits() {
        cfg.batch_pow_bits = g;
        cfg.final_pow_bits = g;
        cfg.starting_folding_pow_bits.iter_mut().for_each(|b| *b = g);
        cfg.final_folding_pow_bits.iter_mut().for_each(|b| *b = g);
        for rp in &mut cfg.round_parameters {
            rp.queries_pow_bits = g;
            rp.pow_bits.iter_mut().for_each(|b| *b = g);
        }
    }
    cfg
}

/// The hiding-WHIR tests, once per zk ring's Merkle tree and transcript.
#[cfg(test)]
macro_rules! zk_whir_tests {
    ($name:ident, $mmcs:ty, $ch:ty, $make:expr) => {
#[allow(unused_imports)]
mod $name {
    use super::*;
    use crate::whir::jagged::whir_config_for_fold_schedule;
    use crate::whir::stripes::interleave_multilinears_with_fixed_rate;
    use crate::zk_mask::LibraMask;
    use p3_dft::Radix2DitParallel;

    type Mmcs = $mmcs;
    type Ch = $ch;
    const LSH: usize = 11;
    const JAGGED_AT: usize = 0;
    const BLINDS_AT: usize = 320;

    fn config() -> WhirConfig {
        let mut cfg = whir_config_for_fold_schedule(LSH, &[4, 3, 3], 1);
        for rp in cfg.round_parameters.iter_mut() {
            rp.num_queries = 5;
            rp.ood_samples = 2;
            rp.queries_pow_bits = 2;
            rp.pow_bits = alloc::vec![1; rp.folding_factor];
        }
        cfg.final_queries = 5;
        cfg.final_pow_bits = 2;
        cfg.batch_pow_bits = 3;
        cfg
    }

    fn rand_ef(rng: &mut StdRng) -> EF {
        let c: Vec<F> = (0..EF_DIM).map(|_| F::from_u32(rng.gen::<u32>() >> 2)).collect();
        ef_from_base(&c)
    }

    fn commit_round(
        rng: &mut StdRng,
        stripes: usize,
        main: bool,
    ) -> (Vec<Vec<F>>, JaggedWhirProverDataGeneric<Mmcs>) {
        let cells: Vec<Vec<F>> = (0..stripes)
            .map(|_| (0..1usize << LSH).map(|_| F::from_u32(rng.gen::<u32>() >> 2)).collect())
            .collect();
        let interleaves = interleave_multilinears_with_fixed_rate(
            crate::jagged_pcs::DEFAULT_BATCH_SIZE,
            cells.iter().map(|stripe| Arc::new(Mle::from_values(stripe.clone()))).collect(),
            LSH as u32,
        );
        let (_, data) = commit_zk_whir_round::<Mmcs, Radix2DitParallel<F>>(
            &interleaves,
            Vec::new(),
            stripes << LSH,
            LSH as u32,
            $make(),
            Arc::new(Radix2DitParallel::default()),
            config(),
            main,
        );
        (cells, data)
    }

    struct Instance {
        prep: JaggedWhirProverDataGeneric<Mmcs>,
        main: JaggedWhirProverDataGeneric<Mmcs>,
        point: Vec<EF>,
        /// `q(z*) = Σ_j eq(bp, j)·S_j(sp)`.
        dense: EF,
    }

    fn instance(seed: u64, zero_last: bool) -> Instance {
        let mut rng = StdRng::seed_from_u64(seed);
        let (prep_cells, prep) = commit_round(&mut rng, 3, false);
        let (main_cells, main) = commit_round(&mut rng, 2, true);
        let mut point: Vec<EF> = (0..LSH + 3).map(|_| rand_ef(&mut rng)).collect();
        if zero_last {
            // eq(bp, 4) = 0: stripe 4, the main round's last, gets no weight
            // in the jagged identity.
            point[LSH + 2] = EF::ZERO;
        }
        let eq_sp = eq_lsb(&point[..LSH]);
        let eq_bp = eq_lsb(&point[LSH..]);
        let dense = prep_cells
            .iter()
            .chain(main_cells.iter())
            .enumerate()
            .map(|(j, stripe)| eq_bp[j] * eq_weighted_sum(&eq_sp, stripe))
            .sum();
        Instance { prep, main, point, dense }
    }

    /// A claim on a few cells past the blinds, as a shard hands the opening.
    fn shard_claims(inst: &Instance) -> Vec<ZkCellClaim<EF>> {
        let region = zk_region(&inst.main);
        let weights: Vec<(usize, EF)> =
            (0..4).map(|k| (600 + 7 * k, EF::from_u32(11 + k as u32))).collect();
        alloc::vec![ZkCellClaim {
            value: crate::zk_mask::claim_over_cells::<F, EF>(&weights, region),
            weights,
        }]
    }

    fn jagged(inst: &Instance) -> ZkJaggedInput {
        let region = zk_region(&inst.main);
        let mask = LibraMask::<EF>::from_cells(&region[JAGGED_AT..JAGGED_AT + 320], 2);
        let (rho, w_at_z) = (EF::from_u32(1234), EF::from_u32(5678));
        ZkJaggedInput {
            rho,
            w_at_z,
            jagged_offset: JAGGED_AT,
            blind_offset: BLINDS_AT,
            final_claim: w_at_z * inst.dense + rho * mask.evaluate(&inst.point),
        }
    }

    fn open(inst: &Instance) -> StackedWhirProof<F, EF, Mmcs> {
        open_zk_whir_rounds::<Ch, Mmcs, _, _>(
            &[&inst.prep, &inst.main],
            inst.point.clone(),
            &shard_claims(inst),
            jagged(inst),
            &mut Ch::new(),
            $make(),
            Arc::new(Radix2DitParallel::<F>::default()),
            Arc::new(Radix2DitParallel::<EF>::default()),
            config(),
        )
    }

    fn verify_with(
        inst: &Instance,
        proof: &StackedWhirProof<F, EF, Mmcs>,
        claims: &[ZkCellClaim<EF>],
        jagged: ZkJaggedInput,
    ) -> Result<(), WhirVerifierError> {
        verify_zk_whir_rounds::<Ch, Mmcs>(
            $make(),
            config(),
            LSH as u32,
            &[inst.prep.stacked_data.commitment.clone(), inst.main.stacked_data.commitment.clone()],
            &[3 << LSH, 2 << LSH],
            &inst.point,
            proof,
            claims,
            jagged,
            &mut Ch::new(),
        )
    }

    fn verify(inst: &Instance, proof: &StackedWhirProof<F, EF, Mmcs>) -> Result<(), WhirVerifierError> {
        verify_with(inst, proof, &shard_claims(inst), jagged(inst))
    }

    /// A preprocessed round commits `X^T·data_b(X)` deterministically; a main
    /// round draws fresh seeds and masks on every commit.
    #[test]
    fn rounds_commit_the_hiding_rows() {
        let _serial = crate::zk_test_hooks::serial();
        let (_, prep) = commit_round(&mut StdRng::seed_from_u64(1), 3, false);
        let (_, again) = commit_round(&mut StdRng::seed_from_u64(1), 3, false);
        assert_eq!(again.stacked_data.commitment, prep.stacked_data.commitment);
        let (_, main) = commit_round(&mut StdRng::seed_from_u64(2), 2, true);
        let (_, other) = commit_round(&mut StdRng::seed_from_u64(2), 2, true);
        assert_ne!(other.stacked_data.commitment, main.stacked_data.commitment);
        assert_ne!(zk_region(&other), zk_region(&main));
    }

    /// An honest opening verifies; every value it carries, the jagged claim,
    /// the blinded stripe values and every cell claim are bound.
    #[test]
    fn zk_opening_round_trip_and_mutations() {
        let _serial = crate::zk_test_hooks::serial();
        let inst = instance(7, false);
        let proof = open(&inst);
        let stages = zk_stages(&config(), LSH);
        assert_eq!(verify(&inst, &proof), Ok(()));
        assert_eq!(proof.batch_evaluations.len(), 2);
        assert_eq!(proof.batch_evaluations[0].len(), 5, "one blinded value per stripe");
        assert_eq!(proof.batch_evaluations[1].len(), stages.len() + 1);

        let mut bad = jagged(&inst);
        bad.final_claim += EF::ONE;
        assert!(verify_with(&inst, &proof, &shard_claims(&inst), bad).is_err(), "jagged claim");
        let mut bad = jagged(&inst);
        bad.rho += EF::ONE;
        assert!(verify_with(&inst, &proof, &shard_claims(&inst), bad).is_err(), "jagged rho");
        let mut bad = jagged(&inst);
        bad.w_at_z += EF::ONE;
        assert!(verify_with(&inst, &proof, &shard_claims(&inst), bad).is_err(), "w(z*)");
        let mut claims = shard_claims(&inst);
        claims[0].value += EF::ONE;
        assert!(verify_with(&inst, &proof, &claims, jagged(&inst)).is_err(), "cell claim");
        assert!(verify_with(&inst, &proof, &[], jagged(&inst)).is_err(), "a dropped claim");

        for list in 0..2 {
            for k in 0..proof.batch_evaluations[list].len() {
                let mut bad = proof.clone();
                bad.batch_evaluations[list][k] += EF::ONE;
                assert!(verify(&inst, &bad).is_err(), "batch value {list}/{k}");
            }
        }
        let mut bad = proof.clone();
        bad.batch_grinding_witness += F::ONE;
        let _ = verify(&inst, &bad).expect_err("batching grind");
        for r in 0..proof.whir_proof.round_query_openings.len() {
            let mut bad = proof.clone();
            bad.whir_proof.round_query_openings[r].leaves[0].values[0][0] += F::ONE;
            assert!(verify(&inst, &bad).is_err(), "query leaf round {r}");
        }
        let mut bad = proof.clone();
        bad.whir_proof.round_query_openings[0].leaves[1].values[1][0] += F::ONE;
        assert!(verify(&inst, &bad).is_err(), "main-round leaf");
        for r in 0..proof.whir_proof.round_ood_answers.len() {
            let mut bad = proof.clone();
            bad.whir_proof.round_ood_answers[r][0] += EF::ONE;
            assert!(verify(&inst, &bad).is_err(), "ood {r}");
        }
        for r in 0..proof.whir_proof.round_sumcheck_polys.len() {
            let mut bad = proof.clone();
            bad.whir_proof.round_sumcheck_polys[r][0].0[1] += EF::ONE;
            assert!(verify(&inst, &bad).is_err(), "fold message {r}");
        }
        for k in [0, stages.last().unwrap().seeds, proof.whir_proof.final_poly.len() - 1] {
            let mut bad = proof.clone();
            bad.whir_proof.final_poly[k] += EF::ONE;
            assert!(verify(&inst, &bad).is_err(), "disclosed {k}");
        }
    }

    /// A batch point with `eq(bp, last stripe) = 0` takes the main round's
    /// last stripe out of the jagged identity but not out of `G`: the
    /// opening still verifies and still binds every value.
    #[test]
    fn a_zero_last_stripe_coefficient_is_harmless() {
        let _serial = crate::zk_test_hooks::serial();
        let inst = instance(13, true);
        assert_eq!(eq_lsb(&inst.point[LSH..])[4], EF::ZERO);
        let proof = open(&inst);
        assert_eq!(verify(&inst, &proof), Ok(()));
        let mut bad = jagged(&inst);
        bad.final_claim += EF::ONE;
        assert!(verify_with(&inst, &proof, &shard_claims(&inst), bad).is_err());
        let mut bad = proof.clone();
        bad.batch_evaluations[0][4] += EF::ONE;
        assert!(verify(&inst, &bad).is_err(), "the last stripe's value is still bound by G");
    }

    /// Two openings of the same cells at the same point share nothing the
    /// verifier sees but the claims.
    #[test]
    fn zk_openings_are_randomised() {
        let _serial = crate::zk_test_hooks::serial();
        let a = instance(11, false);
        let b = instance(11, false);
        assert_eq!(a.dense, b.dense);
        let pa = open(&a);
        let pb = open(&b);
        assert_eq!(verify(&a, &pa), Ok(()));
        assert_eq!(verify(&b, &pb), Ok(()));
        for k in 0..5 {
            assert_ne!(pa.batch_evaluations[0][k], pb.batch_evaluations[0][k]);
        }
        assert_ne!(pa.whir_proof.final_poly, pb.whir_proof.final_poly);
        assert_ne!(pa.whir_proof.round_ood_answers, pb.whir_proof.round_ood_answers);
        assert!(verify(&a, &pb).is_err(), "a proof binds its own commitment");
    }

    /// With no final-mix grind (`final_pow_bits = 0`) the trailing
    /// `folding_pow` entry is the zero witness: an honest proof verifies, and
    /// a nonzero witness in that slot is refused (a zero-bit grind accepts
    /// only the canonical zero).
    #[test]
    fn a_zero_bit_terminal_mix_grind_accepts_only_zero() {
        let _serial = crate::zk_test_hooks::serial();
        let mut cfg = config();
        cfg.final_pow_bits = 0;
        assert_eq!(final_mix_pow_bits(&cfg), 0);
        let inst = instance(21, false);
        let proof = open_zk_whir_rounds::<Ch, Mmcs, _, _>(
            &[&inst.prep, &inst.main],
            inst.point.clone(),
            &shard_claims(&inst),
            jagged(&inst),
            &mut Ch::new(),
            $make(),
            Arc::new(Radix2DitParallel::<F>::default()),
            Arc::new(Radix2DitParallel::<EF>::default()),
            cfg.clone(),
        );
        let check = |p: &StackedWhirProof<F, EF, Mmcs>| {
            verify_zk_whir_rounds::<Ch, Mmcs>(
                $make(),
                cfg.clone(),
                LSH as u32,
                &[inst.prep.stacked_data.commitment.clone(), inst.main.stacked_data.commitment.clone()],
                &[3 << LSH, 2 << LSH],
                &inst.point,
                p,
                &shard_claims(&inst),
                jagged(&inst),
                &mut Ch::new(),
            )
        };
        assert_eq!(check(&proof), Ok(()));
        assert_eq!(proof.whir_proof.folding_pow.last().unwrap().0, F::ZERO);
        let mut bad = proof.clone();
        bad.whir_proof.folding_pow.last_mut().unwrap().0 = F::ONE;
        assert!(check(&bad).is_err(), "a nonzero witness at zero bits");
    }

    /// Sets the hooks and the fixed randomness for one scope; restores both.
    struct Scoped;
    impl Scoped {
        fn new(seed: u64, off: u8) -> Self {
            crate::zk_rng::set_seed(Some(seed));
            crate::zk_test_hooks::set(crate::zk_test_hooks::Hooks {
                whir_off: off,
                // The mask region is the shard's, not one of the four
                // families: held at zero so the families are isolated.
                region_zero: true,
                ..Default::default()
            });
            Scoped
        }
    }
    impl Drop for Scoped {
        fn drop(&mut self) {
            crate::zk_test_hooks::clear();
            crate::zk_rng::set_seed(None);
        }
    }

    /// The opening of witness `cells_seed` under prover randomness `seed`
    /// with the WHIR randomness families in `off` zeroed, and the proof's
    /// verdict.
    fn open_under(cells_seed: u64, seed: u64, off: u8) -> StackedWhirProof<F, EF, Mmcs> {
        let _scope = Scoped::new(seed, off);
        let inst = instance(cells_seed, false);
        let proof = open(&inst);
        assert_eq!(verify(&inst, &proof), Ok(()), "off {off:#06b}");
        proof
    }

    /// Randomization and wiring only (CODE-REVIEW CR-1; this test does NOT
    /// show hiding): each randomness family of the opening (row seeds, stage
    /// masks, OOD pads, the base case's mask row) is consumed by the
    /// transcript.
    ///
    /// * zeroing a family changes the proof under the same prover randomness
    ///   (it is consumed, not dead);
    /// * with every family off the proof is a function of the witness alone;
    /// * with exactly one family on, the projection `(OOD answers, final
    ///   vector)` changes with the prover randomness.
    ///
    /// The last item is compatible with a transcript `(w, r)` that reveals `w`
    /// exactly, and it looks at a projection of the proof only.  Privacy is
    /// checked by `the_disclosed_view_hides_witness_differences` (a rank test
    /// of the disclosed linear view at fixed challenges).
    #[test]
    fn each_randomness_family_is_wired_into_the_transcript() {
        use crate::zk_test_hooks::{WHIR_ALL, WHIR_MASK_ROW, WHIR_PADS, WHIR_SEEDS, WHIR_STAGE_MASKS};
        let _serial = crate::zk_test_hooks::serial();
        let key = |p: &StackedWhirProof<F, EF, Mmcs>| {
            (p.whir_proof.round_ood_answers.clone(), p.whir_proof.final_poly.clone())
        };
        // Every family off: deterministic, and separates the witnesses.
        let a1 = open_under(7, 1, WHIR_ALL);
        let a2 = open_under(7, 2, WHIR_ALL);
        let b = open_under(8, 1, WHIR_ALL);
        assert!(key(&a1) == key(&a2), "all off: a function of the witness alone");
        assert!(key(&a1) != key(&b), "all off: the distinguisher tells the witnesses apart");
        let honest = open_under(7, 1, 0);
        for (name, fam) in [
            ("seeds", WHIR_SEEDS),
            ("stage masks", WHIR_STAGE_MASKS),
            ("ood pads", WHIR_PADS),
            ("mask row", WHIR_MASK_ROW),
        ] {
            // The family is consumed.
            let without = open_under(7, 1, fam);
            assert!(key(&without) != key(&honest), "{name}: zeroing it changes nothing");
            // The family alone hides.
            let (x1, x2) = (open_under(7, 1, WHIR_ALL & !fam), open_under(7, 2, WHIR_ALL & !fam));
            assert!(key(&x1) != key(&x2), "{name}: with only this family on the projection does not change with the randomness");
            assert!(key(&x1) != key(&a1), "{name}");
        }
        // The OOD answers in particular: the pad alone masks them.
        let (p1, p2) = (open_under(7, 1, WHIR_ALL & !WHIR_PADS), open_under(7, 2, WHIR_ALL & !WHIR_PADS));
        assert!(p1.whir_proof.round_ood_answers != p2.whir_proof.round_ood_answers, "the pad randomizes the OOD answers");
        assert!(a1.whir_proof.round_ood_answers == a2.whir_proof.round_ood_answers);
    }
}
    };
}

#[cfg(test)]
zk_whir_tests!(
    tests,
    crate::shrink::CompactMmcs<crate::shrink::Keccak256Suite>,
    crate::shrink::CompactChallenger<crate::shrink::Keccak256Suite>,
    crate::shrink::compact_mmcs::<crate::shrink::Keccak256Suite>
);

#[cfg(test)]
zk_whir_tests!(
    tests_p2,
    crate::jagged_pcs::JaggedMmcs,
    crate::zk_p2::ZkPoseidon2Challenger,
    crate::jagged_pcs::jagged_mmcs
);

/// Structure tests of the shipped schedule: the stage geometry, the OOD
/// answer's injectivity (ZK-OOD-SEEDS.md F1), the pad's rank and the final
/// mix's budget (F2).
#[cfg(test)]
mod structure_tests {
    use super::*;
    use crate::whir::jagged::whir_config_for_fold_schedule;
    use rand::SeedableRng;

    fn test_config() -> WhirConfig {
        let mut cfg = whir_config_for_fold_schedule(11, &[4, 3, 3], 1);
        for rp in cfg.round_parameters.iter_mut() {
            rp.num_queries = 5;
            rp.ood_samples = 2;
        }
        cfg.final_queries = 5;
        cfg
    }

    fn schedules() -> Vec<(&'static str, WhirConfig, usize)> {
        alloc::vec![("test", test_config(), 11), ("zk_compact", zk_compact_whir_config(21), 21)]
    }

    fn rand_ef(rng: &mut StdRng) -> EF {
        random_ef(rng, 1)[0]
    }

    /// ZK-OOD-SEEDS.md (S4): an OOD sample tells any two different (main,
    /// aux) blocks apart.  A power-of-two `aux_len` made `(main + c·1,
    /// aux − c·1)` indistinguishable from `(main, aux)` (F1, stage 3).
    #[test]
    fn every_ood_sample_separates_main_from_aux() {
        let mut rng = StdRng::seed_from_u64(0x00d);
        let mut blind = Vec::new();
        for (name, cfg, lsh) in schedules() {
            let stages = zk_stages(&cfg, lsh);
            for s in 0..stages.len() - 1 {
                if cfg.round_parameters[s].ood_samples == 0 {
                    continue;
                }
                let next = stages[s + 1];
                let pt: Vec<EF> = (0..next.main_vars()).map(|_| rand_ef(&mut rng)).collect();
                let pt_aux: Vec<EF> = (0..next.aux_vars()).map(|_| rand_ef(&mut rng)).collect();
                let on_main: EF = eq_lsb(&pt).iter().copied().sum();
                let on_aux: EF = eq_lsb(&pt_aux)[..next.aux_len()].iter().copied().sum();
                if on_main - on_aux == EF::ZERO {
                    blind.push(alloc::format!("{name}: stage {}, aux_len {}", s + 1, next.aux_len()));
                }
            }
        }
        assert!(blind.is_empty(), "OOD answers blind to (main + c, aux − c): {blind:?}");
    }

    /// No folded stage of any shipped schedule has a power-of-two auxiliary
    /// block (the input stage has no OOD answers, but is checked as well).
    #[test]
    fn no_stage_has_a_power_of_two_aux_block() {
        for (name, cfg, lsh) in schedules() {
            for (s, st) in zk_stages(&cfg, lsh).iter().enumerate() {
                assert!(!st.aux_len().is_power_of_two(), "{name} stage {s}: aux_len {}", st.aux_len());
            }
        }
    }

    /// Rank of `rows` (each a vector over `EF`) by Gaussian elimination.
    fn rank(mut rows: Vec<Vec<EF>>) -> usize {
        let width = rows.first().map_or(0, |r| r.len());
        let mut rank = 0;
        for col in 0..width {
            let Some(p) = (rank..rows.len()).find(|&i| rows[i][col] != EF::ZERO) else { continue };
            rows.swap(rank, p);
            let inv = rows[rank][col].inverse();
            for i in 0..rows.len() {
                if i != rank && rows[i][col] != EF::ZERO {
                    let f = rows[i][col] * inv;
                    for j in col..width {
                        let v = rows[rank][j];
                        rows[i][j] -= f * v;
                    }
                }
            }
            rank += 1;
            if rank == rows.len() {
                break;
            }
        }
        rank
    }

    /// The OOD samples' weights on a stage's uniform pad form a matrix of full
    /// row rank at the shipped geometry: the answers are `samples` independent
    /// uniform-shifted values, which is what hides them.  (The weights are
    /// `eq(pt_aux)` over the pad entries; the main block adds an unknown that
    /// the pad covers, so the pad matrix alone must have rank `samples`.)
    #[test]
    fn ood_pad_weight_matrix_has_full_rank() {
        let mut rng = StdRng::seed_from_u64(0x9ad);
        for (name, cfg, lsh) in schedules() {
            let stages = zk_stages(&cfg, lsh);
            for s in 1..stages.len() {
                let next = stages[s];
                let samples = cfg.round_parameters[s - 1].ood_samples;
                let pad_from = next.carried_offset() + next.carried;
                let rows: Vec<Vec<EF>> = (0..samples)
                    .map(|_| {
                        let pt_aux: Vec<EF> = (0..next.aux_vars()).map(|_| rand_ef(&mut rng)).collect();
                        eq_lsb(&pt_aux)[pad_from..next.aux_len()].to_vec()
                    })
                    .collect();
                assert!(rows[0].len() >= samples, "{name} stage {s}: pad narrower than samples");
                assert_eq!(rank(rows), samples, "{name} stage {s}: pad weights are dependent");
            }
        }
    }

    /// The shipped step-3 schedule: Johnson `m = 3` (BCHKS25 admits no less),
    /// nominal rates `2^-[5, 7, 9, 11]`, every query phase and folding step at
    /// least 112 raw bits with no grind; the batching term is at its stripe cap
    /// below the floor and relies on its grind.
    #[test]
    fn the_zk_compact_schedule_is_at_the_zero_credit_floor() {
        let params = zk_compact_parameters();
        assert_eq!(params.johnson_m, 1);
        assert_eq!(params.queried_log_inv_rates, vec![6, 9, 11, 13]);
        let cfg = zk_compact_whir_config(21);
        let stages = zk_stages(&cfg, 21);
        let queries: Vec<usize> = stages.iter().map(|s| s.queries).collect();
        assert_eq!(queries, vec![47, 29, 23, 21], "stages {stages:?}");
        for (s, stage) in stages.iter().enumerate() {
            let raw = stage.queries as f64 * bits_per_query_johnson_at(stage.log_inv_rate(), 1);
            assert!(raw >= 112.0, "stage {s}: queries are worth {raw} raw bits");
            let ff = cfg.round_parameters[s].folding_factor;
            for step in 1..=ff {
                let raw = fold_soundness_bits_at(
                    stage.log_inv_rate(),
                    stage.domain_log + ff - step,
                    1,
                );
                assert!(raw >= 112.0, "stage {s} fold {step}: {raw} raw bits");
            }
        }
    }

    /// The batching challenge at the stripe cap (DKT26 curve form over the first
    /// oracle's row code): above the 112 raw floor with no grind, and at the
    /// credited target with the 27-bit grind.
    #[test]
    fn the_batching_term_is_sized_for_the_stripe_cap() {
        let params = zk_compact_parameters();
        let cfg = zk_compact_whir_config(21);
        let at = |stripes: usize| zk_batching_bits(&cfg, 21, params.johnson_m, stripes);
        let grind = crate::zk_budget::effective_grind_bits(cfg.batch_pow_bits);
        assert!(at(ZK_MAX_STRIPES) >= 112.0, "{}", at(ZK_MAX_STRIPES));
        assert!(at(ZK_MAX_STRIPES).floor() + grind >= params.component_target_bits);
        assert!(at(6) > at(ZK_MAX_STRIPES), "fewer stripes, a smaller error");
    }

    /// F2: the final mix `γ⋆` is a proximity-gap step at the last oracle's
    /// rate; with its grind (before the challenge) it meets the component
    /// target, and without the grind it does not.
    #[test]
    fn the_final_mix_meets_the_target() {
        let params = zk_compact_parameters();
        let cfg = zk_compact_whir_config(21);
        let last = *zk_stages(&cfg, 21).last().unwrap();
        let raw = final_mix_bits(&last, params.johnson_m);
        // Johnson m = 1 (charged as m_thm = 3 by DKT26 Theorem 4.4) at the last
        // oracle's rate.  Maximum-degree convention.
        assert!(raw >= 112.0, "the final mix is {raw} raw bits");
        assert!((raw - 119.519545).abs() < 1e-3, "max-degree final mix, got {raw}");
        let pow = final_mix_pow_bits(&cfg);
        assert_eq!(pow, ZK_FINAL_MIX_POW_BITS);
        assert!(raw.floor() < params.component_target_bits, "the mix needs its grind");
        assert!(raw.floor() + pow as f64 >= params.component_target_bits, "{raw} + {pow}");
        // The grind is frozen with the profile digest.  Under the DKT26 charge the mix
        // needs only about 10.5 bits; the shipped 14 leave a margin of 3.5.
        // With the exact credit at the shipped grind (`pow` bits): margin below one bit.
        let credit = terminal_mix_credit(&cfg, 21);
        assert!(credit >= params.component_target_bits, "{credit}");
        assert!(credit - params.component_target_bits < 4.0, "{credit}");
        // A grind below what the mix needs (about 10.5 bits) fails the resolver's
        // assertion.
        let mut weak = cfg.clone();
        weak.final_pow_bits = 10;
        assert_eq!(final_mix_pow_bits(&weak), 10);
        assert!(terminal_mix_credit(&weak, 21) < params.component_target_bits);
    }
}

#[cfg(test)]
mod privacy_tests;
