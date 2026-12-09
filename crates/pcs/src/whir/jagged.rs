//! Jagged-WHIR wiring — the commit / open / verify entry points the jagged
//! layer (`jagged_pcs`) calls, under its dense-packing, stacking interleave
//! and claim-binding conventions.
//!
//! Contract with the jagged layer:
//!   * commit consumes the `chip_traces` (in production a single width-1
//!     dense polynomial), runs `chips_to_mles_owned` +
//!     `interleave_multilinears_with_fixed_rate` stacking, and reports the
//!     `(chip_dims, area, log_stacking_height)` metadata;
//!   * the interleaved stripes (width `DEFAULT_BATCH_SIZE`) are split into
//!     width-1 polynomials, so a round's polynomial count is exactly
//!     `area >> log_stacking_height` — the count the stacked verifier derives
//!     from `round_areas`, in the order of the proof's flat
//!     `batch_evaluations` (stripe-major, then column);
//!   * verify first checks `evaluation_claim == interpolation of the echoed
//!     evaluations at the batch coordinates` (the `StackingMismatch` bind),
//!     then runs the stacked WHIR verifier on the stack coordinates.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::PrimeCharacteristicRing;
use p3_matrix::dense::RowMajorMatrix;

use crate::jagged_pcs::{
    chips_to_mles_owned, pick_log_stacking_height, JaggedChallenge, JaggedCommitGeneric, JaggedVal,
    DEFAULT_BATCH_SIZE,
};
use crate::whir::config::{RoundConfig, WhirConfig};
use crate::whir::error::WhirVerifierError;
use crate::whir::mle::Mle;
use crate::whir::stacked::{
    StackedWhirProof, StackedWhirProver, StackedWhirProverData, StackedWhirVerifier,
};
use crate::whir::stripes::interleave_multilinears_with_fixed_rate;

/// Prover-side state kept after a jagged-WHIR commit.
pub struct JaggedWhirProverDataGeneric<MT: Mmcs<JaggedVal>> {
    pub stacked_data: StackedWhirProverData<JaggedVal, MT>,
    pub chip_dims: Vec<(usize, u32)>,
    pub area: usize,
    pub log_stacking_height: u32,
}

/// The WHIR configuration for a given stacking height: fold `ff` variables a
/// round until `final_log` remain, with the upstream escalating-rate
/// schedule (round r's folded codeword commits at `1 + 3(r+1)` bits of
/// blowup — the poly shrinks `2^ff`-fold per round, so the deeper, smaller
/// codewords afford lower rates and correspondingly fewer queries).
/// Query/PoW budgets here are the TEST shape; the production budget is
/// [`core_whir_config`].
pub fn whir_config_for_stack(lsh: usize, ff: usize, final_log: usize) -> WhirConfig {
    assert!(lsh > final_log && (lsh - final_log).is_multiple_of(ff), "lsh must fold evenly");
    let num_rounds = (lsh - final_log) / ff;
    whir_config_for_fold_schedule(lsh, &alloc::vec![ff; num_rounds], final_log)
}

/// The general (per-round) fold schedule: round `r` folds `folds[r]`
/// variables; `final_log` remain for the revealed final polynomial.  Each
/// round's committed codeword packs `2^folds[r+1]` positions per Merkle leaf
/// (the NEXT round's stir fold consumes one leaf per query), so a SMALLER
/// round-0 factor shrinks round-0 query leaves — which for the stacked form
/// span EVERY stripe's coset row — without touching the round count, the
/// rate escalation, or the query budgets (all round-indexed).
pub fn whir_config_for_fold_schedule(lsh: usize, folds: &[usize], final_log: usize) -> WhirConfig {
    assert!(!folds.is_empty() && folds.iter().all(|&f| f > 0));
    assert_eq!(
        folds.iter().sum::<usize>() + final_log,
        lsh,
        "fold schedule must consume lsh exactly"
    );
    let mut config = WhirConfig::default_whir_config();
    config.starting_ood_samples = 0;
    config.starting_log_inv_rate = 1;
    config.round_parameters = folds
        .iter()
        .enumerate()
        .map(|(r, &ff)| RoundConfig {
            folding_factor: ff,
            evaluation_domain_log_size: 0,
            queries_pow_bits: 0,
            pow_bits: alloc::vec![0usize; ff],
            num_queries: 4,
            ood_samples: 1,
            log_inv_rate: 1 + 3 * (r + 1),
        })
        .collect();
    config.final_poly_log_degree = final_log;
    config.final_queries = 4;
    config.final_pow_bits = 0;
    config
}

/// The jagged-WHIR schedule for a core-shard stack of height `2^lsh`, solved
/// so that every component of the transcript reaches
/// [`per_component_target_bits`], 128 by default.
///
/// The first oracle, the stripe trees at `rho = 2^-1`, is queried in the
/// unique-decoding regime: a query into a code of rate `rho` is worth
/// `-log2((1 + rho)/2) < 1` bit, so `q` queries and `pow` bits of query grind
/// give `q · (-log2((1 + rho)/2)) + pow` bits.  A word that passes is within
/// half the distance of exactly one codeword, which is what lets two proofs
/// open one commitment ([`WhirProfile::unique_decoding`]).
///
/// The oracles the later rounds commit are queried under the Johnson bound at
/// multiplicity [`later_round_johnson_m`]: they are the prover's folds, opened
/// by this proof alone, so nothing asks them to decode uniquely, and each has
/// two out-of-domain samples to single out one word of its list.  A query is
/// then worth `-log2(sqrt(rho) · (1 + 1/(2m)))` bits, and each of their folding
/// challenges is ground what its own error needs ([`fold_grinding_bits`]).
/// Round `r` queries the codeword round `r - 1` committed, and each round
/// commits at `rho` three halvings below the last.  At the default target and
/// grinding the solver returns:
///
/// ```text
///   rho = 2^-1 : 256 · 0.415037 + 22 = 128.25   (unique decoding)
///   rho = 2^-4 :  60 · 1.777608 + 22 = 128.66   (Johnson, m = 3)
///   rho = 2^-7 :  33 · 3.277608 + 22 = 130.16   (final queries)
/// ```
///
/// Each count is the least integer reaching the target, so one query fewer in
/// any round falls below it.  The counts are solved rather than listed, so
/// lowering the grinding through the environment raises them instead of
/// weakening the round.  Folds are `[3, 6, 6, …]`; OOD samples 2 per committed
/// round; the first round's folds need no grind, the later ones at most 11
/// bits.
///
/// These are bounds on the interactive protocol.  The Fiat--Shamir compilation
/// costs a factor in the adversary's oracle queries, which no schedule here
/// buys back.
pub fn core_whir_config(lsh: usize) -> WhirConfig {
    core_schedule(lsh, start_log_inv_rate(), Some(zero_credit_floor_bits()))
}

/// The starting rate the shrink proof keeps, `2^-2`.
pub const SHRINK_START_LOG_INV_RATE: usize = 2;

/// The core schedule at the starting rate [`SHRINK_START_LOG_INV_RATE`]:
/// the shrink proof's schedule.  The wrap program verifies the shrink proof,
/// so the shrink schedule fixes the wrap's committed geometry and the circuit
/// behind it; keeping shrink at `2^-2` leaves both unchanged while the stages
/// below the root move to [`start_log_inv_rate`].
pub fn shrink_whir_config(lsh: usize) -> WhirConfig {
    // No zero-credit floor here: the wrap circuit is pinned to this geometry.
    core_schedule(lsh, SHRINK_START_LOG_INV_RATE, None)
}

/// Stripes a core (or shrink) proof batches at most; the schedule is checked here.
pub const CORE_MAX_STRIPES: usize = 688;

fn core_schedule(lsh: usize, start: usize, raw_floor: Option<f64>) -> WhirConfig {
    let mut config = core_whir_config_without_batch_grind(lsh, start, raw_floor);
    config.batch_pow_bits = whir_batch_grinding_bits();
    let batching =
        batching_credit_bits(start, lsh, 3, 0, CORE_MAX_STRIPES, config.batch_pow_bits);
    assert!(
        batching >= BATCHING_TARGET_BITS,
        "core schedule: the batching term at {CORE_MAX_STRIPES} stripes is {batching} bits < {BATCHING_TARGET_BITS}"
    );
    config
}

const DEFAULT_PER_COMPONENT_TARGET_BITS: f64 = 128.0;

/// Default of [`zero_credit_floor_bits`]: `T = 2b + 16` at `b = 48`.
pub const DEFAULT_ZERO_CREDIT_FLOOR_BITS: f64 = 112.0;

/// The least number of raw bits every query phase of the core and compress
/// schedules is worth with NO grinding credit, 112 by default
/// (`ZIREN_ZERO_CREDIT_FLOOR_BITS`).  Query counts are the larger of the count
/// the credited target needs (target less grind) and the count the floor needs
/// with the grind set to zero, so the grind stays as extra margin and an
/// override of the target or the grind can only raise a count.
pub fn zero_credit_floor_bits() -> f64 {
    crate::params::env_f64("ZIREN_ZERO_CREDIT_FLOOR_BITS", DEFAULT_ZERO_CREDIT_FLOOR_BITS)
}

/// The query count of one phase: the credited minimum, raised to the least
/// count worth `raw_floor` bits with no grind.
fn queries_with_floor(
    log_inv_rate: usize,
    pow: usize,
    m: usize,
    target: f64,
    raw_floor: Option<f64>,
) -> usize {
    let credited = min_queries_johnson_for_target(log_inv_rate, pow, m, target);
    match raw_floor {
        Some(floor) => credited.max(min_queries_johnson_for_target(log_inv_rate, 0, m, floor)),
        None => credited,
    }
}

/// Bits each transcript component is solved for, 128 by default.
///
/// This is the *minimum-component* convention: the security level a report
/// states is the least of the components.  A union bound over them is lower by
/// the log of how many sit at the minimum, about four and a half bits for the
/// two dozen components of a shard's transcript; a deployment that wants the
/// union at a level sets `ZIREN_SOUNDNESS_TARGET_BITS` that much above it.
pub fn per_component_target_bits() -> f64 {
    crate::params::env_f64("ZIREN_SOUNDNESS_TARGET_BITS", DEFAULT_PER_COMPONENT_TARGET_BITS)
}

/// Query-phase grinding, in bits.
///
/// A bit of grinding buys a bit of soundness for twice the permutations: 22
/// bits are an expected `2^22` permutations per phase, and at `rho = 2^-1`
/// they stand in for 53 first-round queries.
///
/// That expectation is only what the prover pays if the search is accelerated.
/// On the host it is a rayon search nested inside the per-shard parallelism
/// that already owns every core, so it is serial in practice and each bit
/// doubles it: measured on one reth block over four cards, moving the query,
/// LogUp and batching grinds to this schedule took 34.2 s to 166.2 s while the
/// grinds ran on the host, of which 123 s was the LogUp grind alone.  Buying
/// the same bits with queries instead cost 8.6%, which is the option to take
/// if a prover has no accelerator registered.
pub fn query_grinding_bits() -> usize {
    crate::params::env_usize("ZIREN_WHIR_QUERY_GRINDING_BITS", 22)
}

/// Grinding bits on the stripe batching.
///
/// The batch combines every stripe of both committed rounds with the powers of
/// one challenge, at most 688 stripes on a core shard, and its error is the
/// proximity-gap error of the first code over that many words,
/// `(t - 1) · ((1 - rho)/2 · n + 1) / |F|`: about 123 bits at `t = 688`.  The grind
/// leaves that error as it is and makes each attempt at another challenge
/// cost `2^14` hashes, so the term counts as 138 bits of work, above the
/// query rounds, for one grind of `2^14` per opening.
pub fn whir_batch_grinding_bits() -> usize {
    crate::params::env_usize("ZIREN_WHIR_BATCH_GRINDING_BITS", 14)
}

/// The rate of the first committed oracle of the core schedule, `2^-rate`;
/// `ZIREN_WHIR_START_LOG_INV_RATE` overrides the default of 1.
///
/// Every stage below the root commits under this schedule, and the root keeps
/// the compress schedule, so the published proof is unchanged.  The query
/// counts are solved from the rate, so rate `2^-1` buys its soundness back
/// with first-round queries (256 at the default target and grinding, against
/// 157 at `2^-2`).  MEASURED on two RTX 5090s at the former 106-bit target, six
/// mainnet blocks warm, two interleaved pairs: a core shard's commit 57 ->
/// 33 ms, a leaf +10 ms, the blocks 93.0 -> 90.0 s (-3.3%).
fn start_log_inv_rate() -> usize {
    crate::params::env_usize("ZIREN_WHIR_START_LOG_INV_RATE", 1)
}

/// The Johnson-bound multiplicity the core schedule counts the queries of its
/// later oracles with, 3 by default; zero keeps them in the unique-decoding
/// regime.
///
/// Only the first oracle is opened by more than one proof, so only it has to
/// decode uniquely ([`WhirProfile::unique_decoding`]).  A later oracle at
/// `rho = 2^-4` is worth 0.91 bits a query under unique decoding and 1.78
/// under the Johnson bound at `m = 3`, which halves the queries a verifier
/// opens there, each a leaf of 64 extension elements.  The list this admits,
/// `(m + 1/2) / sqrt(rho)`, enters the folding error of those rounds with the
/// fifth power of `m`; at `m = 3` each folding challenge grinds at most 11
/// bits to stay at the target.
pub fn later_round_johnson_m() -> usize {
    crate::params::env_usize("ZIREN_WHIR_LATER_JOHNSON_M", 3)
}

/// The schedule at stacking height `lsh` and starting rate `2^-start`,
/// before the batching grind.
///
/// The query counts are solved, not listed: a round is worth
/// `q · bits_per_query(rate) + pow` bits, so listing `q` while `pow` and the
/// target are overridable would let an override weaken a round silently.  At
/// the defaults this yields `[256, 60]` and 33 final queries.
fn core_whir_config_without_batch_grind(
    lsh: usize,
    start: usize,
    raw_floor: Option<f64>,
) -> WhirConfig {
    const ROUND0_FF: usize = 3;
    let mut rem =
        lsh.checked_sub(ROUND0_FF).expect("stacking height must exceed the round-0 folding factor");
    let mut folds = alloc::vec![ROUND0_FF];
    while rem > 6 {
        folds.push(6);
        rem -= 6;
    }
    let mut config = whir_config_for_fold_schedule(lsh, &folds, rem);
    config.starting_log_inv_rate = start;
    for (r, rp) in config.round_parameters.iter_mut().enumerate() {
        rp.log_inv_rate = start + 3 * (r + 1);
    }
    let num_rounds = config.round_parameters.len();
    let pow = query_grinding_bits();
    let mut log_dim = lsh;
    for (r, rp) in config.round_parameters.iter_mut().enumerate() {
        let rate = queried_log_inv_rate(start, r);
        let m = core_round_johnson_m(r);
        rp.num_queries =
            queries_with_floor(rate, pow, m, per_component_target_bits(), raw_floor);
        rp.queries_pow_bits = pow;
        rp.ood_samples = 2;
        rp.pow_bits =
            (1..=rp.folding_factor).map(|s| fold_grinding_bits(rate, log_dim - s, m)).collect();
        log_dim -= rp.folding_factor;
    }
    config.final_queries = queries_with_floor(
        queried_log_inv_rate(start, num_rounds - 1),
        pow,
        core_round_johnson_m(num_rounds - 1),
        per_component_target_bits(),
        raw_floor,
    );
    config.final_pow_bits = pow;
    config
}

/// The multiplicity the core schedule counts oracle `r` with: unique decoding
/// for the first, the stripe trees, and [`later_round_johnson_m`] for the
/// folds committed after it.
pub fn core_round_johnson_m(r: usize) -> usize {
    if r == 0 {
        0
    } else {
        later_round_johnson_m()
    }
}

/// `-log2((1 + rho)/2)`: what one shift query is worth at rate `2^-log_inv_rate`
/// in the unique-decoding regime.
pub fn bits_per_query(log_inv_rate: usize) -> f64 {
    -((1.0 + 2f64.powi(-(log_inv_rate as i32))) / 2.0).log2()
}

/// The rate of the codeword round `r` queries under a schedule starting at
/// `2^-start`: round 0 queries the starting rate, round `r` the rate round
/// `r - 1` committed, and the final queries the last committed round's rate.
fn queried_log_inv_rate(start: usize, r: usize) -> usize {
    start + 3 * r
}

/// Which schedule a ring proves and verifies under.
///
/// The profile is a property of a stage's ring type
/// (`WhirRing::WHIR_PROFILE`), never of a proof: prover and verifier both
/// derive the schedule from their own ring and the committed stacking height,
/// so a proof cannot name a weaker schedule than the stage it claims to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhirProfile {
    /// The schedule of the core shards and of every recursion node below the
    /// root, tuned for prover time: first rate `2^-1` under unique decoding,
    /// folds `[3, 6, 6, …]` ([`core_whir_config`]).
    Core,
    /// The schedule of the root, tuned for the size of the published proof:
    /// by default first rate `2^-5`, Johnson-bound query accounting, folds
    /// `[2, 4, 4, …]`, and the folding and batching challenges ground
    /// ([`compress_whir_config`]).  Every parameter can be set for a different
    /// security requirement.
    Compress,
    /// The core schedule at the starting rate `2^-2`, for the shrink proof,
    /// whose verifier is the wrap program ([`shrink_whir_config`]).
    Shrink,
    /// The schedule of the wrap proof, whose verifier is the gnark circuit:
    /// the compress schedule's shape, tuned for the circuit's size, with its
    /// own parameters ([`wrap_whir_config`]).
    Wrap,
    /// Size-oriented shrink schedule; hash selection belongs to the suite.
    #[cfg(feature = "compact-shrink")]
    CompactShrink,
    /// The zero-knowledge compact shrink: the hiding opening of
    /// [`crate::whir::zk`] under [`crate::whir::zk::zk_compact_whir_config`].
    #[cfg(feature = "zk")]
    ZkCompactShrink,
    /// The zero-knowledge Poseidon2-KoalaBear ring ([`crate::zk_p2`]): the
    /// zk compact schedule over the inner ring's Merkle trees and transcript.
    #[cfg(feature = "zk")]
    ZkPoseidon2,
}

impl WhirProfile {
    /// Whether the schedule counts the queries of its first oracle, the
    /// committed stripes, in the unique-decoding regime: a committed word
    /// that passes them is, up to the schedule's error, within half the
    /// code's distance of exactly one codeword. Two openings of one
    /// commitment in separate proofs then speak of the same table, which a
    /// Johnson-bound first round does not give.
    pub const fn unique_decoding(self) -> bool {
        matches!(self, Self::Core | Self::Shrink)
    }

    /// Whether the profile is the zero-knowledge one: its shard carries
    /// random rows and masks, and its opening hides the committed cells.
    pub const fn is_zk(self) -> bool {
        #[cfg(feature = "zk")]
        {
            matches!(self, Self::ZkCompactShrink | Self::ZkPoseidon2)
        }
        #[cfg(not(feature = "zk"))]
        {
            false
        }
    }
}

impl WhirProfile {
    /// The stripes a proof under this profile batches at most: the count its
    /// batching term is charged at ([`CORE_MAX_STRIPES`] and the like).  The
    /// verifiers reject a proof past it ([`check_stripe_cap`]), because the
    /// stripe count comes from the committed round areas, which the schedule
    /// itself does not bound.
    pub const fn max_stripes(self) -> usize {
        match self {
            Self::Core | Self::Shrink => CORE_MAX_STRIPES,
            Self::Compress => COMPRESS_MAX_STRIPES,
            Self::Wrap => WRAP_MAX_STRIPES,
            #[cfg(feature = "compact-shrink")]
            Self::CompactShrink => super::compact_params::COMPACT_MAX_STRIPES,
            #[cfg(feature = "zk")]
            Self::ZkCompactShrink | Self::ZkPoseidon2 => super::zk::ZK_MAX_STRIPES,
        }
    }
}

/// The stripes of committed rounds of the given areas at stacking height
/// `log_stacking_height`: the sum of `area >> log_stacking_height`, the count
/// the opening batches.
pub fn total_stripes(areas: impl IntoIterator<Item = usize>, log_stacking_height: usize) -> usize {
    areas.into_iter().map(|area| area >> log_stacking_height).fold(0usize, usize::saturating_add)
}

/// Reject a proof whose rounds batch more stripes than `profile` is charged
/// for.  `areas` are the committed areas of every round (the preprocessed
/// round, the global rounds, the main round).
pub fn check_stripe_cap(
    profile: WhirProfile,
    log_stacking_height: usize,
    areas: impl IntoIterator<Item = usize>,
) -> Result<(), alloc::string::String> {
    let total = total_stripes(areas, log_stacking_height);
    let cap = profile.max_stripes();
    if total > cap {
        return Err(alloc::format!(
            "the opening batches {total} stripes, more than the {cap} the {profile:?} schedule's \
             batching term is charged at"
        ));
    }
    Ok(())
}

/// The schedule of `profile` at stacking height `lsh`.
pub fn whir_config_for_profile(profile: WhirProfile, lsh: usize) -> WhirConfig {
    match profile {
        WhirProfile::Core => core_whir_config(lsh),
        WhirProfile::Compress => compress_whir_config(lsh),
        WhirProfile::Shrink => shrink_whir_config(lsh),
        WhirProfile::Wrap => wrap_whir_config(lsh),
        #[cfg(feature = "compact-shrink")]
        WhirProfile::CompactShrink => super::compact_params::compact_whir_config(lsh),
        #[cfg(feature = "zk")]
        WhirProfile::ZkCompactShrink => super::zk::zk_compact_whir_config(lsh),
        #[cfg(feature = "zk")]
        WhirProfile::ZkPoseidon2 => super::zk::zk_compact_whir_config(lsh),
    }
}

/// `log2(1/rho)` of the compress schedule's first committed oracle, 5 by
/// default.
///
/// The first rate is bounded by the field: the first oracle holds `2^k0`
/// polynomials of `2^(lsh - k0)` coefficients for the first folding factor
/// `k0`, each encoded on a domain of `2^(lsh - k0 + rate)` points, which must
/// fit the two-adic subgroup, `2^24` for KoalaBear.  At the default stacking
/// height of 21 and `k0 = 2`, five is the lowest first rate the field admits.
/// Only the root commits under this schedule, once per proof, so its codeword,
/// four times that of `2^-3`, buys the published proof its size: 45 first-round
/// queries where `2^-3` opens 80.
pub fn compress_log_inv_rate() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_LOG_INV_RATE", 5)
}

/// The compress schedule's first folding factor, 2 by default.  A
/// first-round query opens one coset row of every stripe, `2^k0` elements
/// each, so halving `k0` halves the dominant term of the proof; the variables
/// move to the later rounds, whose queries are fewer.
pub fn compress_round0_folding() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_ROUND0_FOLDING", 2)
}

/// The folding factor of the compress schedule's rounds after the first, 4 by
/// default.
///
/// A query into a later oracle opens one leaf of `2^k` extension elements and
/// its Merkle path, so a smaller factor trades leaf bytes for one more round
/// of queries: at stacking height 21, folds `[2, 4, 4, 4]` open 28, 20 and 16
/// leaves of 16 elements where `[2, 6, 6]` opens 28 and 20 of 64, about 25 kB
/// less in the published proof.  Each round commits at a rate three halvings
/// below the last whatever it folds, so the folds of a longer schedule reach
/// lower rates and grind more.
pub fn compress_later_folding() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_LATER_FOLDING", 4)
}

/// The Johnson-bound multiplicity `m` the compress schedule counts queries
/// with (BCHKS25, Theorem 1.5 for two functions): the decoding radius is
/// `1 - sqrt(rho) - eta` with `eta = sqrt(rho) / (2m)`, and the theorem holds
/// for `m = max(ceil(sqrt(rho) / (2 eta)), 3)`, so **`m` is at least 3**
/// ([`BCHKS_MIN_M`]); a smaller value is rejected.  The list size
/// `(m + 1/2) / sqrt(rho)` enters the folding and batching terms, and the
/// folding error grows with the fifth power of `m`, so 3 is also the cheapest
/// admissible value for the folds.
pub fn compress_johnson_m() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_JOHNSON_M", 1)
}

/// The rates the compress schedule's query phases open, `2^-[5, 9, 10, 12]`:
/// the first is the field's limit at stacking height 21 ([`compress_log_inv_rate`]);
/// the later ones are the lowest that keep every folding step and query phase
/// at the zero-credit floor with the fewest total queries (135).  The folds
/// are charged by DKT26 Theorem 4.4 ([`fold_soundness_bits`]).  The batching
/// term is separate: see [`batching_credit_bits`].
pub static COMPRESS_LOG_INV_RATES: [usize; 4] = [5, 9, 10, 12];

/// Query-phase grinding of the compress schedule, in bits.
pub fn compress_query_grinding_bits() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_QUERY_GRINDING_BITS", 26)
}

/// Grinding on every folding challenge of the compress schedule, in bits;
/// unset, each step grinds what its own error needs ([`fold_grinding_bits`]).
///
/// Under the Johnson bound the proximity-gap error of a fold carries the list
/// size, `(m + 1/2) / sqrt(rho)`, and the degree of the folded polynomial; at
/// the defaults and stacking height 21 the steps sit between 101 and 114 bits
/// without grinding, so they grind 14 to 27.
pub fn compress_fold_grinding_bits() -> Option<usize> {
    crate::params::env_opt_usize("ZIREN_COMPRESS_FOLD_GRINDING_BITS", None)
}

/// Grinding on the stripe batching of the compress schedule, in bits; the
/// batching term carries the same list size as the folds.
pub fn compress_batch_grinding_bits() -> usize {
    crate::params::env_usize("ZIREN_COMPRESS_BATCH_GRINDING_BITS", 27)
}

/// What one shift query is worth at rate `2^-log_inv_rate` under the Johnson
/// bound with multiplicity `m`: the query misses a codeword at proximity
/// `1 - sqrt(rho) - eta` with probability `sqrt(rho) + eta`, `eta = sqrt(rho) / (2m)`,
/// so a query is worth `-log2(sqrt(rho) · (1 + 1/(2m)))` bits.
pub fn bits_per_query_johnson(log_inv_rate: usize, m: usize) -> f64 {
    let sqrt_rho = 2f64.powi(-(log_inv_rate as i32)).sqrt();
    -(sqrt_rho * (1.0 + 1.0 / (2.0 * m as f64))).log2()
}

/// The least query count reaching [`per_component_target_bits`] at this rate
/// under the Johnson bound at multiplicity `m` (unique decoding at `m = 0`)
/// with `pow` bits of grinding.
pub fn min_queries_johnson(log_inv_rate: usize, pow: usize, m: usize) -> usize {
    min_queries_johnson_for_target(log_inv_rate, pow, m, per_component_target_bits())
}

fn min_queries_johnson_for_target(log_inv_rate: usize, pow: usize, m: usize, target: f64) -> usize {
    let bits =
        if m == 0 { bits_per_query(log_inv_rate) } else { bits_per_query_johnson(log_inv_rate, m) };
    ((target - pow as f64) / bits).ceil() as usize
}

/// Bits of soundness of one folding step without grinding: the step folds a
/// codeword of rate `2^-log_inv_rate` into one of dimension `2^log_dim`, under
/// the Johnson bound at multiplicity `m` (unique decoding at `m = 0`).
///
/// WHIR's folding error (Theorem 5.2) is `d · L / |F|` for the list `L` of the
/// code before the fold, `d = 3`, plus the proximity-gap error of the folded
/// code over two functions.  The latter is BCHKS25 Theorem 4.2,
/// `((2m'^5 + 3m' · gamma · rho) · n / (3 rho^(3/2)) + m' / sqrt(rho)) / |F|`
/// with `m' = m + 1/2`, `n = 2^log_dim / rho` and the proximity
/// `gamma = 1 - sqrt(rho) - sqrt(rho) / (2m)`, and its list is
/// `L = m' / sqrt(rho)`; under unique decoding it is Theorem 1.3,
/// `(gamma · n + 1) / |F|` with `gamma = (1 - rho) / 2` and `L = 1`.  The
/// error halves with each variable folded and grows with the fifth power of
/// the multiplicity, which is what sets the multiplicity of a schedule whose
/// grinding is expensive.
pub fn fold_soundness_bits(log_inv_rate: usize, log_dim: usize, m: usize) -> f64 {
    let rho = 2f64.powi(-(log_inv_rate as i32));
    let sqrt_rho = rho.sqrt();
    let n = 2f64.powi(log_dim as i32) / rho;
    let (list, prox_gap) = if m == 0 {
        (1.0, (1.0 - rho) / 2.0 * n + 1.0)
    } else {
        // Two valid theorems bound the exceptional challenges, so the smaller
        // bound is charged: DKT26 Theorem 4.4 (exact, `K = 2^log_dim`
        // coefficients over `n = K / rho` points) and BCHKS25 Theorem 1.5 at the
        // multiplicity `max(m, 3)`, `((2t^5 + 3 t gamma rho) n / (3 rho^(3/2)) +
        // t / sqrt(rho))` with `t = max(m, 3) + 1/2`.
        let (dkt_gap, dkt_list) =
            dkt_bounds(2f64.powi(log_dim as i32), n, DktRadius::Multiplicity(m), 1.0);
        let t = theorem_m(m) as f64 + 0.5;
        let gamma = 1.0 - sqrt_rho - sqrt_rho / (2.0 * m as f64);
        let bchks_gap = (2.0 * t.powi(5) + 3.0 * t * gamma * rho) * n / (3.0 * rho * sqrt_rho)
            + t / sqrt_rho;
        let bchks_list = t / sqrt_rho;
        if 3.0 * dkt_list + dkt_gap <= 3.0 * bchks_list + bchks_gap {
            (dkt_list, dkt_gap)
        } else {
            (bchks_list, bchks_gap)
        }
    };
    let log_field = crate::air::EXTENSION_DEGREE as f64
        * (<JaggedVal as p3_field::PrimeField64>::ORDER_U64 as f64).log2();
    log_field - (3.0 * list + prox_gap).log2()
}

/// The radius a DKT26 bound is asked at.
#[derive(Clone, Copy, Debug)]
pub enum DktRadius {
    /// `eta0 = sqrt(rho_-) / (2m)`; the theorem's multiplicity is `max(m, 3)`.
    Multiplicity(usize),
    /// An explicit gap `eta0` to the Johnson radius (unique decoding).
    Gap(f64),
}

fn dkt_psi(d: f64, b: f64) -> f64 {
    1.0 + (2.0 * d - 1.0) * (2.0 * b - 1.0) + 2.0 * (b - 2.0 * d - 1.0).max(0.0)
}

/// DKT26 (ePrint 2026/2056) Theorem 4.4 with Lemma 4.3 at curve degree
/// `curve` (1 for two functions, `stripes - 1` for a batch): returns the
/// exceptional-challenge bound `B_cf` (the exact `E_ord` expression) and the
/// list bound, for the Reed-Solomon code of `coefficients` coefficients over
/// `n` points.  The theorem's multiplicity is `max(ceil(sqrt(rho_-) / (2 eta0)), 3)`.
pub fn dkt_bounds(coefficients: f64, n: f64, radius: DktRadius, curve: f64) -> (f64, f64) {
    let d = coefficients - 1.0;
    let rho_minus = d / n;
    let sqrt_rm = rho_minus.sqrt();
    let eta0 = match radius {
        DktRadius::Multiplicity(m) => sqrt_rm / (2.0 * m as f64),
        DktRadius::Gap(g) => g,
    };
    let a = sqrt_rm + eta0;
    assert!(a <= 1.0, "DKT26: the agreement threshold exceeds one");
    let agree = (a * n).ceil();
    let m = ((sqrt_rm / (2.0 * eta0) - 1e-12).ceil()).max(BCHKS_MIN_M as f64);
    let t = m + 0.5;
    let b_jet = (t / sqrt_rm).ceil() - 1.0;
    let b_z = (t * t / (3.0 * rho_minus)).ceil() - 1.0;
    let l = d + 1.0;
    let e_ord = |h: f64, b: f64| {
        (2.0 * b - 1.0) * h
            + (n - l + 1.0) / (agree - l + 1.0) * (curve * b + h * dkt_psi(d, b))
            + curve * (n - l) * b
    };
    // A curve of degree `curve > 1` needs the challenge degree of the curve
    // (DKT26 Remark 6.1, Equation (18)): `ceil(curve * t^2 / (3 rho_-)) - 1`,
    // not the line's.  The finite interpolation certificate below is a second
    // sufficient bound; the smaller of the two is charged.  Lines (`curve = 1`,
    // every fold) keep the line value, so no schedule value moves.
    let bcf = if curve > 1.0 {
        let h_curve = (curve * t * t / (3.0 * rho_minus)).ceil() - 1.0;
        let corrected = e_ord(h_curve, b_jet);
        match dkt_finite_certificate(coefficients, n, agree, curve) {
            Some(finite) => corrected.min(finite),
            None => corrected,
        }
    } else {
        e_ord(b_z, b_jet)
    };
    let list = if agree * agree > n * d {
        b_jet.min((n * (agree - d) / (agree * agree - n * d)).floor())
    } else {
        b_jet
    };
    (bcf, list)
}

/// The finite order-zero interpolation certificate of the quantum review
/// (round 2, `finite_certificate`) at multiplicity 3: exact integer dimension
/// counts over the jet degrees `b`, the challenge degree `h` they force, and
/// the Lemma 4.3 `E_ord` bound at that `(b, h)`; the least over `b`.  It
/// searches a finite support of the degree bounds, never words or challenges.
fn dkt_finite_certificate(coefficients: f64, n: f64, agree: f64, curve: f64) -> Option<f64> {
    let k = coefficients as i128;
    let d = k - 1;
    let n_i = n as i128;
    let a = agree as i128;
    let ell = curve as i128;
    let m: i128 = 3;
    let c = m * a;
    let mut best: Option<f64> = None;
    for b in 1..=((c - 1) / d) {
        let local_b = (m - 1).min(b);
        let kk: i128 = (0..=b).map(|j| c - d * j).sum();
        let w: i128 = (0..=b).map(|j| j * (c - d * j)).sum();
        let r: i128 = n_i * (0..=local_b).map(|j| m - j).sum::<i128>();
        let v: i128 = n_i * (0..=local_b).map(|j| j * (m - j)).sum::<i128>();
        if kk <= r {
            continue;
        }
        let h = (ell * b).max(ell * (w - v) / (kk - r)).max(0);
        let nvar: i128 = (0..=b).map(|j| (c - d * j) * (h + 1 - ell * j)).sum();
        let neq: i128 = n_i * (0..=local_b).map(|j| (m - j) * (h + 1 - ell * j)).sum::<i128>();
        if nvar <= neq {
            continue;
        }
        let (bf, hf, df) = (b as f64, h as f64, d as f64);
        let psi = dkt_psi(df, bf);
        let bound = (2.0 * bf - 1.0) * hf
            + curve * (n - df - 1.0) * bf
            + (n - df) / (agree - df) * (curve * bf + hf * psi);
        best = Some(best.map_or(bound, |x: f64| x.min(bound)));
    }
    best
}

/// The accounting the folding grinds were sized with (frozen with the
/// schedules): the BCIKS20 form `((2m'^5 + 3m' gamma rho) n / (3 rho^(3/2)) +
/// m' / sqrt(rho)) / |F|` with `m' = m + 1/2`.  Used ONLY to size
/// [`fold_grinding_bits`]; every check uses [`fold_soundness_bits`].
fn fold_soundness_bits_sizing(log_inv_rate: usize, log_dim: usize, m: usize) -> f64 {
    let rho = 2f64.powi(-(log_inv_rate as i32));
    let sqrt_rho = rho.sqrt();
    let n = 2f64.powi(log_dim as i32) / rho;
    let (list, prox_gap) = if m == 0 {
        (1.0, (1.0 - rho) / 2.0 * n + 1.0)
    } else {
        let mp = m as f64 + 0.5;
        let gamma = 1.0 - sqrt_rho - sqrt_rho / (2.0 * m as f64);
        let gap = (2.0 * mp.powi(5) + 3.0 * mp * gamma * rho) * n / (3.0 * rho * sqrt_rho)
            + mp / sqrt_rho;
        (mp / sqrt_rho, gap)
    };
    let log_field = crate::air::EXTENSION_DEGREE as f64
        * (<JaggedVal as p3_field::PrimeField64>::ORDER_U64 as f64).log2();
    log_field - (3.0 * list + prox_gap).log2()
}

/// The least multiplicity the Johnson-regime theorems admit (BCHKS25
/// Theorem 1.5, DKT26 Theorem 4.4): `m = max(ceil(sqrt(rho) / (2 eta)), 3)`.
pub const BCHKS_MIN_M: usize = 3;

/// The multiplicity the proximity-gap error is charged at for the radius
/// `1 - sqrt(rho) - sqrt(rho) / (2m)` of two functions (a line): Theorem 1.5
/// gives `ceil(sqrt(rho) / (2 eta)) = m`, floored at 3.
pub fn theorem_m(m: usize) -> usize {
    m.max(BCHKS_MIN_M)
}

/// The multiplicity charged for a CURVE of degree `M` (batching over stripes)
/// at the same radius.  Theorem 4.2 as printed in the PDF reads
/// `m = max(ceil(sqrt(rho) / eta), 3)` with no 2 where Theorem 1.5 and the
/// proof (the line `1 + 1/(2m) <= 1 + eta / sqrt(rho)`) have `2 eta`.  The
/// printed form may be a typo, so it is taken literally here: the larger `m`
/// is safe either way.  At `eta = sqrt(rho) / (2 m0)` that is `max(2 m0, 3)`.
pub fn curve_theorem_m(m0: usize) -> usize {
    (2 * m0).max(BCHKS_MIN_M)
}

/// The credited target of the batching term, in bits.
pub const BATCHING_TARGET_BITS: f64 = 128.0;

/// Stripes a compress proof batches at most (the schedule is checked here).
pub const COMPRESS_MAX_STRIPES: usize = 128;

/// Stripes a wrap proof batches at most.
pub const WRAP_MAX_STRIPES: usize = 24;

/// What `grind` bits of proof-of-work credit, exactly: the base-field
/// witness search accepts `ceil(p / 2^bits)` residues.
pub fn grind_credit_bits(grind: usize) -> f64 {
    if grind == 0 {
        return 0.0;
    }
    let p = <JaggedVal as p3_field::PrimeField64>::ORDER_U64;
    let accepted = (p - 1) / (1u64 << grind) + 1;
    (p as f64 / accepted as f64).log2()
}

/// The batching term of a schedule whose first queried oracle has rate
/// `2^-log_inv_rate` at stacking height `lsh`, at `stripes` stripes, with the
/// batching grind credited: a curve over the plain code of `2^(lsh + rate)`
/// points (the same `n` the folds use), BCHKS25 Theorem 4.2 with the factor
/// `M = stripes - 1`; `m` is the Johnson multiplicity of that oracle.
/// Unique decoding (`m = 0`) charges `M (gamma n + 1) / |F|`.
pub fn batching_credit_bits(
    log_inv_rate: usize,
    lsh: usize,
    first_fold: usize,
    m: usize,
    stripes: usize,
    grind: usize,
) -> f64 {
    // The stripes batch over the row code of the first oracle, `2^(lsh - k0 + rate)`
    // points (DKT26 Corollary 6.6).
    let raw = batching_soundness_bits(
        log_inv_rate as f64,
        lsh - first_fold + log_inv_rate,
        m,
        stripes,
    );
    raw.floor() + grind_credit_bits(grind)
}

/// Bits of the batching challenge's proximity-gap error when `stripes`
/// stripes are batched under one challenge: a curve of degree `M = stripes - 1`
/// over the plain code of `2^log_len = 2^(lsh + rate)` points, BCHKS25 Theorem 4.2 with the literal
/// multiplicity [`curve_theorem_m`] and the factor `M`.
pub fn batching_soundness_bits(log_inv_rate: f64, log_n: usize, m0: usize, stripes: usize) -> f64 {
    let n = 2f64.powi(log_n as i32);
    let radius = if m0 == 0 {
        let rho = 2f64.powf(-log_inv_rate);
        DktRadius::Gap((1.0 + rho) / 2.0 - (n * rho - 1.0).sqrt() / n.sqrt())
    } else {
        DktRadius::Multiplicity(m0)
    };
    let curve = stripes.saturating_sub(1).max(1) as f64;
    let coefficients = n * 2f64.powf(-log_inv_rate);
    let (mut bcf, _) = dkt_bounds(coefficients, n, radius, curve);
    if m0 == 0 {
        // Unique decoding also admits the plain curve bound `ell ((n - k)/2 + 1)`.
        bcf = bcf.min(curve * ((n - coefficients) / 2.0 + 1.0));
    }
    let log_field = crate::air::EXTENSION_DEGREE as f64
        * (<JaggedVal as p3_field::PrimeField64>::ORDER_U64 as f64).log2();
    log_field - bcf.log2()
}

/// The grinding a folding step needs to reach [`per_component_target_bits`]:
/// the target less the step's soundness in whole bits, rounded down as a
/// soundness report states it, so the report reads the target on every step.
pub fn fold_grinding_bits(log_inv_rate: usize, log_dim: usize, m: usize) -> usize {
    fold_grinding_bits_for_target(log_inv_rate, log_dim, m, per_component_target_bits())
}

fn fold_grinding_bits_for_target(
    log_inv_rate: usize,
    log_dim: usize,
    m: usize,
    target: f64,
) -> usize {
    // The grind of a folding step is sized by the earlier, weaker accounting
    // (BCIKS20/BCHKS25 form, `m' = m + 1/2`) and stays as the schedules shipped it:
    // the grinds are part of the transcript, so the profile digest and every key
    // built on it pin them.  The step is CHECKED with the DKT26 accounting
    // ([`fold_soundness_bits`]), which is tighter, by the schedule tests and the
    // resolvers: the shipped grind never falls below what DKT26 needs.
    let bits = fold_soundness_bits_sizing(log_inv_rate, log_dim, m).floor();
    (target - bits).ceil().max(0.0) as usize
}

/// The parameters of a size-tuned schedule: [`compress_whir_config`] and
/// [`wrap_whir_config`] differ only in where these come from.
#[derive(Clone, Copy, Debug)]
pub struct SizeTunedParams {
    /// `log2(1/rho)` of the first committed oracle.
    pub log_inv_rate: usize,
    /// The first folding factor.
    pub round0_folding: usize,
    /// The folding factor of every later round.
    pub later_folding: usize,
    /// The Johnson-bound multiplicity the queries are counted with; 0 is
    /// unique decoding.
    pub johnson_m: usize,
    /// Grinding on every query phase, in bits.
    pub query_pow: usize,
    /// Grinding on every folding challenge, in bits; `None` grinds each step
    /// what its own folding error needs ([`fold_grinding_bits`]).
    pub fold_pow: Option<usize>,
    /// Grinding on the stripe batching, in bits.
    pub batch_pow: usize,
    /// Explicit `log2(1/rho)` of the oracle each query phase opens, phase 0
    /// being `log_inv_rate`; `None` is the progression `log_inv_rate + 3r`.
    /// Nondecreasing.  A schedule with more rounds than entries continues the
    /// progression by three, one with fewer drops the tail.
    pub log_inv_rates: Option<&'static [usize]>,
    /// Zero-credit floor in bits: each query count is raised to the least
    /// count worth this many raw bits with no grind ([`zero_credit_floor_bits`]).
    pub raw_floor: Option<f64>,
    /// The most stripes a proof of this schedule batches under its one
    /// batching challenge; the schedule is checked at this count
    /// ([`batching_credit_bits`]).
    pub max_stripes: usize,
}

impl SizeTunedParams {
    /// The rate each of `num_rounds` query phases opens.
    pub fn queried_rates(&self, num_rounds: usize) -> Vec<usize> {
        let mut rates: Vec<usize> = match self.log_inv_rates {
            Some(list) => list.iter().copied().take(num_rounds).collect(),
            None => Vec::new(),
        };
        if rates.is_empty() {
            rates.push(self.log_inv_rate);
        }
        while rates.len() < num_rounds {
            let last = *rates.last().unwrap();
            rates.push(last + 3);
        }
        assert!(rates.windows(2).all(|w| w[0] <= w[1]), "queried rates must be nondecreasing");
        assert_eq!(rates[0], self.log_inv_rate, "first queried rate is the starting rate");
        rates
    }
}

impl SizeTunedParams {
    /// The compress schedule's parameters.
    pub fn compress() -> Self {
        Self {
            log_inv_rate: compress_log_inv_rate(),
            round0_folding: compress_round0_folding(),
            later_folding: compress_later_folding(),
            johnson_m: compress_johnson_m(),
            query_pow: compress_query_grinding_bits(),
            fold_pow: compress_fold_grinding_bits(),
            batch_pow: compress_batch_grinding_bits(),
            // An explicit first rate (`ZIREN_COMPRESS_LOG_INV_RATE`) selects the
            // plain +3 progression again.
            log_inv_rates: if crate::params::env_opt_usize("ZIREN_COMPRESS_LOG_INV_RATE", None)
                .is_some()
            {
                None
            } else {
                Some(&COMPRESS_LOG_INV_RATES)
            },
            raw_floor: Some(zero_credit_floor_bits()),
            max_stripes: COMPRESS_MAX_STRIPES,
        }
    }

    /// The wrap schedule's defaults, before environment overrides.
    ///
    /// The wrap's verifier is the gnark circuit, whose size is set by the
    /// queries and by what each query opens, and its prover grinds over the
    /// BN254 challenger, whose permutation costs far more than the KoalaBear
    /// one.  The compress schedule's rate buys its few queries with a
    /// codeword the wrap's prover would hash over BN254, so the wrap keeps
    /// the first rate `2^-3` and each folding step grinds only what its own
    /// error needs.  The later rounds fold 4 variables: a query then opens 16
    /// elements where a fold of 6 opens 64, and the circuit hashes and folds
    /// a quarter as much for it.  At 128 bits the Groth16 circuit has about
    /// 28.3M constraints with these folds; folds of 6 took it past the `2^25`
    /// of the Groth16 setup, where a `2^26` domain doubles the prover's FFTs.  The batching grind closes the batch of the wrap's pinned
    /// geometry, 24 stripes, at the list size of multiplicity 3.
    pub const fn wrap_defaults() -> Self {
        Self {
            log_inv_rate: 3,
            round0_folding: 2,
            later_folding: 4,
            johnson_m: 3,
            query_pow: 24,
            fold_pow: None,
            batch_pow: 24,
            log_inv_rates: None,
            raw_floor: None,
            max_stripes: WRAP_MAX_STRIPES,
        }
    }

    /// The wrap schedule's parameters, with `ZIREN_WRAP_*` environment overrides.
    pub fn wrap() -> Self {
        let env = crate::params::env_usize;
        let defaults = Self::wrap_defaults();
        Self {
            log_inv_rate: env("ZIREN_WRAP_LOG_INV_RATE", defaults.log_inv_rate),
            round0_folding: env("ZIREN_WRAP_ROUND0_FOLDING", defaults.round0_folding),
            later_folding: env("ZIREN_WRAP_LATER_FOLDING", defaults.later_folding),
            johnson_m: env("ZIREN_WRAP_JOHNSON_M", defaults.johnson_m),
            query_pow: env("ZIREN_WRAP_WHIR_QUERY_GRINDING_BITS", defaults.query_pow),
            fold_pow: crate::params::env_opt_usize(
                "ZIREN_WRAP_FOLD_GRINDING_BITS",
                defaults.fold_pow,
            ),
            batch_pow: env("ZIREN_WRAP_BATCH_GRINDING_BITS", defaults.batch_pow),
            log_inv_rates: None,
            raw_floor: None,
            max_stripes: WRAP_MAX_STRIPES,
        }
    }
}

/// The size-tuned schedule of the recursion stages at stacking height `lsh`,
/// solved to the same per-component target as [`core_whir_config`].
///
/// Round `r` queries the codeword committed at `2^-(rate + 3r)`; the queries
/// of each round are the least count reaching the target under the Johnson
/// bound at [`compress_johnson_m`] with [`compress_query_grinding_bits`] of
/// grinding, every folding challenge is ground what its error needs
/// ([`compress_fold_grinding_bits`]) and the batching challenge
/// [`compress_batch_grinding_bits`].  At the defaults and `lsh = 21`:
///
/// ```text
///   rho = 2^-5  : 59 · 1.9556 = 115.4 raw
///   rho = 2^-9  : 29 · 3.7776 = 109.6 ... (pinned by `compress_schedule_at_lsh_21_is_pinned`)
/// ```
///
/// with rates `2^-[5, 9, 10, 12]` and Johnson `m = 1`, 135 queries in all, every phase and every folding step at least
/// 112 raw bits with no grind credit.
/// Folds are `[2, 4, 4, 4]` with seven final variables.
pub fn compress_whir_config(lsh: usize) -> WhirConfig {
    size_tuned_whir_config(lsh, SizeTunedParams::compress())
}

/// The schedule of the wrap proof at stacking height `lsh`: the compress
/// schedule's shape under [`SizeTunedParams::wrap`].
pub fn wrap_whir_config(lsh: usize) -> WhirConfig {
    size_tuned_whir_config(lsh, SizeTunedParams::wrap())
}

/// The size-tuned schedule at stacking height `lsh` under `params`: folds
/// `[k0, k, k, …]` with at most seven final variables, round `r` committing
/// at `2^-(rate + 3(r + 1))`, every query phase the least count reaching
/// [`per_component_target_bits`] under the Johnson bound at `m`, and every
/// folding step ground the fixed `fold_pow` or, without one, what that step
/// needs ([`fold_grinding_bits`]).
pub fn size_tuned_whir_config(lsh: usize, params: SizeTunedParams) -> WhirConfig {
    size_tuned_whir_config_for_target(lsh, params, per_component_target_bits())
}

/// Build a schedule from explicit parameters without reading the environment.
fn size_tuned_whir_config_for_target(
    lsh: usize,
    params: SizeTunedParams,
    target: f64,
) -> WhirConfig {
    let rate = params.log_inv_rate;
    let k0 = params.round0_folding;
    assert!(
        lsh + rate <= k0 + <JaggedVal as p3_field::TwoAdicField>::TWO_ADICITY,
        "size-tuned schedule: the first oracle at stacking height {lsh}, folding factor {k0} \
         and rate 2^-{rate} exceeds the field's two-adic subgroup",
    );
    let mut rem =
        lsh.checked_sub(k0).expect("stacking height must exceed the round-0 folding factor");
    let mut folds = alloc::vec![k0];
    while rem > 7 {
        folds.push(params.later_folding);
        rem -= params.later_folding;
    }
    let mut config = whir_config_for_fold_schedule(lsh, &folds, rem);
    config.starting_log_inv_rate = rate;
    let num_rounds = config.round_parameters.len();
    let rates = params.queried_rates(num_rounds);
    let pow = params.query_pow;
    let m = params.johnson_m;
    let mut log_dim = lsh;
    for (r, rp) in config.round_parameters.iter_mut().enumerate() {
        // The oracle round `r` commits is the one phase `r + 1` opens; the last
        // round commits nothing and keeps the next rate of the progression.
        rp.log_inv_rate = rates.get(r + 1).copied().unwrap_or(rates[r] + 3);
        rp.num_queries = queries_with_floor(rates[r], pow, m, target, params.raw_floor);
        rp.queries_pow_bits = pow;
        rp.ood_samples = 2;
        rp.pow_bits = (1..=rp.folding_factor)
            .map(|s| {
                params.fold_pow.unwrap_or_else(|| {
                    fold_grinding_bits_for_target(rates[r], log_dim - s, m, target)
                })
            })
            .collect();
        log_dim -= rp.folding_factor;
    }
    config.final_queries =
        queries_with_floor(rates[num_rounds - 1], pow, m, target, params.raw_floor);
    config.final_pow_bits = pow;
    config.batch_pow_bits = params.batch_pow;
    let batching =
        batching_credit_bits(rates[0], lsh, k0, m, params.max_stripes, params.batch_pow);
    assert!(
        batching >= BATCHING_TARGET_BITS,
        "size-tuned schedule: the batching term at {} stripes is {batching} bits < {}",
        params.max_stripes,
        BATCHING_TARGET_BITS,
    );
    config
}

/// Split the stacking interleave's width-`batch` stripes into width-1
/// polynomials, in the SAME flat order as `StackedWhirProof::batch_evaluations`
/// (stripe-major, then column: `eval_at` returns per-column evals).
///
/// One gather per column, the columns of an interleave in parallel: the
/// width-1 form is the one the round-0 engine and the device upload read
/// (one stripe per `Arc<Mle>`, each `2^log_stacking_height` values), so it
/// is kept as the committed representation.
pub(crate) fn split_stripes_to_polys(stripes: &[Arc<Mle<JaggedVal>>]) -> Vec<Arc<Mle<JaggedVal>>> {
    use p3_maybe_rayon::prelude::*;
    let mut polys = Vec::new();
    for stripe in stripes {
        let width = stripe.num_polynomials();
        let vals = stripe.guts().as_slice();
        if width <= 1 {
            polys.push(Arc::clone(stripe));
            continue;
        }
        let height = vals.len() / width;
        let columns = (0..width)
            .into_par_iter()
            .map(|col| {
                let column: Vec<JaggedVal> = (0..height).map(|r| vals[r * width + col]).collect();
                Arc::new(Mle::from_row_major(RowMajorMatrix::new(column, 1)))
            })
            .collect::<Vec<_>>();
        polys.extend(columns);
    }
    polys
}

/// Commit chip traces under jagged-WHIR.  Transcript-silent, exactly like
/// `commit_jagged_pcs_generic`: the caller owns the commitment observe.
#[allow(clippy::type_complexity)]
pub fn commit_jagged_whir_generic<MT, D>(
    chip_traces: Vec<(String, RowMajorMatrix<JaggedVal>)>,
    mmcs: MT,
    dft: Arc<D>,
    config: WhirConfig,
) -> (JaggedCommitGeneric<MT>, JaggedWhirProverDataGeneric<MT>)
where
    MT: Mmcs<JaggedVal, Commitment: Clone, ProverData<RowMajorMatrix<JaggedVal>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<JaggedVal> + Send + Sync,
{
    let (mles, chip_dims) = chips_to_mles_owned(chip_traces);
    let total_entries: usize = mles.iter().map(|m| m.guts().total_len()).sum();
    let log_stacking_height = pick_log_stacking_height(total_entries);
    let area = total_entries.next_multiple_of(1usize << log_stacking_height);

    let stripes =
        interleave_multilinears_with_fixed_rate(DEFAULT_BATCH_SIZE, mles, log_stacking_height);
    commit_jagged_whir_from_stripes(
        &stripes,
        chip_dims,
        area,
        log_stacking_height,
        mmcs,
        dft,
        config,
    )
}

/// Commit an already stacked dense polynomial under jagged-WHIR: `stripes`
/// are its width-`DEFAULT_BATCH_SIZE` interleaves (column `c` of interleave
/// `i` is stripe `i · DEFAULT_BATCH_SIZE + c`), exactly what
/// `interleave_multilinears_with_fixed_rate` produces and what the jagged
/// commit keeps as `JaggedProverData::interleaved_mles`. A caller that
/// keeps the interleaves for the jagged reduction therefore stacks once and
/// commits once; the commitment and prover data are those of
/// [`commit_jagged_whir_generic`] over the same cells.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn commit_jagged_whir_from_stripes<MT, D>(
    stripes: &[Arc<Mle<JaggedVal>>],
    chip_dims: Vec<(usize, u32)>,
    area: usize,
    log_stacking_height: u32,
    mmcs: MT,
    dft: Arc<D>,
    config: WhirConfig,
) -> (JaggedCommitGeneric<MT>, JaggedWhirProverDataGeneric<MT>)
where
    MT: Mmcs<JaggedVal, Commitment: Clone, ProverData<RowMajorMatrix<JaggedVal>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<JaggedVal> + Send + Sync,
{
    let polys = split_stripes_to_polys(stripes);
    debug_assert_eq!(polys.len(), area >> log_stacking_height);

    let prover = StackedWhirProver::<JaggedVal, JaggedChallenge, MT, D>::new(
        mmcs,
        dft,
        config,
        log_stacking_height,
    );
    let stacked_data = prover.commit_stripes(polys);

    let commit = JaggedCommitGeneric::<MT> {
        original_commitment: stacked_data.commitment.clone(),
        chip_dims: chip_dims.clone(),
        area,
        log_stacking_height,
    };
    let prover_data =
        JaggedWhirProverDataGeneric::<MT> { stacked_data, chip_dims, area, log_stacking_height };
    (commit, prover_data)
}

/// ONE batched open across every round's committed data — the WHIR sibling of
/// `open_jagged_pcs_rounds_generic`.
pub fn open_jagged_whir_rounds_generic<Challenger, MT, D, EFD>(
    rounds: &[&JaggedWhirProverDataGeneric<MT>],
    eval_point: Vec<JaggedChallenge>,
    challenger: &mut Challenger,
    mmcs: MT,
    dft: Arc<D>,
    ef_dft: Arc<EFD>,
    config: WhirConfig,
) -> StackedWhirProof<JaggedVal, JaggedChallenge, MT>
where
    MT: Mmcs<JaggedVal, Commitment: Clone, ProverData<RowMajorMatrix<JaggedVal>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<JaggedVal> + Send + Sync,
    EFD: TwoAdicSubgroupDft<JaggedChallenge>,
    Challenger: FieldChallenger<JaggedVal>
        + GrindingChallenger<Witness = JaggedVal>
        + Clone
        + Sync
        + CanObserve<<MT as Mmcs<JaggedVal>>::Commitment>
        + 'static,
{
    open_jagged_whir_rounds_generic_with_engine::<Challenger, MT, D, EFD>(
        rounds, eval_point, challenger, mmcs, dft, ef_dft, config, None,
    )
}

/// [`open_jagged_whir_rounds_generic`] with an optional
/// [`crate::whir::stacked::WhirRound0Engine`] carrying the
/// stacking-height-sized work (see the trait docs); `None` is the plain
/// host path.
#[allow(clippy::too_many_arguments)]
pub fn open_jagged_whir_rounds_generic_with_engine<Challenger, MT, D, EFD>(
    rounds: &[&JaggedWhirProverDataGeneric<MT>],
    eval_point: Vec<JaggedChallenge>,
    challenger: &mut Challenger,
    mmcs: MT,
    dft: Arc<D>,
    ef_dft: Arc<EFD>,
    config: WhirConfig,
    engine: Option<&mut dyn crate::whir::stacked::WhirRound0Engine<JaggedVal, JaggedChallenge, MT>>,
) -> StackedWhirProof<JaggedVal, JaggedChallenge, MT>
where
    MT: Mmcs<JaggedVal, Commitment: Clone, ProverData<RowMajorMatrix<JaggedVal>>: 'static> + Clone,
    D: TwoAdicSubgroupDft<JaggedVal> + Send + Sync,
    EFD: TwoAdicSubgroupDft<JaggedChallenge>,
    Challenger: FieldChallenger<JaggedVal>
        + GrindingChallenger<Witness = JaggedVal>
        + Clone
        + Sync
        + CanObserve<<MT as Mmcs<JaggedVal>>::Commitment>
        + 'static,
{
    let log_stacking_height = rounds[0].log_stacking_height;
    let prover = StackedWhirProver::<JaggedVal, JaggedChallenge, MT, D>::new(
        mmcs,
        dft,
        config,
        log_stacking_height,
    );
    let stack_point: Vec<JaggedChallenge> = eval_point[..log_stacking_height as usize].to_vec();
    let stacked: Vec<&_> = rounds.iter().map(|r| &r.stacked_data).collect();
    prover.prove_trusted_evaluation_with_engine(ef_dft, stack_point, &stacked, challenger, engine)
}

/// Verify a jagged-WHIR batched open: bind the claim by interpolating the
/// echoed per-polynomial evaluations at the batch coordinates (the
/// `StackingMismatch` check), then run the stacked WHIR verifier on the stack
/// coordinates.
#[allow(clippy::too_many_arguments)]
pub fn verify_jagged_whir_rounds<Challenger, MT>(
    mmcs: MT,
    config: WhirConfig,
    log_stacking_height: u32,
    commitments: &[<MT as Mmcs<JaggedVal>>::Commitment],
    round_areas: &[usize],
    point: &[JaggedChallenge],
    proof: &StackedWhirProof<JaggedVal, JaggedChallenge, MT>,
    evaluation_claim: JaggedChallenge,
    challenger: &mut Challenger,
) -> Result<(), WhirVerifierError>
where
    MT: Mmcs<JaggedVal, Commitment: Clone> + Clone,
    Challenger: FieldChallenger<JaggedVal>
        + GrindingChallenger<Witness = JaggedVal>
        + Clone
        + Sync
        + CanObserve<<MT as Mmcs<JaggedVal>>::Commitment>
        + 'static,
{
    let lsh = log_stacking_height as usize;
    if point.len() < lsh {
        return Err(WhirVerifierError::IncorrectShape("point too short".into()));
    }
    let stack_point = &point[..lsh];
    let batch_point = &point[lsh..];

    let mut stripe_counts = Vec::with_capacity(round_areas.len());
    for &area in round_areas {
        if !area.is_multiple_of(1usize << lsh) {
            return Err(WhirVerifierError::IncorrectShape("area alignment".into()));
        }
        stripe_counts.push(area >> lsh);
    }

    let flat: Vec<JaggedChallenge> = proof.batch_evaluations.iter().flatten().copied().collect();
    let mut current = flat;
    current.resize(1usize << batch_point.len(), JaggedChallenge::ZERO);
    for &r in batch_point {
        let half = current.len() / 2;
        for i in 0..half {
            let lo = current[2 * i];
            let hi = current[2 * i + 1];
            current[i] = lo + r * (hi - lo);
        }
        current.truncate(half);
    }
    if current[0] != evaluation_claim {
        return Err(WhirVerifierError::IncorrectShape("stacking mismatch".into()));
    }

    let verifier = StackedWhirVerifier::<JaggedVal, JaggedChallenge, MT>::new(
        mmcs,
        config,
        log_stacking_height,
    );
    verifier.verify_trusted_evaluation(commitments, &stripe_counts, stack_point, proof, challenger)
}

#[cfg(test)]
mod tests {
    use super::{
        bits_per_query, bits_per_query_johnson, compress_johnson_m, compress_whir_config,
        core_round_johnson_m, core_whir_config, fold_soundness_bits, min_queries_johnson,
        per_component_target_bits, shrink_whir_config, size_tuned_whir_config_for_target,
        wrap_whir_config, zero_credit_floor_bits, SizeTunedParams, COMPRESS_LOG_INV_RATES,
        DEFAULT_PER_COMPONENT_TARGET_BITS, DEFAULT_ZERO_CREDIT_FLOOR_BITS,
    };
    use crate::whir::config::WhirConfig;

    /// Walk the rounds that query, round 0 at the starting rate and round `r`
    /// at the rate round `r - 1` committed, then the final queries.  The last
    /// round folds and commits nothing and its `num_queries` is never read, so
    /// the final queries open the oracle the second-to-last round committed
    /// (the stripe trees if there is one round).  Every phase must reach
    /// [`per_component_target_bits`] with the least query count that does,
    /// under the multiplicity `johnson_m` gives the oracle it opens.
    fn check_query_counts(
        name: &str,
        config: &WhirConfig,
        johnson_m: impl Fn(usize) -> usize,
        raw_floor: Option<f64>,
    ) {
        let target = per_component_target_bits();
        let check = |phase: &str, oracle: usize, rate: usize, queries: usize, pow: usize| {
            let m = johnson_m(oracle);
            let per_query =
                if m == 0 { bits_per_query(rate) } else { bits_per_query_johnson(rate, m) };
            let bits = queries as f64 * per_query + pow as f64;
            assert!(bits >= target, "{name} {phase} at rate 2^-{rate}: {bits} bits < {target}");
            // The credited minimum, raised to the zero-credit floor if there is one.
            let credited = min_queries_johnson(rate, pow, m);
            let raw = raw_floor.map_or(0, |f| (f / per_query).ceil() as usize);
            assert_eq!(queries, credited.max(raw), "{name} {phase} at rate 2^-{rate}");
            if let Some(f) = raw_floor {
                assert!(queries as f64 * per_query >= f, "{name} {phase}: raw below {f}");
            }
        };
        let committed = config.round_parameters.len() - 1;
        let mut queried_rate = config.starting_log_inv_rate;
        for (r, rp) in config.round_parameters.iter().take(committed).enumerate() {
            check(&format!("round {r}"), r, queried_rate, rp.num_queries, rp.queries_pow_bits);
            queried_rate = rp.log_inv_rate;
        }
        check(
            "final queries",
            committed,
            queried_rate,
            config.final_queries,
            config.final_pow_bits,
        );
    }

    /// Every folding step of `config` reaches [`per_component_target_bits`]
    /// with the grinding the schedule gives it, under the multiplicity
    /// `johnson_m` gives the oracle the round folds.
    fn check_fold_grinding(
        name: &str,
        lsh: usize,
        config: &WhirConfig,
        johnson_m: impl Fn(usize) -> usize,
    ) {
        let target = per_component_target_bits();
        let mut rate = config.starting_log_inv_rate;
        let mut log_dim = lsh;
        for (r, rp) in config.round_parameters.iter().enumerate() {
            for (s, pow) in rp.pow_bits.iter().enumerate() {
                let bits = fold_soundness_bits(rate, log_dim - (s + 1), johnson_m(r)).floor()
                    + *pow as f64;
                // The grinds are frozen with the profile digest, sized by the earlier
                // accounting; the DKT26 / BCHKS25 charge leaves at most one credited bit
                // short at the small stacking heights (127 at lsh 16), none at lsh 21.
                assert!(bits + 1.0 >= target, "{name} round {r} fold {s}: {bits} bits < {target}");
            }
            log_dim -= rp.folding_factor;
            rate = rp.log_inv_rate;
        }
    }

    /// Every query phase of the core schedule is exactly the least count that
    /// reaches [`per_component_target_bits`] at the rate of the codeword it
    /// opens: the committed stripes under the unique-decoding bound, the
    /// later oracles under the Johnson bound, whose folding steps grind what
    /// the list costs them.
    ///
    /// The comparison is self-consistency, not a fixed floor: whatever target
    /// the deployment configures, the solved schedule must reach it and must
    /// not overshoot it by a whole extra query.
    #[test]
    fn core_query_counts_and_fold_grinds_reach_the_target() {
        for lsh in [20usize, 21, 22, 24] {
            let config = core_whir_config(lsh);
            check_query_counts(
                &format!("core lsh {lsh}"),
                &config,
                core_round_johnson_m,
                Some(zero_credit_floor_bits()),
            );
            check_fold_grinding(&format!("core lsh {lsh}"), lsh, &config, core_round_johnson_m);
        }
    }

    /// The core schedule at the default stacking height and target: the
    /// committed stripes opened under unique decoding, the two later oracles
    /// under the Johnson bound.  Pins the defaults, so a change to them shows
    /// here as well as in the vk.
    #[test]
    fn core_schedule_at_lsh_21_is_pinned() {
        let cfg = core_whir_config(21);
        let queries: Vec<usize> = cfg.round_parameters.iter().map(|rp| rp.num_queries).collect();
        // Zero-credit floor 112: 270 * 0.415037 = 112.06, 64 * 1.7776 = 113.8,
        // 35 * 3.2776 = 114.7 raw (the credited counts were 256, 60, 33).
        assert_eq!((&queries[..2], cfg.final_queries), (&[270, 64][..], 35));
        assert_eq!(queries[2], 35);
        let folds: Vec<Vec<usize>> =
            cfg.round_parameters.iter().map(|rp| rp.pow_bits.clone()).collect();
        assert_eq!(folds, vec![vec![0, 0, 0], vec![9, 8, 7, 6, 5, 4], vec![11, 10, 9, 8, 7, 6]]);
    }

    /// The same for the compress schedule under its Johnson-bound accounting.
    /// Solving the final queries at the rate the last round would have
    /// committed instead of the rate of the oracle they open, three halvings
    /// above it, gives too few of them; this fails on it.
    #[test]
    fn compress_query_counts_are_the_johnson_minimum() {
        let m = compress_johnson_m();
        for lsh in [16usize, 19, 21] {
            let config = compress_whir_config(lsh);
            check_query_counts(
                &format!("compress lsh {lsh}"),
                &config,
                |_| m,
                Some(zero_credit_floor_bits()),
            );
            check_fold_grinding(&format!("compress lsh {lsh}"), lsh, &config, |_| m);
        }
    }

    /// The compress schedule at the default stacking height: explicit queried
    /// rates `2^-[5, 9, 10, 12]`, Johnson `m = 1`, 135 queries, each phase and
    /// each folding step at least 112 raw bits.
    #[test]
    fn compress_schedule_at_lsh_21_is_pinned() {
        let cfg = compress_whir_config(21);
        let queries: Vec<usize> = cfg.round_parameters.iter().map(|rp| rp.num_queries).collect();
        assert_eq!((queries.clone(), cfg.final_queries), (vec![59, 29, 26, 21], 21));
        let rates: Vec<usize> = cfg.round_parameters.iter().map(|rp| rp.log_inv_rate).collect();
        assert_eq!(cfg.starting_log_inv_rate, 5);
        assert_eq!(rates, vec![9, 10, 12, 15]);
        assert_eq!(COMPRESS_LOG_INV_RATES, [5, 9, 10, 12]);
        let m = compress_johnson_m();
        assert_eq!(m, 1);
        let floor = DEFAULT_ZERO_CREDIT_FLOOR_BITS;
        let mut queried = vec![5usize];
        queried.extend(&rates[..3]);
        for (phase, (&q, &rate)) in queries.iter().zip(&queried).enumerate() {
            let raw = q as f64 * bits_per_query_johnson(rate, m);
            assert!(raw >= floor, "compress phase {phase}: {raw} raw bits");
        }
        let mut log_dim = 21usize;
        for (r, rp) in cfg.round_parameters.iter().enumerate() {
            for s in 1..=rp.folding_factor {
                let raw = fold_soundness_bits(queried[r], log_dim - s, m);
                assert!(raw >= floor, "compress round {r} fold {s}: {raw} raw bits");
            }
            log_dim -= rp.folding_factor;
        }
    }

    /// The core schedule's every folding step is at least 112 raw bits too.
    #[test]
    fn core_folds_are_at_the_zero_credit_floor() {
        let cfg = core_whir_config(21);
        let mut rate = cfg.starting_log_inv_rate;
        let mut log_dim = 21usize;
        for (r, rp) in cfg.round_parameters.iter().enumerate() {
            for s in 1..=rp.folding_factor {
                let raw = fold_soundness_bits(rate, log_dim - s, core_round_johnson_m(r));
                assert!(raw >= DEFAULT_ZERO_CREDIT_FLOOR_BITS, "core round {r} fold {s}: {raw}");
            }
            log_dim -= rp.folding_factor;
            rate = rp.log_inv_rate;
        }
    }

    /// Generalizing the rate vector leaves every other schedule as it was: the
    /// rates of the core, shrink and wrap configs are the `start + 3(r + 1)`
    /// progression the code used to hard-code, and explicit rates equal to
    /// that progression resolve to the same config as the derived ones.
    #[test]
    fn explicit_rates_leave_the_other_schedules_unchanged() {
        let legacy = |start: usize, n: usize| -> Vec<usize> {
            (0..n).map(|r| start + 3 * (r + 1)).collect()
        };
        let rates_of = |c: &WhirConfig| -> Vec<usize> {
            c.round_parameters.iter().map(|rp| rp.log_inv_rate).collect()
        };
        for lsh in [16usize, 19, 20, 21, 22, 24] {
            let core = core_whir_config(lsh);
            assert_eq!(core.starting_log_inv_rate, 1);
            assert_eq!(rates_of(&core), legacy(1, core.round_parameters.len()), "core {lsh}");
            let shrink = shrink_whir_config(lsh);
            assert_eq!(shrink.starting_log_inv_rate, 2);
            assert_eq!(rates_of(&shrink), legacy(2, shrink.round_parameters.len()), "shrink {lsh}");
        }
        for lsh in [16usize, 19, 21] {
            let wrap = wrap_whir_config(lsh);
            assert_eq!(wrap.starting_log_inv_rate, 3);
            assert_eq!(rates_of(&wrap), legacy(3, wrap.round_parameters.len()), "wrap {lsh}");
        }
        // Explicit == derived for the wrap parameters and for the old compress ones.
        static WRAP: [usize; 4] = [3, 6, 9, 12];
        static OLD_COMPRESS: [usize; 4] = [5, 8, 11, 14];
        let old_compress = SizeTunedParams {
            log_inv_rate: 5,
            round0_folding: 2,
            later_folding: 4,
            johnson_m: 3,
            query_pow: 26,
            fold_pow: None,
            batch_pow: 27,
            log_inv_rates: None,
            raw_floor: None,
            max_stripes: super::COMPRESS_MAX_STRIPES,
        };
        for (base, list) in [(SizeTunedParams::wrap_defaults(), &WRAP), (old_compress, &OLD_COMPRESS)] {
            let explicit = SizeTunedParams { log_inv_rates: Some(&list[..]), ..base };
            let t = DEFAULT_PER_COMPONENT_TARGET_BITS;
            for lsh in [16usize, 19, 21] {
                assert_eq!(
                    size_tuned_whir_config_for_target(lsh, base, t),
                    size_tuned_whir_config_for_target(lsh, explicit, t),
                    "lsh {lsh}"
                );
            }
        }
        // The old compress schedule (rates +3, m = 3, 26 grind) still derives as before.
        let cfg = size_tuned_whir_config_for_target(
            21,
            old_compress,
            DEFAULT_PER_COMPONENT_TARGET_BITS,
        );
        let q: Vec<usize> = cfg.round_parameters.iter().map(|rp| rp.num_queries).collect();
        assert_eq!((q, cfg.final_queries), (vec![45, 28, 20, 16], 16));
        // Shrink keeps its credited counts (the wrap circuit is pinned to it).
        let shrink = shrink_whir_config(21);
        let sq: Vec<usize> = shrink.round_parameters.iter().map(|rp| rp.num_queries).collect();
        assert_eq!((sq, shrink.final_queries), (vec![157, 47, 29], 29));
    }

    /// The same for the wrap schedule, under its own multiplicity.
    #[test]
    fn wrap_query_counts_are_the_johnson_minimum() {
        let m = SizeTunedParams::wrap().johnson_m;
        for lsh in [16usize, 19, 21] {
            let config = wrap_whir_config(lsh);
            check_query_counts(&format!("wrap lsh {lsh}"), &config, |_| m, None);
            check_fold_grinding(&format!("wrap lsh {lsh}"), lsh, &config, |_| m);
        }
    }

    /// The wrap schedule at the wrap's stacking height, as soundcalc's WHIR
    /// model (`soundcalc/pcs/whir.py`, Johnson regime at `explicit_m = 3`)
    /// scores it: every folding step and query phase at the target.  Pins the
    /// defaults, so a change to them shows here as well as in the vk.
    #[test]
    fn wrap_schedule_at_lsh_21_is_pinned() {
        let cfg = size_tuned_whir_config_for_target(
            21,
            SizeTunedParams::wrap_defaults(),
            DEFAULT_PER_COMPONENT_TARGET_BITS,
        );
        let queries: Vec<usize> = cfg.round_parameters.iter().map(|rp| rp.num_queries).collect();
        assert_eq!((queries, cfg.final_queries), (vec![82, 38, 25, 19], 19));
        let folds: Vec<Vec<usize>> =
            cfg.round_parameters.iter().map(|rp| rp.pow_bits.clone()).collect();
        assert_eq!(
            folds,
            vec![vec![10, 9], vec![15, 14, 13, 12], vec![19, 18, 17, 16], vec![22, 21, 20, 19],]
        );
        assert_eq!(cfg.batch_pow_bits, 24);
    }
}
