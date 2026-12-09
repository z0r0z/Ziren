//! The budgets and the error terms of the zero-knowledge compact shrink.
//!
//! The zk shard proof hides its witness with committed randomness, and each
//! kind of randomness hides exactly as many values as it has degrees of
//! freedom.  A [`ZkBudget`] counts, for one WHIR schedule and one shard shape,
//! what the verifier learns against what the prover committed:
//!
//! * **row seeds** — every row of every hiding oracle starts with `T` uniform
//!   coefficients and the oracle's `t` queries open it at `t` points: the
//!   opened values are uniform while `t < T`, with one coefficient to spare
//!   for the unopened leaves;
//! * **stage masks** — each stage's mask `U` has `2(k + 1)` extension
//!   coefficients and its `k`-variable folding sumcheck reveals `1 + 2k`;
//! * **out-of-domain pads** — the auxiliary block of every folded oracle ends
//!   in uniform entries the out-of-domain answers weigh;
//! * **the mask region** — the shard's masks and the opening's stripe blinds
//!   fit the region the main round commits;
//! * **random rows** — each main column is opened at two points, `2·DIM` base
//!   coordinates, against `2·DIM` uniform random rows;
//! * **leaf entropy** — no leaf is salted: an unopened leaf of `K` base cells
//!   keeps `(K − DIM)·log2 p` bits once the folded seeds are known.
//!
//! [`ZkErrors`] turns the counts into the soundness error the masks add, in
//! units of `1/|EF|`, and the simulation error of the compiled proof.  The
//! census (`crates/prover/scripts/soundcalc_params.rs`) prints both and the
//! query phases at the zk rates, and fails hard when a budget does not hold.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::whir::config::WhirConfig;
use crate::whir::zk::{region_cells, zk_stages_unchecked, ZkStage, EF_DIM, ZK_MASK_COORDS};
use crate::zk_mask::{ZkCellLayout, GKR_MASK_DEGREE};

/// `⌊100·log2 p⌋` for KoalaBear, `p = 2^31 − 2^24 + 1`.
pub const BASE_FIELD_CENTIBITS: usize = 3098;
/// Bits of a uniform challenge element, floored.
pub const EF_BITS: usize = floor_bits(EF_DIM);
/// Points at which the shard verifier learns every main column.
pub const COLUMN_EVALUATIONS: usize = 2;
/// Random-oracle queries the simulation error is quoted at.
pub const LOG_RO_QUERIES: usize = 64;
/// Free coefficients each WHIR folding message reveals: three, less the one
/// the running claim fixes.
const FOLD_MESSAGE_FREE: usize = 2;
/// Degree of an unmasked LogUp-GKR layer sumcheck.
const GKR_PLAIN_DEGREE: usize = 3;

/// `⌊elements · log2 p⌋`: the entropy of that many uniform base cells.
pub const fn floor_bits(elements: usize) -> usize {
    elements * BASE_FIELD_CENTIBITS / 100
}

const fn ceil_log2(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

/// One stage's counts.
#[derive(Clone, Debug, PartialEq)]
pub struct StageBudget {
    pub rows: usize,
    pub seeds: usize,
    pub queries: usize,
    pub mask_coefficients: usize,
    pub mask_revealed: usize,
    /// Uniform pad entries of the auxiliary block and the out-of-domain
    /// samples that weigh them; `None` on the input oracle.
    pub ood_pad: Option<(usize, usize)>,
    /// Base cells of a leaf, and its entropy in bits once the folded seeds
    /// are known.
    pub leaf_cells: usize,
    pub leaf_bits: usize,
    pub leaves: usize,
    /// `log2(1/ρ)` of the oracle with its seeds and auxiliary block, and the
    /// bits its query phase is worth at that rate (Johnson bound, grinding
    /// included).
    pub log_inv_rate: f64,
    pub query_bits: f64,
    /// The weakest folding step of the stage at that rate, grinding included.
    pub fold_bits: f64,
}

/// The checks every stage must pass for the oracle to hide what it opens: row
/// seeds outnumber queries, the fold's mask covers what its sumcheck reveals
/// and the pad covers the out-of-domain samples.
fn structural_checks(check: &mut impl FnMut(bool, String), s: usize, st: &StageBudget) {
    check(
        st.queries < st.seeds,
        alloc::format!("stage {s} row seeds: {} queries, {} seeds", st.queries, st.seeds),
    );
    check(
        st.mask_revealed <= st.mask_coefficients,
        alloc::format!(
            "stage {s} mask: {} revealed, {} coefficients",
            st.mask_revealed,
            st.mask_coefficients
        ),
    );
    if let Some((pad, samples)) = st.ood_pad {
        check(samples <= pad, alloc::format!("stage {s} ood pad: {samples} > {pad}"));
    }
}

/// What the verifier of one zk shard learns against what the prover
/// committed; see the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub struct ZkBudget {
    pub log_stacking_height: usize,
    /// Stripes the main round covers, and every stripe of the opening.
    pub main_stripes: usize,
    pub stripes: usize,
    pub stages: Vec<StageBudget>,
    /// Cells of the mask region and the cells the shard's layout and the
    /// stripe blinds use.
    pub mask_cells: usize,
    pub mask_cells_used: usize,
    /// Base coordinates of each main column's openings, and the uniform
    /// random rows each column carries.
    pub column_coordinates: usize,
    pub random_rows: usize,
    /// The final mix `γ⋆` of the last stage: its proximity-gap term with the
    /// grind before the challenge included.
    pub final_mix_bits: f64,
    pub target_bits: f64,
}

impl ZkBudget {
    /// The budget of `config` (the zk schedule) for a shard whose masks follow
    /// `layout`, whose main round covers `main_stripes` stripes of height
    /// `2^lsh` and whose opening covers `stripes` stripes in all.
    pub fn for_schedule(
        config: &WhirConfig,
        lsh: usize,
        layout: &ZkCellLayout,
        main_stripes: usize,
        stripes: usize,
    ) -> Self {
        let params = crate::whir::zk::zk_compact_parameters();
        let m = params.johnson_m;
        let stages = zk_stages_unchecked(config, lsh);
        let rounds = &config.round_parameters;
        let n = rounds.len();
        let stage_budget = |s: usize, stage: &ZkStage| {
            let k = stage.width.trailing_zeros() as usize;
            let (ood_pad, leaf_cells) = if s == 0 {
                (None, main_stripes * stage.width)
            } else {
                let pad = stage.aux * stage.width - ZK_MASK_COORDS * stage.width - stage.carried;
                (Some((pad, rounds[s - 1].ood_samples)), stage.width * EF_DIM)
            };
            let pow =
                if s + 1 < n { rounds[s].queries_pow_bits } else { config.final_pow_bits } as f64;
            let rate = stage.log_inv_rate();
            let fold_bits = (1..=rounds[s].folding_factor)
                .map(|step| {
                    crate::whir::zk::fold_soundness_bits_at(
                        rate,
                        stage.domain_log + rounds[s].folding_factor - step,
                        m,
                    )
                    .floor()
                        + rounds[s].pow_bits[step - 1] as f64
                })
                .fold(f64::INFINITY, f64::min);
            StageBudget {
                rows: stage.width,
                seeds: stage.seeds,
                queries: stage.queries,
                mask_coefficients: ZK_MASK_COORDS * (k + 1),
                mask_revealed: 1 + FOLD_MESSAGE_FREE * k,
                ood_pad,
                leaf_cells,
                leaf_bits: floor_bits(leaf_cells.saturating_sub(EF_DIM)),
                leaves: 1usize << stage.domain_log,
                log_inv_rate: rate,
                query_bits: stage.queries as f64
                    * crate::whir::zk::bits_per_query_johnson_at(rate, m)
                    + pow,
                fold_bits,
            }
        };
        Self {
            log_stacking_height: lsh,
            main_stripes,
            stripes,
            stages: stages.iter().enumerate().map(|(s, st)| stage_budget(s, st)).collect(),
            mask_cells: region_cells(lsh),
            mask_cells_used: layout.end + stripes * EF_DIM,
            column_coordinates: COLUMN_EVALUATIONS * EF_DIM,
            random_rows: crate::shard_level::zk::zk_random_rows_for_dim(EF_DIM),
            final_mix_bits: crate::whir::zk::final_mix_bits(stages.last().expect("a stage"), m)
                .floor()
                + crate::whir::zk::final_mix_pow_bits(config) as f64,
            target_bits: params.component_target_bits,
        }
    }

    /// The structural budgets of the zk stages of `config` at `lsh` alone
    /// (seeds against queries, mask against what the fold reveals, pad
    /// against OOD samples), one line each; the prover, the verifier and the
    /// circuit assert it empty through [`zk_stages`].
    ///
    /// [`zk_stages`]: crate::whir::zk::zk_stages
    pub fn stage_violations(config: &WhirConfig, lsh: usize) -> Vec<String> {
        let layout = ZkCellLayout::for_shard(EF_DIM, 20, 1);
        let budget = Self::for_schedule(config, lsh, &layout, 1, 1);
        let mut out = Vec::new();
        let mut check = |ok: bool, what: String| {
            if !ok {
                out.push(what);
            }
        };
        for (s, st) in budget.stages.iter().enumerate() {
            structural_checks(&mut check, s, st);
        }
        out
    }

    /// The fewest bits an unopened leaf of any oracle keeps.
    pub fn leaf_bits(&self) -> usize {
        self.stages.iter().map(|s| s.leaf_bits).min().unwrap_or(0)
    }

    /// Leaves over every oracle.
    pub fn leaves(&self) -> usize {
        self.stages.iter().map(|s| s.leaves).sum()
    }

    /// The budgets that do not hold, one line each; empty when the shard
    /// proof is hiding and every query and folding phase meets the target.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut check = |ok: bool, what: String| {
            if !ok {
                out.push(what);
            }
        };
        for (s, st) in self.stages.iter().enumerate() {
            structural_checks(&mut check, s, st);
            check(
                st.query_bits >= self.target_bits,
                alloc::format!("stage {s} query phase: {:.2} bits", st.query_bits),
            );
            check(
                st.fold_bits >= self.target_bits,
                alloc::format!("stage {s} folding: {:.2} bits", st.fold_bits),
            );
        }
        check(
            self.mask_cells_used <= self.mask_cells,
            alloc::format!("mask cells: {} used, {}", self.mask_cells_used, self.mask_cells),
        );
        check(
            self.column_coordinates <= self.random_rows,
            alloc::format!(
                "column coordinates: {} learned, {} random rows",
                self.column_coordinates,
                self.random_rows
            ),
        );
        check(
            self.final_mix_bits >= self.target_bits,
            alloc::format!("final mix gamma*: {:.2} bits", self.final_mix_bits),
        );
        out
    }

    /// Whether every budget holds.
    pub fn holds(&self) -> bool {
        self.violations().is_empty()
    }
}

impl fmt::Display for ZkBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "[zk_compact_shrink.budget]")?;
        writeln!(f, "log_stacking_height = {}", self.log_stacking_height)?;
        writeln!(f, "main_stripes = {}", self.main_stripes)?;
        writeln!(f, "stripes = {}", self.stripes)?;
        for (s, st) in self.stages.iter().enumerate() {
            write!(
                f,
                "stage_{s} = {{ rows = {}, seeds = {}, queries = {}, log_inv_rate = {:.3}, \
                 query_bits = {:.2}, fold_bits = {:.2}, mask_coefficients = {}, mask_revealed = {}, ",
                st.rows,
                st.seeds,
                st.queries,
                st.log_inv_rate,
                st.query_bits,
                st.fold_bits,
                st.mask_coefficients,
                st.mask_revealed
            )?;
            if let Some((pad, samples)) = st.ood_pad {
                write!(f, "ood_pad = {pad}, ood_samples = {samples}, ")?;
            }
            writeln!(
                f,
                "leaf_cells = {}, leaf_bits = {}, leaves = {} }}",
                st.leaf_cells, st.leaf_bits, st.leaves
            )?;
        }
        writeln!(f, "mask_cells = {}", self.mask_cells)?;
        writeln!(f, "mask_cells_used = {}   # masks + stripe blinds", self.mask_cells_used)?;
        writeln!(f, "column_coordinates = {}", self.column_coordinates)?;
        writeln!(f, "random_rows = {}", self.random_rows)?;
        writeln!(f, "final_mix_bits = {:.2}", self.final_mix_bits)?;
        writeln!(f, "target_bits = {}", self.target_bits)?;
        writeln!(f, "holds = {}", self.holds())
    }
}

/// The error terms the zk shrink adds to the security statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkErrors {
    /// Soundness error the masks add, in units of `1/|EF|`.
    pub soundness_units: usize,
    /// `−log2` of that error, floored.
    pub soundness_bits: usize,
    /// Cell claims the opening batches.
    pub cell_claims: usize,
    /// `−log2` of the simulation error of the compiled proof at
    /// `2^LOG_RO_QUERIES` random-oracle queries.
    pub simulation_bits: usize,
}

impl ZkErrors {
    /// The terms for a shard with `num_interaction_variables` whose masks
    /// follow `layout` under `budget`.
    pub fn new(budget: &ZkBudget, layout: &ZkCellLayout, num_interaction_variables: usize) -> Self {
        let merge_rounds = num_interaction_variables + 1;
        // The zerocheck's and the jagged reduction's mask challenges.
        let mut units = 2;
        for (k, round) in layout.gkr.iter().enumerate() {
            units += 1;
            units += if k < merge_rounds {
                GKR_MASK_DEGREE * round.variables
            } else {
                (GKR_MASK_DEGREE - GKR_PLAIN_DEGREE) * round.variables
            };
        }
        // GKR rounds, the two leaf claims, the zerocheck's and the jagged
        // reduction's.
        let cell_claims = layout.gkr.len() + 4;
        // μ batches the claims; each stage's ε and the base case's γ⋆.  Only
        // the Schwartz–Zippel part of γ⋆ counts here; its proximity-gap part
        // is `ZkBudget::final_mix_bits`.
        units += cell_claims + budget.stages.len() + 1;
        Self {
            soundness_units: units,
            soundness_bits: EF_BITS - ceil_log2(units),
            cell_claims,
            simulation_bits: budget
                .leaf_bits()
                .saturating_sub(LOG_RO_QUERIES + ceil_log2(budget.leaves())),
        }
    }
}

impl fmt::Display for ZkErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "[zk_compact_shrink.errors]")?;
        writeln!(f, "cell_claims = {}", self.cell_claims)?;
        writeln!(f, "mask_soundness_units = {}   # of 1/|EF|", self.soundness_units)?;
        writeln!(f, "mask_soundness_bits = {}", self.soundness_bits)?;
        writeln!(
            f,
            "simulation_bits = {}   # at 2^{LOG_RO_QUERIES} random-oracle queries",
            self.simulation_bits
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT;
    use crate::whir::zk::zk_compact_whir_config;

    /// The zk compact schedule keeps every budget and every query and
    /// folding phase at the target for the shrink shard's shapes.
    #[test]
    fn zk_compact_schedule_keeps_every_budget() {
        let lsh = DEFAULT_LOG_STACKING_HEIGHT as usize;
        let config = zk_compact_whir_config(lsh);
        for i in 1..=10 {
            let layout = ZkCellLayout::for_shard(EF_DIM, 20, i);
            let budget = ZkBudget::for_schedule(&config, lsh, &layout, 3, 6);
            assert_eq!(budget.violations(), Vec::<String>::new(), "{budget}");
            let errors = ZkErrors::new(&budget, &layout, i);
            assert!(errors.soundness_bits >= 140, "{errors}");
            assert!(errors.simulation_bits >= 128, "{errors}");
        }
    }

    #[test]
    fn field_bits_are_floored() {
        assert_eq!(EF_BITS, floor_bits(5));
        assert_eq!(floor_bits(8), 247);
    }
}
