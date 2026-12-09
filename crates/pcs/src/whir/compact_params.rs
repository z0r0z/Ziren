//! Compact shrink WHIR schedules. Child core/compress proofs retain their own
//! parameters. The resolved configuration is bound by `shrink_key_digest`.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use super::config::WhirConfig;
use super::jagged::{bits_per_query_johnson, fold_soundness_bits, whir_config_for_fold_schedule};

/// Stripes a compact shrink proof batches at most; the schedule is checked here.
pub const COMPACT_MAX_STRIPES: usize = 544;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactWhirParameters {
    pub folds: Vec<usize>,
    /// Rates of the oracles actually queried, including the final query phase.
    pub queried_log_inv_rates: Vec<usize>,
    pub johnson_m: usize,
    /// Target of every query round and every folding step, in bits.
    pub component_target_bits: f64,
    pub query_grinding_bits: usize,
    pub folding_grinding_bits: usize,
    pub batching_grinding_bits: usize,
    pub ood_samples: usize,
}

impl Default for CompactWhirParameters {
    fn default() -> Self {
        Self {
            folds: vec![3, 4, 4, 3, 3],
            queried_log_inv_rates: vec![6, 7, 9, 10, 11],
            johnson_m: 1,
            component_target_bits: 145.0,
            query_grinding_bits: 28,
            folding_grinding_bits: 28,
            batching_grinding_bits: 28,
            ood_samples: 2,
        }
    }
}

impl CompactWhirParameters {
    /// The batching term of these parameters at [`COMPACT_MAX_STRIPES`] stripes
    /// with the batching grind credited (DKT26 curve form over the first oracle's
    /// row code); an error if it falls below the batching target.
    pub fn check_batching(&self, lsh: usize) -> Result<(), String> {
        let batching = super::jagged::batching_credit_bits(
            self.queried_log_inv_rates[0],
            lsh,
            self.folds[0],
            self.johnson_m,
            COMPACT_MAX_STRIPES,
            self.batching_grinding_bits,
        );
        if batching < super::jagged::BATCHING_TARGET_BITS {
            return Err(format!("the batching term is {batching} bits at {COMPACT_MAX_STRIPES} stripes"));
        }
        Ok(())
    }

    /// Validate geometry, solve query counts for the target and check that the
    /// folding grind lifts every folding step to it. Batching and OOD sampling
    /// are not checked here (see the Solidity package parameter model).
    pub fn resolve(&self, lsh: usize) -> Result<WhirConfig, String> {
        let fail = |message: &str| Err(message.to_owned());
        if self.folds.is_empty() || self.folds.len() != self.queried_log_inv_rates.len() {
            return fail("one queried rate is required for each fold, including final queries");
        }
        if self.folds.iter().any(|&f| f == 0 || f > 8) || self.folds.iter().sum::<usize>() >= lsh {
            return fail("folds must be 1..=8 and leave at least one final variable");
        }
        if self.johnson_m == 0 || self.johnson_m > 64 || self.ood_samples < 2 {
            return fail("Johnson m must be 1..=64; retain at least two OOD samples");
        }
        if !self.component_target_bits.is_finite() || self.component_target_bits < 128.0 {
            return fail("compact component target must not be reduced below 128 bits");
        }
        if [self.query_grinding_bits, self.folding_grinding_bits, self.batching_grinding_bits]
            .into_iter()
            .any(|g| g > 28)
        {
            return fail("base-field grinding witness search is capped at 28 bits");
        }
        let mut remaining = lsh;
        let mut previous_rate = 0;
        for (&fold, &rate) in self.folds.iter().zip(&self.queried_log_inv_rates) {
            if rate == 0 || rate > 24 || rate < previous_rate {
                return fail("queried rates must be positive, nondecreasing and at most 24");
            }
            // DFT batch height is 2^(remaining + rate - fold), not the
            // interleaved matrix's total number of cells 2^(remaining+rate).
            if remaining + rate - fold > 24 {
                return fail("interleaved DFT height exceeds KoalaBear's two-adicity");
            }
            remaining -= fold;
            previous_rate = rate;
        }
        let mut cfg = whir_config_for_fold_schedule(lsh, &self.folds, remaining);
        cfg.starting_log_inv_rate = self.queried_log_inv_rates[0];
        cfg.batch_pow_bits = self.batching_grinding_bits;
        let mut log_dim = lsh;
        for (i, round) in cfg.round_parameters.iter_mut().enumerate() {
            let queried_rate = self.queried_log_inv_rates[i];
            let bits = bits_per_query_johnson(queried_rate, self.johnson_m);
            if !bits.is_finite() || bits <= 0.0 {
                return fail("Johnson agreement bound must be strictly below one");
            }
            for step in 1..=round.folding_factor {
                let step_bits = fold_soundness_bits(queried_rate, log_dim - step, self.johnson_m);
                if step_bits.floor() + (self.folding_grinding_bits as f64)
                    < self.component_target_bits
                {
                    return fail("folding grind leaves a folding step below the target");
                }
            }
            log_dim -= round.folding_factor;
            round.num_queries = ((self.component_target_bits - self.query_grinding_bits as f64)
                / bits)
                .ceil() as usize;
            // A non-final fold commits the code queried by the next round.
            // The last fold never commits; repeat its consumed rate there.
            round.log_inv_rate =
                self.queried_log_inv_rates.get(i + 1).copied().unwrap_or(queried_rate);
            round.queries_pow_bits = self.query_grinding_bits;
            round.pow_bits = vec![self.folding_grinding_bits; round.folding_factor];
            round.ood_samples = if i + 1 == self.folds.len() { 0 } else { self.ood_samples };
        }
        cfg.final_queries = cfg.round_parameters.last().unwrap().num_queries;
        cfg.final_pow_bits = self.query_grinding_bits;
        // These shape-template fields are not consumed by stacked WHIR; keep
        // their values consistent with the actual first/last folding grinds.
        cfg.starting_folding_pow_bits = cfg.round_parameters[0].pow_bits.clone();
        cfg.final_folding_pow_bits = cfg.round_parameters.last().unwrap().pow_bits.clone();
        Ok(cfg)
    }
}

/// Version-one compact shrink schedule. It is fixed by the ring type, shared by
/// commitment, opening, verification, key identity and export. Environment
/// variables and submitted proofs cannot select its parameters.
pub fn compact_whir_config(lsh: usize) -> WhirConfig {
    let params = CompactWhirParameters::default();
    params.check_batching(lsh).expect("compact batching term");
    params.resolve(lsh).expect("valid compact WHIR parameters")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_final_rate_drives_final_queries() {
        let p = CompactWhirParameters {
            folds: vec![2, 6, 6],
            queried_log_inv_rates: vec![3, 6, 9],
            johnson_m: 6,
            // 107.5 raw bits is this fixture's weakest fold; with 28 bits of grind the
            // target 145 of the shipped schedule is out of reach at these rates.
            component_target_bits: 135.0,
            query_grinding_bits: 26,
            ..Default::default()
        };
        let cfg = p.resolve(21).unwrap();
        assert_eq!(cfg.final_queries, 25);
        assert_eq!(
            cfg.round_parameters.iter().map(|r| r.num_queries).collect::<Vec<_>>(),
            vec![79, 38, 25]
        );
    }

    #[test]
    fn default_is_schedule_q6() {
        let p = CompactWhirParameters::default();
        p.check_batching(21).unwrap();
        let cfg = p.resolve(21).unwrap();
        assert_eq!(cfg.final_poly_log_degree, 4);
        assert_eq!(cfg.final_queries, 24);
        assert_eq!(
            cfg.round_parameters.iter().map(|r| r.num_queries).collect::<Vec<_>>(),
            vec![49, 41, 30, 27, 24]
        );
        let mut bad = p;
        bad.queried_log_inv_rates[0] = 22;
        assert!(bad.resolve(21).is_err());
    }

    #[test]
    fn reject_malformed_and_query_target_downgrades() {
        let original = CompactWhirParameters::default();
        let mut p = original.clone();
        p.component_target_bits = 127.0;
        assert!(p.resolve(21).is_err());
        let mut p = original.clone();
        p.folding_grinding_bits = 0;
        p.johnson_m = 64;
        assert!(p.resolve(21).is_err());
        let mut p = original.clone();
        p.query_grinding_bits = 29;
        assert!(p.resolve(21).is_err());
        let mut p = original.clone();
        p.folds[0] = 0;
        assert!(p.resolve(21).is_err());
        let mut p = original.clone();
        p.queried_log_inv_rates.pop();
        assert!(p.resolve(21).is_err());
        let mut p = original;
        p.ood_samples = 1;
        assert!(p.resolve(21).is_err());
    }
}
