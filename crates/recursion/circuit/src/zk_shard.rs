//! The whole zk shard verifier in the recursion circuit: the circuit twin of
//! [`zkm_pcs::shard_level::zk_verifier::verify_shard_zk`] (with `verify_zk_opening`) as the zk Poseidon2 wrap runs it
//! (`ZKMProver::verify_zk_p2_for_digest` → `StarkMachine::verify` → `verify_shard_proofs` → `verify_shard_zk`).
//!
//! One real Poseidon2 duplex challenger is threaded through every stage in native order: the key's observations (a
//! constant sponge, the key is baked in), the machine's public values, the shard prologue (public values, main
//! commitment, chip count, heights, names), the masked LogUp-GKR, the masked zerocheck, the jagged reduction and
//! evaluation, and the hiding WHIR opening.
//!
//! What is fixed when the program is built ([`ZkShardKey`]): the key (its preprocessed root and chips), the chip set
//! and every chip's committed height (taken from a reference proof; a proof of other heights has no witness in this
//! program), the packing of the jagged opening (derived from the key and the heights, never from a proof), every
//! round area, the mask layout and every length the stages read. What is a witness ([`ZkShardValues`]): every value
//! the native verifier reads from the proof, typed. The vk is never parsed from the proof.
//!
//! Checks the native verifier makes on fields this circuit does not read (the decode-level canonical-encoding checks,
//! the empty fields of `check_canonical_shard`, the packing equal to the key's, the shape of every list) are made by
//! [`ZkShardValues::from_proof`] / [`ZkShardKey::admit`] when the witness is written: a proof failing them has no
//! witness, which the entry point reports as a refusal.

use std::collections::BTreeMap;

use p3_air::BaseAir;
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use zkm_pcs::jagged_pcs::jagged::{build_jagged_verify_inputs, JaggedPcsProofGeneric, PackingMeta};
use zkm_pcs::jagged_pcs::{JaggedMmcs, DEFAULT_LOG_STACKING_HEIGHT};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::shard_level::shard_proof::{EvaluationProof, JaggedShardProof};
use zkm_pcs::shard_level::types as st;
use zkm_pcs::whir::config::WhirConfig;
use zkm_pcs::zk_mask::ZkCellLayout;
use zkm_pcs::{InnerChallenge as EF, InnerVal as F, MachineAir, MachineChip, StarkVerifyingKey, WhirRing, ZkPoseidon2};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt};
use zkm_recursion_core::machine::RecursionAir;

use crate::challenger::{CanObserveVariable, DuplexChallengerVariable};
use crate::chip_opened_values::{JaggedAirOpenedValues, JaggedChipOpenedValues, JaggedShardOpenedValues};
use crate::jagged_zk::{verify_jagged_zk, JaggedReductionVariable, ZkJaggedShape};
use crate::logup_gkr_zk::{verify_logup_gkr_zk, ZkCellClaimVariable};
use crate::logup_proof::{ChipEvaluation, LogUpEvaluations, LogUpGkrOutput, LogupGkrProof, LogupGkrRoundProof};
use crate::partial_sumcheck::PartialSumcheckProof;
use crate::univariate::UnivariatePolynomial;
use crate::whir_circuit::{read_stacked_whir_from_stream, write_stacked_whir_to_stream, RecursiveStackedWhirProof};
use crate::witness::{WitnessWriter, Witnessable};
use crate::zerocheck_zk::verify_zerocheck_zk;
use crate::zk_whir_circuit::{host_zk_whir_to_recursive, RecursiveZkWhirVerifier, ZkJaggedInputVariable};

type C = InnerConfig;
/// The circuit's chip type: the shrink AIRs (the zk ring proves the same machine).
type SC = KoalaBearPoseidon2;
pub type ShardAir = RecursionAir<F, 3>;
type A = ShardAir;
type Digest = [F; 8];

/// Everything the program fixes. Built by [`ZkShardKey::new`] from the trusted key and a reference proof.
pub struct ZkShardKey {
    /// The shrink machine and the shard's chips (indices into it), in shard (name) order.
    pub machine: zkm_pcs::StarkMachine<SC, A>,
    pub chip_idx: Vec<usize>,
    pub heights: Vec<usize>,
    pub constrained: Vec<usize>,
    pub max_log_row_count: usize,
    /// How many public values the machine observes before the shard (`StarkMachine::num_pv_elts`).
    pub machine_num_pv: usize,
    pub num_pv: usize,
    pub has_pv_buses: bool,
    pub beta_seed_dim: usize,
    /// The LogUp-GKR grinding bits, a constant of the key (never the build's environment).
    pub gkr_grinding_bits: usize,
    pub layout: ZkCellLayout,
    /// The transcript after `vk.observe_into`.
    pub prefix_state: [F; 16],
    pub prefix_input: Vec<F>,
    pub prefix_output: Vec<F>,
    /// The key's preprocessed chips `(name, width, height)` in name order, and its root.
    pub prep_dims: Vec<(String, usize, usize)>,
    pub prep_root: Option<Digest>,
    /// The packing every accepted bundle carries (derived from the key and the heights).
    pub packing: PackingMeta,
    pub jagged_shape: ZkJaggedShape,
    pub round_areas: Vec<usize>,
    pub whir_config: WhirConfig,
    pub lsh: usize,
    /// The reference proof's witness: its shape is every read's shape.
    pub template: ZkShardValues,
    template_kinds: Vec<u8>,
    template_lens: Vec<usize>,
}

/// The typed witness: every proof value the zk shard verifier reads.
#[derive(Clone)]
pub struct ZkShardValues {
    pub public_values: Vec<F>,
    pub main_commitment: Digest,
    pub main_original_commitment: Digest,
    pub preprocessed_original_commitment: Digest,
    /// The bundle's main WHIR root (its `commit.original_commitment`, single-root cap).
    pub bundle_root: Digest,
    /// The bundle's preceding (preprocessed) roots.
    pub preceding_roots: Vec<Digest>,
    pub gkr: LogupGkrProof<F, EF>,
    pub zerocheck: PartialSumcheckProof<EF>,
    pub opened: JaggedShardOpenedValues<EF>,
    pub y_per_chip: Vec<Vec<EF>>,
    pub reduction_rounds: Vec<[EF; 3]>,
    pub reduction_point: Vec<EF>,
    pub q_at_z: EF,
    pub jagged_eval: PartialSumcheckProof<EF>,
    pub whir: RecursiveStackedWhirProof<F, EF, Digest>,
    /// Decode-level values the checks on admission read (not witnessed).
    heights: BTreeMap<String, usize>,
    bundle_packing: PackingMeta,
    bundle_area: usize,
}

/// The circuit's view of [`ZkShardValues`].
pub struct ZkShardVariables {
    pub public_values: Vec<Felt<F>>,
    pub main_commitment: [Felt<F>; 8],
    pub main_original_commitment: [Felt<F>; 8],
    pub preprocessed_original_commitment: [Felt<F>; 8],
    pub bundle_root: [Felt<F>; 8],
    pub preceding_roots: Vec<[Felt<F>; 8]>,
    pub gkr: LogupGkrProof<Felt<F>, Ext<F, EF>>,
    pub zerocheck: PartialSumcheckProof<Ext<F, EF>>,
    pub opened: JaggedShardOpenedValues<Ext<F, EF>>,
    pub y_per_chip: Vec<Vec<Ext<F, EF>>>,
    pub reduction: JaggedReductionVariable<C>,
    pub jagged_eval: PartialSumcheckProof<Ext<F, EF>>,
    pub whir: RecursiveStackedWhirProof<Felt<F>, Ext<F, EF>, [Felt<F>; 8]>,
}

fn psp(p: &st::PartialSumcheckProof<EF>) -> PartialSumcheckProof<EF> {
    PartialSumcheckProof {
        univariate_polys: p
            .univariate_polys
            .iter()
            .map(|u| UnivariatePolynomial { coefficients: u.coefficients.clone() })
            .collect(),
        claimed_sum: p.claimed_sum,
        point_and_eval: p.point_and_eval.clone(),
    }
}

/// The LogUp-GKR proof as the circuit reads it. `chip_openings[*].log_degree` is dropped: the native verifier never
/// reads it. An absent opening and an empty one are the same opening to the native verifier (it reads `map_or(0,
/// len)`); both become the circuit's form (main present, preprocessed absent when empty).
fn gkr(p: &st::LogupGkrProof<F, EF>) -> LogupGkrProof<F, EF> {
    LogupGkrProof {
        circuit_output: LogUpGkrOutput {
            numerator: p.circuit_output.numerator.clone(),
            denominator: p.circuit_output.denominator.clone(),
        },
        round_proofs: p
            .round_proofs
            .iter()
            .map(|r| LogupGkrRoundProof {
                numerator_0: r.numerator_0,
                numerator_1: r.numerator_1,
                denominator_0: r.denominator_0,
                denominator_1: r.denominator_1,
                sumcheck_proof: psp(&r.sumcheck_proof),
            })
            .collect(),
        logup_evaluations: LogUpEvaluations {
            point: p.logup_evaluations.point.clone(),
            chip_openings: p
                .logup_evaluations
                .chip_openings
                .iter()
                .map(|(name, o)| {
                    let main = o.main_trace_evaluations_full.clone().unwrap_or_default();
                    let prep = o.preprocessed_trace_evaluations_full.clone().unwrap_or_default();
                    (
                        name.clone(),
                        ChipEvaluation {
                            main_trace_evaluations_full: Some(main),
                            preprocessed_trace_evaluations_full: if prep.is_empty() { None } else { Some(prep) },
                        },
                    )
                })
                .collect(),
        },
        witness: p.witness,
    }
}

fn log2_ceil(h: usize) -> usize {
    if h <= 1 {
        0
    } else {
        (h - 1).next_power_of_two().trailing_zeros() as usize
    }
}

fn root(cap: &p3_symmetric::MerkleCap<F, Digest>) -> Result<Digest, String> {
    match cap.roots() {
        [r] => Ok(*r),
        _ => Err("a zk Poseidon2 commitment is a single-root cap".into()),
    }
}

/// Records the kind of every witness block written: two witnesses of the same kind sequence are read by the same
/// program without misalignment.
#[derive(Default)]
struct Kinds(Vec<u8>);

impl WitnessWriter<C> for Kinds {
    fn write_bit(&mut self, _: bool) {
        self.0.push(0);
    }
    fn write_var(&mut self, _: <C as zkm_recursion_compiler::ir::Config>::N) {
        self.0.push(1);
    }
    fn write_felt(&mut self, _: F) {
        self.0.push(2);
    }
    fn write_ext(&mut self, _: EF) {
        self.0.push(3);
    }
}

impl ZkShardValues {
    /// The witness of a decoded zk shard proof, after the native verifier's key-independent decode checks: the
    /// machine-level public values equal the shard's, lane zero, no global round, no global proof of work, the
    /// canonical empty fields (`check_canonical_shard`), the opening carried as bytes in its canonical encoding, a
    /// single-root cap, the commit's shape its area's, the protocol's stacking height.
    pub fn from_proof(
        shard_public_values: &[F],
        global_chain_lane: u8,
        proof: &JaggedShardProof<F, EF>,
    ) -> Result<Self, String> {
        if shard_public_values != proof.public_values.as_slice() {
            return Err("public values mismatch".into());
        }
        if global_chain_lane != 0 {
            return Err("a zk shard names no lane".into());
        }
        if !proof.preceding_rounds.is_empty() || proof.global_pow_witness.is_some() {
            return Err("a zk shard has no global round and no global proof of work".into());
        }
        if proof.opened_values.chips.len() != proof.chip_heights.len() {
            return Err("one opening per chip".into());
        }
        for ((_, &h), o) in proof.chip_heights.iter().zip(proof.opened_values.chips.iter()) {
            if !o.preprocessed.next.is_empty()
                || !o.main.next.is_empty()
                || !o.permutation.local.is_empty()
                || !o.permutation.next.is_empty()
                || o.quotient.len() != 1
                || o.log_degree != log2_ceil(h)
            {
                return Err("an opening field no check reads is not empty".into());
            }
        }
        if !proof.row_counts.is_empty()
            || !proof.padding_column_counts.is_empty()
            || !proof.preprocessed_row_counts.is_empty()
            || !proof.padding_row_heights.is_empty()
        {
            return Err("a derived field is not the one the opening determines".into());
        }
        let bytes = match &proof.evaluation_proof {
            EvaluationProof::Bytes(b) => b,
            _ => return Err("a zk shard carries its opening as bytes".into()),
        };
        let bundle = JaggedPcsProofGeneric::<JaggedMmcs>::from_bytes_for_verification(bytes)
            .ok_or_else(|| "bundle deserialize failed".to_string())?;
        if bundle.to_bytes() != *bytes {
            return Err("the bundle bytes are not its canonical encoding".into());
        }
        let a = bundle.commit.area.max(1);
        if bundle.commit.chip_dims != [(1usize, a.next_power_of_two().trailing_zeros())] {
            return Err("the commit's shape is not its area's".into());
        }
        if bundle.commit.log_stacking_height != DEFAULT_LOG_STACKING_HEIGHT {
            return Err("the stacking height is not the protocol's".into());
        }
        let bundle_root = root(&bundle.commit.original_commitment)?;
        let preceding_roots = bundle.preceding_commits.iter().map(root).collect::<Result<Vec<_>, _>>()?;
        let whir = std::panic::catch_unwind(|| host_zk_whir_to_recursive::<JaggedMmcs, Digest>(&bundle.whir_proof))
            .map_err(|_| "the WHIR proof's shape".to_string())?;
        Ok(Self {
            public_values: proof.public_values.clone(),
            main_commitment: proof.main_commitment,
            main_original_commitment: proof.main_original_commitment,
            preprocessed_original_commitment: proof.preprocessed_original_commitment,
            bundle_root,
            preceding_roots,
            gkr: gkr(&proof.logup_gkr_proof),
            zerocheck: psp(&proof.zerocheck_proof),
            opened: JaggedShardOpenedValues {
                chips: proof
                    .opened_values
                    .chips
                    .iter()
                    .map(|o| JaggedChipOpenedValues {
                        preprocessed: JaggedAirOpenedValues { local: o.preprocessed.local.clone() },
                        main: JaggedAirOpenedValues { local: o.main.local.clone() },
                        degree: o.quotient[0].clone(),
                        local_cumulative_sum: o.local_cumulative_sum,
                    })
                    .collect(),
            },
            y_per_chip: bundle.y_per_chip.clone(),
            reduction_rounds: bundle.reduction.rounds.iter().map(|r| r.evals).collect(),
            reduction_point: bundle.reduction.eval_point.clone(),
            q_at_z: bundle.reduction.q_at_z,
            jagged_eval: psp(&bundle.jagged_eval.partial_sumcheck_proof),
            whir,
            heights: proof.chip_heights.clone(),
            bundle_packing: bundle.packing.clone(),
            bundle_area: bundle.commit.area,
        })
    }

    fn kinds(&self) -> Vec<u8> {
        let mut k = Kinds::default();
        self.write(&mut k);
        k.0
    }

    /// The length of every list the witness holds, in a fixed order.
    fn lens(&self) -> Vec<usize> {
        let mut l = Vec::new();
        let ps = |l: &mut Vec<usize>, p: &PartialSumcheckProof<EF>| {
            l.push(p.univariate_polys.len());
            l.extend(p.univariate_polys.iter().map(|u| u.coefficients.len()));
            l.push(p.point_and_eval.0.len());
        };
        l.push(self.public_values.len());
        l.push(self.preceding_roots.len());
        l.push(self.gkr.circuit_output.numerator.len());
        l.push(self.gkr.circuit_output.denominator.len());
        l.push(self.gkr.round_proofs.len());
        for r in &self.gkr.round_proofs {
            ps(&mut l, &r.sumcheck_proof);
        }
        l.push(self.gkr.logup_evaluations.point.len());
        l.push(self.gkr.logup_evaluations.chip_openings.len());
        for o in self.gkr.logup_evaluations.chip_openings.values() {
            l.push(o.main_trace_evaluations_full.as_ref().map_or(usize::MAX, Vec::len));
            l.push(o.preprocessed_trace_evaluations_full.as_ref().map_or(usize::MAX, Vec::len));
        }
        ps(&mut l, &self.zerocheck);
        l.push(self.opened.chips.len());
        for c in &self.opened.chips {
            l.extend([c.preprocessed.local.len(), c.main.local.len(), c.degree.len()]);
        }
        l.push(self.y_per_chip.len());
        l.extend(self.y_per_chip.iter().map(Vec::len));
        l.push(self.reduction_rounds.len());
        l.push(self.reduction_point.len());
        ps(&mut l, &self.jagged_eval);
        let w = &self.whir;
        l.push(w.round_sumcheck_polys.len());
        l.extend(w.round_sumcheck_polys.iter().map(Vec::len));
        l.push(w.round_ood_answers.len());
        l.extend(w.round_ood_answers.iter().map(Vec::len));
        l.push(w.round_commitments.len());
        l.push(w.round_query_openings.len());
        for op in &w.round_query_openings {
            l.push(op.leaves.len());
            for leaf in &op.leaves {
                l.push(leaf.values.len());
                l.extend(leaf.values.iter().map(Vec::len));
                l.push(leaf.ef_values.len());
                l.push(leaf.path.len());
            }
        }
        l.push(w.final_poly.len());
        l.push(w.final_sumcheck_polys.len());
        l.push(w.folding_pow.len());
        l.push(w.batch_evaluations.len());
        l.extend(w.batch_evaluations.iter().map(Vec::len));
        l
    }
}

impl Witnessable<C> for ZkShardValues {
    type WitnessVariable = ZkShardVariables;

    fn read(&self, builder: &mut Builder<C>) -> ZkShardVariables {
        ZkShardVariables {
            public_values: self.public_values.read(builder),
            main_commitment: self.main_commitment.read(builder),
            main_original_commitment: self.main_original_commitment.read(builder),
            preprocessed_original_commitment: self.preprocessed_original_commitment.read(builder),
            bundle_root: self.bundle_root.read(builder),
            preceding_roots: self.preceding_roots.read(builder),
            gkr: self.gkr.read(builder),
            zerocheck: self.zerocheck.read(builder),
            opened: self.opened.read(builder),
            y_per_chip: self.y_per_chip.read(builder),
            reduction: JaggedReductionVariable {
                rounds: self.reduction_rounds.read(builder),
                eval_point: self.reduction_point.read(builder),
                q_at_z: self.q_at_z.read(builder),
            },
            jagged_eval: self.jagged_eval.read(builder),
            whir: read_stacked_whir_from_stream(&self.whir, builder),
        }
    }

    fn write(&self, w: &mut impl WitnessWriter<C>) {
        self.public_values.write(w);
        self.main_commitment.write(w);
        self.main_original_commitment.write(w);
        self.preprocessed_original_commitment.write(w);
        self.bundle_root.write(w);
        self.preceding_roots.write(w);
        self.gkr.write(w);
        self.zerocheck.write(w);
        self.opened.write(w);
        self.y_per_chip.write(w);
        self.reduction_rounds.write(w);
        self.reduction_point.write(w);
        self.q_at_z.write(w);
        self.jagged_eval.write(w);
        write_stacked_whir_to_stream(&self.whir, w);
    }
}

impl ZkShardKey {
    /// The shard's chips in shard order.
    pub fn chips(&self) -> Vec<&MachineChip<SC, A>> {
        self.chip_idx.iter().map(|&i| &self.machine.chips()[i]).collect()
    }

    /// The program's constants from the trusted key `vk` and a reference proof (`reference`, already admitted by
    /// [`ZkShardValues::from_proof`]), whose chip heights and list shapes the program fixes. `max_log_row_count`,
    /// `machine_num_pv` and `has_pv_buses` are the zk machine's. Every key-side check of `verify_shard_zk` that does
    /// not depend on the proof's values is made here, so a key or a height set native refuses has no program.
    pub fn new(
        vk: &StarkVerifyingKey<ZkPoseidon2>,
        reference: ZkShardValues,
        max_log_row_count: usize,
        machine_num_pv: usize,
        has_pv_buses: bool,
    ) -> Result<Self, String> {
        let machine = A::shrink_machine(SC::default());
        let names: Vec<String> = reference.heights.keys().cloned().collect();
        let mut chip_idx: Vec<usize> = Vec::new();
        for n in &names {
            chip_idx.push(
                machine
                    .chips()
                    .iter()
                    .position(|c| c.name() == *n)
                    .ok_or_else(|| format!("the heights name a chip the machine does not have: {n}"))?,
            );
        }
        let refs: Vec<&MachineChip<SC, A>> = chip_idx.iter().map(|&i| &machine.chips()[i]).collect();
        let heights: Vec<usize> = reference.heights.values().copied().collect();
        let n = max_log_row_count;
        let num_pv = reference.public_values.len();
        if machine_num_pv > num_pv {
            return Err("the machine observes more public values than the shard has".into());
        }

        // The key: its preprocessed chips and root.
        let prep_dims: Vec<(String, usize, usize)> =
            vk.chip_information.iter().map(|(name, _, (w, h))| (name.clone(), *w, *h)).collect();
        let mut machine_prep: Vec<(String, usize)> = machine
            .chips()
            .iter()
            .filter_map(|c| {
                let w = <A as BaseAir<F>>::preprocessed_width(&c.air);
                (w > 0).then(|| (c.name(), w))
            })
            .collect();
        machine_prep.sort();
        if prep_dims.len() != machine_prep.len()
            || prep_dims.iter().zip(&machine_prep).any(|((kn, kw, _), (mn, mw))| kn != mn || kw != mw)
        {
            return Err("the key's preprocessed chips are not the machine's".into());
        }
        let prep_root = if prep_dims.is_empty() { None } else { Some(root(&vk.commit)?) };

        // The transcript after `vk.observe_into`.
        let mut ch = zkm_pcs::ZkPoseidon2Challenger::new();
        vk.observe_into(&mut ch);
        let sponge = ch.sponge().clone();

        // Heights (verify_shard_zk's prologue checks).
        let random_rows = zkm_pcs::shard_level::zk::zk_random_rows::<F, EF>();
        let mut constrained = Vec::with_capacity(refs.len());
        for (chip, &h) in refs.iter().zip(&heights) {
            zkm_pcs::shard_level::zk::check_zk_chip(*chip)?;
            if h > 1usize << n {
                return Err(format!("chip {}: height above the row cube", chip.name()));
            }
            let main_width = chip.width();
            let prep_width = chip.preprocessed_width();
            let prep_height = prep_dims.iter().find(|(nm, _, _)| *nm == chip.name()).map(|(_, _, h)| *h);
            let cut = if main_width == 0 {
                match prep_height {
                    Some(p) if p == h => h,
                    _ => return Err(format!("chip {}: no main columns, not the key's height", chip.name())),
                }
            } else {
                zkm_pcs::shard_level::zk::constrained_height(h, main_width, random_rows)
                    .ok_or_else(|| format!("chip {}: height cannot hold the random rows", chip.name()))?
            };
            if prep_width > 0 && prep_height != Some(cut) {
                return Err(format!("chip {}: constrained height is not the key's", chip.name()));
            }
            constrained.push(cut);
        }
        let max_arity = refs
            .iter()
            .flat_map(|c| c.sends().iter().chain(c.receives().iter()))
            .map(|i| i.values.len() + 1)
            .max()
            .unwrap_or(1);
        let beta_seed_dim = max_arity.next_power_of_two().trailing_zeros() as usize;
        let i_vars = crate::logup_gkr_zk::num_interaction_variables::<SC, A>(&refs);
        let layout = ZkCellLayout::for_shard(<EF as BasedVectorSpace<F>>::DIMENSION, n, i_vars);

        // The packing, from the key and the heights (verify_zk_opening's geometry, run forwards).
        let lsh = DEFAULT_LOG_STACKING_HEIGHT as usize;
        let cube = 1usize << n;
        let mut round_counts: Vec<Vec<(usize, usize)>> = Vec::new();
        if !prep_dims.is_empty() {
            round_counts.push(prep_dims.iter().map(|(_, w, h)| (*h, *w)).collect());
        }
        round_counts.push(refs.iter().zip(&heights).map(|(c, &h)| (h, c.width())).collect());
        let mut padding_heights = Vec::new();
        let mut round_areas = Vec::new();
        for round in &round_counts {
            let total: usize = round.iter().map(|(h, w)| h * w).sum();
            let area = zkm_pcs::jagged::committed_dense_len(total, lsh);
            let pads = zkm_pcs::jagged::round_padding_heights(total, area, None, lsh, cube)
                .ok_or_else(|| "a round's padding split".to_string())?;
            round_areas.push(pads.iter().fold(total, |a, h| a + h));
            padding_heights.push(pads);
        }
        let column_counts = zkm_pcs::jagged_pcs::canonical_column_counts(&round_counts, &padding_heights);
        let col_heights = zkm_pcs::jagged_pcs::canonical_column_heights(&round_counts, &padding_heights);
        let mut offsets = Vec::with_capacity(col_heights.len() + 1);
        let mut acc = 0usize;
        for h in &col_heights {
            offsets.push(acc);
            acc += h;
        }
        offsets.push(acc);
        let total_values = acc;
        let log_dense_size = if total_values == 0 { 0 } else { total_values.next_power_of_two().trailing_zeros() as usize };
        let packing = PackingMeta {
            offsets: offsets.clone(),
            total_values,
            log_dense_size,
            column_counts,
            round_counts,
            padding_heights,
            ..reference.bundle_packing.clone()
        };
        zkm_pcs::jagged_pcs::check_canonical_packing(&packing, "zk rec key")?;
        let widths: Vec<usize> = refs.iter().map(|c| c.width()).collect();
        let point0 = vec![EF::ZERO; n];
        let (infos, _, _) = build_jagged_verify_inputs(&packing, &widths, &point0);
        let jagged_shape = ZkJaggedShape {
            chip_infos: infos.iter().map(|i| (i.row_count, i.column_count)).collect(),
            offsets,
            total_values,
            log_dense_size,
            log_stacking_height: lsh,
        };
        let whir_config = <ZkPoseidon2 as WhirRing>::whir_config(lsh);
        drop(refs);
        let template_kinds = reference.kinds();
        let template_lens = reference.lens();
        let key = Self {
            machine,
            chip_idx,
            heights,
            constrained,
            max_log_row_count: n,
            machine_num_pv,
            num_pv,
            has_pv_buses,
            beta_seed_dim,
            gkr_grinding_bits: zkm_pcs::logup_gkr::GKR_GRINDING_BITS,
            layout,
            prefix_state: sponge.sponge_state,
            prefix_input: sponge.input_buffer.clone(),
            prefix_output: sponge.output_buffer.clone(),
            prep_dims,
            prep_root,
            packing,
            jagged_shape,
            round_areas,
            whir_config,
            lsh,
            template: reference.clone(),
            template_kinds,
            template_lens,
        };
        key.admit(&reference)?;
        Ok(key)
    }

    /// The key-dependent admission checks: the heights are the program's, the bundle's packing and area are the
    /// key's, the openings have the machine's widths and every list has the program's length. Native refuses every
    /// proof failing the packing, area and width checks; a proof of other heights (or another list shape) may be
    /// accepted natively but has no witness in this program.
    pub fn admit(&self, v: &ZkShardValues) -> Result<(), String> {
        let names: Vec<String> = self.chips().iter().map(|c| c.name()).collect();
        if v.heights.keys().cloned().collect::<Vec<_>>() != names
            || v.heights.values().copied().collect::<Vec<_>>() != self.heights
        {
            return Err("shape: the chip heights are not the program's".into());
        }
        // The bundle's packing must be the key's. A zero-width chip's claimed height is read by no check natively
        // (`check_round_geometry` skips it, it adds no column), so it is not compared here either.
        let p = &v.bundle_packing;
        let k = &self.packing;
        let rounds_ok = p.round_counts.len() == k.round_counts.len()
            && p.round_counts.iter().zip(&k.round_counts).all(|(a, b)| {
                a.len() == b.len() && a.iter().zip(b).all(|(&(ha, wa), &(hb, wb))| wa == wb && (wb == 0 || ha == hb))
            });
        if !rounds_ok
            || p.offsets != k.offsets
            || p.total_values != k.total_values
            || p.log_dense_size != k.log_dense_size
            || p.column_counts != k.column_counts
            || p.padding_heights != k.padding_heights
        {
            return Err("the bundle's packing is not the key's".into());
        }
        if v.bundle_area != *self.round_areas.last().unwrap() {
            return Err("the main round's area".into());
        }
        if v.preceding_roots.len() != usize::from(self.prep_root.is_some()) {
            return Err("the bundle's rounds are not the machine's".into());
        }
        for (chip, (o, name)) in self.chips().into_iter().zip(v.opened.chips.iter().zip(&names)) {
            if o.main.local.len() != chip.width() || o.preprocessed.local.len() != chip.preprocessed_width() {
                return Err(format!("opening width of {name}"));
            }
            let g = v.gkr.logup_evaluations.chip_openings.get(name);
            let gm = g.and_then(|g| g.main_trace_evaluations_full.as_ref()).map_or(0, Vec::len);
            let gp = g.and_then(|g| g.preprocessed_trace_evaluations_full.as_ref()).map_or(0, Vec::len);
            if gm != chip.width() || gp != chip.preprocessed_width() {
                return Err(format!("LogUp-GKR opening width of {name}"));
            }
        }
        if v.gkr.logup_evaluations.chip_openings.keys().cloned().collect::<Vec<_>>() != names {
            return Err("shape: the LogUp-GKR openings do not name the shard's chips".into());
        }
        if v.public_values.len() != self.num_pv {
            return Err("public values length".into());
        }
        if v.lens() != self.template_lens || v.kinds() != self.template_kinds {
            return Err("shape: a list's length is not the program's".into());
        }
        Ok(())
    }
}

/// The zk shard verifier in the circuit; see the module documentation. Panics (at build time) only on a key whose
/// shape the stages do not support.
pub fn verify_zk_shard(builder: &mut Builder<C>, key: &ZkShardKey, v: &ZkShardVariables) {
    let refs: Vec<&MachineChip<SC, A>> = key.chips();
    let n = key.max_log_row_count;
    let felt = |b: &mut Builder<C>, x: usize| -> Felt<F> { b.constant(F::from_usize(x)) };

    // ---- transcript header: the key (constant), the machine's public values, the shard prologue
    let mut ch = DuplexChallengerVariable::<C> {
        sponge_state: core::array::from_fn(|i| builder.constant(key.prefix_state[i])),
        input_buffer: key.prefix_input.iter().map(|&x| builder.constant(x)).collect(),
        output_buffer: key.prefix_output.iter().map(|&x| builder.constant(x)).collect(),
    };
    assert_eq!(v.public_values.len(), key.num_pv, "public values length");
    for &pv in &v.public_values[..key.machine_num_pv] {
        ch.observe(builder, pv);
    }
    for &pv in &v.public_values {
        ch.observe(builder, pv);
    }
    for &c in &v.main_commitment {
        ch.observe(builder, c);
    }
    let count = felt(builder, refs.len());
    ch.observe(builder, count);
    for (chip, &h) in refs.iter().zip(&key.heights) {
        let name = chip.name();
        let hv = felt(builder, h);
        ch.observe(builder, hv);
        let lv = felt(builder, name.len());
        ch.observe(builder, lv);
        for byte in name.bytes() {
            let bv = felt(builder, byte as usize);
            ch.observe(builder, bv);
        }
    }

    // ---- the bundle's commitments
    for i in 0..8 {
        // the bundle's main root is the observed main commitment
        builder.assert_felt_eq(v.bundle_root[i], v.main_commitment[i]);
        // check_canonical_shard: the main original commitment is the main commitment, the preprocessed one zero
        builder.assert_felt_eq(v.main_original_commitment[i], v.main_commitment[i]);
        builder.assert_felt_eq(v.preprocessed_original_commitment[i], F::ZERO);
    }
    assert_eq!(v.preceding_roots.len(), usize::from(key.prep_root.is_some()), "preceding round count");
    if let (Some(r), Some(p)) = (key.prep_root, v.preceding_roots.first()) {
        // the preprocessed round is the key's
        for i in 0..8 {
            builder.assert_felt_eq(p[i], r[i]);
        }
    }

    // ---- masked LogUp-GKR
    let degree_bits: Vec<Vec<Ext<F, EF>>> = v.opened.chips.iter().map(|c| c.degree.clone()).collect();
    let mut claims: Vec<ZkCellClaimVariable<C>> = verify_logup_gkr_zk::<C, SC, A, _>(
        builder,
        &v.gkr,
        &refs,
        &degree_bits,
        &key.constrained,
        &key.layout,
        n,
        key.beta_seed_dim,
        key.has_pv_buses,
        key.gkr_grinding_bits,
        &mut ch,
    );

    // ---- masked zerocheck (binds the degree bits to the observed heights and the cumulative sums to zero)
    claims.push(verify_zerocheck_zk::<C, SC, A, _>(
        builder,
        &refs,
        &v.zerocheck,
        &v.gkr.logup_evaluations,
        &v.public_values,
        n,
        &mut ch,
        &v.opened,
        &key.heights,
        &key.constrained,
        &key.layout,
    ));

    // ---- jagged opening: the column groups are the very opened values the zerocheck consumed
    let zero: Ext<F, EF> = builder.constant(EF::ZERO);
    let mut opened_main: Vec<Vec<Ext<F, EF>>> = Vec::new();
    let rounds = key.packing.round_counts.len();
    for r in 0..rounds {
        if r + 1 == rounds {
            opened_main.extend(v.opened.chips.iter().map(|c| c.main.local.clone()));
        } else {
            for (name, _, _) in &key.prep_dims {
                let idx = refs.iter().position(|c| c.name() == *name).expect("a preprocessed chip is absent");
                opened_main.push(v.opened.chips[idx].preprocessed.local.clone());
            }
        }
        opened_main.extend(core::iter::repeat_n(vec![zero], key.packing.padding_heights[r].len()));
    }
    assert_eq!(opened_main.len(), key.jagged_shape.chip_infos.len(), "the cross-bind's column groups");
    let z_row = v.zerocheck.point_and_eval.0.clone();
    let out = verify_jagged_zk::<C, _>(
        builder,
        &key.jagged_shape,
        &z_row,
        &v.y_per_chip,
        &opened_main,
        &v.reduction,
        &v.jagged_eval,
        &mut ch,
    );
    let total_stripes: usize = key.round_areas.iter().map(|a| a >> key.lsh).sum();
    let target_dim = key.lsh + total_stripes.max(1).next_power_of_two().trailing_zeros() as usize;
    assert_eq!(out.z_star.len(), target_dim, "the reduction's point is not the opening's");

    // ---- hiding WHIR opening of [preprocessed (the key's root), main (the observed commitment)]
    let mut commitments: Vec<[Felt<F>; 8]> = Vec::new();
    if let Some(r) = key.prep_root {
        commitments.push(core::array::from_fn(|i| builder.constant(r[i])));
    }
    commitments.push(v.main_commitment);
    let jagged = ZkJaggedInputVariable {
        rho: out.rho,
        w_at_z: out.w_at_z,
        final_claim: out.final_claim,
        jagged_offset: key.layout.jagged,
        blind_offset: key.layout.end,
    };
    RecursiveZkWhirVerifier::<SC> {
        config: key.whir_config.clone(),
        log_stacking_height: key.lsh as u32,
        _hasher: Default::default(),
    }
    .verify::<C, _>(builder, &commitments, &key.round_areas, &out.z_star, &v.whir, &claims, &jagged, &mut ch);
}
