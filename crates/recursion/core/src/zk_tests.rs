//! Shard-level tests of the zero-knowledge compact shrink ring on the
//! recursion machine (feature `zk`): an honest round trip, rejection of
//! every mutated proof field and of AIR violations on the last real rows,
//! acceptance of the (constraint-violating) random rows, and the
//! linear-leakage test under fixed challenges (feature `zk-test-hooks`).
//! The dishonest-prover tests and the leakage test under the real transcript
//! are in `zk_tests_hooked.rs`.  The feature `zk-test-hooks` builds only
//! with `ZKM_ZK_TEST_HOOKS=1` set; run in release mode on one thread:
//! `ZKM_ZK_TEST_HOOKS=1 cargo test --release -p zkm-recursion-core
//! --features zk-test-hooks --lib -- zk_tests --test-threads 1`.
//!
//! The suite runs once per zk ring: `zk_tests_keccak` (the compact Keccak
//! ring) and `zk_tests_p2` (the Poseidon2-KoalaBear ring), each of which
//! names its ring types in its `ring` module and includes this file.

use std::iter::once;
use std::sync::Arc;

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField32};
use p3_koala_bear::{KoalaBear, Poseidon2InternalLayerKoalaBear};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::shard_level::shard_proof::EvaluationProof;
use zkm_pcs::{CpuProver, MachineProof, MachineProver, StarkGenericConfig, ZKMCoreOpts};

use super::ring::{flip_root, RingMmcs, SC};

use crate::machine::RecursionAir;
use crate::runtime::{instruction as instr, BaseAluOpcode, RecursionProgram, Runtime};
use crate::{Block, ExecutionRecord, MemAccessKind};

type F = KoalaBear;
type EF = <KoalaBearPoseidon2 as StarkGenericConfig>::Challenge;
type A = RecursionAir<F, 3>;
type Bundle = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric<RingMmcs>;

/// Fibonacci to `n`, then `a + b` of two hinted values checked against 12:
/// every witness pair summing to 12 proves the same (empty) statement.
pub(crate) fn hinted_program(n: u32) -> Arc<RecursionProgram<F>> {
    let mut program = RecursionProgram::new(
        crate::RawProgram::from_linear(hinted_instructions(n)),
        0,
        Vec::new(),
        None,
    );
    program.total_memory = program.computed_total_memory();
    Arc::new(program)
}

/// The instructions of [`hinted_program`].
pub(crate) fn hinted_instructions(n: u32) -> Vec<crate::Instruction<F>> {
    use crate::runtime::instruction::HintInstr;
    use crate::{Address, Instruction};
    let base = n + 10;
    let (mut a, mut b) = (F::ZERO, F::ONE);
    for _ in 2..=n {
        (a, b) = (b, a + b);
    }
    let instructions = once(instr::mem(MemAccessKind::Write, 1, 0, 0))
        .chain(once(instr::mem(MemAccessKind::Write, 2, 1, 1)))
        .chain((2..=n).map(|i| instr::base_alu(BaseAluOpcode::AddF, 2, i, i - 2, i - 1)))
        .chain(once(instr::mem_single(MemAccessKind::Read, 1, n - 1, a)))
        .chain(once(instr::mem_single(MemAccessKind::Read, 2, n, b)))
        .chain(once(Instruction::Hint(HintInstr {
            output_addrs_mults: vec![
                (Address(F::from_u32(base)), F::ONE),
                (Address(F::from_u32(base + 1)), F::ONE),
            ],
        })))
        .chain(once(instr::base_alu(BaseAluOpcode::AddF, 1, base + 2, base, base + 1)))
        .chain(once(instr::mem(MemAccessKind::Read, 1, base + 2, 12)))
        // One permutation, whose chip's constraints bind every row: the random
        // rows past its real ones violate them.
        .chain((0..16).map(|i| instr::mem(MemAccessKind::Write, 1, base + 10 + i, 7 * i + 1)))
        .chain(once(instr::poseidon2(
            [0; 16],
            core::array::from_fn(|i| base + 30 + i as u32),
            core::array::from_fn(|i| base + 10 + i as u32),
        )))
        .collect::<Vec<_>>();
    instructions
}

pub(crate) fn record(program: &Arc<RecursionProgram<F>>, witness: [u32; 2]) -> ExecutionRecord<F> {
    let mut runtime = Runtime::<F, EF, Poseidon2InternalLayerKoalaBear<16>>::new(
        program.clone(),
        KoalaBearPoseidon2::new().perm,
    );
    runtime.witness_stream =
        witness.iter().map(|&v| Block::from(F::from_u32(v))).collect::<Vec<_>>().into();
    runtime.run().unwrap();
    runtime.record
}

fn prover() -> CpuProver<SC, A> {
    CpuProver::new(A::shrink_machine(SC::default()))
}

fn prove(
    prover: &CpuProver<SC, A>,
    program: &Arc<RecursionProgram<F>>,
    witness: [u32; 2],
) -> (zkm_pcs::StarkVerifyingKey<SC>, MachineProof<SC>) {
    let (pk, vk) = prover.setup(program);
    let mut challenger = prover.machine().config().challenger();
    let proof = prover
        .prove(&pk, vec![record(program, witness)], &mut challenger, ZKMCoreOpts::default())
        .unwrap();
    (vk, proof)
}

fn verify(
    prover: &CpuProver<SC, A>,
    vk: &zkm_pcs::StarkVerifyingKey<SC>,
    proof: &MachineProof<SC>,
) -> Result<(), String> {
    let mut challenger = prover.machine().config().challenger();
    prover.machine().verify(vk, proof, &mut challenger).map_err(|e| format!("{e:?}"))
}

fn bundle(proof: &MachineProof<SC>) -> Bundle {
    match &proof.shard_proofs[0].jagged_shard_proof.evaluation_proof {
        EvaluationProof::Bytes(bytes) => Bundle::from_bytes(bytes).expect("a bundle"),
        _ => panic!("the zk ring opens to bytes"),
    }
}

fn with_bundle(proof: &MachineProof<SC>, edit: impl FnOnce(&mut Bundle)) -> MachineProof<SC> {
    let mut b = bundle(proof);
    edit(&mut b);
    let mut out = proof.clone();
    out.shard_proofs[0].jagged_shard_proof.evaluation_proof = EvaluationProof::Bytes(b.to_bytes());
    out
}

/// Every chip of the shrink machine admits uniform random rows: its
/// lookups' multiplicities ignore the main columns and none is global.
#[test]
fn every_shrink_chip_is_a_zk_chip() {
    let machine = A::shrink_machine(SC::default());
    for chip in machine.chips() {
        zkm_pcs::shard_level::zk::check_zk_chip(chip).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// An honest zk shard proves and verifies, and two proofs of one record
/// differ in every value the verifier reads.
#[test]
fn zk_shard_round_trip() {
    let prover = prover();
    let program = hinted_program(10);
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("an honest zk shard verifies");
    let (_, again) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &again).expect("again");
    let (a, b) = (&proof.shard_proofs[0].jagged_shard_proof, &again.shard_proofs[0].jagged_shard_proof);
    assert_ne!(a.main_commitment, b.main_commitment);
    for (x, y) in a.opened_values.chips.iter().zip(b.opened_values.chips.iter()) {
        if !x.main.local.is_empty() {
            assert_ne!(x.main.local, y.main.local, "openings at z* are re-randomised");
        }
    }
    assert_ne!(a.zerocheck_proof.univariate_polys, b.zerocheck_proof.univariate_polys);
    assert_ne!(a.logup_gkr_proof.circuit_output, b.logup_gkr_proof.circuit_output);
    eprintln!(
        "zk shard proof: {} bytes (bincode)",
        bincode::serialize(&proof.shard_proofs[0]).unwrap().len()
    );
}

/// The hiding budget is enforced by the PROVER (the verifier does not check it): an honest
/// 7-chip shard proves and verifies, its counted column evaluations are two, and the prover's
/// budget check refuses a shard with a third evaluation.
#[test]
fn zk_shard_counts_column_evaluations() {
    use zkm_pcs::shard_level::zk_prover::{
        assert_hiding_budget, counted_column_evaluations, hiding_violations,
    };
    let prover = prover();
    let program = hinted_program(10);
    // the prover itself asserts the budget on what it wrote before returning
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("an honest shard verifies");
    let machine = prover.machine();
    let chips: Vec<_> = machine.chips().iter().collect();
    let layout = zkm_pcs::zk_mask::ZkCellLayout::for_shard(
        5,
        machine.max_log_row_count(),
        zkm_pcs::shard_level::zk::num_interaction_variables(&chips),
    );
    let honest = &proof.shard_proofs[0].jagged_shard_proof;
    let n = counted_column_evaluations(&honest.opened_values, &honest.logup_gkr_proof.logup_evaluations);
    assert_eq!(n, 2, "an honest column is opened at two points");
    assert_eq!(hiding_violations::<SC>(honest, &layout).unwrap(), Vec::<String>::new());
    // a third opening (a `next` row): counted, reported, and the prover's assertion panics
    let mut bad = honest.clone();
    {
        let c = bad.opened_values.chips.iter_mut().find(|c| !c.main.local.is_empty()).unwrap();
        c.main.next = c.main.local.clone();
    }
    let v = hiding_violations::<SC>(&bad, &layout).unwrap();
    assert!(v.iter().any(|l| l.contains("column coordinates")), "{v:?}");
    let refused = std::panic::catch_unwind(|| assert_hiding_budget::<SC>(&bad, &layout));
    assert!(refused.is_err(), "the prover refuses a shard with a third column evaluation");
}

/// Every new proof field and every check is bound: a mutation of the
/// zerocheck's skip message, a multilinear round, the claimed sum, the final
/// evaluation, an opening at either point, a GKR output fraction, a GKR round
/// value or message, the chip heights, the jagged reduction (rounds, point,
/// a nonzero `q_at_z`), the blinded stripe values, the WHIR mask sums, the
/// batching witness, a query leaf, an out-of-domain answer, the disclosed
/// vector or the commitments is rejected.
#[test]
fn zk_shard_rejects_every_mutation() {
    let prover = prover();
    let program = hinted_program(10);
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    let edit = |f: &dyn Fn(&mut zkm_pcs::shard_level::shard_proof::JaggedShardProof<F, EF>)| {
        let mut p = proof.clone();
        f(&mut p.shard_proofs[0].jagged_shard_proof);
        p
    };
    let one = EF::ONE;
    let mut cases: Vec<(&str, MachineProof<SC>)> = vec![
        ("skip message", edit(&|p| p.zerocheck_proof.univariate_polys[0].coefficients[0] += one)),
        ("skip message top", edit(&|p| p.zerocheck_proof.univariate_polys[0].coefficients[60] += one)),
        ("zerocheck round", edit(&|p| p.zerocheck_proof.univariate_polys[1].coefficients[2] += one)),
        ("zerocheck last round", edit(&|p| {
            let k = p.zerocheck_proof.univariate_polys.len() - 1;
            p.zerocheck_proof.univariate_polys[k].coefficients[4] += one
        })),
        ("zerocheck claimed sum", edit(&|p| p.zerocheck_proof.claimed_sum += one)),
        ("zerocheck final eval", edit(&|p| p.zerocheck_proof.point_and_eval.1 += one)),
        ("opening at z*", edit(&|p| {
            let c = p.opened_values.chips.iter_mut().find(|c| !c.main.local.is_empty()).unwrap();
            c.main.local[0] += one
        })),
        ("preprocessed opening at z*", edit(&|p| {
            let c = p.opened_values.chips.iter_mut().find(|c| !c.preprocessed.local.is_empty()).unwrap();
            c.preprocessed.local[0] += one
        })),
        ("GKR grinding witness", edit(&|p| p.logup_gkr_proof.witness += F::ONE)),
        ("GKR output", edit(&|p| p.logup_gkr_proof.circuit_output.numerator[0] += one)),
        ("GKR output denominator", edit(&|p| p.logup_gkr_proof.circuit_output.denominator[1] += one)),
        ("GKR first round value", edit(&|p| p.logup_gkr_proof.round_proofs[0].numerator_0 += one)),
        ("GKR merge round message", edit(&|p| {
            p.logup_gkr_proof.round_proofs[1].sumcheck_proof.univariate_polys[0].coefficients[3] += one
        })),
        ("GKR layer round value", edit(&|p| {
            let k = p.logup_gkr_proof.round_proofs.len() - 1;
            p.logup_gkr_proof.round_proofs[k].denominator_1 += one
        })),
        ("GKR layer message", edit(&|p| {
            let k = p.logup_gkr_proof.round_proofs.len() - 2;
            p.logup_gkr_proof.round_proofs[k].sumcheck_proof.univariate_polys[1].coefficients[5] += one
        })),
        ("GKR opening at ζ", edit(&|p| {
            let o = p.logup_gkr_proof.logup_evaluations.chip_openings.values_mut().find(|o| {
                o.main_trace_evaluations_full.as_ref().is_some_and(|m| !m.is_empty())
            }).unwrap();
            o.main_trace_evaluations_full.as_mut().unwrap()[0] += one
        })),
        ("chip height", edit(&|p| {
            let (_, h) = p.chip_heights.iter_mut().next().unwrap();
            *h += 1
        })),
        ("main commitment", edit(&|p| p.main_commitment[0] += F::ONE)),
    ];
    cases.push(("jagged round", with_bundle(&proof, |b| b.reduction.rounds[0].evals[1] += one)));
    cases.push(("jagged last round", with_bundle(&proof, |b| {
        let k = b.reduction.rounds.len() - 1;
        b.reduction.rounds[k].evals[2] += one
    })));
    cases.push(("jagged q_at_z", with_bundle(&proof, |b| b.reduction.q_at_z += one)));
    cases.push(("jagged point", with_bundle(&proof, |b| b.reduction.eval_point[0] += one)));
    cases.push(("jagged eval proof", with_bundle(&proof, |b| {
        b.jagged_eval.partial_sumcheck_proof.claimed_sum += one
    })));
    cases.push(("column claim", with_bundle(&proof, |b| b.y_per_chip[0][0] += one)));
    for j in 0..bundle(&proof).whir_proof.batch_evaluations[0].len() {
        cases.push(("blinded stripe value", with_bundle(&proof, |b| {
            b.whir_proof.batch_evaluations[0][j] += one
        })));
    }
    for k in 0..bundle(&proof).whir_proof.batch_evaluations[1].len() {
        cases.push(("WHIR mask sum", with_bundle(&proof, |b| b.whir_proof.batch_evaluations[1][k] += one)));
    }
    cases.push(("batching witness", with_bundle(&proof, |b| b.whir_proof.batch_grinding_witness += F::ONE)));
    cases.push(("input query leaf", with_bundle(&proof, |b| {
        b.whir_proof.whir_proof.round_query_openings[0].leaves[1].values[0][3] += F::ONE
    })));
    cases.push(("folded query leaf", with_bundle(&proof, |b| {
        b.whir_proof.whir_proof.round_query_openings[1].leaves[0].values[0][0] += F::ONE
    })));
    cases.push(("final query mask row", with_bundle(&proof, |b| {
        let k = b.whir_proof.whir_proof.round_query_openings.len() - 1;
        b.whir_proof.whir_proof.round_query_openings[k].leaves[0].values[1][0] += F::ONE
    })));
    cases.push(("ood answer", with_bundle(&proof, |b| b.whir_proof.whir_proof.round_ood_answers[0][1] += one)));
    cases.push(("fold message", with_bundle(&proof, |b| {
        b.whir_proof.whir_proof.round_sumcheck_polys[0][2].0[2] += one
    })));
    cases.push(("final fold message", with_bundle(&proof, |b| {
        b.whir_proof.whir_proof.final_sumcheck_polys[0].0[0] += one
    })));
    cases.push(("disclosed vector", with_bundle(&proof, |b| b.whir_proof.whir_proof.final_poly[0] += one)));
    cases.push(("folded commitment", with_bundle(&proof, |b| {
        let mut roots = b.whir_proof.whir_proof.round_commitments[0].roots().to_vec();
        flip_root(&mut roots[0]);
        b.whir_proof.whir_proof.round_commitments[0] = p3_symmetric::MerkleCap::new(roots);
    })));
    cases.push(("fold pow", with_bundle(&proof, |b| b.whir_proof.whir_proof.folding_pow[0].0 += F::ONE)));
    let mut failed = Vec::new();
    for (what, bad) in &cases {
        if verify(&prover, &vk, bad).is_ok() {
            failed.push(*what);
        }
    }
    assert!(failed.is_empty(), "accepted mutations: {failed:?}");
    eprintln!("{} mutations rejected", cases.len());
}

/// A trace that violates the AIR on its last real row, or on the row 16
/// above it (the boundary of the skip blocks), does not verify; the random
/// rows past the real ones violate every constraint and an honest proof
/// carrying them does.
#[test]
fn zk_shard_rejects_violations_on_real_rows() {
    let prover = prover();
    // 126 fibonacci additions and the hinted one fill the ALU's 32 rows of
    // four entries, so its rows h - 1 and h - 16 are live.
    let program = hinted_program(127);
    let (pk, vk) = prover.setup(&program);
    let rec = record(&program, [3, 9]);
    let chip_name = "BaseAlu";
    let traces = prover.generate_traces(&rec).unwrap();
    let h = traces.get(chip_name).unwrap().num_real_entries();
    assert!(h > 16, "the chip needs more than one skip block");
    assert_eq!(h, 32);
    for (row, label) in [(h - 1, "last real row"), (h - 16, "row h - 16"), (0, "first row")] {
        let mut traces = prover.generate_traces(&rec).unwrap();
        let pm = traces.named_traces.get_mut(chip_name).unwrap();
        let mle = pm.inner().as_ref().unwrap();
        let width = pm.num_polynomials();
        let mut values = mle.guts().as_slice().to_vec();
        // The ALU's first output value column: off by one breaks `out = in1 + in2`.
        values[row * width] += F::ONE;
        *pm = zkm_pcs::multilinear::PaddedMle::padded_with_zeros(
            Arc::new(zkm_pcs::whir::mle::Mle::from_row_major(
                p3_matrix::dense::RowMajorMatrix::new(values, width),
            )),
            pm.num_variables(),
        );
        let data = prover.commit(&rec, traces, None);
        let mut challenger = prover.machine().config().challenger();
        pk.observe_into(&mut challenger);
        let proof = prover.open(&pk, data, &mut challenger).unwrap();
        let proof = MachineProof::from_shards(vec![proof]);
        assert!(verify(&prover, &vk, &proof).is_err(), "a violation on the {label} must be rejected");
    }
}

/// Uniform rows violate the permutation chip's constraints, which bind every
/// row; the honest proofs above carry such rows past every chip's real ones
/// and verify, so a violation confined to the random rows is accepted.
#[test]
fn random_rows_violate_the_air() {
    use zkm_pcs::air::MachineAir;
    use rand::{Rng, SeedableRng};
    let machine = A::shrink_machine(SC::default());
    let chip = machine.chips().iter().find(|c| c.name() == "Poseidon2WideDeg3").unwrap();
    let width = p3_air::BaseAir::<F>::width(chip);
    let prep_width = p3_air::BaseAir::<F>::preprocessed_width(chip);
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let row: Vec<F> = (0..width).map(|_| F::from_u32(rng.gen_range(0..F::ORDER_U32))).collect();
    let alpha = EF::from_basis_coefficients_fn(|i| F::from_u32(17 + i as u32));
    let value = zkm_pcs::shard_level::zerocheck_poly::eval_air_constraints_at_row::<F, F, EF, A>(
        chip,
        alpha,
        &[],
        &vec![F::ZERO; prep_width],
        &row,
    );
    assert_ne!(value, EF::ZERO, "a uniform row violates the permutation's constraints");
}

#[cfg(feature = "zk-test-hooks")]
#[path = "zk_tests_hooked.rs"]
mod hooked;

/// Solve `B·x = t` over `F`, or `None` when `t` is outside `B`'s column
/// space (`rank(B) < rank([B | t])`).
#[cfg(feature = "zk-test-hooks")]
fn solve(b: &[Vec<F>], t: &[F]) -> Option<Vec<F>> {
    use p3_field::Field;
    let n = b[0].len();
    let mut m: Vec<Vec<F>> =
        b.iter().zip(t).map(|(row, &v)| row.iter().copied().chain(once(v)).collect()).collect();
    let mut pivots = Vec::new();
    for c in 0..n {
        let r = pivots.len();
        let Some(p) = (r..m.len()).find(|&i| m[i][c] != F::ZERO) else { continue };
        m.swap(r, p);
        let inv = m[r][c].inverse();
        m[r].iter_mut().for_each(|v| *v *= inv);
        let pivot = m[r].clone();
        for (i, row) in m.iter_mut().enumerate() {
            if i != r && row[c] != F::ZERO {
                let f = row[c];
                row.iter_mut().zip(&pivot).for_each(|(v, &p)| *v -= f * p);
            }
        }
        pivots.push(c);
    }
    if m[pivots.len()..].iter().any(|row| row[n] != F::ZERO) {
        return None;
    }
    let mut x = vec![F::ZERO; n];
    for (i, &c) in pivots.iter().enumerate() {
        x[c] = m[i][n];
    }
    Some(x)
}

/// The linear-leakage test (feature `zk-test-hooks`): under fixed
/// challenges and fixed prover randomness, prove one statement with two
/// witnesses (hints `3 + 9` and `5 + 7`) and check that every linear
/// functional of the trace the proof reveals is consistent with both.
///
/// Each main column's openings at the GKR point `ζ` and at the zerocheck
/// point `z*` are `A·w + B·r` over the real cells `w` and the random cells
/// `r`, with `B` the `2·DIM × R` weights of the random rows.  The first
/// proof's view is consistent with the second witness iff `rank(B) =
/// rank([B | O₁ − A·w₂])`; the test solves both systems, checks that the
/// first one returns exactly the random rows the prover drew, and records
/// the rows the second one forces.  The preprocessed openings and the public
/// values are identical, the reduction sends no dense value (`q_at_z = 0`)
/// and the stripe values carry fresh blinds.
///
/// Negative control: the dense polynomial's value at the jagged point
/// differs between `(w₁, r₁)` and `(w₂, r₂')`, so a proof that sent `q(z*)`
/// (review item 2) would be inconsistent with the second witness and this
/// test would catch it.
#[cfg(feature = "zk-test-hooks")]
#[test]
fn zk_linear_leakage_two_witnesses() {
    use p3_matrix::dense::RowMajorMatrix;
    use rand::{rngs::StdRng, SeedableRng};
    use zkm_pcs::air::MachineAir;
    use zkm_pcs::shard_level::zk::{
        append_random_rows, base_rank, random_row_matrix, skip_row_weight, zk_random_rows,
    };
    use super::ring::FixedSC;
    use zkm_pcs::shrink::fixed::set_fixed_seed;
    use zkm_pcs::whir::mle::Mle;
    type FixedBundle = Bundle;
    const CHALLENGE_SEED: u64 = 0x51de;
    const PROVER_SEED: u64 = 0xfeed;
    let dim = <EF as BasedVectorSpace<F>>::DIMENSION;
    let rows = zk_random_rows::<F, EF>();
    let witnesses = [[3u32, 9], [5, 7]];

    let prover = CpuProver::<FixedSC, A>::new(A::shrink_machine(FixedSC::default()));
    let program = hinted_program(127);
    let (pk, vk) = prover.setup(&program);
    let proofs = witnesses.map(|witness| {
        set_fixed_seed(CHALLENGE_SEED);
        zkm_pcs::zk_rng::set_seed(Some(PROVER_SEED));
        let mut challenger = prover.machine().config().challenger();
        let proof = prover
            .prove(&pk, vec![record(&program, witness)], &mut challenger, ZKMCoreOpts::default())
            .unwrap();
        zkm_pcs::zk_rng::set_seed(None);
        let mut challenger = prover.machine().config().challenger();
        prover.machine().verify(&vk, &proof, &mut challenger).expect("a fixed-challenge proof verifies");
        proof
    });
    let (j1, j2) =
        (&proofs[0].shard_proofs[0].jagged_shard_proof, &proofs[1].shard_proofs[0].jagged_shard_proof);
    assert_eq!(proofs[0].shard_proofs[0].public_values, proofs[1].shard_proofs[0].public_values);
    assert_eq!(j1.chip_heights, j2.chip_heights, "one shape");
    let zeta = j1.logup_gkr_proof.logup_evaluations.point.clone();
    let z_star = j1.zerocheck_proof.point_and_eval.0.clone();
    assert_eq!(zeta, j2.logup_gkr_proof.logup_evaluations.point, "fixed challenges");
    assert_eq!(z_star, j2.zerocheck_proof.point_and_eval.0, "fixed challenges");

    let traces = witnesses.map(|w| prover.generate_traces(&record(&program, w)).unwrap());
    // The random rows the first proof carries: the prover's first draw.
    let drawn = {
        let mut t = traces[0].clone();
        zkm_pcs::pad_to_global_family(prover.machine(), &mut t);
        append_random_rows(prover.machine().chips(), t, rows, &mut StdRng::seed_from_u64(PROVER_SEED))
    };
    let eq_lsb_at = |point: &[EF], row: usize| -> EF {
        point.iter().enumerate().fold(EF::ONE, |acc, (i, &x)| {
            acc * if (row >> i) & 1 == 1 { x } else { EF::ONE - x }
        })
    };
    let coords = |e: EF| e.as_basis_coefficients_slice().to_vec();

    let chips: Vec<_> = prover.machine().shard_chips_named(&j1.chip_heights).collect();
    assert_eq!(chips.len(), j1.opened_values.chips.len());
    // Per chip, the random cells (row-major, `R × width`) the first proof's
    // openings force for each witness.
    let mut forced: std::collections::BTreeMap<String, [Vec<F>; 2]> = Default::default();
    let (mut columns, mut witness_chips, mut violating_chips) = (0usize, 0usize, 0usize);
    for (i, chip) in chips.iter().enumerate() {
        let name = chip.name();
        let (o1, o2) = (&j1.opened_values.chips[i], &j2.opened_values.chips[i]);
        let g1 = &j1.logup_gkr_proof.logup_evaluations.chip_openings[&name];
        let g2 = &j2.logup_gkr_proof.logup_evaluations.chip_openings[&name];
        assert_eq!(o1.preprocessed.local, o2.preprocessed.local, "{name}: preprocessed at z*");
        assert_eq!(
            g1.preprocessed_trace_evaluations_full, g2.preprocessed_trace_evaluations_full,
            "{name}: preprocessed at ζ"
        );
        let width = o1.main.local.len();
        if width == 0 {
            continue;
        }
        let h = j1.chip_heights[&name] - rows;
        let real: Vec<Vec<F>> = traces
            .iter()
            .map(|t| {
                let pm = &t[&name];
                assert_eq!((pm.num_polynomials(), pm.num_real_entries()), (width, h), "{name}");
                pm.inner().as_ref().unwrap().guts().as_slice().to_vec()
            })
            .collect();
        let drawn_rows = drawn[&name].inner().as_ref().unwrap().guts().as_slice()[h * width..].to_vec();
        assert_eq!(drawn_rows.len(), rows * width);
        let b = random_row_matrix::<F, EF>(&zeta, &z_star, h, rows);
        assert_eq!(base_rank(b.clone(), rows), 2 * dim, "{name}: the random rows hide its openings");
        let eq_zeta: Vec<EF> = (0..h).map(|row| eq_lsb_at(&zeta, row)).collect();
        let eq_z: Vec<EF> = (0..h).map(|row| skip_row_weight::<F, EF>(&z_star, row)).collect();
        let main_at_zeta = g1.main_trace_evaluations_full.as_ref().unwrap();
        let mut cells = [vec![F::ZERO; rows * width], vec![F::ZERO; rows * width]];
        for k in 0..width {
            for (which, w) in real.iter().enumerate() {
                let (a, z) = (0..h).fold((EF::ZERO, EF::ZERO), |(a, z), row| {
                    let v = w[row * width + k];
                    (a + eq_zeta[row] * v, z + eq_z[row] * v)
                });
                let target: Vec<F> = coords(main_at_zeta[k] - a)
                    .into_iter()
                    .chain(coords(o1.main.local[k] - z))
                    .collect();
                let r = solve(&b, &target).unwrap_or_else(|| {
                    panic!("{name} column {k}: the first proof is inconsistent with witness {which}")
                });
                for (j, v) in r.into_iter().enumerate() {
                    cells[which][j * width + k] = v;
                }
            }
            columns += 1;
        }
        assert!(cells[0] == drawn_rows, "{name}: the openings determine the drawn random rows");
        // The proof verified with these rows past the constrained height.
        let alpha = EF::from_basis_coefficients_fn(|i| F::from_u32(17 + i as u32));
        let prep_width = p3_air::BaseAir::<F>::preprocessed_width(*chip);
        violating_chips += usize::from(
            zkm_pcs::shard_level::zerocheck_poly::eval_air_constraints_at_row::<F, F, EF, A>(
                chip,
                alpha,
                &proofs[0].shard_proofs[0].public_values,
                &vec![F::ZERO; prep_width],
                &drawn_rows[..width],
            ) != EF::ZERO,
        );
        // A chip the witnesses do not touch needs the same random rows.
        assert_eq!(real[0] != real[1], cells[0] != cells[1], "{name}: forced random rows");
        witness_chips += usize::from(real[0] != real[1]);
        forced.insert(name, cells);
    }
    assert!(columns > 0 && witness_chips > 0);
    assert!(violating_chips > 0, "the accepted proof's random rows violate the AIR");

    let bundle_of = |j: &zkm_pcs::shard_level::shard_proof::JaggedShardProof<F, EF>| match &j
        .evaluation_proof
    {
        EvaluationProof::Bytes(bytes) => FixedBundle::from_bytes(bytes).expect("a bundle"),
        _ => panic!("the zk ring opens to bytes"),
    };
    let (b1, b2) = (bundle_of(j1), bundle_of(j2));
    assert_eq!(b1.reduction.q_at_z, EF::ZERO, "the reduction sends no dense value");
    assert_eq!(b2.reduction.q_at_z, EF::ZERO, "the reduction sends no dense value");
    assert_eq!(b1.reduction.eval_point, b2.reduction.eval_point, "fixed challenges");
    assert_eq!(b1.y_per_chip.len(), b2.y_per_chip.len());
    assert_eq!(
        b1.whir_proof.batch_evaluations[0].len(),
        b2.whir_proof.batch_evaluations[0].len(),
        "one blinded value per stripe"
    );

    // Negative control: the main round's share of `q(z*)` for `(w₁, r₁)` and
    // for `(w₂, r₂')`; the preprocessed share is common to both.
    let q_main = |which: usize| -> EF {
        let mut t = traces[which].clone();
        zkm_pcs::pad_to_global_family(prover.machine(), &mut t);
        let views: Vec<zkm_pcs::jagged_pcs::jagged::ChipTraceView> = t
            .iter()
            .map(|(name, pm)| {
                let width = pm.num_polynomials();
                let pm = match (forced.get(name), pm.inner().as_ref()) {
                    (Some(cells), Some(mle)) if width > 0 => {
                        let mut values = mle.guts().as_slice().to_vec();
                        values.extend_from_slice(&cells[which]);
                        zkm_pcs::multilinear::PaddedMle::padded_with_zeros(
                            Arc::new(Mle::from_row_major(RowMajorMatrix::new(values, width))),
                            pm.num_variables(),
                        )
                    }
                    _ => pm.clone(),
                };
                (name.clone(), pm)
            })
            .collect();
        let input = zkm_pcs::jagged_commit_input(&views, None);
        let counts: Vec<(usize, usize)> =
            input.packing.chip_infos.iter().map(|ci| (ci.row_count, ci.column_count)).collect();
        assert_eq!(Some(&counts), b1.packing.round_counts.last(), "the main round's geometry");
        let dense = zkm_pcs::whir::stripes::dense_from_interleaved_mles::<F>(
            &input.interleaved_mles,
            input.area,
        );
        let base = b1.packing.total_values - input.area;
        let mut full = vec![F::ZERO; 1usize << b1.packing.log_dense_size];
        full[base..base + input.area].copy_from_slice(&dense[..input.area]);
        Mle::from_values(full).eval_at(&b1.reduction.eval_point)[0]
    };
    let (q1, q2) = (q_main(0), q_main(1));
    assert_ne!(q1, q2, "a proof that sent q(z*) would be inconsistent with the second witness");
    eprintln!(
        "linear leakage: {columns} main columns in {} chips ({witness_chips} touched by the \
         witness, {violating_chips} whose accepted random rows violate the AIR) consistent with \
         both witnesses (rank 2·DIM = {}), q_at_z = 0, public values equal; control: q(z*) \
         differs",
        forced.len(),
        2 * dim
    );
}
