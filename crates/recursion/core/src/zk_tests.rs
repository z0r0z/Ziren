//! Shard-level tests of the zero-knowledge compact shrink ring on the
//! recursion machine (feature `zk`): an honest round trip, rejection of
//! every mutated proof field and of AIR violations on the last real rows,
//! acceptance of the (constraint-violating) random rows, and the
//! linear-leakage test under fixed challenges (feature `zk-test-hooks`).
//! Run in release mode.

use std::iter::once;
use std::sync::Arc;

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField32};
use p3_koala_bear::{KoalaBear, Poseidon2InternalLayerKoalaBear};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::shard_level::shard_proof::EvaluationProof;
use zkm_pcs::shrink::{CompactMmcs, Keccak256Suite};
use zkm_pcs::{
    CpuProver, MachineProof, MachineProver, StarkGenericConfig, ZKMCoreOpts, ZkCompactShrink,
};

use crate::machine::RecursionAir;
use crate::runtime::{instruction as instr, BaseAluOpcode, RecursionProgram, Runtime};
use crate::{Block, ExecutionRecord, MemAccessKind};

type F = KoalaBear;
type EF = <KoalaBearPoseidon2 as StarkGenericConfig>::Challenge;
type A = RecursionAir<F, 3>;
type SC = ZkCompactShrink<Keccak256Suite>;
type Bundle = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric<CompactMmcs<Keccak256Suite>>;

/// Fibonacci to `n`, then `a + b` of two hinted values checked against 12:
/// every witness pair summing to 12 proves the same (empty) statement.
pub(crate) fn hinted_program(n: u32) -> Arc<RecursionProgram<F>> {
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
    let mut program =
        RecursionProgram::new(crate::RawProgram::from_linear(instructions), 0, Vec::new(), None);
    program.total_memory = program.computed_total_memory();
    Arc::new(program)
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
        roots[0][0] ^= 1;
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
