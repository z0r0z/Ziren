//! Tests of the in-circuit zk zerocheck ([`crate::zerocheck_zk`]) and jagged opening ([`crate::jagged_zk`]) on real zk
//! shrink proofs.
//!
//! Vectors (`test-data/zk_zc/proof{1,2}/{zc,jagged}.json`, from the EVM verifier's `e2e/zk/zcvec.py`, whose reference
//! matches the native verifier's stage dumps on both proofs): every proof value the stage reads, the shape, every
//! challenge it samples and every felt it observes, and the native outputs (the zerocheck's claim; `z_col`, `ρ_J`,
//! `z*`, `w(z*)` and the reduction's final claim). The proofs use the Keccak transcript, which the circuit does not
//! hash, so a replay challenger hands the circuit the native challenges:
//!
//! * `genuine_*`: the replay asserts every felt the circuit observes equals the native transcript's, in order, and
//!   the circuit's outputs are asserted equal to the native ones. Executed in the recursion runtime.
//! * `mutants` (ignored; `ZK_ZC_MUTANTS=<dir>`): each mutant's own transcript (the reference run permissively), no
//!   observation check, so only the circuit's constraints (or its build-time shape checks) can refuse.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::zk_mask::ZkCellLayout;
use p3_air::BaseAir;
use zkm_pcs::{InnerChallenge, InnerVal, MachineAir, MachineChip};
use zkm_recursion_compiler::circuit::{AsmCompiler, AsmConfig};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt, SymbolicExt};
use zkm_recursion_core::machine::RecursionAir;
use zkm_recursion_core::Runtime;

use crate::challenger::{DuplexChallengerVariable, CanObserveVariable, CanSampleBitsVariable, CanSampleVariable, FieldChallengerVariable};
use crate::chip_opened_values::{JaggedAirOpenedValues, JaggedChipOpenedValues, JaggedShardOpenedValues};
use crate::jagged_zk::{verify_jagged_zk, JaggedReductionVariable, ZkJaggedShape};
use crate::logup_proof::{ChipEvaluation, LogUpEvaluations};
use crate::partial_sumcheck::PartialSumcheckProof;
use crate::univariate::UnivariatePolynomial;
use crate::witness::{WitnessBlock, Witnessable};
use crate::zerocheck_zk::verify_zerocheck_zk;

type F = InnerVal;
type EF = InnerChallenge;
type C = InnerConfig;
type SC = KoalaBearPoseidon2;
type A = RecursionAir<F, 3>;
type J = serde_json::Value;

struct ReplayChallenger {
    exts: VecDeque<EF>,
    observed: Option<VecDeque<u32>>,
}

impl CanObserveVariable<C, Felt<F>> for ReplayChallenger {
    fn observe(&mut self, builder: &mut Builder<C>, value: Felt<F>) {
        if let Some(obs) = self.observed.as_mut() {
            let want = obs.pop_front().expect("the circuit observes more than the native transcript");
            builder.assert_felt_eq(value, F::from_u32(want));
        }
    }
}

impl CanSampleVariable<C, Felt<F>> for ReplayChallenger {
    fn sample(&mut self, _: &mut Builder<C>) -> Felt<F> {
        unreachable!("these stages sample extension elements only")
    }
}

impl CanSampleBitsVariable<C, Felt<F>> for ReplayChallenger {
    fn sample_bits(&mut self, _: &mut Builder<C>, _: usize) -> Vec<Felt<F>> {
        unreachable!("these stages sample no bits")
    }
}

impl FieldChallengerVariable<C, Felt<F>> for ReplayChallenger {
    fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<F, EF> {
        // a mutant's permissive transcript may end early; later challenges are then arbitrary
        let e = self.exts.pop_front().unwrap_or(EF::ONE);
        builder.constant(e)
    }
    fn check_witness(&mut self, builder: &mut Builder<C>, _: usize, witness: Felt<F>) {
        self.observe(builder, witness);
    }
    fn duplexing(&mut self, _: &mut Builder<C>) {}
}

fn ef(v: &J) -> EF {
    let c: Vec<F> = v.as_array().unwrap().iter().map(|x| F::from_u32(x.as_u64().unwrap() as u32)).collect();
    EF::from_basis_coefficients_slice(&c).unwrap()
}
fn efs(v: &J) -> Vec<EF> {
    v.as_array().unwrap().iter().map(ef).collect()
}
fn us(v: &J) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}
fn psp(v: &J) -> PartialSumcheckProof<EF> {
    PartialSumcheckProof {
        univariate_polys: v["polys"].as_array().unwrap().iter().map(|p| UnivariatePolynomial::new(efs(p))).collect(),
        claimed_sum: ef(&v["claimed_sum"]),
        point_and_eval: (efs(&v["point"]), ef(&v["eval"])),
    }
}

fn data_dir(proof: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("test-data/zk_zc").join(proof)
}

fn load(dir: &std::path::Path, file: &str) -> J {
    serde_json::from_slice(&std::fs::read(dir.join(file)).unwrap()).unwrap()
}


fn panic_msg(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// Compile and execute; Err on a failed constraint or witness generation.
fn execute(ops: zkm_recursion_compiler::prelude::TracedVec<zkm_recursion_compiler::ir::DslIr<C>>, witness: Vec<WitnessBlock<C>>) -> Result<(), String> {
    let program = Arc::new(AsmCompiler::<AsmConfig<F, EF>>::default().compile(ops));
    let mut runtime = Runtime::<F, EF, _>::new(program, SC::default().perm.clone());
    runtime.witness_stream.extend(witness);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime.run()))
        .map_err(|e| format!("run: {}", panic_msg(&e)))?
        .map_err(|e| format!("run: {e:?}"))
}

fn replay(v: &J, check: bool) -> ReplayChallenger {
    ReplayChallenger {
        exts: efs(&v["challenges"]).into_iter().collect(),
        observed: check.then(|| v["observed"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()),
    }
}

/// Builds the zerocheck stage on `v` (zc.json) into `builder` with challenger `ch`, its witness into `witness`;
/// `shape` the genuine vectors (heights). `check`: the claim must equal the native one. Panics on a shape mismatch.
fn zc_stage<FC: FieldChallengerVariable<C, Felt<F>>>(
    builder: &mut Builder<C>,
    v: &J,
    shape: &J,
    ch: &mut FC,
    check: bool,
    witness: &mut Vec<WitnessBlock<C>>,
) {
    // the zk shrink machine; its chips in name order are the shard's
    let machine = A::shrink_machine(SC::default());
    let mut chip_refs: Vec<&MachineChip<SC, A>> = machine.chips().iter().collect();
    chip_refs.sort_by_key(|c| c.name());
    let chips = &chip_refs;
    let names: Vec<String> = chips.iter().map(|c| c.name()).collect();
    let n = shape["max_log_row_count"].as_u64().unwrap() as usize;
    let heights = us(&shape["heights"]);
    let constrained: Vec<usize> = heights.iter().zip(chips.iter()).map(|(&h, c)| if c.width() == 0 { h } else { h - 10 }).collect();
    let i_vars = crate::logup_gkr_zk::num_interaction_variables::<SC, A>(&chip_refs);
    let layout = ZkCellLayout::for_shard(<EF as BasedVectorSpace<F>>::DIMENSION, n, i_vars);

    let zc = psp(&v["zerocheck"]);
    let gkr = LogUpEvaluations {
        point: efs(&v["gkr_point"]),
        chip_openings: v["gkr_openings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| {
                let main = efs(&o[1]);
                let prep = efs(&o[2]);
                (
                    o[0].as_str().unwrap().to_string(),
                    ChipEvaluation {
                        main_trace_evaluations_full: Some(main),
                        preprocessed_trace_evaluations_full: if prep.is_empty() { None } else { Some(prep) },
                    },
                )
            })
            .collect::<BTreeMap<_, _>>(),
    };
    let opened = JaggedShardOpenedValues {
        chips: v["opened"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| {
                let q = o["quotient"].as_array().unwrap();
                JaggedChipOpenedValues {
                    preprocessed: JaggedAirOpenedValues { local: efs(&o["prep"]) },
                    main: JaggedAirOpenedValues { local: efs(&o["main"]) },
                    // the canonical form has one quotient entry; another count fails the shape (as `check_canonical_shard`)
                    degree: if q.len() == 1 { efs(&q[0]) } else { vec![] },
                    local_cumulative_sum: ef(&o["cumsum"]),
                }
            })
            .collect(),
    };
    let pvs: Vec<F> = us(&v["public_values"]).into_iter().map(|x| F::from_u32(x as u32)).collect();
    assert_eq!(v["chips"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(), names);

    let zc_var = Witnessable::<C>::read(&zc, builder);
    let gkr_var = Witnessable::<C>::read(&gkr, builder);
    let opened_var = Witnessable::<C>::read(&opened, builder);
    let pv_var = Witnessable::<C>::read(&pvs, builder);
    let claim = verify_zerocheck_zk::<C, SC, A, _>(
        builder,
        &chip_refs,
        &zc_var,
        &gkr_var,
        &pv_var,
        n,
        ch,
        &opened_var,
        &heights,
        &constrained,
        &layout,
    );
    if check {
        let native = &v["claim"];
        builder.assert_ext_eq(claim.value, ef(&native["value"]));
        let basis = |l: usize| EF::from_basis_coefficients_fn(|i| if i == l { F::ONE } else { F::ZERO });
        let half = F::TWO.inverse();
        let mut acc: BTreeMap<usize, SymbolicExt<F, EF>> = BTreeMap::new();
        for &(o, w) in &claim.cells {
            for l in 0..5 {
                *acc.entry(o + l).or_insert(SymbolicExt::ZERO) += SymbolicExt::<F, EF>::from(w) * basis(l);
            }
        }
        let (offset, degree, rho, point) = claim.mask.as_ref().expect("the zerocheck claim has a mask");
        assert_eq!(*degree, zkm_pcs::zk_mask::ZEROCHECK_MASK_DEGREE);
        let mut at = *offset;
        for z in point {
            let mut power: SymbolicExt<F, EF> = SymbolicExt::ONE;
            for _ in 0..*degree {
                power = power * SymbolicExt::<F, EF>::from(*z);
                let w = (power - SymbolicExt::<F, EF>::from(half)) * SymbolicExt::<F, EF>::from(*rho);
                for l in 0..5 {
                    *acc.entry(at).or_insert(SymbolicExt::ZERO) += w * basis(l);
                    at += 1;
                }
            }
        }
        let mut nat: BTreeMap<usize, EF> = BTreeMap::new();
        for p in native["weights"].as_array().unwrap() {
            *nat.entry(p[0].as_u64().unwrap() as usize).or_insert(EF::ZERO) += ef(&p[1]);
        }
        for o in nat.keys() {
            assert!(acc.contains_key(o), "native weighs cell {o}, the circuit does not");
        }
        for (o, w) in acc {
            builder.assert_ext_eq(w, nat.get(&o).copied().unwrap_or(EF::ZERO));
        }
    }
    Witnessable::<C>::write(&zc, witness);
    Witnessable::<C>::write(&gkr, witness);
    Witnessable::<C>::write(&opened, witness);
    Witnessable::<C>::write(&pvs, witness);
}

/// Builds the jagged stage on `v` (jagged.json); the packing comes from `shape` (the genuine vectors, standing in for
/// the key's). `check`: the outputs must equal the native ones. Panics on a shape mismatch.
fn jagged_stage<FC: FieldChallengerVariable<C, Felt<F>>>(
    builder: &mut Builder<C>,
    v: &J,
    shape: &J,
    ch: &mut FC,
    check: bool,
    witness: &mut Vec<WitnessBlock<C>>,
) {
    let pk = ZkJaggedShape {
        chip_infos: shape["chip_infos"].as_array().unwrap().iter().map(|c| { let c = us(c); (c[0], c[1]) }).collect(),
        offsets: us(&shape["offsets"]),
        total_values: shape["total_values"].as_u64().unwrap() as usize,
        log_dense_size: shape["log_dense_size"].as_u64().unwrap() as usize,
        log_stacking_height: shape["log_stacking_height"].as_u64().unwrap() as usize,
    };
    // A mutant's own packing must be the key's: the circuit has no input for it.
    for k in ["chip_infos", "offsets", "total_values", "log_dense_size", "log_stacking_height"] {
        assert!(v[k] == shape[k], "the packing's {k} is not the key's");
    }
    let z_row = efs(&v["z_row"]);
    let y: Vec<Vec<EF>> = v["y_per_chip"].as_array().unwrap().iter().map(efs).collect();
    let om: Vec<Vec<EF>> = v["opened_main"].as_array().unwrap().iter().map(efs).collect();
    let red = &v["reduction"];
    let rounds: Vec<[EF; 3]> = red["rounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| efs(r).try_into().expect("a reduction round is not three evaluations"))
        .collect();
    let eval_point = efs(&red["eval_point"]);
    let q = ef(&red["q_at_z"]);
    let je = psp(&v["jagged_eval"]);

    let z_row_v = Witnessable::<C>::read(&z_row, builder);
    let y_v = Witnessable::<C>::read(&y, builder);
    let om_v = Witnessable::<C>::read(&om, builder);
    let red_v = JaggedReductionVariable::<C> {
        rounds: Witnessable::<C>::read(&rounds, builder),
        eval_point: Witnessable::<C>::read(&eval_point, builder),
        q_at_z: Witnessable::<C>::read(&q, builder),
    };
    let je_v = Witnessable::<C>::read(&je, builder);
    let out = verify_jagged_zk::<C, _>(builder, &pk, &z_row_v, &y_v, &om_v, &red_v, &je_v, ch);
    if check {
        let o = &v["out"];
        assert_eq!(out.z_col.len(), efs(&o["z_col"]).len());
        for (a, b) in out.z_col.iter().zip(efs(&o["z_col"])) {
            builder.assert_ext_eq(*a, b);
        }
        builder.assert_ext_eq(out.rho, ef(&o["rho"]));
        for (a, b) in out.z_star.iter().zip(efs(&o["z_star"])) {
            builder.assert_ext_eq(*a, b);
        }
        builder.assert_ext_eq(out.w_at_z, ef(&o["w_at_z"]));
        builder.assert_ext_eq(out.final_claim, ef(&o["final_claim"]));
    }
    Witnessable::<C>::write(&z_row, witness);
    Witnessable::<C>::write(&y, witness);
    Witnessable::<C>::write(&om, witness);
    Witnessable::<C>::write(&rounds, witness);
    Witnessable::<C>::write(&eval_point, witness);
    Witnessable::<C>::write(&q, witness);
    Witnessable::<C>::write(&je, witness);
}

type Ops = zkm_recursion_compiler::prelude::TracedVec<zkm_recursion_compiler::ir::DslIr<C>>;

fn build(f: impl FnOnce(&mut Builder<C>, &mut Vec<WitnessBlock<C>>)) -> Result<(), String> {
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut builder = Builder::<C>::default();
        let mut witness: Vec<WitnessBlock<C>> = Vec::new();
        f(&mut builder, &mut witness);
        let ops: Ops = builder.into_operations();
        (ops, witness)
    }))
    .map_err(|e| format!("build: {}", panic_msg(&e)))?;
    execute(built.0, built.1)
}

/// The zerocheck stage alone, on the replayed Keccak challenges.
fn run_zc(v: &J, shape: &J, check: bool) -> Result<(), String> {
    build(|b, w| {
        let mut ch = replay(v, check);
        zc_stage(b, v, shape, &mut ch, check, w);
        if check {
            assert!(ch.exts.is_empty(), "the circuit samples fewer challenges than native");
            assert!(ch.observed.unwrap().is_empty(), "the circuit observes fewer felts than native");
        }
    })
}

/// The jagged stage alone, on the replayed Keccak challenges.
fn run_jagged(v: &J, shape: &J, check: bool) -> Result<(), String> {
    build(|b, w| {
        let mut ch = replay(v, check);
        jagged_stage(b, v, shape, &mut ch, check, w);
        if check {
            assert!(ch.exts.is_empty(), "the circuit samples fewer challenges than native");
            assert!(ch.observed.unwrap().is_empty(), "the circuit observes fewer felts than native");
        }
    })
}

// ---- the Poseidon2 zk ring: the circuit's own transcript -----------------------------------------------------

/// The native transcript log (`TLOG O <felt>` observe, `TLOG W <felt>` one sampled felt, `TLOG S <stage>` stage start)
/// replayed into the host Poseidon2 duplex sponge, every sample checked against the log. Returns the sponge at the
/// start of each named stage.
fn host_states(log: &str) -> BTreeMap<String, zkm_pcs::InnerChallenger> {
    use p3_challenger::{CanObserve, CanSample};
    let mut ch = zkm_pcs::InnerChallenger::new(zkm_primitives::poseidon2_init());
    let mut out = BTreeMap::new();
    for line in log.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["TLOG", "O", x] => ch.observe(F::from_u32(u32::from_str_radix(x, 16).unwrap())),
            ["TLOG", "W", x] => {
                let s: F = ch.sample();
                assert_eq!(s, F::from_u32(u32::from_str_radix(x, 16).unwrap()), "the host sponge is not the native transcript");
            }
            ["TLOG", "S", name] => {
                out.insert(name.to_string(), ch.clone());
            }
            _ => panic!("transcript line {line}"),
        }
    }
    out
}

fn challenger_var(builder: &mut Builder<C>, h: &zkm_pcs::InnerChallenger) -> DuplexChallengerVariable<C> {
    DuplexChallengerVariable {
        sponge_state: core::array::from_fn(|i| builder.constant(h.sponge_state[i])),
        input_buffer: h.input_buffer.iter().map(|&x| builder.constant(x)).collect(),
        output_buffer: h.output_buffer.iter().map(|&x| builder.constant(x)).collect(),
    }
}

/// Zerocheck then the jagged layer in one program on the circuit's own Poseidon2 challenger, started from the native
/// sponge at the zerocheck's start (the earlier stages observe nothing these mutate). With `check`, the outputs equal
/// native and the circuit's sponge at the end equals the native sponge at the WHIR stage's start: the circuit observed
/// and sampled exactly what native did.
fn run_p2(zv: &J, jv: &J, gz: &J, gj: &J, states: &BTreeMap<String, zkm_pcs::InnerChallenger>, check: bool) -> Result<(), String> {
    build(|b, w| {
        let mut ch = challenger_var(b, &states["zerocheck"]);
        zc_stage(b, zv, gz, &mut ch, check, w);
        jagged_stage(b, jv, gj, &mut ch, check, w);
        if check {
            let end = &states["whir"];
            assert_eq!(ch.input_buffer.len(), end.input_buffer.len(), "input buffer length");
            assert_eq!(ch.output_buffer.len(), end.output_buffer.len(), "output buffer length");
            for (a, &x) in ch.sponge_state.iter().zip(end.sponge_state.iter()) {
                b.assert_felt_eq(*a, x);
            }
            for (a, &x) in ch.input_buffer.iter().zip(end.input_buffer.iter()) {
                b.assert_felt_eq(*a, x);
            }
            for (a, &x) in ch.output_buffer.iter().zip(end.output_buffer.iter()) {
                b.assert_felt_eq(*a, x);
            }
        }
    })
}

fn p2_states() -> BTreeMap<String, zkm_pcs::InnerChallenger> {
    host_states(&std::fs::read_to_string(data_dir("p2").join("transcript.log")).unwrap())
}

#[test]
fn genuine_p2_real_transcript() {
    let dir = data_dir("p2");
    let (zv, jv) = (load(&dir, "zc.json"), load(&dir, "jagged.json"));
    run_p2(&zv, &jv, &zv, &jv, &p2_states(), true).unwrap();
}

/// A transcript that differs anywhere before the zerocheck (one more observed felt) must fail on the real challenger.
#[test]
fn p2_shifted_transcript_fails() {
    use p3_challenger::CanObserve;
    let dir = data_dir("p2");
    let (zv, jv) = (load(&dir, "zc.json"), load(&dir, "jagged.json"));
    let mut states = p2_states();
    states.get_mut("zerocheck").unwrap().observe(F::ONE);
    assert!(run_p2(&zv, &jv, &zv, &jv, &states, false).is_err());
}

/// Every mutant under `ZK_ZC_P2_MUTANTS` (zcvec.py --p2-mutants; all refused natively by `zk_p2_oracle`) on the real
/// challenger, no output check: only the circuit's constraints and shape checks can refuse.
#[test]
#[ignore]
fn p2_mutants() {
    let root = std::path::PathBuf::from(std::env::var("ZK_ZC_P2_MUTANTS").expect("ZK_ZC_P2_MUTANTS=<dir>"));
    let g = data_dir("p2");
    let (gz, gj) = (load(&g, "zc.json"), load(&g, "jagged.json"));
    let states = p2_states();
    println!("MUTANT genuine {}", match run_p2(&gz, &gj, &gz, &gj, &states, false) { Ok(()) => "accept".into(), Err(e) => format!("REFUSE({e})") });
    let mut names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
    names.sort();
    for dir in names {
        let name = dir.file_name().unwrap().to_string_lossy().to_string();
        let r = run_p2(&load(&dir, "zc.json"), &load(&dir, "jagged.json"), &gz, &gj, &states, false);
        let v = match r {
            Ok(()) => "accept".to_string(),
            Err(e) => format!("REFUSE({})", e.chars().take(90).collect::<String>().replace('\n', " ")),
        };
        println!("MUTANT {name} {v}");
    }
}

fn genuine(proof: &str) {
    let dir = data_dir(proof);
    let zc = load(&dir, "zc.json");
    run_zc(&zc, &zc, true).unwrap();
    let jg = load(&dir, "jagged.json");
    run_jagged(&jg, &jg, true).unwrap();
}

#[test]
fn genuine_proof1() {
    genuine("proof1");
}

#[test]
fn genuine_proof2() {
    genuine("proof2");
}

/// A changed challenge (the proof is then inconsistent with its transcript) must fail, in both stages. Not every
/// challenge feeds a check of its own stage: the zerocheck's α and ρ and the jagged layer's ρ_J only shape the claims
/// the hiding opening checks, so those are left out.
#[test]
fn wrong_challenge_fails() {
    let dir = data_dir("proof1");
    let zc = load(&dir, "zc.json");
    for i in [1usize, 2, 4, 10, 20] {
        let mut m = zc.clone();
        m["challenges"][i][0] = J::from((m["challenges"][i][0].as_u64().unwrap() + 1) % 0x7f00_0001);
        assert!(run_zc(&m, &zc, false).is_err(), "zerocheck challenge {i}");
    }
    let jg = load(&dir, "jagged.json");
    for i in [0usize, 8, 10, 40, 83] {
        let mut m = jg.clone();
        m["challenges"][i][0] = J::from((m["challenges"][i][0].as_u64().unwrap() + 1) % 0x7f00_0001);
        assert!(run_jagged(&m, &jg, false).is_err(), "jagged challenge {i}");
    }
}

/// Every mutant directory under `ZK_ZC_MUTANTS` (zcvec.py --mutants): one verdict line per stage.
#[test]
#[ignore]
fn mutants() {
    let root = std::path::PathBuf::from(std::env::var("ZK_ZC_MUTANTS").expect("ZK_ZC_MUTANTS=<dir>"));
    let g = root.join("genuine");
    let (gz, gj) = (load(&g, "zc.json"), load(&g, "jagged.json"));
    let mut names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
    names.sort();
    for dir in names {
        let name = dir.file_name().unwrap().to_string_lossy().to_string();
        if !dir.join("zc.json").exists() {
            println!("MUTANT {name} NOVEC");
            continue;
        }
        let (z, j) = (load(&dir, "zc.json"), load(&dir, "jagged.json"));
        let vz = run_zc(&z, &gz, false);
        let vj = run_jagged(&j, &gj, false);
        let fmt = |r: &Result<(), String>| match r {
            Ok(()) => "accept".to_string(),
            Err(e) => format!("REFUSE({})", e.chars().take(90).collect::<String>().replace('\n', " ")),
        };
        println!("MUTANT {name} zc={} jagged={} ref_zc={} ref_jagged={}", fmt(&vz), fmt(&vj), z["ref_reject"], j["ref_reject"]);
    }
}
