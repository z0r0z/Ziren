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

use crate::challenger::{CanObserveVariable, CanSampleBitsVariable, CanSampleVariable, FieldChallengerVariable};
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

/// The zerocheck stage on `v` (zc.json); `shape` the genuine vectors (heights). `check`: observations and the native claim.
fn run_zc(v: &J, shape: &J, check: bool) -> Result<(), String> {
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

    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut builder = Builder::<C>::default();
        let zc_var = Witnessable::<C>::read(&zc, &mut builder);
        let gkr_var = Witnessable::<C>::read(&gkr, &mut builder);
        let opened_var = Witnessable::<C>::read(&opened, &mut builder);
        let pv_var = Witnessable::<C>::read(&pvs, &mut builder);
        let mut ch = replay(v, check);
        let claim = verify_zerocheck_zk::<C, SC, A, _>(
            &mut builder,
            &chip_refs,
            &zc_var,
            &gkr_var,
            &pv_var,
            n,
            &mut ch,
            &opened_var,
            &heights,
            &constrained,
            &layout,
        );
        if check {
            assert!(ch.exts.is_empty(), "the circuit samples fewer challenges than native");
            assert!(ch.observed.unwrap().is_empty(), "the circuit observes fewer felts than native");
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
        let mut witness: Vec<WitnessBlock<C>> = Vec::new();
        Witnessable::<C>::write(&zc, &mut witness);
        Witnessable::<C>::write(&gkr, &mut witness);
        Witnessable::<C>::write(&opened, &mut witness);
        Witnessable::<C>::write(&pvs, &mut witness);
        (builder.into_operations(), witness)
    }))
    .map_err(|e| format!("build: {}", panic_msg(&e)))?;
    execute(built.0, built.1)
}

/// The jagged stage on `v` (jagged.json); the packing comes from `shape` (the genuine vectors).
fn run_jagged(v: &J, shape: &J, check: bool) -> Result<(), String> {
    let pk = ZkJaggedShape {
        chip_infos: shape["chip_infos"].as_array().unwrap().iter().map(|c| { let c = us(c); (c[0], c[1]) }).collect(),
        offsets: us(&shape["offsets"]),
        total_values: shape["total_values"].as_u64().unwrap() as usize,
        log_dense_size: shape["log_dense_size"].as_u64().unwrap() as usize,
        log_stacking_height: shape["log_stacking_height"].as_u64().unwrap() as usize,
    };
    // A mutant's own packing must be the key's: the circuit has no input for it.
    for k in ["chip_infos", "offsets", "total_values", "log_dense_size", "log_stacking_height"] {
        if v[k] != shape[k] {
            return Err(format!("build: the packing's {k} is not the key's"));
        }
    }
    let z_row = efs(&v["z_row"]);
    let y: Vec<Vec<EF>> = v["y_per_chip"].as_array().unwrap().iter().map(efs).collect();
    let om: Vec<Vec<EF>> = v["opened_main"].as_array().unwrap().iter().map(efs).collect();
    let red = &v["reduction"];
    let rounds: Vec<[EF; 3]> = red["rounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| efs(r).try_into().map_err(|_| "a reduction round is not three evaluations".to_string()))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("build: {e}"))?;
    let eval_point = efs(&red["eval_point"]);
    let q = ef(&red["q_at_z"]);
    let je = psp(&v["jagged_eval"]);

    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut builder = Builder::<C>::default();
        let z_row_v = Witnessable::<C>::read(&z_row, &mut builder);
        let y_v = Witnessable::<C>::read(&y, &mut builder);
        let om_v = Witnessable::<C>::read(&om, &mut builder);
        let red_v = JaggedReductionVariable::<C> {
            rounds: Witnessable::<C>::read(&rounds, &mut builder),
            eval_point: Witnessable::<C>::read(&eval_point, &mut builder),
            q_at_z: Witnessable::<C>::read(&q, &mut builder),
        };
        let je_v = Witnessable::<C>::read(&je, &mut builder);
        let mut ch = replay(v, check);
        let out = verify_jagged_zk::<C, _>(&mut builder, &pk, &z_row_v, &y_v, &om_v, &red_v, &je_v, &mut ch);
        if check {
            assert!(ch.exts.is_empty(), "the circuit samples fewer challenges than native");
            assert!(ch.observed.unwrap().is_empty(), "the circuit observes fewer felts than native");
            let o = &v["out"];
            for (a, b) in out.z_col.iter().zip(efs(&o["z_col"])) {
                builder.assert_ext_eq(*a, b);
            }
            assert_eq!(out.z_col.len(), efs(&o["z_col"]).len());
            builder.assert_ext_eq(out.rho, ef(&o["rho"]));
            for (a, b) in out.z_star.iter().zip(efs(&o["z_star"])) {
                builder.assert_ext_eq(*a, b);
            }
            builder.assert_ext_eq(out.w_at_z, ef(&o["w_at_z"]));
            builder.assert_ext_eq(out.final_claim, ef(&o["final_claim"]));
        }
        let mut witness: Vec<WitnessBlock<C>> = Vec::new();
        Witnessable::<C>::write(&z_row, &mut witness);
        Witnessable::<C>::write(&y, &mut witness);
        Witnessable::<C>::write(&om, &mut witness);
        Witnessable::<C>::write(&rounds, &mut witness);
        Witnessable::<C>::write(&eval_point, &mut witness);
        Witnessable::<C>::write(&q, &mut witness);
        Witnessable::<C>::write(&je, &mut witness);
        (builder.into_operations(), witness)
    }))
    .map_err(|e| format!("build: {}", panic_msg(&e)))?;
    execute(built.0, built.1)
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
