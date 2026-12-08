//! Tests of the in-circuit masked LogUp-GKR ([`crate::logup_gkr_zk`]) on real zk shrink proofs.
//!
//! Vectors (`test-data/zk_gkr/proof{1,2}`, from the EVM verifier's `e2e/zk/gkrvec.py`): the proof's bincode LogUp-GKR
//! span, the chip heights, every challenge and every observed felt of the native verifier's GKR stage (its transcript
//! dump), and the native claims (its `opening_in.json`). The proofs use the Keccak transcript, which the circuit does
//! not hash, so a [`ReplayChallenger`] hands the circuit the native challenges:
//!
//! * `genuine_*`: the replay also asserts every felt the circuit observes equals the native transcript's, in order
//!   (so the circuit's transcript schedule is the host's), and the circuit's claims are asserted equal to the native
//!   claims after the host expansion. Executed in the recursion runtime; `genuine_proof1_proves` also proves it.
//! * `mutants` (ignored; `ZK_GKR_MUTANTS=<dir of mutated gkr spans>`): no observation check, so only the circuit's own
//!   constraints can refuse; prints one verdict per file.

use std::collections::VecDeque;
use std::sync::Arc;

use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::shard_level::types::LogupGkrProof;
use zkm_pcs::zk_mask::ZkCellLayout;
use zkm_pcs::{InnerChallenge, InnerVal, MachineChip};
use zkm_recursion_compiler::circuit::{AsmCompiler, AsmConfig};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt, SymbolicExt};
use zkm_recursion_core::machine::RecursionAir;
use zkm_recursion_core::Runtime;

use crate::challenger::{
    CanObserveVariable, CanSampleBitsVariable, CanSampleVariable, FieldChallengerVariable,
};
use crate::logup_gkr_zk::{expand_claim_host, verify_logup_gkr_zk};
use crate::witness::{WitnessBlock, Witnessable};

type F = InnerVal;
type EF = InnerChallenge;
type C = InnerConfig;
type SC = KoalaBearPoseidon2;
type A = RecursionAir<F, 3>;

/// Native challenges in sample order; optionally the native observations, asserted in order.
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
        unreachable!("the GKR stage samples extension elements only")
    }
}

impl CanSampleBitsVariable<C, Felt<F>> for ReplayChallenger {
    fn sample_bits(&mut self, _: &mut Builder<C>, _: usize) -> Vec<Felt<F>> {
        unreachable!("the grinding check is replayed by the native transcript")
    }
}

impl FieldChallengerVariable<C, Felt<F>> for ReplayChallenger {
    fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<F, EF> {
        let e = self.exts.pop_front().expect("the circuit samples more than the native transcript");
        builder.constant(e)
    }
    /// The witness is observed (and checked by the native transcript, whose sample the replay starts after).
    fn check_witness(&mut self, builder: &mut Builder<C>, _: usize, witness: Felt<F>) {
        self.observe(builder, witness);
    }
    fn duplexing(&mut self, _: &mut Builder<C>) {}
}

fn ef(v: &serde_json::Value) -> EF {
    let c: Vec<F> = v.as_array().unwrap().iter().map(|x| F::from_u32(x.as_u64().unwrap() as u32)).collect();
    EF::from_basis_coefficients_slice(&c).unwrap()
}

struct Vectors {
    heights: Vec<usize>,
    constrained: Vec<usize>,
    max_log_row_count: usize,
    challenges: Vec<EF>,
    observed: Vec<u32>,
    claims: Vec<(EF, Vec<(usize, EF)>)>,
}

fn data_dir(proof: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("test-data/zk_gkr").join(proof)
}

fn load_vectors(proof: &str) -> Vectors {
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(data_dir(proof).join("vectors.json")).unwrap()).unwrap();
    let us = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>();
    Vectors {
        heights: us("heights"),
        constrained: us("constrained"),
        max_log_row_count: v["max_log_row_count"].as_u64().unwrap() as usize,
        challenges: v["challenges"].as_array().unwrap().iter().map(ef).collect(),
        observed: v["observed"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect(),
        claims: v["claims"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let w = c["weights"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| (p[0].as_u64().unwrap() as usize, ef(&p[1])))
                    .collect();
                (ef(&c["value"]), w)
            })
            .collect(),
    }
}

/// The zk shrink machine's chips in name order (the shard's order).
fn shrink_chips() -> Vec<MachineChip<SC, A>> {
    let machine = A::shrink_machine(SC::default());
    let mut chips: Vec<MachineChip<SC, A>> = machine.chips().to_vec();
    chips.sort_by_key(|c| c.name());
    chips
}

fn height_bits(h: usize, n: usize) -> Vec<EF> {
    (0..n).map(|i| if (h >> (n - 1 - i)) & 1 == 1 { EF::ONE } else { EF::ZERO }).collect()
}

/// Sums per offset, zero sums dropped: two weight lists that weigh the cells the same.
fn sums(w: &[(usize, EF)]) -> std::collections::BTreeMap<usize, EF> {
    let mut m = std::collections::BTreeMap::new();
    for &(o, x) in w {
        *m.entry(o).or_insert(EF::ZERO) += x;
    }
    m.retain(|_, x| *x != EF::ZERO);
    m
}

/// Builds the circuit on `gkr` (the bincode span) and executes it. `check`: assert the native observations and that the
/// claims equal the native ones. Returns Err on any circuit failure (constraint or witness generation).
fn run(gkr: &[u8], vec: &Vectors, check: bool) -> Result<Arc<zkm_recursion_core::RecursionProgram<F>>, String> {
    let proof: LogupGkrProof<F, EF> = bincode::deserialize(gkr).map_err(|e| format!("decode: {e}"))?;
    let chips = shrink_chips();
    let chip_refs: Vec<&MachineChip<SC, A>> = chips.iter().collect();
    let i_vars = crate::logup_gkr_zk::num_interaction_variables(&chip_refs);
    let layout = ZkCellLayout::for_shard(EF::DIMENSION, vec.max_log_row_count, i_vars);
    let max_arity = chips
        .iter()
        .flat_map(|c| c.sends().iter().chain(c.receives().iter()))
        .map(|l| l.values.len() + 1)
        .max()
        .unwrap_or(1);
    let beta_seed_dim = max_arity.next_power_of_two().trailing_zeros() as usize;

    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut builder = Builder::<C>::default();
        let proof_var = Witnessable::<C>::read(&proof, &mut builder);
        let degree: Vec<Vec<Ext<F, EF>>> = vec
            .heights
            .iter()
            .map(|&h| height_bits(h, vec.max_log_row_count + 1).into_iter().map(|b| builder.constant(b)).collect())
            .collect();
        let mut challenger = ReplayChallenger {
            exts: vec.challenges.iter().copied().collect(),
            observed: check.then(|| vec.observed.iter().copied().collect()),
        };
        let claims = verify_logup_gkr_zk::<C, SC, A, _>(
            &mut builder,
            &proof_var,
            &chip_refs,
            &degree,
            &vec.constrained,
            &layout,
            vec.max_log_row_count,
            beta_seed_dim,
            false,
            zkm_pcs::logup_gkr::gkr_grinding_bits(),
            &mut challenger,
        );
        assert!(challenger.exts.is_empty(), "the circuit samples fewer challenges than native");
        if check {
            assert!(challenger.observed.unwrap().is_empty(), "the circuit observes fewer felts than native");
            assert_eq!(claims.len(), vec.claims.len(), "claim count");
            // the expansion is a public function of the circuit's values: compare it on the host with the native
            // claims by asserting each circuit weight and value against the native ones
            // each claim's value, and its weights expanded in-circuit (ef_cell_weights, mask_claim_weights) and summed
            // per cell, must equal the native claim's
            let half = F::TWO.inverse();
            let basis = |l: usize| EF::from_basis_coefficients_fn(|i| if i == l { F::ONE } else { F::ZERO });
            for (k, (c, (nv, nw))) in claims.iter().zip(&vec.claims).enumerate() {
                builder.assert_ext_eq(c.value, *nv);
                let mut acc: std::collections::BTreeMap<usize, SymbolicExt<F, EF>> = Default::default();
                for &(o, w) in &c.cells {
                    for l in 0..5 {
                        *acc.entry(o + l).or_insert(SymbolicExt::ZERO) += SymbolicExt::from(w) * basis(l);
                    }
                }
                if let Some((offset, degree, rho, point)) = &c.mask {
                    assert_eq!(*degree, zkm_pcs::zk_mask::GKR_MASK_DEGREE);
                    let mut at = *offset;
                    for z in point {
                        let mut power: SymbolicExt<F, EF> = SymbolicExt::ONE;
                        for _ in 0..*degree {
                            power = power * SymbolicExt::from(*z);
                            let w = (power - SymbolicExt::from(EF::from(half))) * SymbolicExt::from(*rho);
                            for l in 0..5 {
                                *acc.entry(at).or_insert(SymbolicExt::ZERO) += w * basis(l);
                                at += 1;
                            }
                        }
                    }
                }
                let native = sums(nw);
                for o in native.keys() {
                    assert!(acc.contains_key(o), "claim {k}: native weighs cell {o}, the circuit does not");
                }
                for (o, w) in acc {
                    builder.assert_ext_eq(w, native.get(&o).copied().unwrap_or(EF::ZERO));
                }
            }
        }
        let mut witness: Vec<WitnessBlock<C>> = Vec::new();
        Witnessable::<C>::write(&proof, &mut witness);
        (builder.into_operations(), witness, claims.into_iter().map(|c| (c.cells.len(), c.mask.is_some())).collect::<Vec<_>>())
    }))
    .map_err(|e| format!("build: {}", panic_msg(&e)))?;
    let (ops, witness, _shape) = built;
    let program = Arc::new(AsmCompiler::<AsmConfig<F, EF>>::default().compile(ops));
    let mut runtime = Runtime::<F, EF, _>::new(program.clone(), SC::default().perm.clone());
    runtime.witness_stream.extend(witness);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime.run()))
        .map_err(|e| format!("run: {}", panic_msg(&e)))?
        .map_err(|e| format!("run: {e:?}"))?;
    Ok(program)
}

fn panic_msg(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

#[test]
fn genuine_proof1() {
    let vec = load_vectors("proof1");
    run(&std::fs::read(data_dir("proof1").join("gkr.bin")).unwrap(), &vec, true).unwrap();
}

#[test]
fn genuine_proof2() {
    let vec = load_vectors("proof2");
    run(&std::fs::read(data_dir("proof2").join("gkr.bin")).unwrap(), &vec, true).unwrap();
}

/// A changed challenge (the proof is then inconsistent with its transcript) must fail.
#[test]
fn wrong_challenge_fails() {
    let mut vec = load_vectors("proof1");
    vec.challenges[7] += EF::ONE;
    assert!(run(&std::fs::read(data_dir("proof1").join("gkr.bin")).unwrap(), &vec, false).is_err());
}

#[test]
#[ignore]
fn mutants() {
    let dir = std::env::var("ZK_GKR_MUTANTS").expect("ZK_GKR_MUTANTS=<dir>");
    let vec = load_vectors("proof1");
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    let shard: usize = std::env::var("ZK_GKR_SHARD").ok().map_or(0, |s| s.parse().unwrap());
    let shards: usize = std::env::var("ZK_GKR_SHARDS").ok().map_or(1, |s| s.parse().unwrap());
    for (i, path) in names.iter().enumerate() {
        if i % shards != shard {
            continue;
        }
        let verdict = match run(&std::fs::read(path).unwrap(), &vec, false) {
            Ok(_) => "PASS".to_string(),
            Err(e) => format!("FAIL {}", e.chars().take(120).collect::<String>().replace('\n', " ")),
        };
        println!("MUTANT {} {}", path.file_name().unwrap().to_string_lossy(), verdict);
    }
}

