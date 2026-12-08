//! Witness-forging fuzz over the compress machine (the machine step 4 is proven on).
//!
//! A real program touching every compress chip (base/ext ALU incl. division, select, ext2felt,
//! prefix-sum checks, Poseidon2, hints, public values) is executed and its traces generated.
//! Then every cell of every main trace (all real rows, two padding rows per chip) is perturbed
//! (+1, -1 and a random delta) as a malicious prover would, and the forgery is checked against
//! - the chip's constraints on that row (the exported symbolic constraints, evaluated), and
//! - the memory bus: a cell inside a lookup tuple whose multiplicity is nonzero changes the
//!   multiset, which the LogUp argument refuses (w.h.p. over its challenges).
//!
//! A forgery neither refuses is ACCEPTED and printed with its chip, column and row kind. The
//! controls: the honest traces satisfy every constraint and the honest bus balances.
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use p3_air::{BaseAir, BaseEntry, BaseLeaf, SymbolicExpr, SymbolicExpression};
use p3_field::{PrimeCharacteristicRing, PrimeField32};
use p3_matrix::Matrix;
use rand::{Rng, SeedableRng};
use zkm_pcs::air::capture_machine_constraints;
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::{InnerChallenge as EF, InnerVal as F, MachineAir};
use zkm_recursion_compiler::circuit::CircuitV2Builder;
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt};
use zkm_recursion_core::air::{RecursionPublicValues, RECURSIVE_PROOF_NUM_PV_ELTS};
use zkm_recursion_core::machine::RecursionAir;
use zkm_recursion_core::runtime::ExecutionRecord;
use zkm_primitives::types::RecursionProgramType;

use crate::witness::Witnessable;
use crate::CircuitConfig;

type C = InnerConfig;
type A = RecursionAir<F, 3>;

fn eval(
    e: &SymbolicExpression<F>,
    prep: &[F],
    main: &[F],
    pv: &[F],
    memo: &mut HashMap<*const SymbolicExpression<F>, F>,
) -> F {
    let k = e as *const _;
    if let Some(v) = memo.get(&k) {
        return *v;
    }
    let v = match e {
        SymbolicExpr::Leaf(BaseLeaf::Variable(v)) => match v.entry {
            BaseEntry::Preprocessed { .. } => prep[v.index],
            BaseEntry::Main { .. } => main[v.index],
            BaseEntry::Public => pv[v.index],
            BaseEntry::Periodic => panic!("periodic"),
        },
        SymbolicExpr::Leaf(BaseLeaf::Constant(c)) => *c,
        SymbolicExpr::Leaf(_) => panic!("row selector in a recursion chip"),
        SymbolicExpr::Add { x, y, .. } => eval(x, prep, main, pv, memo) + eval(y, prep, main, pv, memo),
        SymbolicExpr::Sub { x, y, .. } => eval(x, prep, main, pv, memo) - eval(y, prep, main, pv, memo),
        SymbolicExpr::Mul { x, y, .. } => eval(x, prep, main, pv, memo) * eval(y, prep, main, pv, memo),
        SymbolicExpr::Neg { x, .. } => -eval(x, prep, main, pv, memo),
    };
    memo.insert(k, v);
    v
}

/// A program touching every compress chip, and its witness stream.
fn program() -> (zkm_recursion_core::RecursionProgram<F>, Vec<zkm_recursion_core::air::Block<F>>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(11);
    let fs: Vec<F> = (0..8).map(|_| F::from_u32(rng.gen::<u32>() % 0x7f00_0000 + 1)).collect();
    let es: Vec<EF> = (0..3)
        .map(|_| {
            use p3_field::BasedVectorSpace;
            EF::from_basis_coefficients_iter((0..5).map(|_| F::from_u32(rng.gen::<u32>() % 0x7f00_0000 + 1)))
                .unwrap()
        })
        .collect();
    let mut stream = Vec::new();
    Witnessable::<C>::write(&fs, &mut stream);
    Witnessable::<C>::write(&es, &mut stream);

    let mut b = Builder::<C>::new(RecursionProgramType::Compress);
    let x: Vec<Felt<F>> = Witnessable::<C>::read(&fs, &mut b);
    let e: Vec<Ext<F, EF>> = Witnessable::<C>::read(&es, &mut b);
    let add: Felt<F> = b.eval(x[0] + x[1]);
    let sub: Felt<F> = b.eval(x[2] - x[3]);
    let mul: Felt<F> = b.eval(x[4] * x[5]);
    let div: Felt<F> = b.eval(x[6] / x[7]);
    let eadd: Ext<F, EF> = b.eval(e[0] + e[1]);
    let emul: Ext<F, EF> = b.eval(e[0] * e[2]);
    let ediv: Ext<F, EF> = b.eval(e[1] / e[2]);
    let esub: Ext<F, EF> = b.eval(emul - ediv);
    let bits = b.num2bits_v2_f(x[0], 31);
    let sel = C::select_chain_f(&mut b, bits[0], [add, sub], [mul, div]);
    let limbs = b.ext2felt_v2(esub);
    let (lag, felt) = b.prefix_sum_checks_v2(bits[1..5].to_vec(), vec![eadd, emul, ediv, esub]);
    let lagf = b.ext2felt_v2(lag);
    let mut input = sel.clone();
    input.extend(limbs);
    input.extend(lagf);
    input.push(felt);
    let digest = b.poseidon2_hash_v2(&input);
    let zero: Felt<F> = b.eval(F::ZERO);
    let zeros = [zero; RECURSIVE_PROOF_NUM_PV_ELTS];
    let blank: &RecursionPublicValues<Felt<F>> = std::borrow::Borrow::borrow(zeros.as_slice());
    let mut pv = *blank;
    pv.digest = digest;
    b.commit_public_values_v2(pv);
    let program = zkm_recursion_compiler::circuit::AsmCompiler::<C>::default().compile(b.into_operations());
    (program, stream)
}

#[test]
fn zk_trace_fuzz_every_cell() {
    let (program, stream) = program();
    let program = Arc::new(program);
    let mut rt = zkm_recursion_core::Runtime::<F, EF, _>::new(program.clone(), KoalaBearPoseidon2::default().perm.clone());
    rt.witness_stream = stream.into();
    rt.run().expect("honest run");
    let record: ExecutionRecord<F> = std::mem::take(&mut rt.record);
    let machine = A::compress_machine(KoalaBearPoseidon2::default());
    let pv: Vec<F> = record.public_values.as_array().to_vec();

    struct T {
        name: String,
        prep: Vec<Vec<F>>,
        main: Vec<Vec<F>>,
    }
    let mut tables = Vec::new();
    for chip in machine.chips() {
        let main = chip.air.generate_trace(&record, &mut ExecutionRecord::default()).unwrap();
        let prep = chip.air.generate_preprocessed_trace(&*program);
        let h = main.height();
        let rows = |m: &p3_matrix::dense::RowMajorMatrix<F>| -> Vec<Vec<F>> {
            (0..m.height()).map(|i| m.row_slice(i).unwrap().to_vec()).collect()
        };
        let prep = match prep {
            Some(p) => rows(&p),
            None => vec![vec![]; h],
        };
        assert_eq!(prep.len(), h, "{}: prep/main heights", chip.air.name());
        tables.push(T { name: chip.air.name(), prep, main: rows(&main) });
    }

    // Bus key -> balance, over all chips (control: zero).
    let tuple = |lk: &zkm_pcs::Lookup<F>, p: &[F], m: &[F]| -> (F, Vec<u32>) {
        let mult: F = lk.multiplicity.apply::<F, F>(p, m);
        (mult, lk.values.iter().map(|v| v.apply::<F, F>(p, m).as_canonical_u32()).collect())
    };
    let mut bus: BTreeMap<Vec<u32>, F> = BTreeMap::new();
    for (chip, t) in machine.chips().iter().zip(&tables) {
        for r in 0..t.main.len() {
            for (lks, sign) in [(chip.sends(), F::ONE), (chip.receives(), F::NEG_ONE)] {
                for lk in lks {
                    let (mult, vals) = tuple(lk, &t.prep[r], &t.main[r]);
                    if mult != F::ZERO {
                        *bus.entry(vals).or_insert(F::ZERO) += sign * mult;
                    }
                }
            }
        }
    }
    let unbalanced = bus.values().filter(|v| **v != F::ZERO).count();
    assert_eq!(unbalanced, 0, "control: honest memory bus does not balance");

    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let mut report = Vec::new();
    let mut total = (0usize, 0usize, 0usize, 0usize);
    for (chip, t) in machine.chips().iter().zip(&tables) {
        let cons = capture_machine_constraints::<F, _>(&chip.air);
        let cons = cons.base_constraints();
        let holds = |p: &[F], m: &[F]| -> bool {
            let mut memo = HashMap::new();
            cons.iter().all(|c| eval(c, p, m, &pv, &mut memo) == F::ZERO)
        };
        let real_rows: Vec<usize> = (0..t.main.len())
            .filter(|&r| {
                chip.sends().iter().chain(chip.receives()).any(|lk| tuple(lk, &t.prep[r], &t.main[r]).0 != F::ZERO)
            })
            .collect();
        let pad_rows: Vec<usize> = (0..t.main.len()).filter(|r| !real_rows.contains(r)).take(2).collect();
        for &r in real_rows.iter().chain(&pad_rows) {
            let is_real = real_rows.contains(&r);
            assert!(holds(&t.prep[r], &t.main[r]), "control: {} row {r} honest fails", t.name);
            let honest: Vec<(F, Vec<u32>)> =
                chip.sends().iter().chain(chip.receives()).map(|lk| tuple(lk, &t.prep[r], &t.main[r])).collect();
            for col in 0..chip.air.width() {
                for delta in [F::ONE, F::NEG_ONE, F::from_u32(rng.gen::<u32>() % 0x7f00_0000 + 1)] {
                    let mut m = t.main[r].clone();
                    m[col] += delta;
                    total.0 += 1;
                    if !holds(&t.prep[r], &m) {
                        total.1 += 1;
                        continue;
                    }
                    let moved = chip
                        .sends()
                        .iter()
                        .chain(chip.receives())
                        .zip(&honest)
                        .any(|(lk, h)| h.0 != F::ZERO && tuple(lk, &t.prep[r], &m).1 != h.1);
                    if moved {
                        total.2 += 1;
                        continue;
                    }
                    total.3 += 1;
                    report.push((t.name.clone(), col, is_real));
                }
            }
        }
        eprintln!("FUZZ {} width {} real rows {} padding rows checked {}", t.name, chip.air.width(), real_rows.len(), pad_rows.len());
    }
    let mut agg: BTreeMap<(String, bool), std::collections::BTreeSet<usize>> = BTreeMap::new();
    for (n, c, real) in &report {
        agg.entry((n.clone(), *real)).or_default().insert(*c);
    }
    for ((n, real), cols) in &agg {
        eprintln!("ACCEPTED {n} {} cols {:?}", if *real { "REAL-ROW" } else { "padding" }, cols);
    }
    eprintln!(
        "FUZZ total forgeries {} refused-by-constraint {} refused-by-bus {} accepted {}",
        total.0, total.1, total.2, total.3
    );
    // Accepted forgeries on real rows must be dead outputs (no reader): listed above for review.
}
