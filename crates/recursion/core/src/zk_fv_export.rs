//! FV export: every compress-machine chip (the machine step 4 is proven on; a superset of the shrink chips)'s constraints (as a DAG) and lookups (as linear forms),
//! written to `$ZK_FV_OUT/<chip>.txt` for the determinism checker (`fv/rec-det/det.py`).
//!
//! Line format:
//! - `chip <name> prep <w> main <w> pv <n>`
//! - `n <id> c <u32>` | `n <id> v p|m|pub <i>` | `n <id> sel first|last|trans`
//!   | `n <id> + <a> <b>` | `n <id> - <a> <b>` | `n <id> neg <a>` | `n <id> * <a> <b>`
//! - `con <id>` (one base constraint, `= 0`)
//! - `lk send|recv <kind> mult <lin> vals <lin>;<lin>;...` where `<lin>` is `const p:i:w m:i:w ...`
use std::{collections::HashMap, fmt::Write as _, sync::Arc};

use p3_air::{BaseAir, BaseEntry, BaseLeaf, SymbolicExpr, SymbolicExpression};
use p3_field::{PrimeCharacteristicRing, PrimeField32};
use p3_koala_bear::KoalaBear as F;
use zkm_pcs::{air::capture_machine_constraints, koala_bear_poseidon2::KoalaBearPoseidon2, MachineAir};

use crate::machine::RecursionAir;

struct Dag {
    out: String,
    ids: HashMap<*const SymbolicExpression<F>, usize>,
    next: usize,
}

impl Dag {
    fn node(&mut self, e: &SymbolicExpression<F>) -> usize {
        let key = e as *const _;
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        let line = match e {
            SymbolicExpr::Leaf(BaseLeaf::Variable(v)) => match v.entry {
                BaseEntry::Preprocessed { offset } => {
                    assert_eq!(offset, 0, "recursion chips are single-row");
                    format!("v p {}", v.index)
                }
                BaseEntry::Main { offset } => {
                    assert_eq!(offset, 0, "recursion chips are single-row");
                    format!("v m {}", v.index)
                }
                BaseEntry::Public => format!("v pub {}", v.index),
                BaseEntry::Periodic => panic!("no periodic columns expected"),
            },
            SymbolicExpr::Leaf(BaseLeaf::IsFirstRow) => "sel first".into(),
            SymbolicExpr::Leaf(BaseLeaf::IsLastRow) => "sel last".into(),
            SymbolicExpr::Leaf(BaseLeaf::IsTransition) => "sel trans".into(),
            SymbolicExpr::Leaf(BaseLeaf::Constant(c)) => format!("c {}", c.as_canonical_u32()),
            SymbolicExpr::Add { x, y, .. } => {
                let (a, b) = (self.arc(x), self.arc(y));
                format!("+ {a} {b}")
            }
            SymbolicExpr::Sub { x, y, .. } => {
                let (a, b) = (self.arc(x), self.arc(y));
                format!("- {a} {b}")
            }
            SymbolicExpr::Mul { x, y, .. } => {
                let (a, b) = (self.arc(x), self.arc(y));
                format!("* {a} {b}")
            }
            SymbolicExpr::Neg { x, .. } => {
                let a = self.arc(x);
                format!("neg {a}")
            }
        };
        let id = self.next;
        self.next += 1;
        writeln!(self.out, "n {id} {line}").unwrap();
        self.ids.insert(key, id);
        id
    }
    fn arc(&mut self, e: &Arc<SymbolicExpression<F>>) -> usize {
        self.node(e.as_ref())
    }
}

/// A lookup column as `const p:i:w m:i:w ...`, read off by evaluating it on unit vectors.
fn lin(col: &p3_air::VirtualPairCol<F>, pw: usize, mw: usize) -> String {
    let zp = vec![F::ZERO; pw];
    let zm = vec![F::ZERO; mw];
    let c: F = col.apply::<F, F>(&zp, &zm);
    let mut s = format!("{}", c.as_canonical_u32());
    for i in 0..pw {
        let mut p = zp.clone();
        p[i] = F::ONE;
        let w = col.apply::<F, F>(&p, &zm) - c;
        if w != F::ZERO {
            write!(s, " p:{i}:{}", w.as_canonical_u32()).unwrap();
        }
    }
    for i in 0..mw {
        let mut m = zm.clone();
        m[i] = F::ONE;
        let w = col.apply::<F, F>(&zp, &m) - c;
        if w != F::ZERO {
            write!(s, " m:{i}:{}", w.as_canonical_u32()).unwrap();
        }
    }
    s
}

#[test]
fn zk_fv_export_compress_chips() {
    let Ok(dir) = std::env::var("ZK_FV_OUT") else {
        eprintln!("set ZK_FV_OUT to export");
        return;
    };
    std::fs::create_dir_all(&dir).unwrap();
    let machine = RecursionAir::<F, 3>::compress_machine(KoalaBearPoseidon2::default());
    for chip in machine.chips() {
        let (pw, mw) = (chip.preprocessed_width(), chip.width());
        let cons = capture_machine_constraints::<F, _>(&chip.air);
        assert!(cons.extension_constraints().is_empty(), "{}: extension constraints", chip.air.name());
        let mut dag = Dag { out: String::new(), ids: HashMap::new(), next: 0 };
        let mut body = String::new();
        for c in cons.base_constraints() {
            let id = dag.node(c);
            writeln!(body, "con {id}").unwrap();
        }
        for (dir_name, lks) in [("send", chip.sends()), ("recv", chip.receives())] {
            for lk in lks {
                let vals: Vec<String> = lk.values.iter().map(|v| lin(v, pw, mw)).collect();
                writeln!(
                    body,
                    "lk {dir_name} {:?} {:?} mult {} vals {}",
                    lk.kind,
                    lk.scope,
                    lin(&lk.multiplicity, pw, mw),
                    vals.join(";")
                )
                .unwrap();
            }
        }
        let text = format!(
            "chip {} prep {pw} main {mw} pv {}\n{}{}",
            chip.air.name(),
            machine.num_pv_elts(),
            dag.out,
            body
        );
        std::fs::write(format!("{dir}/{}.txt", chip.air.name()), text).unwrap();
        eprintln!("exported {} ({} constraints)", chip.air.name(), cons.base_constraints().len());
    }
}
