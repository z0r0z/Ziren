//! Trusted machine export for the EVM zk shrink verifier (copied into the zk fork as
//! `crates/prover/examples/zk_export_air.rs`, built with `--features zk`). Adapted from OPSuccinct `f7fcb14`
//! `crates/ziren-shrink-export/src/machine.rs` (the AIR RPN export and its parity checks), for the zk machine.
//!
//!   zk_export_air <genuine zk_shrink.bin> <application_vk.bin> <public_values.bin> <out machine.json>
//!
//! Every exported AIR is checked against the native constraint folder on the genuine opening and on three
//! unrelated rows. The proof's own values are not exported: the packet comes from the strict decoder.
use std::collections::HashMap;

use p3_air::symbolic::{BaseEntry, BaseLeaf, SymbolicExpr, SymbolicExpression};
use p3_air::{Air, BaseAir, PairCol, VirtualPairCol};
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField32};
use p3_koala_bear::KoalaBear as F;
use p3_uni_stark::{AirLayout, SymbolicAirBuilder};
use serde_json::{json, Value};
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::{air::LookupScope, air::MachineAir, InnerChallenge as E, MachineProver};
use zkm_pcs::ZkP2VerifierData;
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::{components::DefaultProverComponents, shrink::zk_p2::decode_zk_p2_strict, HashableKey, ZKMProver, ZKMVerifyingKey};

type Zk = zkm_pcs::ZkPoseidon2;

fn affine(c: &VirtualPairCol<F>) -> Value {
    json!({"constant":c.constant_term().as_canonical_u32(),"weights":c.column_weights().iter().map(|(col,w)|{
        let (kind,index)=match col{PairCol::Main(i)=>(0,i),PairCol::Preprocessed(i)=>(1,i)};
        json!([kind,index,w.as_canonical_u32()])
    }).collect::<Vec<_>>()})
}

struct Rpn {
    ops: Vec<(u8, u32, u32)>,
    memo: HashMap<usize, u32>,
    main: usize,
    prep: usize,
}

impl Rpn {
    fn emit(&mut self, e: &SymbolicExpression<F>) -> u32 {
        let ptr = e as *const _ as usize;
        if let Some(&id) = self.memo.get(&ptr) {
            return id;
        }
        let id = match e {
            SymbolicExpr::Leaf(BaseLeaf::Constant(c)) => 0x80000000 | c.as_canonical_u32(),
            SymbolicExpr::Leaf(BaseLeaf::Variable(v)) => match v.entry {
                BaseEntry::Main { offset } => {
                    assert_eq!(offset, 0, "next-row AIR requires an explicit mapping");
                    v.index as u32
                }
                BaseEntry::Preprocessed { offset } => {
                    assert_eq!(offset, 0, "next-row AIR requires an explicit mapping");
                    (self.main + v.index) as u32
                }
                BaseEntry::Public => (self.main + self.prep + v.index) as u32,
                _ => panic!("periodic columns need an explicit verifier mapping"),
            },
            SymbolicExpr::Add { x, y, .. } | SymbolicExpr::Sub { x, y, .. } | SymbolicExpr::Mul { x, y, .. } => {
                let a = self.emit(x);
                let b = self.emit(y);
                let op = match e {
                    SymbolicExpr::Add { .. } => 0,
                    SymbolicExpr::Sub { .. } => 1,
                    _ => 2,
                };
                self.op(op, a, b)
            }
            SymbolicExpr::Neg { x, .. } => {
                let b = self.emit(x);
                self.op(1, 0x80000000, b)
            }
            _ => panic!("row selectors are unsupported by the native shard folder"),
        };
        self.memo.insert(ptr, id);
        id
    }

    fn op(&mut self, op: u8, a: u32, b: u32) -> u32 {
        let id = (self.main + self.prep + zkm_pcs::PROOF_MAX_NUM_PVS + self.ops.len()) as u32;
        self.ops.push((op, a, b));
        id
    }

    fn run(&self, inputs: &[E], roots: &[u32], alpha: E) -> E {
        let mut v = inputs.to_vec();
        let get = |v: &[E], id: u32| if id & 0x80000000 != 0 { E::from_u32(id & 0x7fffffff) } else { v[id as usize] };
        for &(op, a, b) in &self.ops {
            let (a, b) = (get(&v, a), get(&v, b));
            v.push(match op {
                0 => a + b,
                1 => a - b,
                _ => a * b,
            });
        }
        roots.iter().fold(E::ZERO, |acc, &id| acc * alpha + get(&v, id))
    }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() == 4, "zk_export_air <zk_shrink.bin> <application_vk.bin> <public_values.bin> <out>");
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let zk: ZKMReduceProof<Zk> =
        decode_zk_p2_strict(&std::fs::read(&a[0])?).map_err(|e| anyhow::anyhow!("{e}"))?;
    let trusted = ZkP2VerifierData::from_trusted_key(zk.vk.clone());
    let app: ZKMVerifyingKey = bincode::deserialize(&std::fs::read(&a[1])?)?;
    let raw = std::fs::read(&a[2])?;
    let public_values = bincode::deserialize::<ZKMPublicValues>(&raw).unwrap_or_else(|_| ZKMPublicValues::from(&raw));
    prover
        .verify_zk_p2_with(&zk, &app, &trusted, &public_values)
        .map_err(|e| anyhow::anyhow!("genuine proof: {e:?}"))?;
    let statement = prover.zk_shrink_statement(&app, &public_values);

    let zk_prover = zkm_prover::shrink::zk_p2::zk_p2_prover();
    let machine = zk_prover.machine();
    let shard = &zk.proof.jagged_shard_proof;
    let mut chips = Vec::new();
    let mut chip_refs = Vec::new();
    for (index, chip) in machine.shard_chips_named(&shard.chip_heights).enumerate() {
        chip_refs.push(chip);
        let main = chip.air.width();
        let prep = BaseAir::<F>::preprocessed_width(&chip.air);
        assert!(chip.sends.iter().chain(&chip.receives).all(|l| l.scope == LookupScope::Local));
        let mut builder = SymbolicAirBuilder::<F>::new(AirLayout {
            main_width: main,
            preprocessed_width: prep,
            num_public_values: zkm_pcs::PROOF_MAX_NUM_PVS,
            ..Default::default()
        });
        chip.air.eval(&mut builder);
        let expressions = builder.base_constraints();
        assert!(builder.extension_constraints().is_empty());
        let mut rpn = Rpn { ops: Vec::new(), memo: HashMap::new(), main, prep };
        let roots = expressions.iter().map(|e| rpn.emit(e)).collect::<Vec<_>>();
        let opening = &shard.opened_values.chips[index];
        for trial in 0..=3usize {
            let mut changed = opening.clone();
            let mut pv = zk.proof.public_values.clone();
            let mut alpha = E::from_basis_coefficients_fn(|i| F::from_usize(i + 7));
            if trial > 0 {
                for (i, x) in changed.main.local.iter_mut().chain(changed.preprocessed.local.iter_mut()).enumerate() {
                    *x = E::from_basis_coefficients_fn(|j| F::from_usize((i + 11) * (j + 3) * (trial + 7) + trial));
                }
                pv = (0..pv.len()).map(|i| F::from_usize(i * 19 + trial * 31)).collect();
                alpha = E::from_basis_coefficients_fn(|j| F::from_usize(j * 3 + trial + 11));
            }
            let mut inputs = changed.main.local.clone();
            inputs.extend(&changed.preprocessed.local);
            inputs.extend(pv.iter().copied().map(E::from));
            let expected = zkm_pcs::shard_level::constraint_folder::eval_constraints_shard_host(chip, &changed, alpha, &pv);
            assert_eq!(rpn.run(&inputs, &roots, alpha), expected, "AIR export parity, chip {}, trial {trial}", chip.name());
        }
        let lookups = chip.sends.iter().map(|l| (l, true)).chain(chip.receives.iter().map(|l| (l, false))).map(|(l, send)| {
            json!({"send":send,"kind":l.argument_index(),"multiplicity":affine(&l.multiplicity),
                   "multiplicity_constant_on_main":zkm_pcs::shard_level::zk::multiplicity_is_constant_on_main(l),
                   "values":l.values.iter().map(affine).collect::<Vec<_>>()})
        }).collect::<Vec<_>>();
        chips.push(json!({"name":chip.name(),"main_width":main,"prep_width":prep,"air_ops":rpn.ops,"air_roots":roots,"lookups":lookups}));
    }
    let pv = zkm_recursion_core::air::RECURSION_PUBLIC_VALUES_COL_MAP;
    let canonical = |xs: &[F]| xs.iter().map(|v| v.as_canonical_u32()).collect::<Vec<_>>();
    let vk = &zk.vk;
    let metadata = json!({
        "suite":"keccak256-v1",
        "key_id":hex::encode(trusted.id()),
        "chips":chips,
        "vk":{"root":vk.commit.roots()[0].iter().map(|x| x.as_canonical_u32()).collect::<Vec<_>>(),"pc_start":vk.pc_start.as_canonical_u32(),
              "prep":vk.chip_information.iter().map(|(n,d,(w,h))|json!([n,w,h,d.shift.as_canonical_u32(),d.log_size])).collect::<Vec<_>>()},
        "max_log_row_count":machine.max_log_row_count(),
        "num_pv_elts":machine.num_pv_elts(),
        "public_value_buses":machine.has_public_value_buses(),
        "random_rows":zkm_pcs::shard_level::zk::zk_random_rows::<F, E>(),
        "interaction_variables":zkm_pcs::shard_level::zk::num_interaction_variables(&chip_refs),
        "skip_domain":zkm_pcs::shard_level::univariate_skip::skip_domain::<F>().iter().map(|x|x.as_canonical_u32()).collect::<Vec<_>>(),
        "statement":canonical(&statement),
        "public_binding":{"application":canonical(&app.hash_koalabear()),"recursion_root":canonical(&prover.recursion_vk_root),
            "application_offset":pv.zkm_vk_digest[0],"root_offset":pv.vk_root[0],"complete_offset":pv.is_complete,
            "execution_offset":pv.contains_execution_shard,"exit_offset":pv.exit_code,
            "committed_offset":pv.committed_value_digest[0].0[0],"digest_offset":pv.digest[0],
            "digest_inputs":pv.zkm_vk_digest.iter().copied()
                .chain(pv.committed_value_digest.iter().flat_map(|w| w.0.iter().copied()))
                .chain(std::iter::once(pv.exit_code)).chain(pv.vk_root.iter().copied()).collect::<Vec<_>>()},
        "gkr_grinding_bits":zkm_pcs::logup_gkr::gkr_grinding_bits(),
        "whir_config":zkm_pcs::whir::jagged::whir_config_for_profile(zkm_pcs::whir::jagged::WhirProfile::ZkPoseidon2, 21),
        "poseidon_constants":zkm_primitives::RC_16_38.iter().map(|r|canonical(r)).collect::<Vec<_>>(),
    });
    std::fs::write(&a[3], serde_json::to_vec(&metadata)?)?;
    eprintln!("exported {} chips", chip_refs.len());
    Ok(())
}
