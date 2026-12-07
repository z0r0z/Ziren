//! Replay of a real proof's hiding WHIR opening in the circuit: the opening's inputs and transcript come from
//! [`zkm_pcs::jagged_zk::ZkWhirCapture`] (armed around a native verification of the whole proof), the circuit's
//! challenger starts from the captured sponge, and [`mutants`] are the opening's tampered twins.
use alloc::{format, string::String, sync::Arc, vec::Vec};

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use zkm_pcs::jagged_pcs::JaggedMmcs;
use zkm_pcs::jagged_zk::ZkWhirCapture;
use zkm_pcs::whir::zk::verify_zk_whir_rounds;
use zkm_pcs::zk_p2::ZkPoseidon2Challenger;
use zkm_pcs::{InnerChallenge as EF, InnerVal as F};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Felt};

use crate::challenger::DuplexChallengerVariable;
use crate::whir_circuit::{read_stacked_whir_from_stream, write_stacked_whir_to_stream};
use crate::witness::{WitnessBlock, Witnessable};
use crate::zk_whir_circuit::{
    host_zk_whir_to_recursive, RecursiveZkWhirVerifier, ZkCellClaimVariable, ZkJaggedInputVariable,
};

pub type Capture = ZkWhirCapture<ZkPoseidon2Challenger, JaggedMmcs>;
type HP = zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;

/// The native opening on the capture (its own transcript copy).
pub fn native(c: &Capture) -> bool {
    let mut ch = c.challenger.clone();
    verify_zk_whir_rounds::<ZkPoseidon2Challenger, JaggedMmcs>(
        c.mmcs.clone(),
        c.config.clone(),
        c.log_stacking_height,
        &c.commitments,
        &c.areas,
        &c.point,
        &c.proof,
        &c.shard_claims,
        c.jagged,
        &mut ch,
    )
    .is_ok()
}

/// A claim's weights as ef cells: every native weight group is `w·e_l` on cells `o..o+5` (both
/// `ef_cell_weights` and `mask_claim_weights` give exactly that). `None` when a claim is not of that shape.
pub fn as_cells(weights: &[(usize, EF)]) -> Option<Vec<(usize, EF)>> {
    if weights.len() % 5 != 0 {
        return None;
    }
    let mut out = Vec::new();
    for g in weights.chunks(5) {
        let (o, w) = g[0];
        for (l, &(ol, wl)) in g.iter().enumerate() {
            let e = EF::from_basis_coefficients_fn(|i| if i == l { F::ONE } else { F::ZERO });
            if ol != o + l || wl != w * e {
                return None;
            }
        }
        out.push((o, w));
    }
    Some(out)
}

/// The circuit on the capture, executed in the recursion runtime: whether every assertion held.
pub fn circuit(c: &Capture) -> bool {
    let host = host_zk_whir_to_recursive::<JaggedMmcs, [F; 8]>(&c.proof);
    let roots: Vec<[F; 8]> = c
        .commitments
        .iter()
        .map(|cap| {
            assert_eq!(cap.roots().len(), 1, "replay: cap height 0");
            cap.roots()[0]
        })
        .collect();
    let cells: Vec<Vec<(usize, EF)>> =
        c.shard_claims.iter().map(|cl| as_cells(&cl.weights).expect("replay: a claim is not ef cells")).collect();
    let sponge = c.challenger.sponge();

    let mut builder = Builder::<InnerConfig>::default();
    let commit_vars: Vec<[Felt<F>; 8]> =
        roots.iter().map(|d| core::array::from_fn(|i| d[i].read(&mut builder))).collect();
    let point_vars: Vec<_> = c.point.iter().map(|x| x.read(&mut builder)).collect();
    let claim_vars: Vec<ZkCellClaimVariable<InnerConfig>> = c
        .shard_claims
        .iter()
        .zip(&cells)
        .map(|(cl, cs)| ZkCellClaimVariable {
            value: cl.value.read(&mut builder),
            cells: cs.iter().map(|&(o, w)| (o, w.read(&mut builder))).collect(),
            mask: None,
        })
        .collect();
    let jv = ZkJaggedInputVariable {
        rho: c.jagged.rho.read(&mut builder),
        w_at_z: c.jagged.w_at_z.read(&mut builder),
        final_claim: c.jagged.final_claim.read(&mut builder),
        jagged_offset: c.jagged.jagged_offset,
        blind_offset: c.jagged.blind_offset,
    };
    let proof_var = read_stacked_whir_from_stream(&host, &mut builder);
    let sponge_state: [Felt<F>; 16] = core::array::from_fn(|i| sponge.sponge_state[i].read(&mut builder));
    let input_buffer: Vec<Felt<F>> = sponge.input_buffer.iter().map(|x| x.read(&mut builder)).collect();
    let output_buffer: Vec<Felt<F>> = sponge.output_buffer.iter().map(|x| x.read(&mut builder)).collect();
    let mut challenger = DuplexChallengerVariable::<InnerConfig> { sponge_state, input_buffer, output_buffer };
    RecursiveZkWhirVerifier::<HP> {
        config: c.config.clone(),
        log_stacking_height: c.log_stacking_height,
        _hasher: Default::default(),
    }
    .verify::<InnerConfig, _>(&mut builder, &commit_vars, &c.areas, &point_vars, &proof_var, &claim_vars, &jv, &mut challenger);

    let mut ws: Vec<WitnessBlock<InnerConfig>> = Vec::new();
    for d in &roots {
        for f in d {
            Witnessable::<InnerConfig>::write(f, &mut ws);
        }
    }
    for x in &c.point {
        Witnessable::<InnerConfig>::write(x, &mut ws);
    }
    for (cl, cs) in c.shard_claims.iter().zip(&cells) {
        Witnessable::<InnerConfig>::write(&cl.value, &mut ws);
        for (_, w) in cs {
            Witnessable::<InnerConfig>::write(w, &mut ws);
        }
    }
    for x in [&c.jagged.rho, &c.jagged.w_at_z, &c.jagged.final_claim] {
        Witnessable::<InnerConfig>::write(x, &mut ws);
    }
    write_stacked_whir_to_stream::<InnerConfig, _>(&host, &mut ws);
    for x in sponge.sponge_state.iter().chain(&sponge.input_buffer).chain(&sponge.output_buffer) {
        Witnessable::<InnerConfig>::write(x, &mut ws);
    }

    let ops = builder.into_operations();
    let mut compiler = zkm_recursion_compiler::circuit::AsmCompiler::<InnerConfig>::default();
    let program = Arc::new(compiler.compile(ops));
    let mut runtime = zkm_recursion_core::Runtime::<F, EF, _>::new(program, HP::default().perm.clone());
    runtime.witness_stream.extend(ws);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || runtime.run().is_ok())).unwrap_or(false)
}

/// The opening's tampered twins: every transcript value, the ends of every query's rows and path, every
/// disclosed coefficient, and the stage inputs.
pub fn mutants(c: &Capture) -> Vec<(String, Capture)> {
    let mut cases: Vec<(String, Capture)> = Vec::new();
    let mut add = |name: String, f: &dyn Fn(&mut Capture)| {
        let mut m = c.clone();
        f(&mut m);
        cases.push((name, m));
    };
    let p = &c.proof;
    for l in 0..p.batch_evaluations.len() {
        for k in 0..p.batch_evaluations[l].len() {
            add(format!("batch {l}/{k}"), &move |m| m.proof.batch_evaluations[l][k] += EF::ONE);
        }
    }
    add("batch pow".into(), &|m| m.proof.batch_grinding_witness += F::ONE);
    for k in 0..p.whir_proof.folding_pow.len() {
        add(format!("fold pow {k}"), &move |m| m.proof.whir_proof.folding_pow[k].0 += F::ONE);
    }
    add("final pow".into(), &|m| m.proof.whir_proof.final_pow.0 += F::ONE);
    for r in 0..p.whir_proof.round_sumcheck_polys.len() {
        for v in 0..p.whir_proof.round_sumcheck_polys[r].len() {
            for k in 0..p.whir_proof.round_sumcheck_polys[r][v].0.len() {
                add(format!("msg {r}/{v}/{k}"), &move |m| m.proof.whir_proof.round_sumcheck_polys[r][v].0[k] += EF::ONE);
            }
        }
    }
    for v in 0..p.whir_proof.final_sumcheck_polys.len() {
        for k in 0..p.whir_proof.final_sumcheck_polys[v].0.len() {
            add(format!("final msg {v}/{k}"), &move |m| m.proof.whir_proof.final_sumcheck_polys[v].0[k] += EF::ONE);
        }
    }
    for r in 0..p.whir_proof.round_ood_answers.len() {
        for k in 0..p.whir_proof.round_ood_answers[r].len() {
            add(format!("ood {r}/{k}"), &move |m| m.proof.whir_proof.round_ood_answers[r][k] += EF::ONE);
        }
    }
    for r in 0..p.whir_proof.round_commitments.len() {
        add(format!("root {r}"), &move |m| {
            let mut roots = m.proof.whir_proof.round_commitments[r].roots().to_vec();
            roots[0][0] += F::ONE;
            m.proof.whir_proof.round_commitments[r] = p3_symmetric::MerkleCap::new(roots);
        });
    }
    for r in 0..p.whir_proof.round_query_openings.len() {
        let nl = p.whir_proof.round_query_openings[r].leaves.len();
        for q in [0, nl / 2, nl - 1] {
            let leaf = &p.whir_proof.round_query_openings[r].leaves[q];
            for mi in 0..leaf.values.len() {
                let w = leaf.values[mi].len();
                for vi in [0, w / 2, w - 1] {
                    add(format!("row {r}/{q}/{mi}/{vi}"), &move |m| {
                        m.proof.whir_proof.round_query_openings[r].leaves[q].values[mi][vi] += F::ONE
                    });
                }
            }
            for pi in 0..leaf.proof.len() {
                add(format!("path {r}/{q}/{pi}"), &move |m| {
                    m.proof.whir_proof.round_query_openings[r].leaves[q].proof[pi][pi % 8] += F::ONE
                });
            }
        }
    }
    for k in 0..p.whir_proof.final_poly.len() {
        add(format!("disclosed {k}"), &move |m| m.proof.whir_proof.final_poly[k] += EF::ONE);
    }
    for i in 0..c.shard_claims.len() {
        add(format!("claim value {i}"), &move |m| m.shard_claims[i].value += EF::ONE);
        add(format!("claim weight {i}"), &move |m| {
            for w in m.shard_claims[i].weights.iter_mut().take(5) {
                w.1 += w.1;
            }
        });
    }
    add("jagged final".into(), &|m| m.jagged.final_claim += EF::ONE);
    add("jagged rho".into(), &|m| m.jagged.rho += EF::ONE);
    add("jagged w".into(), &|m| m.jagged.w_at_z += EF::ONE);
    for k in 0..c.point.len() {
        add(format!("point {k}"), &move |m| m.point[k] += EF::ONE);
    }
    for k in 0..c.commitments.len() {
        add(format!("commitment {k}"), &move |m| {
            let mut roots = m.commitments[k].roots().to_vec();
            roots[0][1] += F::ONE;
            m.commitments[k] = p3_symmetric::MerkleCap::new(roots);
        });
    }
    cases
}
